import argparse
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from lightning.pytorch.callbacks import Callback
from torch.utils.data import DataLoader, Dataset

from model import HistoDiffusionModule, _pad_to_multiple, _unpad

try:
    from .histo_perceptual_loss import HistoPerceptualLoss
except ImportError:
    from histo_perceptual_loss import HistoPerceptualLoss


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _require_arg(value: str | None, arg_name: str, env_name: str) -> str:
    """Resolve path-like argument from CLI or env var, else raise a clear error."""
    if value:
        return value
    env_value = os.environ.get(env_name)
    if env_value:
        return env_value
    raise ValueError(
        f"Missing required argument {arg_name}. "
        f"Provide {arg_name} or set environment variable {env_name}."
    )


def collect_slice_ids(root: Path) -> List[int]:
    """Collect unique numeric slice IDs from a root directory."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    ids: Dict[int, Path] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in _IMAGE_EXTS:
            continue
        sid = extract_slice_id(p)
        if sid is None:
            continue
        if sid in ids:
            raise ValueError(
                f"Duplicate slice index {sid}:\n"
                f"  {ids[sid]}\n"
                f"  {p}"
            )
        ids[sid] = p

    if not ids:
        raise RuntimeError(
            f"No numeric slice IDs found under: {root}. "
            "Expected filenames like 0001.tiff or slice_00500_HE_full.tif"
        )
    return sorted(ids.keys())


def split_slice_ids(
    slice_ids: Sequence[int],
    val_ratio: float,
    mode: str,
    seed: int,
) -> Tuple[Set[int], Set[int]]:
    """Split slice IDs into train/val sets without creating new files."""
    ids = sorted(slice_ids)
    n = len(ids)
    if n < 3:
        raise ValueError(f"Need at least 3 slices for interpolation, found {n}.")

    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"split_val_ratio must be in (0,1), got {val_ratio}.")

    n_val = max(1, int(round(n * val_ratio)))
    n_val = min(n_val, n - 1)

    if mode == "chronological":
        train_ids = ids[: n - n_val]
        val_ids = ids[n - n_val :]
    elif mode == "random":
        rng = random.Random(seed)
        shuffled = ids[:]
        rng.shuffle(shuffled)
        val_set = set(shuffled[:n_val])
        train_ids = [x for x in ids if x not in val_set]
        val_ids = [x for x in ids if x in val_set]
    else:
        raise ValueError(f"Unsupported split_mode: {mode}")

    return set(train_ids), set(val_ids)


def parse_gap_spec(gap_spec: str) -> List[int]:
    """
    Parse gap specification like:
      "1-15"      -> [1, 2, ..., 15]
      "1,2,4,8"   -> [1, 2, 4, 8]
      "1-3,8,10"  -> [1, 2, 3, 8, 10]
    """
    values = set()
    chunks = [c.strip() for c in gap_spec.split(",") if c.strip()]
    if not chunks:
        raise ValueError("Empty gap specification.")

    for chunk in chunks:
        if "-" in chunk:
            a_str, b_str = chunk.split("-", 1)
            a = int(a_str)
            b = int(b_str)
            if a <= 0 or b <= 0:
                raise ValueError(f"Gap range must be positive: {chunk}")
            lo, hi = sorted((a, b))
            for x in range(lo, hi + 1):
                values.add(x)
        else:
            g = int(chunk)
            if g <= 0:
                raise ValueError(f"Gap must be positive: {chunk}")
            values.add(g)

    return sorted(values)


def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
    """Spherical linear interpolation on latent tensors of shape (B, C, H, W)."""
    dtype = v0.dtype
    shape = v0.shape

    v0f = v0.float().reshape(shape[0], -1)
    v1f = v1.float().reshape(shape[0], -1)

    v0n = F.normalize(v0f, dim=-1)
    v1n = F.normalize(v1f, dim=-1)

    dot = (v0n * v1n).sum(dim=-1).clamp(-1.0, 1.0)
    theta = torch.acos(dot)
    s = torch.sin(theta)

    near = (s.abs() < 1e-4).float()
    safe_s = s + near

    w0 = (torch.sin((1.0 - t) * theta) / safe_s).unsqueeze(-1)
    w1 = (torch.sin(t * theta) / safe_s).unsqueeze(-1)

    lw0 = torch.full_like(w0, 1.0 - t)
    lw1 = torch.full_like(w1, t)

    near = near.unsqueeze(-1)
    out = (1.0 - near) * (w0 * v0f + w1 * v1f) + near * (lw0 * v0f + lw1 * v1f)
    return out.reshape(shape).to(dtype)


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return ten.to(device)


def save_image(x: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z = x.detach().cpu().clamp(0.0, 1.0)
    arr = (z * 255.0).round().to(torch.uint8).squeeze(0).permute(1, 2, 0).numpy()
    Image.fromarray(arr).save(path)


def extract_slice_id(path: Path) -> int | None:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


class HistoInterpolationDataset(Dataset):
    """
    Dynamic interpolation dataset with random/controlled gap h.

    Expected layout:
      root/
        *.png / *.tif / ...

    A sample returns top/mid_gt/bottom triplet where:
      top_idx = j - h
      mid_idx = j
      bottom_idx = j + h

    h is sampled from --train_gaps (default: 1-15).
    """

    def __init__(
        self,
        root: str,
        gaps: Sequence[int],
        phase: str = "train",
        patch_size: int = 0,
        random_triplet: bool = True,
        dataset_length: int = 0,
        include_slice_ids: Set[int] | None = None,
    ):
        super().__init__()
        self.root = Path(root)
        self.phase = phase.lower().strip()
        self.gaps = sorted(set(int(g) for g in gaps if int(g) > 0))
        self.patch_size = int(patch_size)
        self.random_triplet = bool(random_triplet)
        self.dataset_length = int(dataset_length)
        self.include_slice_ids = include_slice_ids

        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        if not self.gaps:
            raise ValueError("At least one positive gap is required.")

        all_images = [p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
        if not all_images:
            raise FileNotFoundError(f"No image files found under: {self.root}")

        self.index_to_path: Dict[int, Path] = {}
        for p in sorted(all_images):
            idx = extract_slice_id(p)
            if idx is None:
                continue
            if idx in self.index_to_path:
                raise ValueError(
                    f"Duplicate slice index {idx}:\n"
                    f"  {self.index_to_path[idx]}\n"
                    f"  {p}"
                )
            self.index_to_path[idx] = p

        if not self.index_to_path:
            raise RuntimeError(
                "No numeric slice IDs could be parsed from filenames. "
                "Example expected: slice_00500_HE_full.tif"
            )

        if self.include_slice_ids is not None:
            self.index_to_path = {
                sid: p for sid, p in self.index_to_path.items() if sid in self.include_slice_ids
            }
            if not self.index_to_path:
                raise RuntimeError(
                    f"No slices from include_slice_ids were found under {self.root}."
                )

        self.slice_ids = sorted(self.index_to_path.keys())
        available = set(self.slice_ids)
        self.triplets: List[Tuple[int, int, int, int]] = []
        for mid in self.slice_ids:
            for h in self.gaps:
                top = mid - h
                bot = mid + h
                if top in available and bot in available:
                    self.triplets.append((top, mid, bot, h))

        if not self.triplets:
            raise RuntimeError(
                f"No valid top-mid-bottom triplets found for gaps={self.gaps[:10]} under {self.root}."
            )

        print(
            f"[data:{self.phase}] slices={len(self.slice_ids)} triplets={len(self.triplets)} "
            f"gaps={self.gaps} patch_size={self.patch_size}"
        )

    def __len__(self) -> int:
        if self.dataset_length > 0:
            return self.dataset_length
        return len(self.triplets)

    def _crop_sync(self, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.patch_size <= 0:
            return a, b, c
        h, w = a.shape[:2]
        ps = self.patch_size
        if h < ps or w < ps:
            pad_h = max(0, ps - h)
            pad_w = max(0, ps - w)
            a = np.pad(a, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            b = np.pad(b, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            c = np.pad(c, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            h, w = a.shape[:2]

        y = random.randint(0, max(0, h - ps))
        x = random.randint(0, max(0, w - ps))
        a = a[y:y + ps, x:x + ps, :]
        b = b[y:y + ps, x:x + ps, :]
        c = c[y:y + ps, x:x + ps, :]
        return a, b, c

    @staticmethod
    def _to_tensor(img: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)

    def __getitem__(self, idx: int):
        if self.random_triplet and self.phase == "train":
            top_id, mid_id, bot_id, h = random.choice(self.triplets)
        else:
            top_id, mid_id, bot_id, h = self.triplets[idx % len(self.triplets)]

        top_path = self.index_to_path[top_id]
        mid_path = self.index_to_path[mid_id]
        bot_path = self.index_to_path[bot_id]

        top = np.asarray(Image.open(top_path).convert("RGB"), dtype=np.uint8)
        mid = np.asarray(Image.open(mid_path).convert("RGB"), dtype=np.uint8)
        bot = np.asarray(Image.open(bot_path).convert("RGB"), dtype=np.uint8)

        if top.shape != mid.shape or top.shape != bot.shape:
            raise ValueError(f"Shape mismatch in triplet: {top.shape}, {mid.shape}, {bot.shape}")

        if self.phase == "train" and self.patch_size > 0:
            top, mid, bot = self._crop_sync(top, mid, bot)

        return {
            "img_top": self._to_tensor(top),
            "img_mid_gt": self._to_tensor(mid),
            "img_bottom": self._to_tensor(bot),
            "top_index": top_id,
            "mid_index": mid_id,
            "bottom_index": bot_id,
            "gap": h,
            "top_path": str(top_path),
            "mid_path": str(mid_path),
            "bottom_path": str(bot_path),
        }


class HistoInterpolationDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_root: str | None,
        val_root: str | None,
        train_gaps: Sequence[int],
        val_gaps: Sequence[int],
        batch_size: int,
        num_workers: int,
        train_crop_size: int = 0,
        val_crop_size: int = 0,
        train_length: int = 0,
        val_length: int = 0,
        data_root_unified: str | None = None,
        split_val_ratio: float = 0.10,
        split_mode: str = "chronological",
        split_seed: int = 42,
    ):
        super().__init__()
        self.train_root = train_root
        self.val_root = val_root
        self.train_gaps = train_gaps
        self.val_gaps = val_gaps
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_crop_size = train_crop_size
        self.val_crop_size = val_crop_size
        self.train_length = train_length
        self.val_length = val_length
        self.data_root_unified = data_root_unified
        self.split_val_ratio = split_val_ratio
        self.split_mode = split_mode
        self.split_seed = split_seed

    def setup(self, stage=None):
        train_ids = None
        val_ids = None
        train_root = self.train_root
        val_root = self.val_root

        if self.data_root_unified:
            root = Path(self.data_root_unified)
            all_ids = collect_slice_ids(root)
            train_ids, val_ids = split_slice_ids(
                slice_ids=all_ids,
                val_ratio=self.split_val_ratio,
                mode=self.split_mode,
                seed=self.split_seed,
            )
            train_root = str(root)
            val_root = str(root)

            train_sorted = sorted(train_ids)
            val_sorted = sorted(val_ids)
            print(
                f"[split] unified_root={root} mode={self.split_mode} val_ratio={self.split_val_ratio} "
                f"seed={self.split_seed}"
            )
            print(
                f"[split] train_ids={len(train_sorted)} range={train_sorted[0]}..{train_sorted[-1]} | "
                f"val_ids={len(val_sorted)} range={val_sorted[0]}..{val_sorted[-1]}"
            )

        self.train_set = HistoInterpolationDataset(
            root=train_root,
            gaps=self.train_gaps,
            phase="train",
            patch_size=self.train_crop_size,
            random_triplet=True,
            dataset_length=self.train_length,
            include_slice_ids=train_ids,
        )
        self.val_set = HistoInterpolationDataset(
            root=val_root,
            gaps=self.val_gaps,
            phase="val",
            patch_size=self.val_crop_size,
            random_triplet=False,
            dataset_length=self.val_length,
            include_slice_ids=val_ids,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )


class InterpolationDiffusionModule(HistoDiffusionModule):
    """
        Interpolation training module.

        Pipeline:
            1) Encodes top/bottom/mid_gt with VAE.
            2) Adds shared noise epsilon at timestep t to top and bottom latents.
            3) Applies Slerp to get z_mid,t from noisy top/bottom.
            4) Conditions ControlNet with c_RM_mid from SwinIR prior.
            5) Trains only ControlNet with epsilon prediction loss.

    UNet, VAE, text encoder, and SwinIR are frozen.
    """

    def __init__(
        self,
        model_id: str,
        swinir_ckpt: str,
        lr: float = 1e-4,
        vae_path: str | None = None,
        histo_encoder_ckpt: str | None = None,
        w_histo_perceptual: float = 0.0,
        histo_w_fine: float = 0.4,
        histo_w_medium: float = 0.6,
    ):
        super().__init__(model_id=model_id, swinir_ckpt=swinir_ckpt, lr=lr, vae_path=vae_path)
        self.w_histo_perceptual = float(w_histo_perceptual)
        self.use_histo_perceptual = self.w_histo_perceptual > 0.0

        if self.use_histo_perceptual:
            if not histo_encoder_ckpt:
                raise ValueError(
                    "w_histo_perceptual > 0 requiere --histo_encoder_ckpt con un checkpoint valido."
                )
            self.histo_perceptual = HistoPerceptualLoss(
                checkpoint_path=histo_encoder_ckpt,
                w_fine=histo_w_fine,
                w_medium=histo_w_medium,
            )
            self.histo_perceptual.eval()
            for p in self.histo_perceptual.parameters():
                p.requires_grad = False
        else:
            self.histo_perceptual = None

        # Freeze UNet explicitly (safety guard requested in architecture spec).
        self.unet.eval()
        for p in self.unet.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def _run_swinir_mid(self, img_top: torch.Tensor, img_bottom: torch.Tensor) -> torch.Tensor:
        """
        Run Stage-1 SwinIR prior generator for midpoint condition.

        Supports multiple calling conventions to stay compatible with different
        modified SwinIR wrappers:
          - swinir(top, bottom)
          - swinir(cat(top,bottom,dim=1))
          - fallback: swinir((top+bottom)/2)
        """
        try:
            irm = self.swinir(img_top, img_bottom)
            if torch.is_tensor(irm):
                return irm.clamp(0.0, 1.0)
        except TypeError:
            pass

        try:
            pair = torch.cat([img_top, img_bottom], dim=1)
            irm = self.swinir(pair)
            if torch.is_tensor(irm):
                return irm.clamp(0.0, 1.0)
        except RuntimeError:
            pass

        irm = self.swinir((img_top + img_bottom) * 0.5)
        return irm.clamp(0.0, 1.0)

    def _interpolation_diffusion_loss(self, batch, stage: str = "train") -> torch.Tensor:
        img_top = batch["img_top"]
        img_mid_gt = batch["img_mid_gt"]
        img_bottom = batch["img_bottom"]

        # Rule of 64 before encoding to latent space
        img_top, pad = _pad_to_multiple(img_top, 64)
        img_mid_gt, _ = _pad_to_multiple(img_mid_gt, 64)
        img_bottom, _ = _pad_to_multiple(img_bottom, 64)

        with torch.no_grad():
            # c_RM_mid from Stage-1 modified SwinIR
            irm_mid = self._run_swinir_mid(img_top, img_bottom)
            if irm_mid.shape[2:] != img_top.shape[2:]:
                irm_mid = F.interpolate(irm_mid, size=img_top.shape[2:], mode="bilinear", align_corners=False)

            z_top = self._encode_vae(img_top)
            z_mid_gt = self._encode_vae(img_mid_gt)
            z_bottom = self._encode_vae(img_bottom)
            c_rm_mid = self._encode_vae(irm_mid)

        bsz = z_mid_gt.shape[0]
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bsz,),
            device=z_mid_gt.device,
            dtype=torch.long,
        )

        # Shared noise for top/bottom/mid_gt
        eps = torch.randn_like(z_mid_gt)

        z_top_t = self.noise_scheduler.add_noise(z_top, eps, timesteps)
        z_bottom_t = self.noise_scheduler.add_noise(z_bottom, eps, timesteps)
        _ = self.noise_scheduler.add_noise(z_mid_gt, eps, timesteps)  # anchors target epsilon to real midpoint

        # Latent interpolation (Slerp) at noisy level
        z_mid_t = slerp(z_top_t, z_bottom_t, t=0.5)

        # CDM input: cat(z_mid,t, c_RM_mid)
        z_cat = torch.cat([z_mid_t, c_rm_mid], dim=1)

        cond = self.empty_prompt_embeds.to(z_mid_t.device).expand(bsz, -1, -1)
        control_down, control_mid = self.controlnet(z_cat, timesteps, cond)

        eps_pred = self.unet(
            z_mid_t,
            timesteps,
            encoder_hidden_states=cond,
            down_block_additional_residuals=control_down,
            mid_block_additional_residual=control_mid,
        ).sample

        loss_diffusion = F.mse_loss(eps_pred, eps)

        loss_histo_perceptual = torch.zeros((), device=loss_diffusion.device, dtype=loss_diffusion.dtype)
        if self.use_histo_perceptual:
            # Reconstruct x0 from epsilon prediction with per-sample timesteps.
            alpha_cumprod = self.noise_scheduler.alphas_cumprod.to(z_mid_t.device)
            alpha_bar_t = alpha_cumprod[timesteps].view(-1, 1, 1, 1).to(z_mid_t.dtype)
            alpha_bar_t = alpha_bar_t.clamp(min=1e-7, max=1.0)
            one_minus_alpha_bar_t = (1.0 - alpha_bar_t).clamp(min=0.0)

            z0_pred = (z_mid_t - one_minus_alpha_bar_t.sqrt() * eps_pred) / alpha_bar_t.sqrt()
            z0_pred = z0_pred.clamp(-10.0, 10.0)

            img_mid_pred = self.vae.decode(z0_pred / self.vae.config.scaling_factor).sample
            img_mid_gt_n1_1 = img_mid_gt * 2.0 - 1.0

            img_mid_pred = _unpad(img_mid_pred, pad)
            img_mid_gt_n1_1 = _unpad(img_mid_gt_n1_1, pad)
            loss_histo_perceptual = self.histo_perceptual(img_mid_pred, img_mid_gt_n1_1)

        loss = loss_diffusion + self.w_histo_perceptual * loss_histo_perceptual

        # Optional sanity check: unpad midpoint for potential future metrics hooks.
        _ = _unpad(img_mid_gt, pad)

        self.log(
            f"{stage}/loss_diffusion",
            loss_diffusion,
            prog_bar=False,
            on_step=(stage == "train"),
            on_epoch=True,
            batch_size=bsz,
        )
        if self.use_histo_perceptual:
            self.log(
                f"{stage}/loss_histo_perceptual",
                loss_histo_perceptual,
                prog_bar=False,
                on_step=(stage == "train"),
                on_epoch=True,
                batch_size=bsz,
            )

        self.log(
            f"{stage}/loss",
            loss,
            prog_bar=True,
            on_step=(stage == "train"),
            on_epoch=True,
            batch_size=bsz,
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._interpolation_diffusion_loss(batch, stage="train")

    def validation_step(self, batch, batch_idx):
        return self._interpolation_diffusion_loss(batch, stage="val")

    @torch.no_grad()
    def infer_mid_slice(
        self,
        img_top: torch.Tensor,
        img_bottom: torch.Tensor,
        steps: int = 50,
        seed: int = 42,
        alpha: float = 0.5,
    ) -> torch.Tensor:
        """
        Denoise-Interpolate-Denoise core primitive.

        1) Encode endpoints to latents.
        2) Add shared noise to both endpoints at t_max.
        3) Interpolate noisy latents with Slerp.
        4) Denoise with frozen UNet + ControlNet guidance from c_RM_mid.
        5) Decode midpoint image.
        """
        self.eval()
        device = img_top.device
        gen = torch.Generator(device=device).manual_seed(seed)

        img_top, pad_top = _pad_to_multiple(img_top, 64)
        img_bottom, _ = _pad_to_multiple(img_bottom, 64)

        irm_mid = self._run_swinir_mid(img_top, img_bottom)
        if irm_mid.shape[2:] != img_top.shape[2:]:
            irm_mid = F.interpolate(irm_mid, size=img_top.shape[2:], mode="bilinear", align_corners=False)

        z_top = self._encode_vae(img_top)
        z_bottom = self._encode_vae(img_bottom)
        c_rm_mid = self._encode_vae(irm_mid)

        self.noise_scheduler.set_timesteps(steps)
        t_max = int(self.noise_scheduler.timesteps[0].item())
        bsz = z_top.shape[0]

        eps = torch.randn(z_top.shape, generator=gen, device=device, dtype=z_top.dtype)
        t_batch = torch.full((bsz,), t_max, device=device, dtype=torch.long)

        z_top_t = self.noise_scheduler.add_noise(z_top, eps, t_batch)
        z_bottom_t = self.noise_scheduler.add_noise(z_bottom, eps, t_batch)
        latents = slerp(z_top_t, z_bottom_t, alpha)

        cond = self.empty_prompt_embeds.to(device).expand(bsz, -1, -1)
        for t in self.noise_scheduler.timesteps:
            t_int = int(t.item())
            t_b = torch.full((bsz,), t_int, device=device, dtype=torch.long)

            z_cat = torch.cat([latents, c_rm_mid], dim=1)
            c_down, c_mid = self.controlnet(z_cat, t_b, cond)
            eps_pred = self.unet(
                latents,
                t_b,
                encoder_hidden_states=cond,
                down_block_additional_residuals=c_down,
                mid_block_additional_residual=c_mid,
            ).sample
            latents = self.noise_scheduler.step(eps_pred, t_int, latents).prev_sample

        latents = latents / self.vae.config.scaling_factor
        pred = self.vae.decode(latents).sample
        pred = (pred / 2.0 + 0.5).clamp(0.0, 1.0)
        pred = _unpad(pred, pad_top)
        return pred


def did_recursive_fill(
    model: InterpolationDiffusionModule,
    known: Dict[int, torch.Tensor],
    left_idx: int,
    right_idx: int,
    steps: int,
    seed: int,
    alpha: float,
) -> None:
    """
    Recursive DID branching.

    If left=0 and right=20, recursion creates 10, then 5/15, then 2/7/12/17, ...
    until all integer midpoints are populated, preserving interval consistency.
    """
    if right_idx - left_idx <= 1:
        return

    mid = (left_idx + right_idx) // 2
    if mid == left_idx or mid == right_idx:
        return

    if mid not in known:
        known[mid] = model.infer_mid_slice(
            img_top=known[left_idx],
            img_bottom=known[right_idx],
            steps=steps,
            seed=seed + mid,
            alpha=alpha,
        )

    did_recursive_fill(model, known, left_idx, mid, steps, seed, alpha)
    did_recursive_fill(model, known, mid, right_idx, steps, seed, alpha)


class RollingCheckpointCallback(Callback):
    """Save a single rolling checkpoint file every N train steps."""

    def __init__(self, every_n_steps: int, filename: str = "rolling_last.ckpt"):
        super().__init__()
        self.every_n_steps = int(every_n_steps)
        self.filename = str(filename)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.every_n_steps <= 0:
            return

        step = int(trainer.global_step)
        if step <= 0 or (step % self.every_n_steps) != 0:
            return

        if not trainer.is_global_zero:
            return

        log_dir = trainer.log_dir
        if not log_dir:
            return

        out_path = Path(log_dir) / "checkpoints" / self.filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(out_path), weights_only=False)
        print(f"[ckpt] rolling checkpoint saved at step={step}: {out_path}")


def run_train(args) -> None:
    if args.kair_root:
        os.environ["KAIR_ROOT"] = args.kair_root

    if args.data_root_unified:
        args.data_root_unified = str(Path(args.data_root_unified))
    else:
        args.train_root = _require_arg(args.train_root, "--train_root", "HISTO_TRAIN_ROOT")
        args.val_root = _require_arg(args.val_root, "--val_root", "HISTO_VAL_ROOT")
    args.swinir_ckpt = _require_arg(args.swinir_ckpt, "--swinir_ckpt", "HISTO_SWINIR_CKPT")

    L.seed_everything(args.seed, workers=True)

    dm = HistoInterpolationDataModule(
        train_root=args.train_root,
        val_root=args.val_root,
        train_gaps=parse_gap_spec(args.train_gaps),
        val_gaps=parse_gap_spec(args.val_gaps),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_crop_size=args.train_crop_size,
        val_crop_size=args.val_crop_size,
        train_length=args.train_length,
        val_length=args.val_length,
        data_root_unified=args.data_root_unified,
        split_val_ratio=args.split_val_ratio,
        split_mode=args.split_mode,
        split_seed=args.split_seed,
    )

    model = InterpolationDiffusionModule(
        model_id=args.model_id,
        swinir_ckpt=args.swinir_ckpt,
        lr=args.lr,
        vae_path=args.vae_path,
        histo_encoder_ckpt=args.histo_encoder_ckpt,
        w_histo_perceptual=args.w_histo_perceptual,
        histo_w_fine=args.histo_w_fine,
        histo_w_medium=args.histo_w_medium,
    )

    ckpt_cb = L.pytorch.callbacks.ModelCheckpoint(
        save_top_k=args.save_top_k,
        monitor="val/loss",
        mode="min",
        save_last=args.save_last,
        save_weights_only=args.save_weights_only,
        every_n_train_steps=args.save_every_n_steps,
    )

    lr_cb = L.pytorch.callbacks.LearningRateMonitor(logging_interval="step")
    rolling_ckpt_cb = RollingCheckpointCallback(
        every_n_steps=args.rolling_ckpt_every_n_steps,
        filename=args.rolling_ckpt_filename,
    )
    tb_logger = L.pytorch.loggers.TensorBoardLogger(save_dir=args.log_dir, name="tb_interp")
    csv_logger = L.pytorch.loggers.CSVLogger(save_dir=args.log_dir, name="csv_interp")

    trainer = L.Trainer(
        max_steps=args.max_steps,
        precision=args.precision,
        gradient_clip_val=args.gradient_clip_val,
        gradient_clip_algorithm=args.gradient_clip_algorithm,
        callbacks=[ckpt_cb, lr_cb, rolling_ckpt_cb],
        logger=[tb_logger, csv_logger],
        log_every_n_steps=args.log_every_n_steps,
        val_check_interval=args.val_check_interval,
    )

    trainer.fit(model, datamodule=dm, ckpt_path=args.resume_from_checkpoint)


def run_did_infer(args) -> None:
    if args.kair_root:
        os.environ["KAIR_ROOT"] = args.kair_root

    args.checkpoint = _require_arg(args.checkpoint, "--checkpoint", "HISTO_INTERP_CHECKPOINT")
    args.swinir_ckpt = _require_arg(args.swinir_ckpt, "--swinir_ckpt", "HISTO_SWINIR_CKPT")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = InterpolationDiffusionModule(
        model_id=args.model_id,
        swinir_ckpt=args.swinir_ckpt,
        lr=1e-4,
        vae_path=args.vae_path,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_core = [k for k in missing if not k.startswith("histo_perceptual.")]
    unexpected_core = [k for k in unexpected if not k.startswith("histo_perceptual.")]
    if missing_core or unexpected_core:
        raise RuntimeError(
            "Checkpoint incompatible con la arquitectura actual. "
            f"missing={missing_core[:10]} unexpected={unexpected_core[:10]}"
        )
    model.eval()

    start_path = Path(args.start_img)
    end_path = Path(args.end_img)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    known: Dict[int, torch.Tensor] = {
        int(args.start_index): load_image(start_path, device),
        int(args.end_index): load_image(end_path, device),
    }

    did_recursive_fill(
        model=model,
        known=known,
        left_idx=int(args.start_index),
        right_idx=int(args.end_index),
        steps=args.steps,
        seed=args.seed,
        alpha=args.alpha,
    )

    pad = int(args.name_pad)
    suffix = args.name_suffix
    ext = args.ext
    for idx in sorted(known.keys()):
        name = f"slice_{idx:0{pad}d}{suffix}.{ext}"
        save_image(known[idx], out_dir / name)
    print(f"[info] DID recursion done. Saved {len(known)} slices to {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage-2 Histo-Diffusion interpolation training + DID inference"
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    # -----------------------------
    # TRAIN
    # -----------------------------
    p_train = sub.add_parser("train", help="Train interpolation ControlNet (UNet frozen)")
    p_train.add_argument("--train_root", type=str, default=os.environ.get("HISTO_TRAIN_ROOT"))
    p_train.add_argument("--val_root", type=str, default=os.environ.get("HISTO_VAL_ROOT"))
    p_train.add_argument(
        "--data_root_unified",
        type=str,
        default=os.environ.get("HISTO_DATA_DIR"),
        help=(
            "Carpeta unica de slices para split interno sin copias. "
            "Si se usa, train_root/val_root pasan a ser opcionales."
        ),
    )
    p_train.add_argument(
        "--split_val_ratio",
        type=float,
        default=0.10,
        help="Fraccion de validacion para split interno (0,1).",
    )
    p_train.add_argument(
        "--split_mode",
        type=str,
        choices=["chronological", "random"],
        default="chronological",
        help="Modo de split interno sobre data_root_unified.",
    )
    p_train.add_argument(
        "--split_seed",
        type=int,
        default=42,
        help="Semilla para split interno cuando split_mode=random.",
    )
    p_train.add_argument("--swinir_ckpt", type=str, default=os.environ.get("HISTO_SWINIR_CKPT"))
    p_train.add_argument(
        "--model_id",
        type=str,
        default=os.environ.get("HISTO_MODEL_ID", "sd2-community/stable-diffusion-2-1"),
    )
    p_train.add_argument(
        "--kair_root",
        type=str,
        default=os.environ.get("KAIR_ROOT"),
        help="Ruta de KAIR (si se pasa, sobreescribe KAIR_ROOT en runtime).",
    )
    p_train.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help="Ruta opcional a VAE fine-tuneado (AutoencoderKL.save_pretrained).",
    )
    p_train.add_argument(
        "--histo_encoder_ckpt",
        type=str,
        default=None,
        help="Checkpoint del encoder histologico para perdida perceptual (opcional).",
    )
    p_train.add_argument(
        "--w_histo_perceptual",
        type=float,
        default=0.0,
        help="Peso de perdida histo-perceptual adicional sobre x0 reconstruida.",
    )
    p_train.add_argument(
        "--histo_w_fine",
        type=float,
        default=0.4,
        help="Peso de features finas (layer2) en HistoPerceptualLoss.",
    )
    p_train.add_argument(
        "--histo_w_medium",
        type=float,
        default=0.6,
        help="Peso de features medias (layer3) en HistoPerceptualLoss.",
    )

    p_train.add_argument("--train_gaps", type=str, default="1-15")
    p_train.add_argument("--val_gaps", type=str, default="1-15")

    p_train.add_argument("--batch_size", type=int, default=1)
    p_train.add_argument("--num_workers", type=int, default=4)
    p_train.add_argument("--train_crop_size", type=int, default=0)
    p_train.add_argument("--val_crop_size", type=int, default=0)
    p_train.add_argument("--train_length", type=int, default=0)
    p_train.add_argument("--val_length", type=int, default=0)

    p_train.add_argument("--max_steps", type=int, default=205000)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--precision", type=str, default="32")
    p_train.add_argument("--gradient_clip_val", type=float, default=1.0)
    p_train.add_argument("--gradient_clip_algorithm", type=str, default="norm")

    p_train.add_argument("--log_dir", type=str, default="lightning_logs")
    p_train.add_argument("--log_every_n_steps", type=int, default=50)
    p_train.add_argument("--val_check_interval", type=int, default=2000)
    p_train.add_argument("--save_every_n_steps", type=int, default=10000)
    p_train.add_argument("--save_top_k", type=int, default=1)
    p_train.add_argument("--save_last", action="store_true")
    p_train.add_argument("--save_weights_only", action="store_true", default=True)
    p_train.add_argument("--no_save_weights_only", dest="save_weights_only", action="store_false")
    p_train.add_argument("--resume_from_checkpoint", type=str, default=None)
    p_train.add_argument(
        "--rolling_ckpt_every_n_steps",
        type=int,
        default=0,
        help=(
            "Si >0, guarda checkpoint completo cada N steps en un archivo rolling unico "
            "(sobrescribe siempre el mismo archivo)."
        ),
    )
    p_train.add_argument(
        "--rolling_ckpt_filename",
        type=str,
        default="rolling_last.ckpt",
        help="Nombre del archivo rolling usado por --rolling_ckpt_every_n_steps.",
    )
    p_train.add_argument("--seed", type=int, default=42)

    # -----------------------------
    # DID INFERENCE
    # -----------------------------
    p_did = sub.add_parser("infer_did", help="Recursive DID interpolation between endpoint slices")
    p_did.add_argument("--checkpoint", type=str, default=os.environ.get("HISTO_INTERP_CHECKPOINT"))
    p_did.add_argument("--swinir_ckpt", type=str, default=os.environ.get("HISTO_SWINIR_CKPT"))
    p_did.add_argument(
        "--model_id",
        type=str,
        default=os.environ.get("HISTO_MODEL_ID", "sd2-community/stable-diffusion-2-1"),
    )
    p_did.add_argument(
        "--kair_root",
        type=str,
        default=os.environ.get("KAIR_ROOT"),
        help="Ruta de KAIR (si se pasa, sobreescribe KAIR_ROOT en runtime).",
    )
    p_did.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help="Ruta opcional a VAE fine-tuneado (AutoencoderKL.save_pretrained).",
    )

    p_did.add_argument("--start_img", type=str, required=True)
    p_did.add_argument("--end_img", type=str, required=True)
    p_did.add_argument("--start_index", type=int, required=True)
    p_did.add_argument("--end_index", type=int, required=True)

    p_did.add_argument("--out_dir", type=str, required=True)
    p_did.add_argument("--steps", type=int, default=50)
    p_did.add_argument("--alpha", type=float, default=0.5)
    p_did.add_argument("--seed", type=int, default=42)

    p_did.add_argument("--name_pad", type=int, default=5)
    p_did.add_argument("--name_suffix", type=str, default="_HE_full")
    p_did.add_argument("--ext", type=str, default="png")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "train":
        run_train(args)
    elif args.mode == "infer_did":
        run_did_infer(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
