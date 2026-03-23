#!/usr/bin/env python3
"""
infer_slerp.py — Semantic slice interpolation via Slerp for Histo-Diffusion.

Given two adjacent H&E histopathology slices (top and bottom), predicts the
intermediate slice I_mid using Spherical Linear Interpolation (Slerp) in the
VAE latent space, conditioned on a ControlNet-derived condition latent.

Pipeline
--------
1.  Load model weights (VAE, SwinIR, ControlNet, UNet) from a .ckpt file.
2.  Encode img_top / img_bottom → z_top, z_bottom  (VAE encoder).
3.  Restore both inputs with SwinIR → I_RM_top, I_RM_bottom.
4.  Encode restored images → c_RM_top, c_RM_bottom  (VAE encoder).
5.  Slerp both latent pairs at weight α:
        z_interp = slerp(z_top,    z_bottom,    α)   # content prior
        c_interp = slerp(c_RM_top, c_RM_bottom, α)   # condition latent
6.  Add schedule noise to z_interp at t_max → z_T     (forward diffusion).
7.  Run 50-step DDPM denoising conditioned on c_interp via ControlNet.
8.  Decode final latent z_0 with the VAE decoder → I_mid.

Usage
-----
    # Set KAIR_ROOT so model.py can find network_swinir.py
    $env:KAIR_ROOT = "C:/path/to/KAIR"

    python infer_slerp.py \
        --img_top      data/slices/001_top.png  \
        --img_bottom   data/slices/001_bot.png  \
        --checkpoint   checkpoints/histo_diff.ckpt \
        --swinir_ckpt  checkpoints/70000_G.pth  \
        --out          results/001_mid.png

    # Save debug outputs (I_RM_top, I_RM_bottom) alongside I_mid
    python infer_slerp.py ... --save_debug
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import HistoDiffusionModule, _pad_to_multiple, _unpad


def _require_arg(value: str | None, arg_name: str, env_name: str) -> str:
    if value:
        return value
    env_value = os.environ.get(env_name)
    if env_value:
        return env_value
    raise ValueError(
        f"Missing required argument {arg_name}. "
        f"Provide {arg_name} or set environment variable {env_name}."
    )


def _clear_cuda_cache() -> None:
    """Release cached CUDA blocks to reduce allocator fragmentation."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Image I/O helpers
# ---------------------------------------------------------------------------

def load_image(path: str, device: torch.device) -> torch.Tensor:
    """Load a PNG/TIFF image as a float32 NCHW tensor in [0, 1]."""
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0      # HWC  [0, 1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1)    # CHW
    return tensor.unsqueeze(0).to(device)               # 1CHW


def save_image(tensor: torch.Tensor, path: str) -> None:
    """Save a float32 NCHW tensor (values in [0, 1]) to disk."""
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    arr = (tensor * 255.0).round().to(torch.uint8)
    arr = arr.squeeze(0).permute(1, 2, 0).numpy()      # HWC uint8
    Image.fromarray(arr).save(path)


# ---------------------------------------------------------------------------
# Spherical Linear Interpolation
# ---------------------------------------------------------------------------

def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
    """
    Spherical Linear Interpolation between two latent tensors.

    Each item in the batch is interpolated on its flattened vector.
    Near-parallel vectors (|sin θ| < 1e-4) fall back to linear interpolation
    to avoid numerical instability.

    Args:
        v0:  Starting latent, shape (B, C, H, W).
        v1:  Ending latent,   shape (B, C, H, W).
        t:   Weight in [0, 1].  t=0 → v0,  t=1 → v1,  t=0.5 → midpoint.

    Returns:
        Interpolated tensor with the same shape and dtype as v0.
    """
    orig_dtype = v0.dtype
    orig_shape = v0.shape

    # Operate in float32 for numerical stability
    v0_f = v0.float().reshape(orig_shape[0], -1)   # (B, D)
    v1_f = v1.float().reshape(orig_shape[0], -1)   # (B, D)

    # Unit-normalise both vectors
    v0_n = F.normalize(v0_f, dim=-1)
    v1_n = F.normalize(v1_f, dim=-1)

    # Cosine similarity → angle θ ∈ [0, π]
    dot    = (v0_n * v1_n).sum(dim=-1).clamp(-1.0, 1.0)   # (B,)
    theta  = torch.acos(dot)                                # (B,)
    s_th   = torch.sin(theta)                               # (B,)

    # Detect near-parallel vectors where slerp is numerically unstable
    near_parallel = (s_th.abs() < 1e-4).float()            # (B,)  0 or 1
    safe_s        = s_th + near_parallel                    # avoid /0

    # Slerp weights
    w0 = (torch.sin((1.0 - t) * theta) / safe_s).unsqueeze(-1)   # (B, 1)
    w1 = (torch.sin(t       * theta) / safe_s).unsqueeze(-1)      # (B, 1)

    # Linear-interpolation fallback weights
    lw0 = torch.full_like(w0, 1.0 - t)
    lw1 = torch.full_like(w1, t)

    # Blend slerp / lerp according to near-parallel flag
    np_flag = near_parallel.unsqueeze(-1)                          # (B, 1)
    result_f = (
        (1.0 - np_flag) * (w0 * v0_f + w1 * v1_f)
        + np_flag       * (lw0 * v0_f + lw1 * v1_f)
    )

    return result_f.reshape(orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# Colour statistics matching
# ---------------------------------------------------------------------------

def match_color(pred: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Normalise pred colour statistics to match those of ref (per-channel)."""
    p_mean = pred.mean(dim=(2, 3), keepdim=True)
    p_std  = pred.std(dim=(2, 3),  keepdim=True)
    r_mean = ref.mean(dim=(2, 3),  keepdim=True)
    r_std  = ref.std(dim=(2, 3),   keepdim=True)
    pred   = (pred - p_mean) / (p_std + 1e-6)
    pred   = pred * r_std + r_mean
    return pred.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Model construction and checkpoint loading
# ---------------------------------------------------------------------------

def build_and_load(args, device: torch.device) -> HistoDiffusionModule:
    """
    Instantiate HistoDiffusionModule, warm-up the ControlNet zero-convolution
    modules so their parameter shapes are registered, then load the checkpoint.

    The warm-up forward pass must precede the state-dict load; this mirrors the
    pattern used in infer.py to guarantee all zero-conv weights are present in
    the model's parameter map before strict loading.
    """
    model = HistoDiffusionModule(
        model_id=args.model_id,
        swinir_ckpt=args.swinir_ckpt,
    ).to(device)
    model.eval()

    # --- ControlNet warm-up (must run before checkpoint is loaded) ----------
    # A single forward pass through the ControlNet registers the zero-conv
    # parameter tensors so that strict=True loading succeeds.
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 64, 64, device=device)
        irm_d = model.swinir(dummy).clamp(0.0, 1.0)
        irm_d, _ = _pad_to_multiple(irm_d, 64)
        c_rm_d   = model._encode_vae(irm_d)
        z_d      = torch.randn_like(c_rm_d)
        # Use a safe, hard-coded timestep for the warm-up (no scheduler required)
        t_d      = torch.full((1,), 999, device=device, dtype=torch.long)
        cond_d   = model.empty_prompt_embeds.to(device)
        concat_d = torch.cat([z_d, c_rm_d], dim=1)
        model.controlnet(concat_d, t_d, cond_d)

    # --- Load checkpoint weights -------------------------------------------
    ckpt       = torch.load(args.checkpoint, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict, strict=True)

    if args.fp16 and device.type == "cuda":
        # Halve model memory footprint during inference.
        model.half()

    # Configure scheduler to match training objective and set inference steps
    model.noise_scheduler.register_to_config(prediction_type="epsilon")
    model.noise_scheduler.set_timesteps(args.steps)

    return model


# ---------------------------------------------------------------------------
# Core interpolation pipeline
# ---------------------------------------------------------------------------

@torch.no_grad()
def interpolate_slice(
    model:      HistoDiffusionModule,
    img_top:    torch.Tensor,
    img_bottom: torch.Tensor,
    alpha:      float,
    device:     torch.device,
    seed:       int = 42,
    use_fp16:   bool = False,
) -> tuple:
    """
    Predict the intermediate histopathology slice between img_top and img_bottom.

    Args:
        model:      Loaded HistoDiffusionModule (eval mode, on device).
        img_top:    Upper slice, NCHW float32 tensor in [0, 1].
        img_bottom: Lower slice, NCHW float32 tensor in [0, 1].
        alpha:      Slerp weight (0 = top, 1 = bottom, 0.5 = midpoint).
        device:     Torch device.
        seed:       RNG seed for reproducible denoising noise.

    Returns:
        (I_mid, I_RM_top, I_RM_bottom) each as NCHW float32 tensors in [0, 1]:
          I_mid       — predicted intermediate slice.
          I_RM_top    — SwinIR-restored top slice (useful for debug).
          I_RM_bottom — SwinIR-restored bottom slice (useful for debug).
    """
    # Seeded RNG for reproducible results
    generator = torch.Generator(device=device).manual_seed(seed)

    # ------------------------------------------------------------------
    # Step 1: Pad inputs to multiples of 64 (Rule of 64).
    #         Ensures VAE latents are multiples of 8 (compression ratio 8×).
    # ------------------------------------------------------------------
    img_top_p,    pad_top    = _pad_to_multiple(img_top,    64)
    img_bottom_p, pad_bottom = _pad_to_multiple(img_bottom, 64)

    if img_top_p.shape != img_bottom_p.shape:
        raise ValueError(
            f"Padded spatial sizes do not match: "
            f"top={img_top_p.shape}, bottom={img_bottom_p.shape}. "
            f"Both slices must have identical spatial dimensions."
        )

    # Use autocast on CUDA to reduce activation memory pressure.
    amp_enabled = use_fp16 and (device.type == "cuda")

    # ------------------------------------------------------------------
    # Steps 2-4: Sequential latent extraction to reduce peak VRAM.
    # ------------------------------------------------------------------
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
        z_top = model._encode_vae(img_top_p)
        I_RM_top = model.swinir(img_top_p).clamp(0.0, 1.0)
        # SwinIR may upscale by 4x. ControlNet needs c_RM and z_t with identical
        # latent spatial size, so bring IRM back to input spatial resolution.
        if I_RM_top.shape[2:] != img_top_p.shape[2:]:
            I_RM_top = F.interpolate(
                I_RM_top,
                size=img_top_p.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        I_RM_top, _ = _pad_to_multiple(I_RM_top, 64)
        c_RM_top = model._encode_vae(I_RM_top)

        z_bottom = model._encode_vae(img_bottom_p)
        I_RM_bottom = model.swinir(img_bottom_p).clamp(0.0, 1.0)
        if I_RM_bottom.shape[2:] != img_bottom_p.shape[2:]:
            I_RM_bottom = F.interpolate(
                I_RM_bottom,
                size=img_bottom_p.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        I_RM_bottom, _ = _pad_to_multiple(I_RM_bottom, 64)
        c_RM_bottom = model._encode_vae(I_RM_bottom)

    # ------------------------------------------------------------------
    # Step 5: Slerp interpolation in latent space.
    #         z_interp = slerp(z_top,    z_bottom,    α)  — content prior
    #         c_interp = slerp(c_RM_top, c_RM_bottom, α)  — condition
    # ------------------------------------------------------------------
    z_interp = slerp(z_top,    z_bottom,    alpha)
    c_interp = slerp(c_RM_top, c_RM_bottom, alpha)

    # Free large tensors before entering the denoising loop.
    del z_top, z_bottom, c_RM_top, c_RM_bottom
    _clear_cuda_cache()

    # ------------------------------------------------------------------
    # Step 6: Forward diffusion — add DDPM noise to z_interp at t_max.
    #         z_T = sqrt(ᾱ_T) * z_interp + sqrt(1−ᾱ_T) * ε
    #         At t_max ≈ 980 (first inference step of 50-step DDPM),
    #         the noisy latent is dominated by ε but retains a small
    #         content-prior signal from z_interp.
    # ------------------------------------------------------------------
    noise = torch.randn(
        z_interp.shape, generator=generator, device=device, dtype=z_interp.dtype
    )
    t_max       = model.noise_scheduler.timesteps[0]           # scalar tensor
    t_max_batch = torch.full(
        (z_interp.shape[0],), int(t_max.item()), device=device, dtype=torch.long
    )
    latents = model.noise_scheduler.add_noise(z_interp, noise, t_max_batch)

    # ------------------------------------------------------------------
    # Step 7: Reverse diffusion — 50-step DDPM denoising loop.
    #
    #   At each step t:
    #     concat = cat([z_t, c_interp], dim=1)          shape (B, 8, H, W)
    #     (ctrl_down, ctrl_mid) = ControlNet(concat, t, cond)
    #     ε_θ = UNet(z_t, t, cond,
    #                down_block_additional_residuals=ctrl_down,
    #                mid_block_additional_residual=ctrl_mid)
    #     z_{t-1} = scheduler.step(ε_θ, t, z_t)
    #
    #  cond is the empty-text embedding (no text guidance, as per the paper).
    # ------------------------------------------------------------------
    bsz  = latents.shape[0]
    cond = model.empty_prompt_embeds.to(device).expand(bsz, -1, -1)

    for t in model.noise_scheduler.timesteps:
        t_int = int(t.item())
        t_batch = torch.full((bsz,), t_int, device=device, dtype=torch.long)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            # ControlNet: condition on interpolated c_interp
            concat_latents = torch.cat([latents, c_interp], dim=1)
            control_down, control_mid = model.controlnet(concat_latents, t_batch, cond)

            # UNet: predict noise ε_θ using control signals from ControlNet
            noise_pred = model.unet(
                latents,
                t_batch,
                encoder_hidden_states=cond,
                down_block_additional_residuals=control_down,
                mid_block_additional_residual=control_mid,
            ).sample

        # Denoise one step: z_t → z_{t-1}
        latents = model.noise_scheduler.step(noise_pred, t_int, latents).prev_sample

        # Release per-step intermediates aggressively in low-VRAM settings.
        del concat_latents, control_down, control_mid, noise_pred

    # ------------------------------------------------------------------
    # Step 8: VAE decode — z_0 → pixel space.
    #         I_mid = VAE_dec(z_0 / scaling_factor)
    # ------------------------------------------------------------------
    latents = latents / model.vae.config.scaling_factor
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
        pred = model.vae.decode(latents).sample
    pred    = (pred / 2.0 + 0.5).clamp(0.0, 1.0)       # [-1, 1] → [0, 1]

    del latents, z_interp, c_interp
    _clear_cuda_cache()

    # ------------------------------------------------------------------
    # Step 9: Remove padding and apply colour statistics correction.
    #         Colour is matched to the average of I_RM_top and I_RM_bottom
    #         to compensate for any drift introduced by the denoising process.
    # ------------------------------------------------------------------
    pred        = _unpad(pred,        pad_top)
    I_RM_top    = _unpad(I_RM_top,    pad_top)
    I_RM_bottom = _unpad(I_RM_bottom, pad_bottom)

    irm_avg = (I_RM_top + I_RM_bottom) / 2.0
    pred    = match_color(pred, irm_avg)

    return pred, I_RM_top, I_RM_bottom


def _axis_starts(length: int, tile_size: int, stride: int) -> list:
    """Compute tile start indices that guarantee full coverage."""
    if tile_size >= length:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def _blend_window(height: int, width: int, overlap: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create a 2D cosine blend window to smooth tile seams."""
    ov_h = min(overlap, max(0, height // 2 - 1))
    ov_w = min(overlap, max(0, width // 2 - 1))

    wy = torch.ones(height, device=device, dtype=dtype)
    wx = torch.ones(width, device=device, dtype=dtype)

    if ov_h > 0:
        ramp_h = torch.hann_window(2 * ov_h, periodic=False, device=device, dtype=dtype)
        wy[:ov_h] = ramp_h[:ov_h]
        wy[-ov_h:] = ramp_h[ov_h:]

    if ov_w > 0:
        ramp_w = torch.hann_window(2 * ov_w, periodic=False, device=device, dtype=dtype)
        wx[:ov_w] = ramp_w[:ov_w]
        wx[-ov_w:] = ramp_w[ov_w:]

    w2d = wy[:, None] * wx[None, :]
    return w2d.unsqueeze(0).unsqueeze(0).clamp_min(1e-4)


@torch.no_grad()
def interpolate_slice_tiled(
    model: HistoDiffusionModule,
    img_top: torch.Tensor,
    img_bottom: torch.Tensor,
    alpha: float,
    device: torch.device,
    seed: int,
    use_fp16: bool,
    tile_size: int,
    tile_overlap: int,
) -> tuple:
    """
    Run interpolation patch-by-patch and blend outputs to reduce peak VRAM.

    tile_size must be a multiple of 64 for efficient latent alignment.
    """
    _, _, h, w = img_top.shape
    if img_bottom.shape != img_top.shape:
        raise ValueError(f"Input shapes must match for tiled mode: {img_top.shape} vs {img_bottom.shape}")

    tile_size = min(tile_size, h, w)
    if tile_size < 64:
        raise ValueError(f"--tile_size must be >=64 after clamping to image size, got {tile_size}.")
    if tile_size % 64 != 0:
        raise ValueError(f"--tile_size must be a multiple of 64, got {tile_size}.")
    if tile_overlap < 0:
        raise ValueError("--tile_overlap must be >= 0.")
    if tile_overlap >= tile_size:
        raise ValueError("--tile_overlap must be smaller than --tile_size.")

    stride = tile_size - tile_overlap
    ys = _axis_starts(h, tile_size, stride)
    xs = _axis_starts(w, tile_size, stride)

    pred_acc = torch.zeros((1, 3, h, w), device=device, dtype=torch.float32)
    irm_top_acc = torch.zeros_like(pred_acc)
    irm_bottom_acc = torch.zeros_like(pred_acc)
    w_acc = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)

    total = len(ys) * len(xs)
    done = 0
    for yi in ys:
        for xi in xs:
            done += 1
            print(f"[info] Tile {done}/{total} @ y={yi}, x={xi}")
            y2 = yi + tile_size
            x2 = xi + tile_size

            top_patch = img_top[:, :, yi:y2, xi:x2]
            bottom_patch = img_bottom[:, :, yi:y2, xi:x2]

            p_mid, p_irm_top, p_irm_bottom = interpolate_slice(
                model=model,
                img_top=top_patch,
                img_bottom=bottom_patch,
                alpha=alpha,
                device=device,
                seed=seed + done,
                use_fp16=use_fp16,
            )

            ph, pw = p_mid.shape[2], p_mid.shape[3]
            w_patch = _blend_window(ph, pw, tile_overlap, device=device, dtype=torch.float32)

            pred_acc[:, :, yi:yi + ph, xi:xi + pw] += p_mid.float() * w_patch
            irm_top_acc[:, :, yi:yi + ph, xi:xi + pw] += p_irm_top.float() * w_patch
            irm_bottom_acc[:, :, yi:yi + ph, xi:xi + pw] += p_irm_bottom.float() * w_patch
            w_acc[:, :, yi:yi + ph, xi:xi + pw] += w_patch

            del top_patch, bottom_patch, p_mid, p_irm_top, p_irm_bottom, w_patch
            _clear_cuda_cache()

    pred = pred_acc / w_acc.clamp_min(1e-6)
    irm_top = irm_top_acc / w_acc.clamp_min(1e-6)
    irm_bottom = irm_bottom_acc / w_acc.clamp_min(1e-6)
    return pred.clamp(0.0, 1.0), irm_top.clamp(0.0, 1.0), irm_bottom.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Batch (sliding-window) interpolation
# ---------------------------------------------------------------------------

_IMAGE_EXTS = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}


def _parse_slice_number(path: Path) -> int | None:
    """Return the first integer token found in the file stem, or None."""
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


def _make_output_name(reference_path: Path, mid_number: int) -> str:
    """
    Build the output filename by replacing the numeric token in
    *reference_path*'s stem with *mid_number*, preserving zero-padding.

    Example:  slice_00500_HE_full.tif  +  501  →  slice_00501_HE_full.tif
    """
    stem = reference_path.stem
    m = re.search(r"(\d+)", stem)
    if m:
        pad = len(m.group(1))
        new_stem = stem[: m.start()] + str(mid_number).zfill(pad) + stem[m.end() :]
    else:
        new_stem = stem + f"_{mid_number:05d}"
    return new_stem + reference_path.suffix


def run_batch(args, model, device: torch.device) -> None:
    """
    Sliding-window batch interpolation over a directory of slices.

    For each consecutive pair (slice_N, slice_{N+step}) that both exist,
    predict the midpoint slice_{N + step//2} and save it to *out_dir*.
    After processing a pair the window advances by *step* slice numbers,
    so the pairs are non-overlapping in the source slices:

        step=2:  (00500,00502)→00501,  (00502,00504)→00503,  …
        step=4:  (00500,00504)→00502,  (00504,00508)→00506,  …

    Args:
        args:   Parsed CLI arguments (must include batch_dir, out_dir, step,
                alpha, seed, fp16, tile_size, tile_overlap, save_debug,
                skip_existing).
        model:  Loaded HistoDiffusionModule (eval, on device).
        device: Torch device.
    """
    in_dir  = Path(args.batch_dir)
    out_dir = Path(args.out_dir)
    step    = args.step

    if step < 2:
        raise ValueError("--step must be >= 2.")
    if step % 2 != 0:
        raise ValueError(
            f"--step must be even so that a unique midpoint exists; got {step}. "
            "Use --step 2, 4, 6, … ."
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect all images and map slice_number → path
    all_files = [p for p in in_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTS]
    if not all_files:
        raise FileNotFoundError(f"No image files found in: {in_dir}")

    slice_map: dict[int, Path] = {}
    for f in sorted(all_files):
        n = _parse_slice_number(f)
        if n is not None:
            slice_map[n] = f

    if not slice_map:
        raise RuntimeError(
            f"Could not parse any numeric slice IDs from filenames in {in_dir}. "
            "Expected names like slice_00500_HE_full.tif or 00500.png."
        )

    sorted_numbers = sorted(slice_map.keys())
    num_set   = set(sorted_numbers)
    num_index = {n: idx for idx, n in enumerate(sorted_numbers)}

    # 2. Build non-overlapping pairs advancing by *step* in slice numbering
    pairs: list[tuple[int, int, int]] = []
    i = 0
    while i < len(sorted_numbers):
        top_num = sorted_numbers[i]
        bot_num = top_num + step
        if bot_num in num_set:
            mid_num = top_num + step // 2
            pairs.append((top_num, bot_num, mid_num))
            i = num_index[bot_num]          # advance to the second file of this pair
        else:
            break                           # no partner at top_num + step → done

    if not pairs:
        print(f"[warn] No valid pairs found with --step {step}. "
              f"Available slice numbers: {sorted_numbers[:10]} …")
        return

    print(f"[info] {len(pairs)} pairs to interpolate  (step={step}, α={args.alpha})")

    # 3. Process each pair
    for idx, (top_num, bot_num, mid_num) in enumerate(pairs, 1):
        top_path = slice_map[top_num]
        bot_path = slice_map[bot_num]
        out_name = _make_output_name(top_path, mid_num)
        out_path = out_dir / out_name

        if args.skip_existing and out_path.exists():
            print(f"[skip] ({idx}/{len(pairs)}) {out_path.name}")
            continue

        print(
            f"[info] ({idx}/{len(pairs)})  "
            f"{top_path.name}  +  {bot_path.name}  →  {out_path.name}"
        )

        img_top    = load_image(str(top_path),  device)
        img_bottom = load_image(str(bot_path), device)

        if args.tile_size > 0:
            I_mid, I_RM_top, I_RM_bottom = interpolate_slice_tiled(
                model=model,
                img_top=img_top,
                img_bottom=img_bottom,
                alpha=args.alpha,
                device=device,
                seed=args.seed,
                use_fp16=args.fp16,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
            )
        else:
            I_mid, I_RM_top, I_RM_bottom = interpolate_slice(
                model=model,
                img_top=img_top,
                img_bottom=img_bottom,
                alpha=args.alpha,
                device=device,
                seed=args.seed,
                use_fp16=args.fp16,
            )

        save_image(I_mid, str(out_path))
        print(f"[info]   → {out_path}")

        if args.save_debug:
            stem = out_path.stem
            save_image(I_RM_top,    str(out_dir / f"{stem}_IRM_top.png"))
            save_image(I_RM_bottom, str(out_dir / f"{stem}_IRM_bottom.png"))

        del img_top, img_bottom, I_mid, I_RM_top, I_RM_bottom
        _clear_cuda_cache()

    print(f"[info] Batch done — {len(pairs)} slices written to {out_dir}")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Histo-Diffusion: Slerp-based intermediate H&E slice prediction."
    )

    # ---- Single-image mode ----
    parser.add_argument(
        "--img_top", type=str, default=None,
        help="Path to the upper H&E slice image (PNG / TIFF).  Required in single-image mode.",
    )
    parser.add_argument(
        "--img_bottom", type=str, default=None,
        help="Path to the lower H&E slice image (PNG / TIFF).  Required in single-image mode.",
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help="Output path for the predicted intermediate slice (PNG / TIFF).  Required in single-image mode.",
    )

    # ---- Batch (sliding-window) mode ----
    parser.add_argument(
        "--batch_dir", type=str, default=None,
        help=(
            "Directory that contains the source slices.  "
            "Activates batch mode: all image files are discovered, sorted by "
            "numeric slice ID, and consecutive pairs separated by --step are "
            "interpolated to produce the midpoint slice.  "
            "Example:  --batch_dir data/slices  --out_dir results/interpolated  --step 2"
        ),
    )
    parser.add_argument(
        "--out_dir", type=str, default=None,
        help="Output directory for batch mode (created if it does not exist).",
    )
    parser.add_argument(
        "--step", type=int, default=2,
        help=(
            "Slice-number gap between the two source slices in batch mode.  "
            "Must be a positive even integer.  "
            "step=2 → (00500,00502)→00501;  step=4 → (00500,00504)→00502.  "
            "Default: 2."
        ),
    )
    parser.add_argument(
        "--skip_existing", action="store_true",
        help="In batch mode, skip output files that already exist on disk.",
    )

    parser.add_argument(
        "--checkpoint", type=str, default=os.environ.get("HISTO_INTERP_CHECKPOINT"),
        help="Path to the Histo-Diffusion .ckpt checkpoint file.",
    )
    parser.add_argument(
        "--swinir_ckpt", type=str, default=os.environ.get("HISTO_SWINIR_CKPT"),
        help="Path to the pretrained SwinIR weights (.pth).",
    )
    parser.add_argument(
        "--model_id", type=str,
        default=os.environ.get("HISTO_MODEL_ID", "sd2-community/stable-diffusion-2-1"),
        help="HuggingFace model ID for Stable Diffusion 2.1 (default: sd2-community/stable-diffusion-2-1).",
    )
    parser.add_argument(
        "--kair_root", type=str, default=os.environ.get("KAIR_ROOT"),
        help="Ruta KAIR (si se pasa, sobreescribe KAIR_ROOT en runtime).",
    )
    parser.add_argument(
        "--steps", type=int, default=50,
        help="Number of DDPM denoising steps. Must be 50 (default: 50).",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.5,
        help="Slerp interpolation weight α ∈ [0, 1]. 0=top, 1=bottom, 0.5=midpoint (default: 0.5).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for reproducible denoising noise (default: 42).",
    )
    parser.add_argument(
        "--save_debug", action="store_true",
        help="Also save I_RM_top and I_RM_bottom alongside the interpolated output.",
    )
    parser.add_argument(
        "--fp16", action="store_true",
        help="Use FP16 mixed precision on CUDA to reduce VRAM usage.",
    )
    parser.add_argument(
        "--tile_size", type=int, default=0,
        help="Patch size for tiled inference (multiple of 64). 0 disables tiled mode.",
    )
    parser.add_argument(
        "--tile_overlap", type=int, default=128,
        help="Overlap in pixels between adjacent tiles in tiled mode.",
    )
    args = parser.parse_args()

    # --- Mode detection --------------------------------------------------------
    batch_mode  = args.batch_dir is not None
    single_mode = (args.img_top is not None) or (args.img_bottom is not None) or (args.out is not None)

    if batch_mode and single_mode:
        parser.error(
            "Cannot mix --batch_dir / --out_dir with --img_top / --img_bottom / --out.  "
            "Choose one mode."
        )
    if not batch_mode and not single_mode:
        parser.error(
            "Specify either:\n"
            "  Single-image mode : --img_top X --img_bottom Y --out Z\n"
            "  Batch mode        : --batch_dir X --out_dir Y  [--step N]"
        )

    # --- Common validation -----------------------------------------------------
    if args.steps != 50:
        raise ValueError("Inference must use exactly 50 DDPM steps (--steps 50).")
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"--alpha must be in [0, 1]; got {args.alpha}.")
    args.checkpoint = _require_arg(args.checkpoint, "--checkpoint", "HISTO_INTERP_CHECKPOINT")
    args.swinir_ckpt = _require_arg(args.swinir_ckpt, "--swinir_ckpt", "HISTO_SWINIR_CKPT")
    if args.kair_root:
        os.environ["KAIR_ROOT"] = args.kair_root

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
    if not os.path.isfile(args.swinir_ckpt):
        raise FileNotFoundError(f"swinir_ckpt not found: {args.swinir_ckpt}")

    # --- Single-image validation -----------------------------------------------
    if single_mode:
        if not args.img_top:
            parser.error("--img_top is required in single-image mode.")
        if not args.img_bottom:
            parser.error("--img_bottom is required in single-image mode.")
        if not args.out:
            parser.error("--out is required in single-image mode.")
        if not os.path.isfile(args.img_top):
            raise FileNotFoundError(f"img_top not found: {args.img_top}")
        if not os.path.isfile(args.img_bottom):
            raise FileNotFoundError(f"img_bottom not found: {args.img_bottom}")

    # --- Batch-mode validation -------------------------------------------------
    if batch_mode:
        if not args.out_dir:
            parser.error("--out_dir is required in batch mode.")
        if not os.path.isdir(args.batch_dir):
            raise FileNotFoundError(f"batch_dir not found: {args.batch_dir}")

    # --- Device ----------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device : {device}")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # --- Load model ------------------------------------------------------------
    print("[info] Loading Histo-Diffusion model …")
    model = build_and_load(args, device)
    model.eval()
    print("[info] Model loaded successfully.")

    # ===========================================================================
    # BATCH MODE
    # ===========================================================================
    if batch_mode:
        run_batch(args, model, device)
        return

    # ===========================================================================
    # SINGLE-IMAGE MODE
    # ===========================================================================
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img_top    = load_image(args.img_top,    device)
    img_bottom = load_image(args.img_bottom, device)
    print(f"[info] img_top    : {tuple(img_top.shape)}   {args.img_top}")
    print(f"[info] img_bottom : {tuple(img_bottom.shape)}  {args.img_bottom}")

    if args.tile_size > 0:
        print(
            f"[info] Running tiled Slerp interpolation "
            f"(tile={args.tile_size}, overlap={args.tile_overlap}, α={args.alpha}, seed={args.seed}) …"
        )
        I_mid, I_RM_top, I_RM_bottom = interpolate_slice_tiled(
            model=model,
            img_top=img_top,
            img_bottom=img_bottom,
            alpha=args.alpha,
            device=device,
            seed=args.seed,
            use_fp16=args.fp16,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
        )
    else:
        print(f"[info] Running Slerp interpolation (α={args.alpha}, seed={args.seed}) …")
        I_mid, I_RM_top, I_RM_bottom = interpolate_slice(
            model, img_top, img_bottom,
            alpha=args.alpha,
            device=device,
            seed=args.seed,
            use_fp16=args.fp16,
        )

    save_image(I_mid, str(out_path))
    print(f"[info] Saved I_mid      → {out_path}")

    if args.save_debug:
        stem   = out_path.stem
        parent = out_path.parent
        p_top = parent / f"{stem}_IRM_top.png"
        p_bot = parent / f"{stem}_IRM_bottom.png"
        save_image(I_RM_top,    str(p_top))
        save_image(I_RM_bottom, str(p_bot))
        print(f"[info] Saved I_RM_top   → {p_top}")
        print(f"[info] Saved I_RM_bottom → {p_bot}")


if __name__ == "__main__":
    main()
