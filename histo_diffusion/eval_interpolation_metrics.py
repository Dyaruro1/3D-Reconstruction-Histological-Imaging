import argparse
import csv
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from train_interpolation_diffusion import InterpolationDiffusionModule


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_gap_list(text: str) -> List[int]:
    values = set()
    for chunk in [x.strip() for x in text.split(",") if x.strip()]:
        if "-" in chunk:
            a_str, b_str = chunk.split("-", 1)
            a = int(a_str)
            b = int(b_str)
            lo, hi = sorted((a, b))
            for v in range(lo, hi + 1):
                if v > 0:
                    values.add(v)
        else:
            v = int(chunk)
            if v > 0:
                values.add(v)
    if not values:
        raise ValueError(f"Invalid gap list: {text}")
    return sorted(values)


def extract_slice_id(path: Path) -> int | None:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


def collect_slice_map(root: Path) -> Dict[int, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    mapping: Dict[int, Path] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in _IMAGE_EXTS:
            continue
        sid = extract_slice_id(p)
        if sid is None:
            continue
        if sid in mapping:
            raise ValueError(f"Duplicate slice ID {sid}: {mapping[sid]} and {p}")
        mapping[sid] = p

    if not mapping:
        raise RuntimeError(f"No numeric slice IDs found under {root}")
    return mapping


def load_image_tensor(path: Path, device: torch.device) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return ten.to(device)


def tensor_to_hwc01(x: torch.Tensor) -> np.ndarray:
    arr = x.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    return np.clip(arr, 0.0, 1.0)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float, float]:
    from skimage.metrics import structural_similarity

    pred_np = tensor_to_hwc01(pred)
    tgt_np = tensor_to_hwc01(target)

    mse = float(np.mean((pred_np - tgt_np) ** 2))
    mae = float(np.mean(np.abs(pred_np - tgt_np)))
    ssim = float(structural_similarity(pred_np, tgt_np, channel_axis=2, data_range=1.0))
    return ssim, mae, mse


def build_candidates(slice_ids: Sequence[int], gap: int) -> List[Tuple[int, int, int]]:
    s = set(slice_ids)
    out = []
    for mid in sorted(slice_ids):
        top = mid - gap
        bot = mid + gap
        if top in s and bot in s:
            out.append((top, mid, bot))
    return out


def load_model(args, device: torch.device) -> InterpolationDiffusionModule:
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
            "Checkpoint incompatible with model. "
            f"missing={missing_core[:10]} unexpected={unexpected_core[:10]}"
        )

    model.eval()
    return model


def evaluate_gap(
    model: InterpolationDiffusionModule,
    slice_map: Dict[int, Path],
    gap: int,
    max_samples: int,
    steps: int,
    alpha: float,
    base_seed: int,
    device: torch.device,
) -> List[dict]:
    candidates = build_candidates(sorted(slice_map.keys()), gap)
    if not candidates:
        return []

    random.shuffle(candidates)
    chosen = candidates[: min(max_samples, len(candidates))]

    rows = []
    for idx, (top_id, mid_id, bot_id) in enumerate(chosen):
        top = load_image_tensor(slice_map[top_id], device)
        mid_gt = load_image_tensor(slice_map[mid_id], device)
        bot = load_image_tensor(slice_map[bot_id], device)

        with torch.no_grad():
            pred = model.infer_mid_slice(
                img_top=top,
                img_bottom=bot,
                steps=steps,
                seed=base_seed + idx,
                alpha=alpha,
            )

        ssim, mae, mse = compute_metrics(pred, mid_gt)
        rows.append(
            {
                "gap": gap,
                "top_id": top_id,
                "mid_id": mid_id,
                "bottom_id": bot_id,
                "ssim": ssim,
                "mae": mae,
                "mse": mse,
            }
        )

    return rows


def summarize(rows: List[dict]) -> List[dict]:
    by_gap: Dict[int, List[dict]] = {}
    for r in rows:
        by_gap.setdefault(int(r["gap"]), []).append(r)

    summary = []
    for gap in sorted(by_gap.keys()):
        grp = by_gap[gap]
        ssim_vals = np.array([x["ssim"] for x in grp], dtype=np.float64)
        mae_vals = np.array([x["mae"] for x in grp], dtype=np.float64)
        mse_vals = np.array([x["mse"] for x in grp], dtype=np.float64)
        summary.append(
            {
                "gap": gap,
                "n": int(len(grp)),
                "ssim_mean": float(np.mean(ssim_vals)),
                "ssim_std": float(np.std(ssim_vals)),
                "mae_mean": float(np.mean(mae_vals)),
                "mae_std": float(np.std(mae_vals)),
                "mse_mean": float(np.mean(mse_vals)),
                "mse_std": float(np.std(mse_vals)),
            }
        )
    return summary


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate interpolation metrics (SSIM/MAE/MSE) for multiple gaps.")
    p.add_argument("--data_root", type=str, required=True, help="Root folder with original slices.")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to last.ckpt (or any checkpoint).")
    p.add_argument("--swinir_ckpt", type=str, required=True, help="Path to SwinIR checkpoint.")
    p.add_argument("--kair_root", type=str, default=os.environ.get("KAIR_ROOT"), help="Path to KAIR root.")
    p.add_argument("--model_id", type=str, default=os.environ.get("HISTO_MODEL_ID", "sd2-community/stable-diffusion-2-1"))
    p.add_argument("--vae_path", type=str, default=None, help="Optional path to finetuned VAE directory.")
    p.add_argument("--gaps", type=str, default="2,4,8,16", help="Gap list, e.g. 2,4,8,16 or 1-8.")
    p.add_argument("--max_samples_per_gap", type=int, default=100)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="./metrics_eval")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.kair_root:
        os.environ["KAIR_ROOT"] = args.kair_root

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device={device}")

    gaps = parse_gap_list(args.gaps)
    print(f"[info] gaps={gaps} | max_samples_per_gap={args.max_samples_per_gap}")

    slice_map = collect_slice_map(Path(args.data_root))
    print(f"[info] slices found={len(slice_map)}")

    model = load_model(args, device)

    all_rows: List[dict] = []
    for gap in gaps:
        rows = evaluate_gap(
            model=model,
            slice_map=slice_map,
            gap=gap,
            max_samples=args.max_samples_per_gap,
            steps=args.steps,
            alpha=args.alpha,
            base_seed=args.seed + gap * 10000,
            device=device,
        )
        print(f"[info] gap={gap} evaluated={len(rows)}")
        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("No evaluable triplets found for requested gaps.")

    summary = summarize(all_rows)

    out_dir = Path(args.out_dir)
    details_csv = out_dir / "metrics_details.csv"
    summary_csv = out_dir / "metrics_summary.csv"
    summary_json = out_dir / "metrics_summary.json"

    write_csv(
        details_csv,
        all_rows,
        ["gap", "top_id", "mid_id", "bottom_id", "ssim", "mae", "mse"],
    )
    write_csv(
        summary_csv,
        summary,
        ["gap", "n", "ssim_mean", "ssim_std", "mae_mean", "mae_std", "mse_mean", "mse_std"],
    )

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[done] details: {details_csv}")
    print(f"[done] summary: {summary_csv}")
    print(f"[done] summary json: {summary_json}")


if __name__ == "__main__":
    main()
