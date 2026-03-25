from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from model import HistoVAEInterpolator


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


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


def save_image_tensor(x: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z = x.detach().cpu().clamp(0.0, 1.0)
    arr = (z * 255.0).round().to(torch.uint8).squeeze(0).permute(1, 2, 0).numpy()
    Image.fromarray(arr).save(path)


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


def build_triplet_candidates(slice_ids: List[int], endpoint_gap: int) -> List[Tuple[int, int, int]]:
    if endpoint_gap <= 0:
        raise ValueError(f"endpoint_gap must be > 0, got {endpoint_gap}")
    if endpoint_gap % 2 != 0:
        raise ValueError(
            f"endpoint_gap must be even to have an integer midpoint, got {endpoint_gap}"
        )

    available = set(slice_ids)
    half_gap = endpoint_gap // 2
    candidates: List[Tuple[int, int, int]] = []

    for top_id in sorted(slice_ids):
        bottom_id = top_id + endpoint_gap
        mid_id = top_id + half_gap
        if bottom_id in available and mid_id in available:
            candidates.append((top_id, mid_id, bottom_id))

    return candidates


def summarize(rows: List[dict], endpoint_gap: int) -> dict:
    ssim_vals = np.array([x["ssim"] for x in rows], dtype=np.float64)
    mae_vals = np.array([x["mae"] for x in rows], dtype=np.float64)
    mse_vals = np.array([x["mse"] for x in rows], dtype=np.float64)

    return {
        "endpoint_gap": int(endpoint_gap),
        "n": int(len(rows)),
        "ssim_mean": float(np.mean(ssim_vals)),
        "ssim_std": float(np.std(ssim_vals)),
        "mae_mean": float(np.mean(mae_vals)),
        "mae_std": float(np.std(mae_vals)),
        "mse_mean": float(np.mean(mse_vals)),
        "mse_std": float(np.std(mse_vals)),
    }


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Random-triplet evaluation for VAE+Slerp interpolation (top-bottom endpoint gap protocol)"
    )
    p.add_argument("--data_root", type=str, required=True, help="Root folder with original slices")
    p.add_argument("--vae_path", type=str, default=None, help="Path to finetuned VAE directory")
    p.add_argument("--model_id", type=str, default="stabilityai/sd-vae-ft-mse")
    p.add_argument(
        "--endpoint_gap",
        type=int,
        default=16,
        help="Distance between top and bottom slices (e.g., 16 means top=4526 bottom=4542)",
    )
    p.add_argument("--num_triplets", type=int, default=10, help="Number of random triplets to evaluate")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--pad_multiple", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name_pad", type=int, default=5, help="Zero padding in output filename IDs")
    p.add_argument("--save_ext", type=str, default="tiff", choices=["png", "tif", "tiff", "jpg", "jpeg"])
    p.add_argument("--out_dir", type=str, default="./metrics_eval_vae_slerp_random")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"--alpha must be in [0,1], got {args.alpha}")
    if args.pad_multiple <= 0:
        raise ValueError(f"--pad_multiple must be > 0, got {args.pad_multiple}")
    if args.num_triplets <= 0:
        raise ValueError(f"--num_triplets must be > 0, got {args.num_triplets}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[info] device={device}")

    slice_map = collect_slice_map(Path(args.data_root))
    slice_ids = sorted(slice_map.keys())
    print(f"[info] slices found={len(slice_ids)}")

    candidates = build_triplet_candidates(slice_ids, endpoint_gap=args.endpoint_gap)
    if not candidates:
        raise RuntimeError(
            f"No valid triplets found for endpoint_gap={args.endpoint_gap}. "
            f"Check slice continuity in {args.data_root}."
        )

    random.shuffle(candidates)
    chosen = candidates[: min(args.num_triplets, len(candidates))]
    print(
        f"[info] endpoint_gap={args.endpoint_gap} | available_triplets={len(candidates)} "
        f"| selected={len(chosen)}"
    )

    interpolator = HistoVAEInterpolator(
        model_id=args.model_id,
        vae_path=args.vae_path,
        device=device,
    )

    out_dir = Path(args.out_dir)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    for idx, (top_id, mid_id, bottom_id) in enumerate(chosen, start=1):
        top = load_image_tensor(slice_map[top_id], device)
        mid_gt = load_image_tensor(slice_map[mid_id], device)
        bottom = load_image_tensor(slice_map[bottom_id], device)

        with torch.no_grad():
            pred = interpolator.interpolate(
                img_top=top,
                img_bottom=bottom,
                alpha=args.alpha,
                pad_multiple=args.pad_multiple,
            )

        out_name = (
            f"{top_id:0{args.name_pad}d}top_to_{bottom_id:0{args.name_pad}d}bottom."
            f"{args.save_ext}"
        )
        pred_path = pred_dir / out_name
        save_image_tensor(pred, pred_path)

        ssim, mae, mse = compute_metrics(pred, mid_gt)
        rows.append(
            {
                "endpoint_gap": int(args.endpoint_gap),
                "top_id": int(top_id),
                "mid_id": int(mid_id),
                "bottom_id": int(bottom_id),
                "ssim": ssim,
                "mae": mae,
                "mse": mse,
                "pred_path": str(pred_path),
            }
        )

        print(
            f"[info] {idx}/{len(chosen)} top={top_id} mid={mid_id} bottom={bottom_id} "
            f"| SSIM={ssim:.4f} MAE={mae:.5f} MSE={mse:.6f}"
        )

    summary = summarize(rows, endpoint_gap=args.endpoint_gap)

    details_csv = out_dir / "metrics_details.csv"
    summary_json = out_dir / "metrics_summary.json"
    summary_csv = out_dir / "metrics_summary.csv"

    write_csv(
        details_csv,
        rows,
        ["endpoint_gap", "top_id", "mid_id", "bottom_id", "ssim", "mae", "mse", "pred_path"],
    )
    write_csv(
        summary_csv,
        [summary],
        ["endpoint_gap", "n", "ssim_mean", "ssim_std", "mae_mean", "mae_std", "mse_mean", "mse_std"],
    )

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[done] predictions: {pred_dir}")
    print(f"[done] details: {details_csv}")
    print(f"[done] summary: {summary_csv}")
    print(f"[done] summary json: {summary_json}")


if __name__ == "__main__":
    main()
