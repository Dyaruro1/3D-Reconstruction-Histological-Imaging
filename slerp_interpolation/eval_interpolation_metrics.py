from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from model import HistoVAEInterpolator


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_gap_list(text: str) -> List[int]:
    cleaned = text.strip().replace("(", "").replace(")", "").replace(" ", "")
    values = set()
    for chunk in [x for x in cleaned.split(",") if x]:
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
        raise ValueError(f"Invalid endpoint_gaps list: {text}")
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


def save_image_tensor(x: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z = x.detach().cpu().clamp(0.0, 1.0)
    arr = (z * 255.0).round().to(torch.uint8).squeeze(0).permute(1, 2, 0).numpy()
    Image.fromarray(arr).save(path)


def tensor_to_hwc01(x: torch.Tensor) -> np.ndarray:
    arr = x.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    return np.clip(arr, 0.0, 1.0)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float, float, float]:
    from skimage.metrics import structural_similarity

    pred_np = tensor_to_hwc01(pred)
    tgt_np = tensor_to_hwc01(target)

    mse = float(np.mean((pred_np - tgt_np) ** 2))
    mae = float(np.mean(np.abs(pred_np - tgt_np)))
    ssim = float(structural_similarity(pred_np, tgt_np, channel_axis=2, data_range=1.0))
    psnr = float("inf") if mse <= 1e-12 else float(10.0 * math.log10(1.0 / mse))
    return ssim, mae, mse, psnr


def _choose_mid_id(top_id: int, bottom_id: int, midpoint_policy: str) -> int:
    total = top_id + bottom_id
    if total % 2 == 0:
        return total // 2

    # Odd distance: midpoint is between two integer slices.
    if midpoint_policy == "floor":
        return total // 2
    if midpoint_policy == "ceil":
        return total // 2 + 1
    # round: choose upper central slice for deterministic behavior.
    return total // 2 + 1


def build_triplet_candidates(
    slice_ids: List[int], endpoint_gap: int, midpoint_policy: str
) -> List[Tuple[int, int, int, float]]:
    if endpoint_gap <= 0:
        raise ValueError(f"endpoint_gap must be > 0, got {endpoint_gap}")

    available = set(slice_ids)
    candidates: List[Tuple[int, int, int, float]] = []

    for top_id in sorted(slice_ids):
        bottom_id = top_id + endpoint_gap
        if bottom_id not in available:
            continue

        mid_id = _choose_mid_id(top_id, bottom_id, midpoint_policy=midpoint_policy)
        if mid_id not in available:
            continue

        alpha_used = float((mid_id - top_id) / endpoint_gap)
        candidates.append((top_id, mid_id, bottom_id, alpha_used))

    return candidates


def summarize_gap(rows: List[dict], endpoint_gap: int) -> dict:
    ssim_vals = np.array([x["ssim"] for x in rows], dtype=np.float64)
    mae_vals = np.array([x["mae"] for x in rows], dtype=np.float64)
    mse_vals = np.array([x["mse"] for x in rows], dtype=np.float64)
    psnr_vals = np.array([x["psnr"] for x in rows], dtype=np.float64)

    return {
        "endpoint_gap": int(endpoint_gap),
        "n": int(len(rows)),
        "ssim_mean": float(np.mean(ssim_vals)),
        "ssim_std": float(np.std(ssim_vals)),
        "mae_mean": float(np.mean(mae_vals)),
        "mae_std": float(np.std(mae_vals)),
        "mse_mean": float(np.mean(mse_vals)),
        "mse_std": float(np.std(mse_vals)),
        "psnr_mean": float(np.mean(psnr_vals)),
        "psnr_std": float(np.std(psnr_vals)),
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
        description="Random-triplet evaluation for VAE+Slerp interpolation with multi-gap support"
    )
    p.add_argument("--data_root", type=str, required=True, help="Root folder with original slices")
    p.add_argument("--vae_path", type=str, default=None, help="Path to finetuned VAE directory")
    p.add_argument("--model_id", type=str, default="stabilityai/sd-vae-ft-mse")
    p.add_argument(
        "--endpoint_gaps",
        type=str,
        default="16",
        help="Endpoint gaps list, e.g. 2,4,6,8,12,22,36,51 or 2-8",
    )
    p.add_argument(
        "--num_triplets_per_gap",
        type=int,
        default=10,
        help="Number of random triplets sampled for each gap",
    )
    p.add_argument(
        "--midpoint_policy",
        type=str,
        default="round",
        choices=["floor", "ceil", "round"],
        help="How to pick GT midpoint slice when endpoint gap is odd",
    )
    p.add_argument("--alpha", type=float, default=0.5, help="Fallback alpha when endpoint gap is even")
    p.add_argument("--pad_multiple", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name_pad", type=int, default=5, help="Zero padding in output filename IDs")
    p.add_argument("--save_ext", type=str, default="tiff", choices=["png", "tif", "tiff", "jpg", "jpeg"])
    p.add_argument("--out_dir", type=str, default="./metrics_eval_vae_slerp_random")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.vae_path is None:
        raise ValueError("Provide --vae_path for your finetuned VAE.")
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"--alpha must be in [0,1], got {args.alpha}")
    if args.pad_multiple <= 0:
        raise ValueError(f"--pad_multiple must be > 0, got {args.pad_multiple}")
    if args.num_triplets_per_gap <= 0:
        raise ValueError(f"--num_triplets_per_gap must be > 0, got {args.num_triplets_per_gap}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    endpoint_gaps = parse_gap_list(args.endpoint_gaps)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[info] device={device}")
    print(f"[info] endpoint_gaps={endpoint_gaps}")

    slice_map = collect_slice_map(Path(args.data_root))
    slice_ids = sorted(slice_map.keys())
    print(f"[info] slices found={len(slice_ids)}")

    interpolator = HistoVAEInterpolator(
        model_id=args.model_id,
        vae_path=args.vae_path,
        device=device,
    )

    out_dir = Path(args.out_dir)
    pred_root = out_dir / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    all_rows: List[dict] = []
    summary_rows: List[dict] = []

    for endpoint_gap in endpoint_gaps:
        candidates = build_triplet_candidates(
            slice_ids=slice_ids,
            endpoint_gap=endpoint_gap,
            midpoint_policy=args.midpoint_policy,
        )
        if not candidates:
            print(f"[warn] gap={endpoint_gap}: no valid candidates, skipping.")
            continue

        random.shuffle(candidates)
        chosen = candidates[: min(args.num_triplets_per_gap, len(candidates))]
        print(
            f"[info] gap={endpoint_gap} | available={len(candidates)} "
            f"| selected={len(chosen)}"
        )

        pred_dir = pred_root / f"gap_{endpoint_gap}"
        pred_dir.mkdir(parents=True, exist_ok=True)

        rows_gap: List[dict] = []
        for idx, (top_id, mid_id, bottom_id, alpha_used) in enumerate(chosen, start=1):
            top = load_image_tensor(slice_map[top_id], device)
            mid_gt = load_image_tensor(slice_map[mid_id], device)
            bottom = load_image_tensor(slice_map[bottom_id], device)

            # For odd gap, alpha_used maps exactly to the selected integer mid slice.
            # For even gap, alpha_used equals 0.5 and matches standard midpoint interpolation.
            with torch.no_grad():
                pred = interpolator.interpolate(
                    img_top=top,
                    img_bottom=bottom,
                    alpha=alpha_used,
                    pad_multiple=args.pad_multiple,
                )

            out_name = (
                f"{top_id:0{args.name_pad}d}top_to_{bottom_id:0{args.name_pad}d}bottom."
                f"{args.save_ext}"
            )
            pred_path = pred_dir / out_name
            save_image_tensor(pred, pred_path)

            ssim, mae, mse, psnr = compute_metrics(pred, mid_gt)
            row = {
                "endpoint_gap": int(endpoint_gap),
                "top_id": int(top_id),
                "mid_id": int(mid_id),
                "bottom_id": int(bottom_id),
                "alpha_used": float(alpha_used),
                "ssim": ssim,
                "mae": mae,
                "mse": mse,
                "psnr": psnr,
                "pred_path": str(pred_path),
            }
            rows_gap.append(row)
            all_rows.append(row)

            print(
                f"[info] gap={endpoint_gap} {idx}/{len(chosen)} top={top_id} mid={mid_id} bottom={bottom_id} "
                f"| SSIM={ssim:.4f} MAE={mae:.5f} MSE={mse:.6f} PSNR={psnr:.2f}"
            )

        summary_gap = summarize_gap(rows_gap, endpoint_gap=endpoint_gap)
        summary_rows.append(summary_gap)
        print(
            f"[summary] gap={endpoint_gap} n={summary_gap['n']} "
            f"SSIM={summary_gap['ssim_mean']:.4f} MAE={summary_gap['mae_mean']:.5f} "
            f"MSE={summary_gap['mse_mean']:.6f} PSNR={summary_gap['psnr_mean']:.2f}"
        )

    if not all_rows:
        raise RuntimeError("No evaluated triplets. Check data_root and requested endpoint_gaps.")

    details_csv = out_dir / "metrics_details.csv"
    summary_csv = out_dir / "metrics_summary.csv"
    summary_json = out_dir / "metrics_summary.json"

    write_csv(
        details_csv,
        all_rows,
        [
            "endpoint_gap",
            "top_id",
            "mid_id",
            "bottom_id",
            "alpha_used",
            "ssim",
            "mae",
            "mse",
            "psnr",
            "pred_path",
        ],
    )
    write_csv(
        summary_csv,
        summary_rows,
        [
            "endpoint_gap",
            "n",
            "ssim_mean",
            "ssim_std",
            "mae_mean",
            "mae_std",
            "mse_mean",
            "mse_std",
            "psnr_mean",
            "psnr_std",
        ],
    )

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    print(f"[done] predictions: {pred_root}")
    print(f"[done] details: {details_csv}")
    print(f"[done] summary: {summary_csv}")
    print(f"[done] summary json: {summary_json}")


if __name__ == "__main__":
    main()
