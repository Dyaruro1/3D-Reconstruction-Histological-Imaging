#!/usr/bin/env python3
"""
VAE-only slice interpolation via latent Slerp.

Experiment pipeline:
1) Load top/bottom RGB slices in [0,1].
2) Encode both with VAE encoder.
3) Compute latent midpoint with Slerp(alpha).
4) Decode interpolated latent with VAE decoder.
5) Save reconstructed midpoint.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import HistoVAEInterpolator

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return ten.to(device)


def save_image(x: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = x.detach().cpu().clamp(0.0, 1.0)
    arr = (x * 255.0).round().to(torch.uint8)
    arr = arr.squeeze(0).permute(1, 2, 0).numpy()
    Image.fromarray(arr).save(path)


def _parse_slice_number(path: Path) -> int | None:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


def _make_output_name(reference_path: Path, mid_number: int) -> str:
    stem = reference_path.stem
    m = re.search(r"(\d+)", stem)
    if not m:
        return f"mid_{mid_number}{reference_path.suffix}"

    number_text = m.group(1)
    replacement = f"{mid_number:0{len(number_text)}d}"
    new_stem = stem[: m.start(1)] + replacement + stem[m.end(1) :]
    return new_stem + reference_path.suffix


def _collect_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {folder}")
    images = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
    if not images:
        raise RuntimeError(f"No images found in {folder}")
    return images


def run_single(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    interpolator = HistoVAEInterpolator(
        model_id=args.model_id,
        vae_path=args.vae_path,
        device=device,
    )

    img_top = load_image(Path(args.img_top), device)
    img_bottom = load_image(Path(args.img_bottom), device)

    with torch.no_grad():
        pred = interpolator.interpolate(
            img_top=img_top,
            img_bottom=img_bottom,
            alpha=args.alpha,
            pad_multiple=args.pad_multiple,
        )

    out_path = Path(args.out)
    save_image(pred, out_path)
    print(f"[done] saved interpolated slice: {out_path}")


def run_batch(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    interpolator = HistoVAEInterpolator(
        model_id=args.model_id,
        vae_path=args.vae_path,
        device=device,
    )

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = _collect_images(input_dir)
    if len(images) < 2:
        raise RuntimeError("Batch mode needs at least 2 ordered slices.")

    # Sliding window over adjacent pairs: (i, i+1) -> predicts midpoint between them.
    for idx in range(len(images) - 1):
        top_path = images[idx]
        bottom_path = images[idx + 1]

        top_num = _parse_slice_number(top_path)
        bottom_num = _parse_slice_number(bottom_path)
        if top_num is None or bottom_num is None:
            out_name = f"mid_{idx:05d}{top_path.suffix}"
        else:
            out_name = _make_output_name(top_path, (top_num + bottom_num) // 2)

        out_path = out_dir / out_name

        img_top = load_image(top_path, device)
        img_bottom = load_image(bottom_path, device)

        with torch.no_grad():
            pred = interpolator.interpolate(
                img_top=img_top,
                img_bottom=img_bottom,
                alpha=args.alpha,
                pad_multiple=args.pad_multiple,
            )

        save_image(pred, out_path)
        print(f"[done] {idx + 1}/{len(images) - 1}: {top_path.name} + {bottom_path.name} -> {out_path.name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VAE-only latent Slerp interpolation for histology slices")

    sub = parser.add_subparsers(dest="mode", required=True)

    p_single = sub.add_parser("single", help="Interpolate one top/bottom pair")
    p_single.add_argument("--img_top", type=str, required=True)
    p_single.add_argument("--img_bottom", type=str, required=True)
    p_single.add_argument("--out", type=str, required=True)

    p_batch = sub.add_parser("batch", help="Interpolate adjacent pairs in one folder")
    p_batch.add_argument("--input_dir", type=str, required=True)
    p_batch.add_argument("--out_dir", type=str, required=True)

    for p in (p_single, p_batch):
        p.add_argument("--vae_path", type=str, default=None, help="Path to finetuned VAE folder")
        p.add_argument("--model_id", type=str, default="stabilityai/sd-vae-ft-mse", help="HF model id when --vae_path is not used")
        p.add_argument("--alpha", type=float, default=0.5, help="Slerp interpolation weight in [0,1]")
        p.add_argument("--pad_multiple", type=int, default=64, help="Pad H/W to this multiple before VAE")
        p.add_argument("--cpu", action="store_true", help="Force CPU inference")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"--alpha must be in [0,1], got {args.alpha}")
    if args.pad_multiple <= 0:
        raise ValueError(f"--pad_multiple must be > 0, got {args.pad_multiple}")

    if args.mode == "single":
        run_single(args)
    elif args.mode == "batch":
        run_batch(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
