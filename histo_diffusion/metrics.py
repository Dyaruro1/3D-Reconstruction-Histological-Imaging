import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T


def _gaussian_window(window_size=11, sigma=1.5, channels=3, device="cpu"):
    coords = torch.arange(window_size, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g[:, None] * g[None, :]
    window = window / window.sum()
    window = window.expand(channels, 1, window_size, window_size)
    return window


def ssim(img1, img2, window_size=11, sigma=1.5):
    channels = img1.shape[1]
    window = _gaussian_window(window_size, sigma, channels, device=img1.device)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channels)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channels) - mu1_mu2

    c1 = (0.01 ** 2)
    c2 = (0.03 ** 2)
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean(dim=(1, 2, 3))


def psnr(img1, img2):
    mse = F.mse_loss(img1, img2, reduction="none")
    mse = mse.mean(dim=(1, 2, 3))
    return 10.0 * torch.log10(1.0 / (mse + 1e-10))


def load_image(path):
    img = Image.open(path).convert("RGB")
    return T.ToTensor()(img)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", type=str, required=True)
    parser.add_argument("--gt_dir", type=str, required=True)
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)

    files = sorted([p.name for p in pred_dir.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]])
    if not files:
        raise RuntimeError("No prediction images found.")

    total_psnr = []
    total_ssim = []

    for name in files:
        pred_path = pred_dir / name
        gt_path = gt_dir / name
        if not gt_path.exists():
            continue
        pred = load_image(pred_path).unsqueeze(0)
        gt = load_image(gt_path).unsqueeze(0)
        total_psnr.extend(psnr(pred, gt).tolist())
        total_ssim.extend(ssim(pred, gt).tolist())

    avg_psnr = sum(total_psnr) / len(total_psnr) if total_psnr else 0.0
    avg_ssim = sum(total_ssim) / len(total_ssim) if total_ssim else 0.0

    print(f"Avg PSNR: {avg_psnr:.4f}")
    print(f"Avg SSIM: {avg_ssim:.4f}")


if __name__ == "__main__":
    main()
