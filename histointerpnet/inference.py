import argparse
import numpy as np

import tifffile
import torch

from histointerpnet.backbone import UNIWithCNNBackbone
from histointerpnet.decoder import SynthesisDecoder
from histointerpnet.fusion import FeatureWarpAndFuse
from histointerpnet.inter_branch import EMAInterFrameModule
from histointerpnet.intra_branch import INTRABranch
from histointerpnet.utils import compute_metrics, load_checkpoint, uint8_to_tensor


def center_crop(img, crop_size=256):
    h, w = img.shape[:2]
    if h < crop_size or w < crop_size:
        raise ValueError(f"Input slice too small for {crop_size}x{crop_size} crop: {(h, w)}")
    top = (h - crop_size) // 2
    left = (w - crop_size) // 2
    return img[top : top + crop_size, left : left + crop_size]


def get_window_starts(length, patch_size, stride):
    if length < patch_size:
        raise ValueError(f"Image length {length} is smaller than patch size {patch_size}")
    if length == patch_size:
        return [0]

    starts = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def to_rgb_uint8(img, name="input"):
    """Normalize TIFF inputs to (H,W,3) uint8 expected by training pipeline."""
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    elif img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]
    elif img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"Expected {name} to be grayscale/RGB/RGBA image, got shape {img.shape}")

    if img.dtype == np.uint8:
        return img

    img = img.astype(np.float32)
    img_min = float(img.min())
    img_max = float(img.max())

    # Typical float TIFF export range.
    if img_max <= 1.0 and img_min >= 0.0:
        img = img * 255.0
    # Generic fallback for uint16/float images outside [0,1].
    elif img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
        img = img * 255.0
    else:
        img = np.zeros_like(img)

    return np.clip(img, 0, 255).astype(np.uint8)


def build_blend_window(patch_size):
    """Cosine window to down-weight patch borders and suppress stitch seams."""
    if patch_size < 2:
        return np.ones((patch_size, patch_size, 1), dtype=np.float32)

    w = np.hanning(patch_size).astype(np.float32)
    win2d = np.outer(w, w)
    win2d /= max(float(win2d.max()), 1e-8)
    return win2d[..., None]


def infer_patch(ia_t, ib_t, backbone, ema_module, intra, fusion, decoder):
    """Run a single patch through the full interpolation model."""
    with torch.no_grad():
        f_uni_a, cnn_a = backbone(ia_t)
        f_uni_b, cnn_b = backbone(ib_t)
        cnn_a[0] = intra(cnn_a[0])
        cnn_b[0] = intra(cnn_b[0])

        ema_fused, ema_fa, ema_fb = ema_module(f_uni_a, f_uni_b)
        fusion_dict = fusion(
            ema_fused,
            ema_fa,
            ema_fb,
            f_uni_a,
            f_uni_b,
            cnn_a,
            cnn_b,
        )
        pred = decoder(fusion_dict, ia_t, ib_t)
    return pred


def infer_full_resolution(
    ia_np,
    ib_np,
    backbone,
    ema_module,
    intra,
    fusion,
    decoder,
    device,
    patch_size=256,
    stride=128,
):
    """Sliding-window inference with weighted overlap blending for full-resolution output."""
    h, w, _ = ia_np.shape

    # Reflect padding moves model's per-patch boundary artifacts outside the
    # final crop, which suppresses colored seam/ray artifacts in the output.
    pad = max((patch_size - stride) // 2, 0)
    if pad > 0:
        ia_work = np.pad(ia_np, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        ib_work = np.pad(ib_np, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    else:
        ia_work = ia_np
        ib_work = ib_np

    h_work, w_work, _ = ia_work.shape
    h_starts = get_window_starts(h_work, patch_size, stride)
    w_starts = get_window_starts(w_work, patch_size, stride)
    blend_win = build_blend_window(patch_size)

    acc = np.zeros((h_work, w_work, 3), dtype=np.float32)
    weight = np.zeros((h_work, w_work, 1), dtype=np.float32)

    for top in h_starts:
        for left in w_starts:
            ia_crop = ia_work[top : top + patch_size, left : left + patch_size]
            ib_crop = ib_work[top : top + patch_size, left : left + patch_size]

            ia_t = uint8_to_tensor(ia_crop).unsqueeze(0).to(device)
            ib_t = uint8_to_tensor(ib_crop).unsqueeze(0).to(device)

            pred = infer_patch(ia_t, ib_t, backbone, ema_module, intra, fusion, decoder)
            pred_np = (
                ((pred.squeeze(0) + 1.0) * 127.5)
                .clamp(0, 255)
                .permute(1, 2, 0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            acc[top : top + patch_size, left : left + patch_size] += pred_np * blend_win
            weight[top : top + patch_size, left : left + patch_size] += blend_win

    out_work = acc / np.maximum(weight, 1e-8)

    if pad > 0:
        out = out_work[pad : pad + h, pad : pad + w]
    else:
        out = out_work

    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Inference for HistoPath-InterpNet-v2")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--slice_a", type=str, required=True)
    parser.add_argument("--slice_b", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--gt", type=str, default=None)
    parser.add_argument("--ema_weights", type=str, default=None)
    parser.add_argument(
        "--full_res",
        action="store_true",
        help="Run sliding-window full-resolution inference instead of center-crop 256x256.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=128,
        help="Stride for full-resolution sliding-window inference.",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=256,
        help="Patch size for inference; must be divisible by 32 (256 is default).",
    )
    args = parser.parse_args()

    if args.patch_size <= 0:
        raise ValueError("--patch_size must be > 0")
    if args.patch_size % 32 != 0:
        raise ValueError("--patch_size must be divisible by 32")
    if args.stride <= 0:
        raise ValueError("--stride must be > 0")
    if args.stride > args.patch_size:
        raise ValueError("--stride must be <= --patch_size to avoid coverage gaps")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = UNIWithCNNBackbone(
        lora_rank=8,
        lora_alpha=16,
        freeze_uni=True,
    ).to(device)

    ema_module = EMAInterFrameModule(
        in_channels=1024,
        feat_channels=512,
        num_heads=8,
        ema_ckpt_path=args.ema_weights,
    ).to(device)

    intra = INTRABranch(in_channels=64, out_channels=64).to(device)
    fusion = FeatureWarpAndFuse().to(device)
    decoder = SynthesisDecoder().to(device)

    load_checkpoint(
        args.checkpoint,
        backbone=backbone,
        ema_module=ema_module,
        intra=intra,
        fusion=fusion,
        decoder=decoder,
    )

    backbone.eval()
    ema_module.eval()
    intra.eval()
    fusion.eval()
    decoder.eval()

    ia_np = to_rgb_uint8(tifffile.imread(args.slice_a), name="--slice_a")
    ib_np = to_rgb_uint8(tifffile.imread(args.slice_b), name="--slice_b")

    if ia_np.shape != ib_np.shape:
        raise ValueError(f"slice_a and slice_b must have identical shape, got {ia_np.shape} vs {ib_np.shape}")

    if args.full_res:
        out = infer_full_resolution(
            ia_np,
            ib_np,
            backbone,
            ema_module,
            intra,
            fusion,
            decoder,
            device,
            patch_size=args.patch_size,
            stride=args.stride,
        )
    else:
        ia_np = center_crop(ia_np, crop_size=args.patch_size)
        ib_np = center_crop(ib_np, crop_size=args.patch_size)

        ia = uint8_to_tensor(ia_np).unsqueeze(0).to(device)
        ib = uint8_to_tensor(ib_np).unsqueeze(0).to(device)
        pred = infer_patch(ia, ib, backbone, ema_module, intra, fusion, decoder)
        out = (
            ((pred.squeeze(0) + 1.0) * 127.5)
            .clamp(0, 255)
            .permute(1, 2, 0)
            .byte()
            .cpu()
            .numpy()
        )

    tifffile.imwrite(args.output, out)

    if args.gt is not None:
        gt_np = to_rgb_uint8(tifffile.imread(args.gt), name="--gt")

        if args.full_res:
            if gt_np.shape != out.shape:
                raise ValueError(
                    f"In full_res mode, --gt must match output shape. Got gt={gt_np.shape}, pred={out.shape}"
                )
        else:
            gt_np = center_crop(gt_np, crop_size=args.patch_size)

        metrics = compute_metrics(out, gt_np, device)
        print(
            "SSIM={:.4f}, PSNR={:.2f}dB, LPIPS={:.4f}".format(
                metrics["ssim"], metrics["psnr"], metrics["lpips"]
            )
        )


if __name__ == "__main__":
    main()
