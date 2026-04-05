import argparse
import numpy as np

import tifffile
import torch
import torch.nn.functional as F

from histointerpnet.backbone import SharedResNet34Backbone
from histointerpnet.decoder import HistoInterpDecoder
from histointerpnet.discriminator import PatchGANDiscriminator
from histointerpnet.fusion import MultiScaleFusion
from histointerpnet.inter_branch import RAFTLiteHistology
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


def infer_patch(ia_t, ib_t, backbone, raft, intra, fusion, decoder, device):
    """Run a single 256x256 patch through the full interpolation model."""
    with torch.no_grad():
        fa = backbone(ia_t)
        fb = backbone(ib_t)
        fa[3] = intra(fa[3])
        fb[3] = intra(fb[3])

        flow = raft(ia_t, ib_t, training=False)
        fused = fusion(fa, fb, flow)
        flow_down = F.interpolate(flow, size=32, mode="bilinear", align_corners=False)
        pred = decoder.forward_inference(fused, flow_down, device)
    return pred


def infer_full_resolution(
    ia_np,
    ib_np,
    backbone,
    raft,
    intra,
    fusion,
    decoder,
    device,
    patch_size=256,
    stride=128,
):
    """Sliding-window inference with smooth overlap blending for full-resolution output."""
    h, w, _ = ia_np.shape
    h_starts = get_window_starts(h, patch_size, stride)
    w_starts = get_window_starts(w, patch_size, stride)

    acc = np.zeros((h, w, 3), dtype=np.float32)
    weight = np.zeros((h, w, 1), dtype=np.float32)

    # Smooth blending window reduces visible seams between neighboring patches.
    if patch_size > 1:
        wy = np.hanning(patch_size).astype(np.float32)
        wx = np.hanning(patch_size).astype(np.float32)
        win2d = np.outer(wy, wx)
        win2d = win2d / max(win2d.max(), 1e-6)
        # Keep non-zero floor so border-only regions remain well-defined.
        win2d = np.maximum(win2d, 1e-3)
    else:
        win2d = np.ones((patch_size, patch_size), dtype=np.float32)
    blend = win2d[..., None]  # [H, W, 1]

    for top in h_starts:
        for left in w_starts:
            ia_crop = ia_np[top : top + patch_size, left : left + patch_size]
            ib_crop = ib_np[top : top + patch_size, left : left + patch_size]

            ia_t = uint8_to_tensor(ia_crop).unsqueeze(0).to(device)
            ib_t = uint8_to_tensor(ib_crop).unsqueeze(0).to(device)

            pred = infer_patch(ia_t, ib_t, backbone, raft, intra, fusion, decoder, device)
            pred_np = (
                ((pred.squeeze(0) + 1.0) * 127.5)
                .clamp(0, 255)
                .permute(1, 2, 0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            acc[top : top + patch_size, left : left + patch_size] += pred_np * blend
            weight[top : top + patch_size, left : left + patch_size] += blend

    out = acc / np.maximum(weight, 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Inference for HistoInterpNet-Lite")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--slice_a", type=str, required=True)
    parser.add_argument("--slice_b", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--gt", type=str, default=None)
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
        help="Patch size for inference; 256 is the supported training-size default.",
    )
    args = parser.parse_args()

    if args.patch_size != 256:
        raise ValueError("This model configuration currently supports patch_size=256 for inference.")
    if args.stride <= 0:
        raise ValueError("--stride must be > 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = SharedResNet34Backbone().to(device)
    raft = RAFTLiteHistology().to(device)
    intra = INTRABranch().to(device)
    fusion = MultiScaleFusion().to(device)
    decoder = HistoInterpDecoder().to(device)
    disc = PatchGANDiscriminator().to(device)

    load_checkpoint(args.checkpoint, backbone, raft, intra, fusion, decoder, disc)

    backbone.eval()
    raft.eval()
    intra.eval()
    fusion.eval()
    decoder.eval()

    ia_np = tifffile.imread(args.slice_a)
    ib_np = tifffile.imread(args.slice_b)

    if ia_np.shape != ib_np.shape:
        raise ValueError(f"slice_a and slice_b must have identical shape, got {ia_np.shape} vs {ib_np.shape}")

    if ia_np.ndim != 3 or ia_np.shape[-1] != 3:
        raise ValueError(f"Expected RGB input slices with shape (H,W,3), got {ia_np.shape}")

    if args.full_res:
        out = infer_full_resolution(
            ia_np,
            ib_np,
            backbone,
            raft,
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
        pred = infer_patch(ia, ib, backbone, raft, intra, fusion, decoder, device)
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
        gt_np = tifffile.imread(args.gt)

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
