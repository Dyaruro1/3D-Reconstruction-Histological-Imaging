import argparse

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


def center_crop_256(img):
    h, w = img.shape[:2]
    if h < 256 or w < 256:
        raise ValueError(f"Input slice too small for 256x256 crop: {(h, w)}")
    top = (h - 256) // 2
    left = (w - 256) // 2
    return img[top : top + 256, left : left + 256]


def main():
    parser = argparse.ArgumentParser(description="Inference for HistoInterpNet-Lite")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--slice_a", type=str, required=True)
    parser.add_argument("--slice_b", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--gt", type=str, default=None)
    args = parser.parse_args()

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

    ia_np = center_crop_256(ia_np)
    ib_np = center_crop_256(ib_np)

    ia = uint8_to_tensor(ia_np).unsqueeze(0).to(device)
    ib = uint8_to_tensor(ib_np).unsqueeze(0).to(device)

    with torch.no_grad():
        fa = backbone(ia)
        fb = backbone(ib)
        # Keep intra enhancement connected at inference, matching training graph.
        fa[3] = intra(fa[3])
        fb[3] = intra(fb[3])

        flow = raft(ia, ib, training=False)
        fused = fusion(fa, fb, flow)
        flow_down = F.interpolate(flow, size=32, mode="bilinear", align_corners=False)
        pred = decoder.forward_inference(fused, flow_down, device)

    out = ((pred.squeeze(0) + 1.0) * 127.5).clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()
    tifffile.imwrite(args.output, out)

    if args.gt is not None:
        gt_np = tifffile.imread(args.gt)
        gt_np = center_crop_256(gt_np)
        metrics = compute_metrics(out, gt_np, device)
        print(
            "SSIM={:.4f}, PSNR={:.2f}dB, LPIPS={:.4f}".format(
                metrics["ssim"], metrics["psnr"], metrics["lpips"]
            )
        )


if __name__ == "__main__":
    main()
