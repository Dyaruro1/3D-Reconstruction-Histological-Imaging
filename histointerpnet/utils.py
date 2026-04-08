import numpy as np
import torch


def load_checkpoint(
    path,
    backbone=None,
    ema_module=None,
    intra=None,
    fusion=None,
    decoder=None,
):
    """Load v2 checkpoint states and return stored epoch."""
    ckpt = torch.load(path, map_location="cpu")

    if backbone is not None and "backbone" in ckpt:
        backbone.load_state_dict(ckpt["backbone"], strict=False)
    if ema_module is not None and "ema_module" in ckpt:
        ema_module.load_state_dict(ckpt["ema_module"], strict=False)
    if intra is not None and "intra" in ckpt:
        intra.load_state_dict(ckpt["intra"], strict=False)
    if fusion is not None and "fusion" in ckpt:
        fusion.load_state_dict(ckpt["fusion"], strict=False)
    if decoder is not None and "decoder" in ckpt:
        decoder.load_state_dict(ckpt["decoder"], strict=False)

    return int(ckpt.get("epoch", 0))


def tensor_to_uint8(t):
    """Convert [3,H,W] tensor in [-1,1] to (H,W,3) uint8."""
    out = ((t + 1.0) * 127.5).clamp(0, 255)
    return out.permute(1, 2, 0).byte().cpu().numpy()


def uint8_to_tensor(img):
    """Convert (H,W,3) uint8 numpy image to [3,H,W] float tensor in [-1,1]."""
    t = torch.from_numpy(img).float()
    return t.permute(2, 0, 1) / 127.5 - 1.0


def compute_metrics(pred_uint8, gt_uint8, device):
    """Compute SSIM/PSNR/LPIPS for uint8 RGB predictions and ground truth."""
    import lpips
    import piq

    pred_t = torch.from_numpy(pred_uint8).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    gt_t = torch.from_numpy(gt_uint8).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    pred_t = pred_t.to(device)
    gt_t = gt_t.to(device)

    ssim_val = piq.ssim(pred_t, gt_t, data_range=1.0).item()
    psnr_val = piq.psnr(pred_t, gt_t, data_range=1.0).item()

    # LPIPS expects normalized inputs in [-1,1].
    pred_lp = pred_t * 2.0 - 1.0
    gt_lp = gt_t * 2.0 - 1.0
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    with torch.no_grad():
        lpips_val = lpips_fn(pred_lp, gt_lp).mean().item()

    return {"ssim": ssim_val, "psnr": psnr_val, "lpips": lpips_val}
