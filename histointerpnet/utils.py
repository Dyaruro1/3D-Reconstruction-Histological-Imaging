import numpy as np
import torch


def load_checkpoint(
    path,
    backbone=None,
    ema_module=None,
    intra=None,
    fusion=None,
    decoder=None,
    t_embedder=None,
    raft=None,
    disc=None,
    strict=True,
):
    """Load model weights from a checkpoint file.

    strict=True  (default): all keys must match exactly.
                            Use for val/inference or when
                            architecture has not changed.
    strict=False:           allows missing/extra keys and
                            ignores shape-mismatched tensors.
                            Required when checkpoint weights do
                            not match the current architecture.
    """
    ckpt = torch.load(path, map_location="cpu")

    # strict is captured here in the outer scope and used inside _load via
    # closure. When strict=False we also drop shape-mismatched tensors before
    # calling load_state_dict so older checkpoints can still load partially.
    def _load(module, key, name):
        if module is None:
            return

        if key not in ckpt:
            print(
                f"[load_checkpoint] {name}: "
                f"key '{key}' not in checkpoint "
                f"- skipping (module keeps random init)"
            )
            return

        state_dict = ckpt[key]
        if not strict:
            current_state = module.state_dict()
            filtered_state = {}
            missing = []
            unexpected = []

            for state_key, tensor in state_dict.items():
                if state_key not in current_state:
                    unexpected.append(state_key)
                    continue
                if current_state[state_key].shape != tensor.shape:
                    missing.append(state_key)
                    continue
                filtered_state[state_key] = tensor

            for state_key in current_state.keys():
                if state_key not in filtered_state and state_key not in state_dict:
                    missing.append(state_key)

            incompat = module.load_state_dict(filtered_state, strict=False)
            missing = sorted(set(missing + list(incompat.missing_keys)))
            unexpected = sorted(set(unexpected + list(incompat.unexpected_keys)))
        else:
            incompat = module.load_state_dict(state_dict, strict=True)
            missing = list(incompat.missing_keys)
            unexpected = list(incompat.unexpected_keys)

        if missing or unexpected:
            print(
                f"[load_checkpoint] {name}: "
                f"{len(missing)} missing keys, "
                f"{len(unexpected)} unexpected keys "
                f"(strict={strict})"
            )
            if missing:
                print(f"  Missing  : {missing}")
            if unexpected:
                print(f"  Unexpected: {unexpected}")
        else:
            print(
                f"[load_checkpoint] {name}: loaded perfectly "
                f"(0 missing, 0 unexpected)"
            )

    _load(backbone, "backbone", "backbone")
    _load(ema_module, "ema_module", "ema_module")
    _load(intra, "intra", "intra")
    _load(fusion, "fusion", "fusion")
    _load(decoder, "decoder", "decoder")
    _load(t_embedder, "t_embedder", "t_embedder")

    for key in ("raft", "disc"):
        if key in ckpt:
            print(f"[load_checkpoint] Skipping legacy key: {key}")

    epoch = int(ckpt.get("epoch", 0))
    print(f"[load_checkpoint] Checkpoint from epoch {epoch} loaded with strict={strict}")
    return epoch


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
