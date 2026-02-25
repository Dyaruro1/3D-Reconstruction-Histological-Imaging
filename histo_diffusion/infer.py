import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from data import PairedPatchDataset
from model import HistoDiffusionModule, _pad_to_multiple, _unpad


def _gaussian_window(window_size=11, sigma=1.5, channels=3, device="cpu"):
    coords = torch.arange(window_size, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g[:, None] * g[None, :]
    window = window / window.sum()
    window = window.expand(channels, 1, window_size, window_size)
    return window


def ssim(img1, img2, window_size=11, sigma=1.5):
    # img1, img2: NCHW in [0,1]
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


def match_color(pred, ref):
    # match mean/std per channel
    pred_mean = pred.mean(dim=(2, 3), keepdim=True)
    pred_std = pred.std(dim=(2, 3), keepdim=True)
    ref_mean = ref.mean(dim=(2, 3), keepdim=True)
    ref_std = ref.std(dim=(2, 3), keepdim=True)
    pred = (pred - pred_mean) / (pred_std + 1e-6)
    pred = pred * ref_std + ref_mean
    return pred.clamp(0.0, 1.0)


def save_image(tensor, path):
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    img = (tensor * 255.0).round().to(torch.uint8)
    img = img.permute(1, 2, 0).numpy()
    Image.fromarray(img).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--swinir_ckpt", type=str, required=True)
    parser.add_argument("--model_id", type=str, default="sd2-community/stable-diffusion-2-1")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--save_debug", action="store_true")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50,
                        help="DDPM inference steps. Must be 50 to match the architecture spec.")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.steps != 50:
        raise ValueError("Inference must use exactly 50 DDPM steps (set --steps 50).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    if args.save_debug:
        os.makedirs(os.path.join(args.out_dir, "irm"), exist_ok=True)
        os.makedirs(os.path.join(args.out_dir, "vae_recon"), exist_ok=True)

    dataset = PairedPatchDataset(args.dataset_root, "test")
    if args.limit > 0:
        dataset.files = dataset.files[: args.limit]

    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = HistoDiffusionModule(
        model_id=args.model_id,
        swinir_ckpt=args.swinir_ckpt,
    ).to(device)
    model.eval()

    # Initialize ControlNet zero-conv modules before loading weights
    first_batch = next(iter(loader))
    with torch.no_grad():
        lr_init = first_batch["lr"].to(device)
        irm_init = model.swinir(lr_init).clamp(0.0, 1.0)
        irm_init, pad_init = _pad_to_multiple(irm_init, 64)
        c_rm_init = model._encode_vae(irm_init)
        z_init = torch.randn_like(c_rm_init)
        t_init = model.noise_scheduler.timesteps[:1]
        t_init = torch.full((z_init.shape[0],), int(t_init.item()), device=device, dtype=torch.long)
        cond_init = model.empty_prompt_embeds.to(device).repeat(z_init.shape[0], 1, 1)
        concat_init = torch.cat([z_init, c_rm_init], dim=1)
        model.controlnet(concat_init, t_init, cond_init)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)

    # Match training objective: we trained with epsilon prediction
    model.noise_scheduler.register_to_config(prediction_type="epsilon")
    model.noise_scheduler.set_timesteps(args.steps)

    total_psnr = []
    total_ssim = []

    with torch.no_grad():
        for batch in loader:
            lr = batch["lr"].to(device)
            hr = batch["hr"].to(device)
            names = batch["name"]

            irm = model.swinir(lr).clamp(0.0, 1.0)
            irm, pad = _pad_to_multiple(irm, 64)

            c_rm = model._encode_vae(irm)
            if args.save_debug:
                recon = model.vae.decode(c_rm / model.vae.config.scaling_factor).sample
                recon = (recon / 2.0 + 0.5).clamp(0.0, 1.0)
                recon = _unpad(recon, pad)
            latents = torch.randn_like(c_rm)

            cond = model.empty_prompt_embeds.to(device).repeat(latents.shape[0], 1, 1)

            for t in model.noise_scheduler.timesteps:
                t_int = int(t.item())
                t = torch.full((latents.shape[0],), t_int, device=device, dtype=torch.long)
                concat_latents = torch.cat([latents, c_rm], dim=1)
                control_down, control_mid = model.controlnet(concat_latents, t, cond)
                noise_pred = model.unet(
                    latents,
                    t,
                    encoder_hidden_states=cond,
                    down_block_additional_residuals=control_down,
                    mid_block_additional_residual=control_mid,
                ).sample
                latents = model.noise_scheduler.step(noise_pred, t_int, latents).prev_sample

            latents = latents / model.vae.config.scaling_factor
            pred = model.vae.decode(latents).sample
            pred = (pred / 2.0 + 0.5).clamp(0.0, 1.0)

            pred = _unpad(pred, pad)
            irm = _unpad(irm, pad)

            pred = match_color(pred, irm)

            batch_psnr = psnr(pred, hr).detach().cpu()
            batch_ssim = ssim(pred, hr).detach().cpu()
            total_psnr.extend(batch_psnr.tolist())
            total_ssim.extend(batch_ssim.tolist())

            for i, name in enumerate(names):
                save_image(pred[i], str(Path(args.out_dir) / name))
                if args.save_debug:
                    save_image(irm[i], str(Path(args.out_dir) / "irm" / name))
                    save_image(recon[i], str(Path(args.out_dir) / "vae_recon" / name))

    avg_psnr = sum(total_psnr) / len(total_psnr) if total_psnr else 0.0
    avg_ssim = sum(total_ssim) / len(total_ssim) if total_ssim else 0.0

    print(f"Avg PSNR: {avg_psnr:.4f}")
    print(f"Avg SSIM: {avg_ssim:.4f}")


if __name__ == "__main__":
    main()
