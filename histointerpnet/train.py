import argparse
import glob
import os
import atexit
import sys
from datetime import datetime

import piq
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from histointerpnet.backbone import UNIWithCNNBackbone
from histointerpnet.dataset import HistoInterpDataset
from histointerpnet.decoder import SynthesisDecoder
from histointerpnet.fusion import FeatureWarpAndFuse
from histointerpnet.inter_branch import EMAInterFrameModule
from histointerpnet.intra_branch import INTRABranch
from histointerpnet.loss import HybridLoss
from histointerpnet.utils import load_checkpoint


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def setup_run_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(
        output_dir,
        f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    )
    log_file = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    atexit.register(log_file.close)
    print(f"[logging] Writing training log to: {log_path}")
    return log_path


def prune_old_checkpoints(output_dir, keep_last, protected_path=None):
    """Keep only the most recent ckpt_epoch*.pt files in output_dir."""
    if keep_last <= 0:
        return

    ckpt_paths = sorted(glob.glob(os.path.join(output_dir, "ckpt_epoch*.pt")))
    if len(ckpt_paths) <= keep_last:
        return

    protected_abs = os.path.abspath(protected_path) if protected_path else None
    removable = []
    for path in ckpt_paths:
        if protected_abs is not None and os.path.abspath(path) == protected_abs:
            continue
        removable.append(path)

    excess = len(removable) - keep_last
    if excess <= 0:
        return

    for old_path in removable[:excess]:
        try:
            os.remove(old_path)
            print(f"[checkpoint] Removed old checkpoint: {old_path}")
        except OSError as exc:
            print(f"[checkpoint] Could not remove {old_path}: {exc}")


def build_optimizer(backbone, ema_module, intra, fusion, decoder, lr_scale=1.0):
    lora_params = [
        p
        for n, p in backbone.named_parameters()
        if p.requires_grad and "lora" in n
    ]

    # Single unified optimization setup for v2 (no phase switching).
    # LoRA branch uses the lowest LR to preserve UNI's pretrained H&E priors.
    param_groups = [
        {"params": lora_params, "lr": 5e-6 * lr_scale},
        {"params": backbone.cnn_stream.parameters(), "lr": 5e-5 * lr_scale},
        {"params": backbone.cnn_s1.parameters(), "lr": 5e-5 * lr_scale},
        {"params": backbone.cnn_s2.parameters(), "lr": 5e-5 * lr_scale},
        {"params": backbone.cnn_s3.parameters(), "lr": 5e-5 * lr_scale},
        {"params": backbone.cnn_s4.parameters(), "lr": 5e-5 * lr_scale},
        {"params": backbone.uni_spatial_proj.parameters(), "lr": 5e-5 * lr_scale},
        {"params": ema_module.parameters(), "lr": 1e-4 * lr_scale},
        {"params": intra.parameters(), "lr": 1e-4 * lr_scale},
        {"params": fusion.parameters(), "lr": 1e-4 * lr_scale},
        {"params": decoder.parameters(), "lr": 1e-4 * lr_scale},
    ]
    return AdamW(param_groups, weight_decay=1e-4)


def scale_optimizer_lrs(optimizer, factor):
    for group in optimizer.param_groups:
        group["lr"] *= factor
        if "initial_lr" in group:
            group["initial_lr"] *= factor


def validate(backbone, ema_module, intra, fusion, decoder, val_loader, device, amp_enabled):
    backbone.eval()
    ema_module.eval()
    intra.eval()
    fusion.eval()
    decoder.eval()

    ssim_total = 0.0
    mse_total = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation", leave=False):
            ia = batch["Ia"].to(device)
            ib = batch["Ib"].to(device)
            igt = batch["Igt"].to(device)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                f_uni_a, cnn_a = backbone(ia)
                f_uni_b, cnn_b = backbone(ib)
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
                pred = decoder(fusion_dict, ia, ib)

            pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            gt_safe = torch.nan_to_num(igt, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

            pred01 = ((pred + 1.0) / 2.0).clamp(0.0, 1.0)
            gt01 = ((gt_safe + 1.0) / 2.0).clamp(0.0, 1.0)
            ssim_total += piq.ssim(pred01, gt01, data_range=1.0).item()
            mse_total += F.mse_loss(pred, gt_safe).item()
            n_batches += 1

    if n_batches == 0:
        return 0.0, 0.0

    return ssim_total / n_batches, mse_total / n_batches


def main():
    parser = argparse.ArgumentParser(description="Train HistoPath-InterpNet-v2")
    parser.add_argument("--rgb_dir", type=str, default="./data/pca_bx_rgb")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/run_001")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--n_candidates", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--max_gap",
        type=int,
        default=24,
        help=(
            "Maximum slice gap between input frames. "
            "Curriculum grows from 1 to max_gap over epochs. "
            "Default: 24"
        ),
    )
    parser.add_argument(
        "--gap_curriculum",
        action="store_true",
        default=True,
        help="Grow allowed gap gradually with epoch number.",
    )
    parser.add_argument(
        "--ema_weights",
        type=str,
        default=None,
        help="Optional path to EMA-VFI pretrained checkpoint.",
    )
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument(
        "--max_checkpoints",
        type=int,
        default=3,
        help="Maximum number of ckpt_epoch*.pt files to keep in output_dir (0 disables pruning).",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--no_amp",
        action="store_true",
        help="Disable mixed precision for stability (slower but safer).",
    )
    parser.add_argument(
        "--lr_scale",
        type=float,
        default=1.0,
        help="Global LR multiplier for all optimizer parameter groups (use <1.0 for fine-tuning).",
    )
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    if args.max_checkpoints < 0:
        raise ValueError("--max_checkpoints must be >= 0")
    if args.lr_scale <= 0:
        raise ValueError("--lr_scale must be > 0")

    os.makedirs(args.output_dir, exist_ok=True)
    setup_run_logging(args.output_dir)
    print(f"[config] {vars(args)}")

    train_ds = HistoInterpDataset(
        rgb_dir=args.rgb_dir,
        split="train",
        patch_size=args.patch_size,
        n_candidates=args.n_candidates,
        augment=True,
        max_gap=args.max_gap,
        gap_curriculum=args.gap_curriculum,
    )
    val_ds = HistoInterpDataset(
        rgb_dir=args.rgb_dir,
        split="val",
        patch_size=args.patch_size,
        n_candidates=args.n_candidates,
        augment=False,
        max_gap=1,
        gap_curriculum=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda") and (not args.no_amp)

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
    criterion = HybridLoss().to(device)
    criterion.set_uni_encoder(backbone.uni)

    optimizer = build_optimizer(
        backbone,
        ema_module,
        intra,
        fusion,
        decoder,
        lr_scale=args.lr_scale,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 1
    if args.resume is not None:
        start_epoch = (
            load_checkpoint(
                args.resume,
                backbone=backbone,
                ema_module=ema_module,
                intra=intra,
                fusion=fusion,
                decoder=decoder,
                strict=False,
            )
            + 1
        )
        print(
            f"[resume] Skipping optimizer state load - architecture changed "
            f"(cnn_stream 3ch->4ch). Optimizer starts fresh from lr_scale={args.lr_scale}."
        )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6 * args.lr_scale,
    )

    # Free space early while preserving the checkpoint used to resume.
    prune_old_checkpoints(
        args.output_dir,
        args.max_checkpoints,
        protected_path=args.resume,
    )

    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "tb"))

    global_step = 0
    gen_params = (
        [p for p in backbone.parameters() if p.requires_grad]
        + [p for p in ema_module.parameters() if p.requires_grad]
        + list(intra.parameters())
        + list(fusion.parameters())
        + list(decoder.parameters())
    )

    def forward_and_loss(ia, ib, igt, t_batch, use_amp):
        with torch.amp.autocast("cuda", enabled=use_amp):
            f_uni_a, cnn_a = backbone(ia, t_val=t_batch)
            f_uni_b, cnn_b = backbone(ib, t_val=1.0 - t_batch)

            # INTRABranch enriches the finest 64x64 map before cross-frame fusion.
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

            pred_img = decoder(fusion_dict, ia, ib)
            total_loss, loss_dict = criterion(pred_img, igt)

        return pred_img, total_loss, loss_dict

    for epoch in range(start_epoch, args.epochs + 1):
        train_ds._current_epoch = epoch
        epoch_recovered_amp = 0
        epoch_skipped_pred = 0
        epoch_skipped_loss = 0
        epoch_skipped_grad = 0

        backbone.train()
        ema_module.train()
        intra.train()
        fusion.train()
        decoder.train()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}")
        for batch in pbar:
            ia = batch["Ia"].to(device, non_blocking=True)
            ib = batch["Ib"].to(device, non_blocking=True)
            igt = batch["Igt"].to(device, non_blocking=True)
            t_batch = batch["t"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            pred_img, total_loss, loss_dict = forward_and_loss(
                ia,
                ib,
                igt,
                t_batch,
                use_amp=amp_enabled,
            )

            pred_finite = bool(torch.isfinite(pred_img).all().item())
            loss_finite = bool(torch.isfinite(total_loss).item())

            # Recover unstable AMP batches by retrying the same forward in fp32.
            if amp_enabled and (not pred_finite or not loss_finite):
                pred_img, total_loss, loss_dict = forward_and_loss(
                    ia,
                    ib,
                    igt,
                    t_batch,
                    use_amp=False,
                )
                pred_finite = bool(torch.isfinite(pred_img).all().item())
                loss_finite = bool(torch.isfinite(total_loss).item())
                if pred_finite and loss_finite:
                    epoch_recovered_amp += 1
                    print("[train] Recovered unstable AMP batch via fp32 fallback")

            if not pred_finite:
                bad = int((~torch.isfinite(pred_img)).sum().item())
                epoch_skipped_pred += 1
                print(f"[train] Skipping batch with non-finite prediction values: {bad}")
                continue

            if not loss_finite:
                epoch_skipped_loss += 1
                print("[train] Skipping batch due to non-finite total loss")
                continue

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = clip_grad_norm_(gen_params, 1.0)
            if not bool(torch.isfinite(grad_norm).item()):
                epoch_skipped_grad += 1
                print("[train] Skipping optimizer step due to non-finite gradient norm")
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue

            scaler.step(optimizer)
            scaler.update()

            if global_step % args.log_every == 0:
                writer.add_scalar("loss/total", total_loss.item(), global_step)
                writer.add_scalar("loss/l1", loss_dict["l1"], global_step)
                writer.add_scalar("loss/ssim", loss_dict["ssim"], global_step)
                writer.add_scalar("loss/perc", loss_dict["perc"], global_step)
                writer.add_scalar("loss/edge", loss_dict["edge"], global_step)
                writer.add_scalar(
                    "train/gap_mean",
                    batch["gap"].float().mean().item(),
                    global_step,
                )
                writer.add_scalar("train/t_mean", t_batch.mean().item(), global_step)

            pbar.set_postfix(
                total=f"{total_loss.item():.4f}",
                l1=f"{loss_dict['l1']:.4f}",
                ssim=f"{loss_dict['ssim']:.4f}",
            )
            global_step += 1

        if (
            epoch_recovered_amp > 0
            or epoch_skipped_pred > 0
            or epoch_skipped_loss > 0
            or epoch_skipped_grad > 0
        ):
            print(
                "[train] Stability summary "
                f"(epoch {epoch:03d}) | "
                f"recovered_amp={epoch_recovered_amp}, "
                f"skipped_pred={epoch_skipped_pred}, "
                f"skipped_loss={epoch_skipped_loss}, "
                f"skipped_grad={epoch_skipped_grad}"
            )

        val_ssim, val_mse = validate(
            backbone,
            ema_module,
            intra,
            fusion,
            decoder,
            val_loader,
            device,
            amp_enabled,
        )
        writer.add_scalar("val/ssim", val_ssim, epoch)
        writer.add_scalar("val/mse", val_mse, epoch)

        scheduler.step()

        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.output_dir, f"ckpt_epoch{epoch:04d}.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "backbone": backbone.state_dict(),
                    "ema_module": ema_module.state_dict(),
                    "intra": intra.state_dict(),
                    "fusion": fusion.state_dict(),
                    "decoder": decoder.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                ckpt_path,
            )
            prune_old_checkpoints(args.output_dir, args.max_checkpoints)

    writer.close()


if __name__ == "__main__":
    main()
