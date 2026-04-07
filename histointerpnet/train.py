import argparse
import os

import piq
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from histointerpnet.backbone import SharedResNet34Backbone
from histointerpnet.dataset import HistoInterpDataset
from histointerpnet.decoder import HistoInterpDecoder
from histointerpnet.discriminator import PatchGANDiscriminator
from histointerpnet.fusion import MultiScaleFusion
from histointerpnet.inter_branch import RAFTLiteHistology, get_raft_finetuning_loss
from histointerpnet.intra_branch import INTRABranch
from histointerpnet.loss import HybridLoss, discriminator_loss
from histointerpnet.utils import load_checkpoint


def get_phase(epoch):
    if 1 <= epoch <= 10:
        return 1
    if 11 <= epoch <= 19:
        return 2
    return 3


def build_optimizers(args, phase, backbone, raft, intra, fusion, decoder, disc):
    if phase == 1:
        optimizer_g = AdamW(
            [
                {"params": raft.parameters(), "lr": 1e-5},
                {"params": backbone.parameters(), "lr": 1e-4},
                {"params": intra.parameters(), "lr": 1e-4},
                {"params": fusion.parameters(), "lr": 1e-4},
                {"params": decoder.parameters(), "lr": 1e-4},
            ],
            weight_decay=1e-4,
        )
        optimizer_d = None
    else:
        optimizer_g = AdamW(
            [
                {"params": raft.parameters(), "lr": args.lr},
                {"params": backbone.parameters(), "lr": args.lr},
                {"params": intra.parameters(), "lr": args.lr},
                {"params": fusion.parameters(), "lr": args.lr},
                {"params": decoder.parameters(), "lr": args.lr},
            ],
            weight_decay=1e-4,
        )
        optimizer_d = None
        if phase == 3:
            optimizer_d = AdamW(disc.parameters(), lr=args.lr, weight_decay=1e-4)

    scheduler_g = CosineAnnealingLR(optimizer_g, T_max=args.epochs)
    return optimizer_g, optimizer_d, scheduler_g


def validate(backbone, raft, intra, fusion, decoder, val_loader, device, amp_enabled):
    backbone.eval()
    raft.eval()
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

            with autocast(enabled=amp_enabled):
                fa = backbone(ia)
                fb = backbone(ib)
                # Critical bugfix from original spec: intra branch is explicitly wired into f1.
                fa[3] = intra(fa[3])
                fb[3] = intra(fb[3])

                flow = raft(ia, ib, training=False)
                fused = fusion(fa, fb, flow)
                flow_down = F.interpolate(flow, size=32, mode="bilinear", align_corners=False)
                pred = decoder.forward_inference(fused, flow_down, device)

            pred01 = (pred + 1.0) / 2.0
            gt01 = (igt + 1.0) / 2.0
            ssim_total += piq.ssim(pred01, gt01, data_range=1.0).item()
            mse_total += F.mse_loss(pred, igt).item()
            n_batches += 1

    if n_batches == 0:
        return 0.0, 0.0

    return ssim_total / n_batches, mse_total / n_batches


def main():
    parser = argparse.ArgumentParser(description="Train HistoInterpNet-Lite")
    parser.add_argument("--rgb_dir", type=str, default="./data/pca_bx_rgb")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/run_001")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--n_candidates", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--raft_weights",
        type=str,
        default=os.environ.get("RAFT_WEIGHTS", "./RAFT/models/raft-small.pth"),
        help="Ruta al checkpoint de RAFT (RAFT_WEIGHTS tambien es soportado).",
    )
    parser.add_argument(
        "--raft_core_dir",
        type=str,
        default=os.environ.get("RAFT_CORE_DIR", None),
        help="Ruta a RAFT/core si RAFT no esta instalado como paquete.",
    )
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    train_ds = HistoInterpDataset(
        rgb_dir=args.rgb_dir,
        split="train",
        patch_size=args.patch_size,
        n_candidates=args.n_candidates,
        augment=True,
    )
    val_ds = HistoInterpDataset(
        rgb_dir=args.rgb_dir,
        split="val",
        patch_size=args.patch_size,
        n_candidates=args.n_candidates,
        augment=False,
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
    amp_enabled = device.type == "cuda"

    backbone = SharedResNet34Backbone().to(device)
    raft = RAFTLiteHistology(
        raft_weights_path=args.raft_weights,
        raft_core_dir=args.raft_core_dir,
    ).to(device)
    intra = INTRABranch().to(device)
    fusion = MultiScaleFusion().to(device)
    decoder = HistoInterpDecoder().to(device)
    disc = PatchGANDiscriminator().to(device)
    criterion = HybridLoss().to(device)

    phase = get_phase(1)
    optimizer_g, optimizer_d, scheduler_g = build_optimizers(
        args, phase, backbone, raft, intra, fusion, decoder, disc
    )

    scaler = GradScaler(enabled=amp_enabled)

    start_epoch = 1
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu")
        load_checkpoint(args.resume, backbone, raft, intra, fusion, decoder, disc)

        resume_epoch = int(ckpt["epoch"])
        resume_phase = get_phase(resume_epoch)
        optimizer_g, optimizer_d, scheduler_g = build_optimizers(
            args, resume_phase, backbone, raft, intra, fusion, decoder, disc
        )
        optimizer_g.load_state_dict(ckpt["optimizer_G"])
        start_epoch = resume_epoch + 1

    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "tb"))

    global_step = 0
    current_phase = None

    gen_params = (
        list(raft.parameters())
        + list(backbone.parameters())
        + list(intra.parameters())
        + list(fusion.parameters())
        + list(decoder.parameters())
    )

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_phase = get_phase(epoch)
        if current_phase != epoch_phase:
            optimizer_g, optimizer_d, scheduler_g = build_optimizers(
                args, epoch_phase, backbone, raft, intra, fusion, decoder, disc
            )
            current_phase = epoch_phase

        backbone.train()
        raft.train()
        intra.train()
        fusion.train()
        decoder.train()
        disc.train()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d} | Phase {epoch_phase}")
        for batch in pbar:
            ia = batch["Ia"].to(device, non_blocking=True)
            ib = batch["Ib"].to(device, non_blocking=True)
            igt = batch["Igt"].to(device, non_blocking=True)

            optimizer_g.zero_grad(set_to_none=True)

            with autocast(enabled=amp_enabled):
                fa = backbone(ia)
                fb = backbone(ib)

                # Critical original-spec fix: the instantiated intra branch must feed fused features.
                fa[3] = intra(fa[3])
                fb[3] = intra(fb[3])

                flow = raft(ia, ib, training=True)
                fused = fusion(fa, fb, flow)
                flow_down = F.interpolate(flow, size=32, mode="bilinear", align_corners=False)

                noise_pred, noise_gt = decoder.forward_train(igt, fused, flow_down)
                pred_img = decoder.forward_inference(fused, flow_down, device)

                diff_loss = F.mse_loss(noise_pred, noise_gt)
                raft_loss = get_raft_finetuning_loss(flow, ia, ib) if epoch_phase == 1 else None

                total_loss, loss_dict = criterion(
                    pred_img,
                    igt,
                    flow_pred=flow if epoch_phase == 1 else None,
                    flow_ref=None,
                    discriminator=disc if epoch_phase == 3 else None,
                )

                final_loss = total_loss + diff_loss
                if epoch_phase == 1 and raft_loss is not None:
                    final_loss = final_loss + 0.01 * raft_loss

            d_loss_item = 0.0
            if epoch_phase == 3 and optimizer_d is not None:
                optimizer_d.zero_grad(set_to_none=True)
                with autocast(enabled=amp_enabled):
                    d_loss = discriminator_loss(disc, igt, pred_img)
                scaler.scale(d_loss).backward()
                scaler.unscale_(optimizer_d)
                clip_grad_norm_(disc.parameters(), 1.0)
                scaler.step(optimizer_d)
                d_loss_item = d_loss.item()

            scaler.scale(final_loss).backward()
            scaler.unscale_(optimizer_g)
            clip_grad_norm_(gen_params, 1.0)
            scaler.step(optimizer_g)
            scaler.update()

            if global_step % args.log_every == 0:
                writer.add_scalar("loss/total", final_loss.item(), global_step)
                writer.add_scalar("loss/mse", loss_dict["mse"], global_step)
                writer.add_scalar("loss/ssim", loss_dict["ssim"], global_step)
                writer.add_scalar("loss/perc", loss_dict["perc"], global_step)
                writer.add_scalar("loss/gan", loss_dict["gan"], global_step)
                writer.add_scalar("loss/flow", loss_dict["flow"], global_step)
                writer.add_scalar("loss/diffusion", diff_loss.item(), global_step)
                if epoch_phase == 1 and raft_loss is not None:
                    writer.add_scalar("loss/raft_warmup", raft_loss.item(), global_step)
                if epoch_phase == 3:
                    writer.add_scalar("loss/discriminator", d_loss_item, global_step)

            pbar.set_postfix(
                total=f"{final_loss.item():.4f}",
                diff=f"{diff_loss.item():.4f}",
                gan=f"{loss_dict['gan']:.4f}",
            )
            global_step += 1

        val_ssim, val_mse = validate(
            backbone, raft, intra, fusion, decoder, val_loader, device, amp_enabled
        )
        writer.add_scalar("val/ssim", val_ssim, epoch)
        writer.add_scalar("val/mse", val_mse, epoch)

        scheduler_g.step()

        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.output_dir, f"ckpt_epoch{epoch:04d}.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "backbone": backbone.state_dict(),
                    "raft": raft.state_dict(),
                    "intra": intra.state_dict(),
                    "fusion": fusion.state_dict(),
                    "decoder": decoder.state_dict(),
                    "disc": disc.state_dict(),
                    "optimizer_G": optimizer_g.state_dict(),
                },
                ckpt_path,
            )

    writer.close()


if __name__ == "__main__":
    main()
