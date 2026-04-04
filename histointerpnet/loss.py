import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridLoss(nn.Module):
    w_mse = 0.5
    w_ssim = 0.3
    w_perc = 0.1
    w_gan = 0.1
    w_flow = 0.01

    def __init__(self):
        super().__init__()
        import lpips
        import piq

        self.piq = piq
        self.lpips_fn = lpips.LPIPS(net="vgg").eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad = False
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, gt, flow_pred=None, flow_ref=None, discriminator=None):
        loss_mse = F.mse_loss(pred, gt)

        pred01 = (pred + 1.0) / 2.0
        gt01 = (gt + 1.0) / 2.0
        ssim_val = self.piq.ssim(pred01, gt01, data_range=1.0)
        loss_ssim = 1.0 - ssim_val

        loss_perc = self.lpips_fn(pred, gt).mean()

        if discriminator is not None:
            fake_logits = discriminator(pred)
            loss_gan = self.bce(fake_logits, torch.ones_like(fake_logits))
        else:
            loss_gan = torch.tensor(0.0, device=pred.device)

        if flow_pred is not None and flow_ref is not None:
            loss_flow = F.l1_loss(flow_pred, flow_ref)
        else:
            loss_flow = torch.tensor(0.0, device=pred.device)

        total = (
            self.w_mse * loss_mse
            + self.w_ssim * loss_ssim
            + self.w_perc * loss_perc
            + self.w_gan * loss_gan
            + self.w_flow * loss_flow
        )

        return total, {
            "mse": loss_mse.item(),
            "ssim": loss_ssim.item(),
            "perc": loss_perc.item(),
            "gan": loss_gan.item() if isinstance(loss_gan, torch.Tensor) else loss_gan,
            "flow": loss_flow.item() if isinstance(loss_flow, torch.Tensor) else loss_flow,
        }


def discriminator_loss(discriminator, real, fake):
    bce = nn.BCEWithLogitsLoss()
    real_logits = discriminator(real.detach())
    fake_logits = discriminator(fake.detach())
    loss_real = bce(real_logits, torch.ones_like(real_logits))
    loss_fake = bce(fake_logits, torch.zeros_like(fake_logits))
    return (loss_real + loss_fake) * 0.5
