import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridLoss(nn.Module):
    w_l1 = 0.40
    w_ssim = 0.40
    w_perc = 0.20

    def __init__(self):
        super().__init__()
        import piq

        self.piq = piq
        # v2 uses UNI-only perceptual supervision.
        self._uni_encoder = None

    def set_uni_encoder(self, uni_model):
        self._uni_encoder = uni_model
        for p in self._uni_encoder.parameters():
            p.requires_grad = False

    def _sanitize_img(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        return x.clamp(-1.0, 1.0)

    def forward(self, pred, gt):
        if self._uni_encoder is None:
            raise RuntimeError(
                "HybridLoss requires a UNI encoder. "
                "Call criterion.set_uni_encoder(backbone.uni) before training."
            )

        pred = self._sanitize_img(pred)
        gt = self._sanitize_img(gt)

        loss_l1 = F.l1_loss(pred, gt)

        pred01 = ((pred + 1.0) / 2.0).clamp(0.0, 1.0)
        gt01 = ((gt + 1.0) / 2.0).clamp(0.0, 1.0)
        ssim_val = self.piq.ssim(pred01, gt01, data_range=1.0)
        if not torch.isfinite(ssim_val):
            ssim_val = pred.new_tensor(0.0)
        loss_ssim = 1.0 - ssim_val

        # UNI was pretrained with [0,1] RGB + ImageNet mean/std, while the
        # generator outputs [-1,1]; convert before feature extraction.
        def to_uni(x):
            x01 = (x + 1.0) / 2.0
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
            return (x01 - mean) / std

        with torch.no_grad():
            feat_pred = self._uni_encoder.forward_features(to_uni(pred))[:, 1:, :]
            feat_gt = self._uni_encoder.forward_features(to_uni(gt))[:, 1:, :]
        loss_perc = F.l1_loss(feat_pred, feat_gt)
        if not torch.isfinite(loss_perc):
            loss_perc = pred.new_tensor(0.0)

        total = (
            self.w_l1 * loss_l1
            + self.w_ssim * loss_ssim
            + self.w_perc * loss_perc
        )
        if not torch.isfinite(total):
            total = loss_l1

        return total, {
            "l1": loss_l1.item(),
            "ssim": loss_ssim.item(),
            "perc": loss_perc.item(),
        }
