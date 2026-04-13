import torch
import torch.nn as nn
import torch.nn.functional as F
import lpips


class FocalFrequencyLoss(nn.Module):
    """
    Focal Frequency Loss (Jiang et al., ICCV 2021).
    Penalizes high-frequency components the model fails to recover,
    automatically assigning higher weight to hard-to-learn frequencies.
    """

    def __init__(self, loss_weight=1.0, alpha=1.0):
        super().__init__()
        self.loss_weight = loss_weight
        # alpha controls how aggressively hard frequencies are up-weighted.
        # alpha=1.0 is linear weighting; alpha>1 amplifies hard freqs more.
        self.alpha = alpha

    def forward(self, pred, gt):
        # pred, gt: [B, C, H, W] in [-1, 1]

        # orthonormal FFT keeps frequency-energy scale comparable across image sizes.
        pred_fft = torch.fft.fft2(pred, norm="ortho")
        gt_fft = torch.fft.fft2(gt, norm="ortho")

        # Real/imag stacking makes the complex difference explicit and differentiable.
        pred_freq = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
        gt_freq = torch.stack([gt_fft.real, gt_fft.imag], dim=-1)
        # Shape: [B, C, H, W, 2]

        diff = pred_freq - gt_freq

        # detach() prevents the dynamic focal weight from backpropagating through itself;
        # otherwise the model can game the weighting term instead of reducing spectral error.
        weight = (diff.detach() ** 2).mean(dim=-1, keepdim=True)
        # Normalize by global mean so weighting is relative (hard vs easy frequencies).
        # 1e-8 avoids division-by-zero when prediction and target are already very close.
        weight = (weight / (weight.mean() + 1e-8)) ** (self.alpha / 2)
        # Shape: [B, C, H, W, 1] and broadcasts across real/imag channels.

        loss = (weight * diff ** 2).mean()
        return self.loss_weight * loss


class GramMatrixLoss(nn.Module):
    """
    Gram Matrix / Style Loss (used in FILM, ECCV 2022).
    Penalizes differences in global texture correlations between
    prediction and ground truth using UNI features.
    """

    def __init__(self, loss_weight=50.0):
        super().__init__()
        # Gram entries are typically small (~1e-3), so this scales the term
        # to be numerically comparable with pixel-space losses.
        self.loss_weight = loss_weight
        self._uni = None

    def set_uni_encoder(self, uni_model):
        # Reuse the same UNI encoder instance from HybridLoss to avoid extra params.
        self._uni = uni_model
        for p in self._uni.parameters():
            p.requires_grad = False

    def _gram(self, feat):
        # feat: [B, N, C], where N=tokens and C=channels.
        B, N, C = feat.shape
        # Divide by N so Gram magnitude is invariant to token count;
        # otherwise changing patch grid size would rescale this loss term.
        return torch.bmm(feat.permute(0, 2, 1), feat) / N

    def forward(self, pred, gt):
        if self._uni is None:
            # Return zero tensor when UNI is not available.
            return torch.tensor(0.0, device=pred.device)

        def to_uni_space(x):
            # Convert [-1,1] generator output to UNI's ImageNet-normalized space.
            x01 = (x + 1.0) / 2.0
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
            return (x01 - mean) / std

        with torch.no_grad():
            # forward_features returns [B, 1+N, C]; drop CLS token at index 0.
            # This assumes UNI token layout is unchanged; if backbone changes,
            # this slicing must be revisited.
            feat_pred = self._uni.forward_features(to_uni_space(pred))[:, 1:, :]
            feat_gt = self._uni.forward_features(to_uni_space(gt))[:, 1:, :]

        gram_pred = self._gram(feat_pred)
        gram_gt = self._gram(feat_gt)

        loss = F.mse_loss(gram_pred, gram_gt)
        # Keep this scaled so texture-correlation supervision is not drowned by L1/SSIM.
        return self.loss_weight * loss


class EdgeLoss(nn.Module):
    """
    Sobel edge loss: penalizes differences in image gradients.
    Directly sensitive to sharp boundary mismatch in local tissue structure.
    """

    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def _edges(self, x):
        bsz, ch, h, w = x.shape
        x_flat = x.reshape(bsz * ch, 1, h, w)
        gx = F.conv2d(x_flat, self.sobel_x, padding=1)
        gy = F.conv2d(x_flat, self.sobel_y, padding=1)
        magnitude = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return magnitude.reshape(bsz, ch, h, w)

    def forward(self, pred, gt):
        return self.loss_weight * F.l1_loss(self._edges(pred), self._edges(gt))


class HybridLoss(nn.Module):
    w_l1 = 0.27
    w_ssim = 0.23
    w_perc = 0.13
    w_ffl = 0.17
    w_gram = 0.12
    w_edge = 0.08
    w_gan = 0.00
    w_flow = 0.00

    def __init__(self):
        super().__init__()
        import piq

        self.piq = piq
        # v2 uses UNI-only perceptual supervision.
        self._uni_encoder = None
        self.lpips_fn = lpips.LPIPS(net="vgg").eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad = False
        # New sharpness losses (Tier 1).
        self.ffl = FocalFrequencyLoss(loss_weight=1.0, alpha=1.0)
        self.gram = GramMatrixLoss(loss_weight=50.0)
        self.edge = EdgeLoss(loss_weight=1.0)

    def set_uni_encoder(self, uni_model):
        self._uni_encoder = uni_model
        for p in self._uni_encoder.parameters():
            p.requires_grad = False
        # Share the same UNI instance with GramMatrixLoss to avoid duplicate models.
        self.gram.set_uni_encoder(uni_model)

    def _sanitize_img(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        return x.clamp(-1.0, 1.0)

    def forward(self, pred, gt):
        pred = self._sanitize_img(pred)
        gt = self._sanitize_img(gt)

        loss_l1 = F.l1_loss(pred, gt)

        pred01 = ((pred + 1.0) / 2.0).clamp(0.0, 1.0)
        gt01 = ((gt + 1.0) / 2.0).clamp(0.0, 1.0)
        ssim_val = self.piq.ssim(pred01, gt01, data_range=1.0)
        if not torch.isfinite(ssim_val):
            ssim_val = pred.new_tensor(0.0)
        loss_ssim = 1.0 - ssim_val

        if self._uni_encoder is not None:
            # UNI perceptual: L1 in H&E semantic feature space.
            def to_uni_space(x):
                x01 = (x + 1.0) / 2.0
                mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
                return (x01 - mean) / std

            with torch.no_grad():
                feat_pred = self._uni_encoder.forward_features(to_uni_space(pred))[:, 1:, :]
                feat_gt = self._uni_encoder.forward_features(to_uni_space(gt))[:, 1:, :]
            loss_perc = F.l1_loss(feat_pred, feat_gt)
        else:
            # Fallback: LPIPS-VGG when UNI is not available.
            # This happens during verification scripts and unit tests.
            # In full training, set_uni_encoder() is always called.
            self.lpips_fn = self.lpips_fn.to(pred.device)
            loss_perc = self.lpips_fn(pred, gt).mean()

        if not torch.isfinite(loss_perc):
            loss_perc = pred.new_tensor(0.0)

        # Focal Frequency Loss: penalizes missing high-frequency edges.
        loss_ffl = self.ffl(pred, gt)

        # Gram Matrix Loss: penalizes texture correlation mismatch.
        loss_gram = self.gram(pred, gt)

        # Edge Loss: penalizes gradient mismatch around tissue boundaries.
        loss_edge = self.edge(pred, gt)

        total = (
            self.w_l1 * loss_l1
            + self.w_ssim * loss_ssim
            + self.w_perc * loss_perc
            + self.w_ffl * loss_ffl
            + self.w_gram * loss_gram
            + self.w_edge * loss_edge
        )
        if not torch.isfinite(total):
            total = loss_l1

        return total, {
            "l1": loss_l1.item(),
            "ssim": loss_ssim.item(),
            "perc": loss_perc.item(),
            "ffl": loss_ffl.item(),
            "gram": loss_gram.item(),
            "edge": loss_edge.item(),
            "gan": 0.0,
            "flow": 0.0,
        }
