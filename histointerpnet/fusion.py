import torch
import torch.nn as nn


class FeatureWarpAndFuse(nn.Module):
    """Attention-guided soft warping and multi-scale feature fusion for v2."""

    def __init__(self):
        super().__init__()
        self.uni_proj = nn.Conv2d(1024, 512, kernel_size=1, bias=False)
        self.f3_proj = nn.Conv2d(256, 512, kernel_size=1, bias=False)

        # Soft attention warp replaces grid_sample+optical-flow warping.
        # Histology transitions are deformational/morphological, not rigid pixel motion,
        # so content-adaptive blending is more stable than displacement fields.
        # Warp weights need explicit t input because morphology at t=0.1 and t=0.9
        # can share similar local texture; without t, weights collapse toward 50/50.
        self.warp_weights = nn.Sequential(
            nn.Conv2d(512 * 2 + 64, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 2, kernel_size=1),
            nn.Softmax(dim=1),
        )

        self.context_fuse = nn.Sequential(
            nn.Conv2d(512 + 512 + 512 + 512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU(),
        )

        self.fine_fuse = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.mid_fuse = nn.Sequential(
            nn.Conv2d(128 + 128, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )

        self.confidence_head = nn.Sequential(
            nn.Conv2d(512 * 2, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        # Bias=0 centers sigmoid near 0.5 so training starts from neutral confidence
        # instead of forcing early over-confident blending decisions.
        nn.init.constant_(self.confidence_head[-2].bias, 0.0)

    def forward(
        self,
        ema_fused,
        ema_fa,
        ema_fb,
        f_uni_a,
        f_uni_b,
        cnn_feats_a,
        cnn_feats_b,
        t_emb_16,
    ):
        _ = ema_fused  # Reserved for future explicit conditioning without API churn.
        f1a, f2a, f3a, f4a = cnn_feats_a
        f1b, f2b, f3b, f4b = cnn_feats_b
        _ = (f4a, f4b)

        uni_a_512 = self.uni_proj(f_uni_a)
        uni_b_512 = self.uni_proj(f_uni_b)
        f3a_512 = self.f3_proj(f3a)
        f3b_512 = self.f3_proj(f3b)

        blend_input = torch.cat([ema_fa, ema_fb, t_emb_16], dim=1)
        blend_weights = self.warp_weights(blend_input)
        confidence = self.confidence_head(torch.cat([ema_fa, ema_fb], dim=1))
        alpha_a = blend_weights[:, 0:1]
        alpha_b = blend_weights[:, 1:2]

        warped_a = (ema_fa + uni_a_512 + f3a_512) * alpha_a
        warped_b = (ema_fb + uni_b_512 + f3b_512) * alpha_b

        ctx_fused = self.context_fuse(torch.cat([ema_fa, uni_a_512, ema_fb, uni_b_512], dim=1))

        fused_f1 = self.fine_fuse(torch.cat([f1a, f1b], dim=1))
        fused_f2 = self.mid_fuse(torch.cat([f2a, f2b], dim=1))

        return {
            "ctx": ctx_fused,
            "warped_a": warped_a,
            "warped_b": warped_b,
            "f1": fused_f1,
            "f2": fused_f2,
            "f3a": f3a,
            "f3b": f3b,
            "confidence": confidence,
            "t_emb_16": t_emb_16,
        }
