import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionFusion(nn.Module):
    """Cross-attention fusion for compact spatial feature maps."""

    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_k = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, intra_feat, inter_feat):
        b, c, h, w = intra_feat.shape
        q = intra_feat.flatten(2).permute(0, 2, 1)
        k = inter_feat.flatten(2).permute(0, 2, 1)
        v = k.clone()

        q = self.norm_q(q)
        k = self.norm_k(k)
        out, _ = self.attn(q, k, v)
        out = self.proj_out(out)
        out = out.permute(0, 2, 1).reshape(b, c, h, w)
        return out + intra_feat


class MultiScaleFusion(nn.Module):
    """Multi-level fusion with attention on deep levels only."""

    def __init__(self):
        super().__init__()
        self.ca_f4 = CrossAttentionFusion(512, num_heads=8)
        self.ca_f3 = CrossAttentionFusion(256, num_heads=8)

        self.concat_proj_f2 = nn.Conv2d(256, 128, kernel_size=1)
        self.concat_proj_f1 = nn.Conv2d(128, 64, kernel_size=1)

        self.concat_proj_f4 = nn.Conv2d(1024, 512, kernel_size=1)
        self.concat_proj_f3 = nn.Conv2d(512, 256, kernel_size=1)

        self.final_proj = nn.Conv2d(960, 6, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d(32)

    def forward(self, feats_a, feats_b, flow):
        _ = flow  # Flow is part of forward signature for API compatibility.
        f4a, f3a, f2a, f1a = feats_a
        f4b, f3b, f2b, f1b = feats_b

        fused_f4 = self.ca_f4(f4a, f4b)
        fused_f4 = self.concat_proj_f4(torch.cat([fused_f4, f4b], dim=1))

        fused_f3 = self.ca_f3(f3a, f3b)
        fused_f3 = self.concat_proj_f3(torch.cat([fused_f3, f3b], dim=1))

        fused_f2 = self.concat_proj_f2(torch.cat([f2a, f2b], dim=1))
        fused_f1 = self.concat_proj_f1(torch.cat([f1a, f1b], dim=1))

        target = (64, 64)
        up_f4 = F.interpolate(fused_f4, target, mode="bilinear", align_corners=False)
        up_f3 = F.interpolate(fused_f3, target, mode="bilinear", align_corners=False)
        up_f2 = F.interpolate(fused_f2, target, mode="bilinear", align_corners=False)

        cat_feat = torch.cat([up_f4, up_f3, up_f2, fused_f1], dim=1)
        out = self.final_proj(cat_feat)
        out = self.pool(out)
        return out
