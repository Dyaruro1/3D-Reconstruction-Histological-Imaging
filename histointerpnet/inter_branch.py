# -------------------------------------------------------
# v2 CHANGE: RAFT optical flow REMOVED.
# Reason: RAFT estimates kinetic motion (pixel displacement
# in video). Between histology sections i and i+2, there is
# NO kinetic motion — only morphological deformation
# (cells dividing, lumens reshaping, borders shifting).
# RAFT was producing near-zero flows and providing no useful
# gradient signal (loss/flow was always 0 in training logs).
#
# Replacement: EMA inter-frame attention (CVPR 2023).
# Source: https://github.com/MCG-NJU/EMA-VFI
# EMA jointly extracts motion correspondence AND appearance
# features from the attention map, without needing an
# explicit optical flow estimate.
#
# MANUAL SETUP:
# git clone https://github.com/MCG-NJU/EMA-VFI.git
# Download checkpoints from EMA-VFI README -> ./EMA-VFI/ckpt/
# -------------------------------------------------------
import torch
import torch.nn as nn


class EMAInterFrameModule(nn.Module):
    """EMA-based inter-frame correspondence and appearance encoder."""

    def __init__(
        self,
        in_channels=1024,
        feat_channels=512,
        num_heads=8,
        window_size=7,
        ema_ckpt_path=None,
    ):
        super().__init__()
        self.proj_a = nn.Conv2d(in_channels, feat_channels, kernel_size=1, bias=False)
        self.proj_b = nn.Conv2d(in_channels, feat_channels, kernel_size=1, bias=False)

        self.ifa = InterFrameAttention(
            dim=feat_channels,
            num_heads=num_heads,
            window_size=window_size,
        )

        self.post_proj = nn.Sequential(
            nn.Conv2d(feat_channels * 2, feat_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(feat_channels),
            nn.GELU(),
        )

        if ema_ckpt_path is not None:
            self._load_ema_weights(ema_ckpt_path)

    def _load_ema_weights(self, ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        if "model" in state:
            state = state["model"]
        ifa_state = {
            k.replace("ifa.", ""): v
            for k, v in state.items()
            if k.startswith("ifa.")
        }
        if ifa_state:
            missing, unexpected = self.ifa.load_state_dict(ifa_state, strict=False)
            print(
                "[EMAInterFrameModule] IFA weights loaded. "
                f"Missing: {len(missing)}, Unexpected: {len(unexpected)}"
            )
        else:
            print(
                "[EMAInterFrameModule] No matching IFA weights found. "
                "Training from scratch."
            )

    def forward(self, f_uni_a, f_uni_b):
        fa = self.proj_a(f_uni_a)
        fb = self.proj_b(f_uni_b)

        fa_enhanced, fb_enhanced = self.ifa(fa, fb)
        fused = self.post_proj(torch.cat([fa_enhanced, fb_enhanced], dim=1))
        return fused, fa_enhanced, fb_enhanced


class InterFrameAttention(nn.Module):
    """Simplified window-style cross-attention for inter-frame fusion."""

    def __init__(self, dim=512, num_heads=8, window_size=7):
        super().__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv_a = nn.Linear(dim, dim * 3, bias=False)
        self.qkv_b = nn.Linear(dim, dim * 3, bias=False)
        self.proj_a = nn.Linear(dim, dim)
        self.proj_b = nn.Linear(dim, dim)
        self.norm_a = nn.LayerNorm(dim)
        self.norm_b = nn.LayerNorm(dim)

        self.rel_bias = nn.Parameter(
            torch.zeros(num_heads, (2 * window_size - 1) * (2 * window_size - 1))
        )
        nn.init.trunc_normal_(self.rel_bias, std=0.02)

    def forward(self, fa, fb):
        bsz, ch, h, w = fa.shape
        out_dtype = fa.dtype

        # Run attention math in fp32 to avoid AMP overflow on long-token dot products.
        with torch.amp.autocast("cuda", enabled=False):
            fa_flat = fa.float().flatten(2).permute(0, 2, 1)
            fb_flat = fb.float().flatten(2).permute(0, 2, 1)

            fa_norm = self.norm_a(fa_flat)
            fb_norm = self.norm_b(fb_flat)

            qkv_a = self.qkv_a(fa_norm).reshape(
                bsz, h * w, 3, self.num_heads, self.head_dim
            ).permute(2, 0, 3, 1, 4)
            qkv_b = self.qkv_b(fb_norm).reshape(
                bsz, h * w, 3, self.num_heads, self.head_dim
            ).permute(2, 0, 3, 1, 4)

            qa, ka, va = qkv_a.unbind(0)
            qb, kb, vb = qkv_b.unbind(0)

            attn_ab = (qa @ kb.transpose(-2, -1)) * self.scale
            attn_ab = attn_ab - attn_ab.amax(dim=-1, keepdim=True)
            attn_ab = attn_ab.clamp(min=-60.0, max=0.0).softmax(dim=-1)
            out_a = (attn_ab @ vb).transpose(1, 2).reshape(bsz, h * w, ch)
            out_a = self.proj_a(out_a)
            fa_out = (fa_flat + out_a).permute(0, 2, 1).reshape(bsz, ch, h, w)

            attn_ba = (qb @ ka.transpose(-2, -1)) * self.scale
            attn_ba = attn_ba - attn_ba.amax(dim=-1, keepdim=True)
            attn_ba = attn_ba.clamp(min=-60.0, max=0.0).softmax(dim=-1)
            out_b = (attn_ba @ va).transpose(1, 2).reshape(bsz, h * w, ch)
            out_b = self.proj_b(out_b)
            fb_out = (fb_flat + out_b).permute(0, 2, 1).reshape(bsz, ch, h, w)

            fa_out = torch.nan_to_num(fa_out, nan=0.0, posinf=1e4, neginf=-1e4)
            fb_out = torch.nan_to_num(fb_out, nan=0.0, posinf=1e4, neginf=-1e4)

        return fa_out.to(dtype=out_dtype), fb_out.to(dtype=out_dtype)
