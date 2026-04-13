# -------------------------------------------------------
# v2 CHANGE: Diffusion decoder (32x32 bottleneck) REMOVED.
# Reason: Operating at 32x32 and upsampling x8 with bilinear
# interpolation destroys cellular texture detail (nuclei ~5px).
# The 8-step DDIM loop also doubles training compute per batch.
#
# Replacement: Full-resolution synthesis UNet (256x256).
# Standard encoder-decoder with skip connections from both
# input frames. Operates natively at target resolution.
# No noise, no timesteps, no scheduler.
# -------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F


class SynthesisDecoder(nn.Module):
    """Full-resolution synthesis decoder for intermediate histology slice prediction."""

    def __init__(self):
        super().__init__()
        # GroupNorm is preferred in the decoder because patch-level training often
        # uses very small batch sizes where BatchNorm statistics become noisy.
        # 2113 = 512(ctx) + 512(warped_a) + 512(warped_b) + 256(f3a)
        #      + 256(f3b) + 1(confidence) + 64(t_emb_16).
        self.enc_in = nn.Sequential(
            nn.Conv2d(2113, 512, 3, padding=1, bias=False),
            nn.GroupNorm(32, 512),
            nn.GELU(),
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.GroupNorm(32, 512),
            nn.GELU(),
        )

        self.bottleneck = BottleneckAttention(512)
        self.t_adagn = nn.Linear(64, 512 * 2)

        self.dec1 = DecoderBlock(512, 512, skip_ch=512)
        self.dec2 = DecoderBlock(256, 256, skip_ch=128)
        self.dec3 = DecoderBlock(128, 128, skip_ch=64)
        self.dec4 = DecoderBlock(64, 64, skip_ch=0)
        self.dec5 = DecoderBlock(32, 32, skip_ch=0)

        self.out_head = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.GroupNorm(8, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 1),
            nn.Tanh(),
        )

        self.refine_head = nn.Sequential(
            nn.Conv2d(9, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 3, 1),
        )
        self.t_refine_proj = nn.Linear(64, 32)
        self.t_delta_proj = nn.Conv2d(32, 3, kernel_size=1, bias=True)
        # Zero-init prevents temporal bias from perturbing the pretrained
        # decoder at step 0; t-conditioned refinement grows only when learned.
        nn.init.constant_(self.t_delta_proj.weight, 0.0)
        nn.init.constant_(self.t_delta_proj.bias, 0.0)

        # Start at zero so the model initially behaves like identity refinement
        # (pred_final == pred_init), then learns residual corrections gradually.
        self.refine_scale = nn.Parameter(torch.zeros(1))

    def forward(self, fusion_dict, Ia, Ib, t_emb_flat):
        ctx = fusion_dict["ctx"]
        warped_a = fusion_dict["warped_a"]
        warped_b = fusion_dict["warped_b"]
        f3a = fusion_dict["f3a"]
        f3b = fusion_dict["f3b"]
        conf = fusion_dict["confidence"]
        t_emb_16 = fusion_dict["t_emb_16"]
        f2 = fusion_dict["f2"]
        f1 = fusion_dict["f1"]

        enc_in = torch.cat([ctx, warped_a, warped_b, f3a, f3b, conf, t_emb_16], dim=1)
        enc_out = self.enc_in(enc_in)

        bn_out = self.bottleneck(enc_out)
        t_params = self.t_adagn(t_emb_flat)
        t_scale = t_params[:, :512].unsqueeze(-1).unsqueeze(-1)
        t_shift = t_params[:, 512:].unsqueeze(-1).unsqueeze(-1)
        # (1 + scale) keeps modulation residual at initialization; using only
        # scale*x can collapse activations when scale starts near 0.
        bn_out = bn_out * (1.0 + t_scale) + t_shift

        d1 = self.dec1(bn_out, enc_out)
        d2 = self.dec2(d1, f2)
        d3 = self.dec3(d2, f1)
        d4 = self.dec4(d3, None)
        d5 = self.dec5(d4, None)

        pred_init = self.out_head(d5)

        refine_in = torch.cat([pred_init, Ia, Ib], dim=1)
        delta = self.refine_head(refine_in)
        t_ref = self.t_refine_proj(t_emb_flat).unsqueeze(-1).unsqueeze(-1)
        t_delta_bias = self.t_delta_proj(t_ref.expand(-1, -1, 256, 256))
        delta = delta + t_delta_bias

        effective_scale = self.refine_scale.clamp(min=0.05)
        pred_final = (pred_init + effective_scale * delta).clamp(-1, 1)
        return pred_final


class BottleneckAttention(nn.Module):
    """Stride-2 downsample followed by cheap self-attention at 8x8 resolution."""

    def __init__(self, channels):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, channels),
            nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(channels, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(channels)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        x = self.down(x)
        bsz, ch, h, w = x.shape
        tokens = x.flatten(2).permute(0, 2, 1)
        tokens_norm = self.norm(tokens)
        attended, _ = self.attn(tokens_norm, tokens_norm, tokens_norm)
        out = (tokens + attended).permute(0, 2, 1).reshape(bsz, ch, h, w)
        return self.proj(out)


class DecoderBlock(nn.Module):
    """Upsample + optional skip concatenation + two conv layers with channel halving."""

    def __init__(self, in_ch, out_ch, skip_ch=0):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(max(1, out_ch // 8), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch // 2, 3, padding=1, bias=False),
            nn.GroupNorm(max(1, out_ch // 16), out_ch // 2),
            nn.GELU(),
        )

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            if skip.shape[-2:] != x.shape[-2:]:
                skip = F.interpolate(skip, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)
