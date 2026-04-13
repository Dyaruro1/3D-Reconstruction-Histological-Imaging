import torch
import torch.nn as nn


class UNIWithCNNBackbone(nn.Module):
    """Dual-stream backbone: UNI semantic tokens + lightweight CNN pyramid."""

    def __init__(self, lora_rank=8, lora_alpha=16, freeze_uni=True):
        super().__init__()
        import timm

        # UNI ViT-L/16 pretrained on H&E patches.
        # dynamic_img_size=True is required because our inputs are 256x256.
        self.uni = timm.create_model(
            "hf-hub:MahmoodLab/UNI",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )

        # Freeze UNI base weights; only LoRA adapters are trainable.
        if freeze_uni:
            for p in self.uni.parameters():
                p.requires_grad = False

        # Rank=8 is deliberately small because this dataset is comparatively small
        # (single-biopsy regime). Low-rank adaptation reduces overfitting while
        # still allowing histology-specific attention updates.
        self._inject_lora(lora_rank, lora_alpha)

        # UNI patch tokens are [B, N, 1024]; project before reshaping to spatial.
        self.uni_spatial_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 1024),
            nn.GELU(),
        )

        # Stream stem: 4 -> 32 at 128x128 (RGB + t channel).
        self.cnn_stream = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.cnn_s1 = self._make_stage(32, 64, stride=2)
        self.cnn_s2 = self._make_stage(64, 128, stride=2)
        self.cnn_s3 = self._make_stage(128, 256, stride=2)
        self.cnn_s4 = self._make_stage(256, 512, stride=2)

    def _make_stage(self, in_ch, out_ch, stride):
        return nn.Sequential(
            nn.Conv2d(
                in_ch,
                in_ch,
                3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=False,
            ),
            nn.BatchNorm2d(in_ch),
            nn.GELU(),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def _inject_lora(self, rank, alpha):
        import loralib as lora

        target_names = [
            name
            for name, module in self.uni.named_modules()
            if isinstance(module, nn.Linear) and "qkv" in name
        ]
        for name in target_names:
            parent = self._get_parent(name)
            attr = name.split(".")[-1]
            orig = getattr(parent, attr)
            lora_layer = lora.Linear(
                orig.in_features,
                orig.out_features,
                r=rank,
                lora_alpha=alpha,
                bias=orig.bias is not None,
            )
            # Keep pretrained UNI weights as the frozen base branch.
            lora_layer.weight = orig.weight
            if orig.bias is not None:
                lora_layer.bias = orig.bias
            setattr(parent, attr, lora_layer)

    def _get_parent(self, dotted_name):
        parts = dotted_name.split(".")
        module = self.uni
        for part in parts[:-1]:
            module = getattr(module, part)
        return module

    def forward(self, x, t_val=None):
        # Input arrives in [-1, 1] for generator training stability, but UNI was
        # pretrained with ImageNet-style normalization on [0, 1] RGB.
        # We therefore map to [0,1] and apply mean/std to stay on UNI's training manifold.
        x_uni = (x + 1.0) / 2.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x_uni = (x_uni - mean) / std

        uni_tokens = self.uni.forward_features(x_uni)
        # UNI returns [B, N+1, C] in the standard timm path; keep patch tokens only.
        patch_tokens = uni_tokens[:, 1:, :]
        patch_tokens = self.uni_spatial_proj(patch_tokens)
        bsz, n_tok, ch = patch_tokens.shape
        h_tok = w_tok = int(n_tok**0.5)
        f_uni = patch_tokens.permute(0, 2, 1).reshape(bsz, ch, h_tok, w_tok)

        # Build 4-channel CNN input: RGB + spatially constant t channel.
        bsz_img, _, h_img, w_img = x.shape
        if t_val is not None:
            t_channel = t_val.view(bsz_img, 1, 1, 1).expand(bsz_img, 1, h_img, w_img)
        else:
            t_channel = torch.full(
                (bsz_img, 1, h_img, w_img),
                0.5,
                dtype=x.dtype,
                device=x.device,
            )
        x_cnn_input = torch.cat([x, t_channel.to(dtype=x.dtype)], dim=1)

        x_cnn = self.cnn_stream(x_cnn_input)
        f1 = self.cnn_s1(x_cnn)
        f2 = self.cnn_s2(f1)
        f3 = self.cnn_s3(f2)
        f4 = self.cnn_s4(f3)

        # Return UNI semantic map + CNN pyramid ordered fine->coarse.
        return f_uni, [f1, f2, f3, f4]
