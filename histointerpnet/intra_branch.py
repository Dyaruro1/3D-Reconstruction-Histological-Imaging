import torch
import torch.nn as nn
import torch.nn.functional as F


class INTRABranch(nn.Module):
    """EfficientNet-B0 context enhancer for ResNet34 f1 features."""

    def __init__(self, in_channels=64, out_channels=64):
        super().__init__()
        import timm

        self.input_proj = nn.Conv2d(in_channels, 16, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.input_proj.weight)

        self.eff = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            features_only=True,
            out_indices=(1,),
            in_chans=16,
        )

        self.output_proj = nn.Conv2d(24, out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.output_proj.weight)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, feat):
        b, c, h, w = feat.shape
        _ = (b, c)  # Keep explicit shape unpacking for readability/debugging.

        x = self.input_proj(feat)
        eff_feats = self.eff(x)
        out = eff_feats[0]

        out = self.output_proj(out)
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)

        return feat + self.gamma * out
