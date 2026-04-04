import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN discriminator producing raw logits."""

    def __init__(self):
        super().__init__()

        def conv_block(in_ch, out_ch, stride, norm=True):
            layers = [
                nn.Conv2d(in_ch, out_ch, 4, stride=stride, padding=1, bias=not norm)
            ]
            if norm:
                layers.append(nn.InstanceNorm2d(out_ch, affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *conv_block(3, 64, stride=2, norm=False),
            *conv_block(64, 128, stride=2, norm=True),
            *conv_block(128, 256, stride=2, norm=True),
            *conv_block(256, 512, stride=1, norm=True),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.model(x)
