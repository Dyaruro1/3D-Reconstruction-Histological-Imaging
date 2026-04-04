import torch.nn as nn


class SharedResNet34Backbone(nn.Module):
    """Shared ResNet34 encoder returning [f4,f3,f2,f1]."""

    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        resnet = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)

        self.layer0 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        x = self.layer0(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return [f4, f3, f2, f1]
