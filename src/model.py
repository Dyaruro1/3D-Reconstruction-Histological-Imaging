import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_ch, out_ch, 3, padding=0, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_ch, out_ch, 3, padding=0, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class UpConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.ReplicationPad2d(1),
            nn.Conv2d(in_ch, out_ch, 3, padding=0, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.up(x)


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g  = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.W_x  = nn.Sequential(nn.Conv2d(F_l, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.psi  = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=False)
        psi = self.relu(g1 + x1)
        return x * self.psi(psi)


class AttentionUNet(nn.Module):
    def __init__(self, in_ch=6, out_ch=3):
        super().__init__()
        f = [64, 128, 256, 512, 1024]
        self.enc1 = ConvBlock(in_ch, f[0]); self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(f[0],  f[1]); self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(f[1],  f[2]); self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ConvBlock(f[2],  f[3]); self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(f[3], f[4])
        self.up4 = UpConv(f[4], f[3]); self.ag4 = AttentionGate(f[3], f[3], f[2]); self.dec4 = ConvBlock(f[3]*2, f[3])
        self.up3 = UpConv(f[3], f[2]); self.ag3 = AttentionGate(f[2], f[2], f[1]); self.dec3 = ConvBlock(f[2]*2, f[2])
        self.up2 = UpConv(f[2], f[1]); self.ag2 = AttentionGate(f[1], f[1], f[0]); self.dec2 = ConvBlock(f[1]*2, f[1])
        self.up1 = UpConv(f[1], f[0]); self.ag1 = AttentionGate(f[0], f[0], f[0]//2); self.dec1 = ConvBlock(f[0]*2, f[0])
        self.out_conv = nn.Conv2d(f[0], out_ch, 1)

    def forward(self, img_a, img_b):
        x  = torch.cat([img_a, img_b], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b  = self.bottleneck(self.pool4(e4))
        d4 = self.up4(b);  e4 = self.ag4(d4, e4); d4 = self.dec4(torch.cat([e4, d4], 1))
        d3 = self.up3(d4); e3 = self.ag3(d3, e3); d3 = self.dec3(torch.cat([e3, d3], 1))
        d2 = self.up2(d3); e2 = self.ag2(d2, e2); d2 = self.dec2(torch.cat([e2, d2], 1))
        d1 = self.up1(d2); e1 = self.ag1(d1, e1); d1 = self.dec1(torch.cat([e1, d1], 1))
        return torch.clamp(self.out_conv(d1), 0, 1)
