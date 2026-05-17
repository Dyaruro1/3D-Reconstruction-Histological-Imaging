import torch
import torch.nn as nn
import torch.nn.functional as F

class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.8):
        super().__init__()
        self.alpha = alpha
        self.l1    = nn.L1Loss()

    def ssim_loss(self, pred, target, win=11):
        C1, C2 = 0.01**2, 0.03**2
        pad    = win // 2
        mu_p   = F.avg_pool2d(pred,        win, 1, pad)
        mu_t   = F.avg_pool2d(target,      win, 1, pad)
        sp     = F.avg_pool2d(pred**2,     win, 1, pad) - mu_p**2
        st     = F.avg_pool2d(target**2,   win, 1, pad) - mu_t**2
        spt    = F.avg_pool2d(pred*target, win, 1, pad) - mu_p*mu_t
        num    = (2*mu_p*mu_t + C1) * (2*spt + C2)
        den    = (mu_p**2 + mu_t**2 + C1) * (sp + st + C2)
        return 1.0 - (num / den).mean()

    def forward(self, pred, target):
        return self.alpha * self.l1(pred, target) + (1 - self.alpha) * self.ssim_loss(pred, target)

def psnr_metric(pred, target):
    mse = F.mse_loss(pred, target)
    return 10 * torch.log10(1.0 / mse) if mse > 0 else torch.tensor(100.0)

def ssim_metric(pred, target, win=11):
    C1, C2 = 0.01**2, 0.03**2
    pad    = win // 2
    mu_p   = F.avg_pool2d(pred,        win, 1, pad)
    mu_t   = F.avg_pool2d(target,      win, 1, pad)
    sp     = F.avg_pool2d(pred**2,     win, 1, pad) - mu_p**2
    st     = F.avg_pool2d(target**2,   win, 1, pad) - mu_t**2
    spt    = F.avg_pool2d(pred*target, win, 1, pad) - mu_p*mu_t
    num    = (2*mu_p*mu_t + C1) * (2*spt + C2)
    den    = (mu_p**2 + mu_t**2 + C1) * (sp + st + C2)
    return (num / den).mean()
