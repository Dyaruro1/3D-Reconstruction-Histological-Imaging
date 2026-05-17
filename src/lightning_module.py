import torch
import pytorch_lightning as pl
from torchvision.utils import make_grid

from src.model import AttentionUNet
from src.loss import CombinedLoss, psnr_metric, ssim_metric

class HEInterpolationModule(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config    = config
        self.model     = AttentionUNet(in_ch=6, out_ch=3)
        self.criterion = CombinedLoss(alpha=0.8)

    def forward(self, img_a, img_b):
        return self.model(img_a, img_b)

    def _shared_step(self, batch):
        img_a, img_b, target, _ = batch
        pred = self(img_a, img_b)
        loss = self.criterion(pred, target)
        psnr = psnr_metric(pred, target)
        ssim = ssim_metric(pred, target)
        return loss, psnr, ssim, pred, target

    def training_step(self, batch, batch_idx):
        loss, psnr, ssim, _, _ = self._shared_step(batch)
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/psnr', psnr, on_epoch=True)
        self.log('train/ssim', ssim, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, psnr, ssim, pred, target = self._shared_step(batch)
        self.log('val/loss', loss, on_epoch=True, prog_bar=True)
        self.log('val/psnr', psnr, on_epoch=True, prog_bar=True)
        self.log('val/ssim', ssim, on_epoch=True, prog_bar=True)

        if batch_idx == 0 and self.current_epoch % 5 == 0:
            img_a, img_b, target_imgs, _ = batch
            n    = min(4, img_a.size(0))
            grid = make_grid(torch.cat([
                img_a[:n], img_b[:n], pred[:n], target_imgs[:n]
            ]), nrow=n, padding=4)
            self.logger.experiment.add_image(
                'val/EntradaA_EntradaB_Generada_Original',
                grid, self.current_epoch)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.config['learning_rate'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config['num_epochs'], eta_min=1e-7)
        return {'optimizer': optimizer, 'lr_scheduler': scheduler}
