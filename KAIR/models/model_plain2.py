import torch
import torch.nn.functional as F

from models.loss import PerceptualLoss
from models.model_plain import ModelPlain
from utils.utils_regularizers import regularizer_clip, regularizer_orth

class ModelPlain2(ModelPlain):
    """Train with two inputs (L, C) and with pixel loss"""

    def define_loss(self):
        super().define_loss()
        feature_layer = self.opt_train.get('F_feature_layer', 34)
        perceptual_weights = self.opt_train.get('F_weights', 0)

        if isinstance(perceptual_weights, (list, tuple)):
            self.F_lossfn_weight = float(self.opt_train.get('F_lossfn_weight', 1.0) or 0)
        else:
            # Backward compatibility: scalar F_weights acts as the global perceptual coefficient.
            self.F_lossfn_weight = float(perceptual_weights or 0)

        self.F_input_size = int(self.opt_train.get('F_input_size', 256) or 0)
        self.F_lossfn = None

        if self.F_lossfn_weight > 0:
            F_lossfn_type = self.opt_train.get('F_lossfn_type', 'l1')
            self.F_lossfn = PerceptualLoss(
                feature_layer=feature_layer,
                weights=perceptual_weights,
                lossfn_type=F_lossfn_type
            ).to(self.device)
            self.F_lossfn.eval()

    # ----------------------------------------
    # feed L/H data
    # ----------------------------------------
    def feed_data(self, data, need_H=True):
        if 'input' in data:
            x = data['input'].to(self.device)
            if x.shape[1] != 6:
                raise ValueError('Expected input with 6 channels, but got {} channels.'.format(x.shape[1]))
            self.L = x[:, :3, :, :]
            self.C = x[:, 3:, :, :]

            if need_H:
                if 'target' in data:
                    self.H = data['target'].to(self.device)
                elif 'H' in data:
                    self.H = data['H'].to(self.device)
                else:
                    raise KeyError('Missing key "target" (or fallback "H") for supervised training.')
            return

        self.L = data['L'].to(self.device)
        self.C = data['C'].to(self.device)
        if need_H:
            self.H = data['H'].to(self.device)

    # ----------------------------------------
    # feed (L, C) to netG and get E
    # ----------------------------------------
    def netG_forward(self):
        self.E = self.netG(self.L, self.C)

    def optimize_parameters(self, current_step):
        self.G_optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            self.netG_forward()
            if not torch.isfinite(self.E).all():
                raise FloatingPointError('Non-finite generator output detected at iter {}.'.format(current_step))

            G_pix_loss = self.G_lossfn_weight * self.G_lossfn(self.E, self.H)
            G_loss = G_pix_loss
            F_loss_value = torch.zeros((), device=self.E.device)

            if self.F_lossfn is not None and self.F_lossfn_weight > 0:
                E_for_f = self.E
                H_for_f = self.H
                if self.F_input_size > 0:
                    E_for_f = F.interpolate(E_for_f, size=(self.F_input_size, self.F_input_size), mode='bilinear', align_corners=False)
                    H_for_f = F.interpolate(H_for_f, size=(self.F_input_size, self.F_input_size), mode='bilinear', align_corners=False)

                F_loss_value = self.F_lossfn(E_for_f, H_for_f)
                G_loss = G_loss + self.F_lossfn_weight * F_loss_value

        if not torch.isfinite(G_loss):
            raise FloatingPointError('Non-finite loss detected at iter {}: {}'.format(current_step, G_loss.item()))

        if self.use_amp:
            self.scaler.scale(G_loss).backward()
        else:
            G_loss.backward()

        G_optimizer_clipgrad = self.opt_train['G_optimizer_clipgrad'] if self.opt_train['G_optimizer_clipgrad'] else 0
        if G_optimizer_clipgrad > 0:
            if self.use_amp:
                self.scaler.unscale_(self.G_optimizer)
            torch.nn.utils.clip_grad_norm_(self.netG.parameters(), max_norm=self.opt_train['G_optimizer_clipgrad'], norm_type=2)

        if self.use_amp:
            self.scaler.step(self.G_optimizer)
            self.scaler.update()
        else:
            self.G_optimizer.step()

        G_regularizer_orthstep = self.opt_train['G_regularizer_orthstep'] if self.opt_train['G_regularizer_orthstep'] else 0
        if G_regularizer_orthstep > 0 and current_step % G_regularizer_orthstep == 0 and current_step % self.opt['train']['checkpoint_save'] != 0:
            self.netG.apply(regularizer_orth)
        G_regularizer_clipstep = self.opt_train['G_regularizer_clipstep'] if self.opt_train['G_regularizer_clipstep'] else 0
        if G_regularizer_clipstep > 0 and current_step % G_regularizer_clipstep == 0 and current_step % self.opt['train']['checkpoint_save'] != 0:
            self.netG.apply(regularizer_clip)

        self.log_dict['G_loss'] = G_loss.item()
        self.log_dict['G_pix_loss'] = G_pix_loss.item()
        self.log_dict['F_loss'] = F_loss_value.item() if self.F_lossfn is not None and self.F_lossfn_weight > 0 else 0.0

        if self.opt_train['E_decay'] > 0:
            self.update_E(self.opt_train['E_decay'])

