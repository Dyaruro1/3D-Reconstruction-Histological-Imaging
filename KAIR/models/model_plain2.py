from models.model_plain import ModelPlain

class ModelPlain2(ModelPlain):
    """Train with two inputs (L, C) and with pixel loss"""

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

