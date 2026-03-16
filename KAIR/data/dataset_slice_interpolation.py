import random
import torch.utils.data as data
import utils.utils_image as util


class DatasetSliceInterpolation(data.Dataset):
    '''
    # -----------------------------------------
    # Get top/bottom input slices and middle target slice.
    # Both "dataroot_L" (top), "dataroot_C" (bottom), and "dataroot_H" (middle) are needed.
    # -----------------------------------------
    '''

    def __init__(self, opt):
        super(DatasetSliceInterpolation, self).__init__()
        print('Get top/bottom slices and the ground-truth middle slice for interpolation.')
        self.opt = opt
        self.n_channels = opt['n_channels'] if opt['n_channels'] else 3
        self.patch_size = self.opt['H_size'] if self.opt['H_size'] else 64

        self.paths_H = util.get_image_paths(opt['dataroot_H'])
        self.paths_L = util.get_image_paths(opt['dataroot_L'])
        self.paths_C = util.get_image_paths(opt['dataroot_C'])

        assert self.paths_H, 'Error: H path is empty.'
        assert self.paths_L, 'Error: L path is empty.'
        assert self.paths_C, 'Error: C path is empty.'

        if self.paths_L and self.paths_C and self.paths_H:
            assert len(self.paths_L) == len(self.paths_C) == len(self.paths_H), (
                'Top/bottom/middle mismatch - {}, {}, {}.'.format(
                    len(self.paths_L), len(self.paths_C), len(self.paths_H)
                )
            )

    def __getitem__(self, index):
        H_path = self.paths_H[index]
        L_path = self.paths_L[index]
        C_path = self.paths_C[index]

        img_H = util.imread_uint(H_path, self.n_channels)
        img_L = util.imread_uint(L_path, self.n_channels)
        img_C = util.imread_uint(C_path, self.n_channels)

        if img_L.shape != img_C.shape or img_L.shape != img_H.shape:
            raise ValueError(
                'Top, bottom, and middle slices must share the same image shape: '
                'top {}, bottom {}, middle {}.'.format(img_L.shape, img_C.shape, img_H.shape)
            )

        if self.opt['phase'] == 'train':
            H, W, _ = img_H.shape

            rnd_h = random.randint(0, max(0, H - self.patch_size))
            rnd_w = random.randint(0, max(0, W - self.patch_size))

            patch_L = img_L[rnd_h:rnd_h + self.patch_size, rnd_w:rnd_w + self.patch_size, :]
            patch_C = img_C[rnd_h:rnd_h + self.patch_size, rnd_w:rnd_w + self.patch_size, :]
            patch_H = img_H[rnd_h:rnd_h + self.patch_size, rnd_w:rnd_w + self.patch_size, :]

            mode = random.randint(0, 7)
            patch_L = util.augment_img(patch_L, mode=mode)
            patch_C = util.augment_img(patch_C, mode=mode)
            patch_H = util.augment_img(patch_H, mode=mode)

            img_L = util.uint2tensor3(patch_L)
            img_C = util.uint2tensor3(patch_C)
            img_H = util.uint2tensor3(patch_H)
        else:
            img_L = util.uint2tensor3(img_L)
            img_C = util.uint2tensor3(img_C)
            img_H = util.uint2tensor3(img_H)

        return {'L': img_L, 'C': img_C, 'H': img_H, 'L_path': L_path, 'C_path': C_path, 'H_path': H_path}

    def __len__(self):
        return len(self.paths_H)