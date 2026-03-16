import random
import re
from pathlib import Path

import torch
import torch.utils.data as data

import utils.utils_image as util


class SwinIRInterpolationDataset(data.Dataset):
    """Dynamic top/mid/bottom triplets for slice interpolation.

    It scans one folder with sequential slice files (e.g., slice_0.png ... slice_10256.png),
    samples a center slice j and a random gap h in [min_gap, max_gap], then builds:
        top=i=j-h, target_mid=j, bottom=k=j+h.
    """

    def __init__(self, opt):
        super(SwinIRInterpolationDataset, self).__init__()
        self.opt = opt
        self.n_channels = opt['n_channels'] if opt['n_channels'] else 3

        self.root = Path(opt.get('dataroot') or opt.get('dataroot_H') or '')
        if not self.root.is_dir():
            raise ValueError('dataroot must be an existing folder. Got: {}'.format(self.root))

        self.min_gap = int(opt.get('min_gap', 1))
        self.max_gap = int(opt.get('max_gap', 10))
        if self.min_gap < 1 or self.max_gap < self.min_gap:
            raise ValueError('Invalid gap range: min_gap={}, max_gap={}'.format(self.min_gap, self.max_gap))

        self.min_index = int(opt.get('min_index', 0))
        self.max_index = int(opt.get('max_index', 10256))
        self.random_triplet = bool(opt.get('random_triplet', True))
        self.dataset_length = int(opt.get('dataset_length', 0))

        self.normalize = bool(opt.get('normalize', False))
        norm_mean = opt.get('normalize_mean', [0.5, 0.5, 0.5])
        norm_std = opt.get('normalize_std', [0.5, 0.5, 0.5])
        self.norm_mean = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
        self.norm_std = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)

        self.index_to_path = self._index_slice_files(self.root)
        if len(self.index_to_path) == 0:
            raise ValueError('No valid image slices found in {}'.format(self.root))

        self.slice_indices = sorted(self.index_to_path.keys())
        self.valid_triplets = self._build_valid_triplets()

        if len(self.valid_triplets) == 0:
            raise ValueError(
                'No valid triplets found with min_gap={} and max_gap={} under index bounds [{}, {}].'.format(
                    self.min_gap, self.max_gap, self.min_index, self.max_index
                )
            )

        print('SwinIRInterpolationDataset loaded: {} slices, {} valid triplets.'.format(
            len(self.slice_indices), len(self.valid_triplets)
        ))

    @staticmethod
    def _extract_numeric_index(path_obj):
        # Works for slice_123.png and also any filename containing at least one integer token.
        matches = re.findall(r'\d+', path_obj.stem)
        if not matches:
            return None
        return int(matches[-1])

    def _index_slice_files(self, root_dir):
        image_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.ppm'}
        index_to_path = {}

        for path_obj in root_dir.rglob('*'):
            if not path_obj.is_file() or path_obj.suffix.lower() not in image_exts:
                continue
            slice_idx = self._extract_numeric_index(path_obj)
            if slice_idx is None:
                continue
            if slice_idx in index_to_path:
                raise ValueError(
                    'Duplicate slice index {} found in files:\n{}\n{}'.format(
                        slice_idx, index_to_path[slice_idx], path_obj
                    )
                )
            index_to_path[slice_idx] = path_obj

        return dict(sorted(index_to_path.items(), key=lambda item: item[0]))

    def _is_valid_triplet(self, i, j, k):
        if i < self.min_index or k > self.max_index:
            return False
        return (i in self.index_to_path) and (j in self.index_to_path) and (k in self.index_to_path)

    def _build_valid_triplets(self):
        triplets = []
        for j in self.slice_indices:
            for h in range(self.min_gap, self.max_gap + 1):
                i = j - h
                k = j + h
                if self._is_valid_triplet(i, j, k):
                    triplets.append((i, j, k, h))
        return triplets

    def _load_rgb_tensor(self, path_obj):
        img = util.imread_uint(str(path_obj), n_channels=self.n_channels)
        tensor = util.uint2tensor3(img)
        if self.normalize:
            tensor = (tensor - self.norm_mean) / self.norm_std
        return tensor

    def __len__(self):
        if self.dataset_length > 0:
            return self.dataset_length
        return len(self.valid_triplets)

    def __getitem__(self, index):
        if self.random_triplet:
            i, j, k, h = random.choice(self.valid_triplets)
        else:
            i, j, k, h = self.valid_triplets[index % len(self.valid_triplets)]

        path_top = self.index_to_path[i]
        path_mid = self.index_to_path[j]
        path_bottom = self.index_to_path[k]

        img_top = self._load_rgb_tensor(path_top)
        img_mid_gt = self._load_rgb_tensor(path_mid)
        img_bottom = self._load_rgb_tensor(path_bottom)

        x = torch.cat((img_top, img_bottom), dim=0)

        return {
            'input': x,
            'target': img_mid_gt,
            'L_path': str(path_top),
            'H_path': str(path_mid),
            'C_path': str(path_bottom),
            'top_index': i,
            'mid_index': j,
            'bottom_index': k,
            'gap': h
        }
