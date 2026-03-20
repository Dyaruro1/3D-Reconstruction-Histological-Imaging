import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as data

import utils.utils_image as util


class SwinIRInterpolationDataset(data.Dataset):
    """Dynamic top/mid/bottom triplets for slice interpolation.

    It scans one folder with sequential slice files (e.g., slice_0.png ... slice_10256.png),
    samples a center slice j and a random gap h in [min_gap, max_gap], then builds:
        top=i=j-h, target_mid=j, bottom=k=j+h.

    During training, this dataset can optionally sample synchronized patches from the
    same coordinates across top/mid/bottom and prioritize patches with high tissue content.
    """

    def __init__(self, opt):
        super(SwinIRInterpolationDataset, self).__init__()
        self.opt = opt
        self.n_channels = opt['n_channels'] if opt['n_channels'] else 3
        self.phase = str(opt.get('phase', 'train')).lower()

        # Patch options. If patch_size <= 0, full-resolution slices are used.
        self.patch_size = int(opt.get('patch_size', opt.get('H_size', 0) or 0))
        if self.patch_size < 0:
            raise ValueError('patch_size must be >= 0. Got: {}'.format(self.patch_size))
        self.augment = bool(opt.get('augment', self.phase == 'train'))

        # Tissue-aware sampling options.
        self.tissue_aware = bool(opt.get('tissue_aware', False))
        self.tissue_threshold = int(opt.get('tissue_threshold', 235))
        self.min_tissue_ratio = float(opt.get('min_tissue_ratio', 0.15))
        self.tissue_sampling_trials = max(1, int(opt.get('tissue_sampling_trials', 24)))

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
        self.gap_sampling = str(opt.get('gap_sampling', 'uniform')).lower()

        self.normalize = bool(opt.get('normalize', False))
        norm_mean = opt.get('normalize_mean', [0.5] * self.n_channels)
        norm_std = opt.get('normalize_std', [0.5] * self.n_channels)
        if len(norm_mean) != self.n_channels or len(norm_std) != self.n_channels:
            raise ValueError(
                'normalize_mean/std must have {} entries, got {} and {}.'.format(
                    self.n_channels, len(norm_mean), len(norm_std)
                )
            )
        self.norm_mean = torch.tensor(norm_mean, dtype=torch.float32).view(self.n_channels, 1, 1)
        self.norm_std = torch.tensor(norm_std, dtype=torch.float32).view(self.n_channels, 1, 1)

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

        self.triplets_by_gap = {}
        for triplet in self.valid_triplets:
            gap_value = int(triplet[3])
            self.triplets_by_gap.setdefault(gap_value, []).append(triplet)

        self.available_gaps = np.array(sorted(self.triplets_by_gap.keys()), dtype=np.int64)
        if self.available_gaps.size == 0:
            raise ValueError('No available gaps were indexed from valid triplets.')

        if self.gap_sampling == 'weighted':
            # Harder large-gap samples are up-weighted to improve long-range interpolation quality.
            weights = self.available_gaps.astype(np.float64)
            self.gap_probs = (weights / weights.sum()).astype(np.float64)
        elif self.gap_sampling in ('uniform', 'random'):
            self.gap_probs = None
        else:
            raise ValueError('Unsupported gap_sampling mode: {}. Use "uniform" or "weighted".'.format(self.gap_sampling))

        print(
            'SwinIRInterpolationDataset loaded: {} slices, {} valid triplets, patch_size={}, tissue_aware={}, gap_sampling={}.'
            .format(len(self.slice_indices), len(self.valid_triplets), self.patch_size, self.tissue_aware, self.gap_sampling)
        )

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

    def _load_image_uint(self, path_obj):
        return util.imread_uint(str(path_obj), n_channels=self.n_channels)

    def _to_tensor(self, img):
        tensor = util.uint2tensor3(img)
        if self.normalize:
            tensor = (tensor - self.norm_mean) / self.norm_std
        return tensor

    @staticmethod
    def _pad_to_patch_size(img, patch_size):
        h, w = img.shape[:2]
        pad_h = max(0, patch_size - h)
        pad_w = max(0, patch_size - w)
        if pad_h == 0 and pad_w == 0:
            return img

        pad_cfg = [(0, pad_h), (0, pad_w)]
        if img.ndim == 3:
            pad_cfg.append((0, 0))
        return np.pad(img, tuple(pad_cfg), mode='edge')

    def _estimate_tissue_ratio(self, patch):
        if patch.ndim == 3:
            grayscale = patch.astype(np.float32).mean(axis=2)
        else:
            grayscale = patch.astype(np.float32)
        return float((grayscale < self.tissue_threshold).mean())

    @staticmethod
    def _crop_patch(img, top, left, patch_size):
        return img[top:top + patch_size, left:left + patch_size, ...]

    def _sample_patch_coordinates(self, img_top, img_mid, img_bottom):
        h, w = img_mid.shape[:2]
        max_top = max(0, h - self.patch_size)
        max_left = max(0, w - self.patch_size)

        if not self.tissue_aware:
            rnd_h = random.randint(0, max_top)
            rnd_w = random.randint(0, max_left)
            return rnd_h, rnd_w, -1.0

        best_h, best_w = 0, 0
        best_score = -1.0
        for _ in range(self.tissue_sampling_trials):
            rnd_h = random.randint(0, max_top)
            rnd_w = random.randint(0, max_left)

            top_patch = self._crop_patch(img_top, rnd_h, rnd_w, self.patch_size)
            mid_patch = self._crop_patch(img_mid, rnd_h, rnd_w, self.patch_size)
            bottom_patch = self._crop_patch(img_bottom, rnd_h, rnd_w, self.patch_size)
            score = (
                self._estimate_tissue_ratio(top_patch)
                + self._estimate_tissue_ratio(mid_patch)
                + self._estimate_tissue_ratio(bottom_patch)
            ) / 3.0

            if score > best_score:
                best_h, best_w, best_score = rnd_h, rnd_w, score

            if score >= self.min_tissue_ratio:
                break

        return best_h, best_w, best_score

    def __len__(self):
        if self.dataset_length > 0:
            return self.dataset_length
        return len(self.valid_triplets)

    def __getitem__(self, index):
        if self.random_triplet:
            if self.gap_probs is not None:
                sampled_gap = int(np.random.choice(self.available_gaps, p=self.gap_probs))
                i, j, k, h = random.choice(self.triplets_by_gap[sampled_gap])
            else:
                i, j, k, h = random.choice(self.valid_triplets)
        else:
            i, j, k, h = self.valid_triplets[index % len(self.valid_triplets)]

        path_top = self.index_to_path[i]
        path_mid = self.index_to_path[j]
        path_bottom = self.index_to_path[k]

        img_top = self._load_image_uint(path_top)
        img_mid_gt = self._load_image_uint(path_mid)
        img_bottom = self._load_image_uint(path_bottom)

        if img_top.shape != img_mid_gt.shape or img_top.shape != img_bottom.shape:
            raise ValueError(
                'Top, mid, and bottom slices must share the same shape: top {}, mid {}, bottom {}.'.format(
                    img_top.shape, img_mid_gt.shape, img_bottom.shape
                )
            )

        patch_top = -1
        patch_left = -1
        tissue_ratio = -1.0
        if self.phase == 'train' and self.patch_size > 0:
            img_top = self._pad_to_patch_size(img_top, self.patch_size)
            img_mid_gt = self._pad_to_patch_size(img_mid_gt, self.patch_size)
            img_bottom = self._pad_to_patch_size(img_bottom, self.patch_size)

            patch_top, patch_left, tissue_ratio = self._sample_patch_coordinates(img_top, img_mid_gt, img_bottom)

            img_top = self._crop_patch(img_top, patch_top, patch_left, self.patch_size)
            img_mid_gt = self._crop_patch(img_mid_gt, patch_top, patch_left, self.patch_size)
            img_bottom = self._crop_patch(img_bottom, patch_top, patch_left, self.patch_size)

            if self.augment:
                mode = random.randint(0, 7)
                img_top = util.augment_img(img_top, mode=mode)
                img_mid_gt = util.augment_img(img_mid_gt, mode=mode)
                img_bottom = util.augment_img(img_bottom, mode=mode)

        img_top = self._to_tensor(img_top)
        img_mid_gt = self._to_tensor(img_mid_gt)
        img_bottom = self._to_tensor(img_bottom)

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
            'gap': h,
            'patch_top': patch_top,
            'patch_left': patch_left,
            'tissue_ratio': tissue_ratio
        }
