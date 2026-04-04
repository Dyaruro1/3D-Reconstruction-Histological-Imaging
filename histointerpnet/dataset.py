import glob
import os
from collections import OrderedDict

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset


class HistoInterpDataset(Dataset):
    """Slice-index split dataset for self-supervised histology interpolation."""

    def __init__(
        self,
        rgb_dir,
        split="train",
        patch_size=256,
        n_candidates=16,
        augment=True,
    ):
        self.rgb_dir = rgb_dir
        self.split = split
        self.patch_size = patch_size
        self.n_candidates = n_candidates
        self.augment = augment

        volume_paths = sorted(
            glob.glob(os.path.join(rgb_dir, "**", "volume_rgb.tif"), recursive=True)
        )
        if not volume_paths:
            raise FileNotFoundError(f"No volume_rgb.tif found under: {rgb_dir}")

        self.triplets = []
        for vol_path in volume_paths:
            with tifffile.TiffFile(vol_path) as tif:
                n_slices = len(tif.pages)

            for i in range(0, n_slices - 2, 2):
                if self._keep_for_split(i):
                    self.triplets.append((vol_path, i))

        # LRU cache for loaded volumes; max 3 entries.
        self._cache = OrderedDict()

    def _keep_for_split(self, i):
        if self.split == "train":
            return i < 7354
        if self.split == "val":
            return 7354 <= i < 8928
        if self.split == "test":
            return i >= 8928
        raise ValueError(f"Unknown split: {self.split}")

    def _select_tissue_patch(self, slice_np, patch_size, n_candidates):
        """Choose the highest-variance patch among random candidates."""
        gray = slice_np.mean(axis=2).astype(np.float32)
        h, w = gray.shape

        if h < patch_size or w < patch_size:
            # Fallback to top-left if incoming image is smaller than patch size.
            return 0, 0

        best_var = -1.0
        best_top, best_left = 0, 0

        max_top = h - patch_size
        max_left = w - patch_size

        for _ in range(n_candidates):
            top = np.random.randint(0, max_top + 1)
            left = np.random.randint(0, max_left + 1)
            patch = gray[top : top + patch_size, left : left + patch_size]
            var = float(patch.var())
            if var > best_var:
                best_var = var
                best_top, best_left = top, left

        return best_top, best_left

    def _load_volume(self, vol_path):
        """Load a volume with an LRU cache of size 3."""
        if vol_path in self._cache:
            self._cache.move_to_end(vol_path)
            return self._cache[vol_path]

        if len(self._cache) >= 3:
            self._cache.popitem(last=False)

        vol = tifffile.imread(vol_path)
        self._cache[vol_path] = vol
        return vol

    def _to_tensor(self, img_np):
        t = torch.from_numpy(img_np).float()
        return t.permute(2, 0, 1) / 127.5 - 1.0

    def __getitem__(self, idx):
        vol_path, i = self.triplets[idx]
        vol = self._load_volume(vol_path)

        ia_np = vol[i]
        igt_np = vol[i + 1]
        ib_np = vol[i + 2]

        top, left = self._select_tissue_patch(ia_np, self.patch_size, self.n_candidates)
        p = self.patch_size
        ia_crop = ia_np[top : top + p, left : left + p]
        igt_crop = igt_np[top : top + p, left : left + p]
        ib_crop = ib_np[top : top + p, left : left + p]

        ia = self._to_tensor(ia_crop)
        igt = self._to_tensor(igt_crop)
        ib = self._to_tensor(ib_crop)

        if self.augment and self.split == "train":
            if torch.rand(1).item() < 0.5:
                ia, igt, ib = ia.flip(-1), igt.flip(-1), ib.flip(-1)
            if torch.rand(1).item() < 0.5:
                ia, igt, ib = ia.flip(-2), igt.flip(-2), ib.flip(-2)

            alpha = torch.empty(3, 1, 1).uniform_(0.9, 1.1)
            ia = (ia * alpha).clamp(-1, 1)
            ib = (ib * alpha).clamp(-1, 1)
            igt = (igt * alpha).clamp(-1, 1)

        return {
            "Ia": ia,
            "Ib": ib,
            "Igt": igt,
            "t": torch.tensor(0.5, dtype=torch.float32),
        }

    def __len__(self):
        return len(self.triplets)
