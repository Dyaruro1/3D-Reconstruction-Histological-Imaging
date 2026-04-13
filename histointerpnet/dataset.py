import glob
import os
import random
from collections import OrderedDict

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset


class HistoInterpDataset(Dataset):
    """Slice-index split dataset for self-supervised histology interpolation.

    Supports two on-disk layouts:
    1) Stacked 4D volume files named volume_rgb.tif.
    2) Ordered per-slice TIFF files (e.g. 0000.tiff, 0001.tiff, ...).
    """

    def __init__(
        self,
        rgb_dir,
        split="train",
        patch_size=256,
        n_candidates=16,
        augment=True,
        max_gap=24,
        gap_curriculum=True,
    ):
        self.rgb_dir = rgb_dir
        self.split = split
        self.patch_size = patch_size
        self.n_candidates = n_candidates
        self.augment = augment
        # max_gap is the curriculum ceiling reached in late training.
        self.max_gap = max_gap
        self.gap_curriculum = gap_curriculum
        # train.py updates this every epoch; default keeps behavior deterministic.
        self._current_epoch = 1

        # Keep this cache for stacked volumes as originally designed.
        self._cache = OrderedDict()
        self.slice_paths = None

        volume_paths = sorted(
            glob.glob(os.path.join(rgb_dir, "**", "volume_rgb.tif"), recursive=True)
        )

        self.triplets = []
        if volume_paths:
            for vol_path in volume_paths:
                with tifffile.TiffFile(vol_path) as tif:
                    n_slices = len(tif.pages)

                for i in range(0, n_slices - 2, 1):
                    if self._keep_for_split(i):
                        self.triplets.append(("volume", vol_path, i))
        else:
            # Direct-slice fallback for cloud datasets already exported as 2D TIFFs.
            slice_paths = self._find_slice_files(rgb_dir)
            if not slice_paths:
                raise FileNotFoundError(
                    f"No volume_rgb.tif or per-slice TIFF files found under: {rgb_dir}"
                )

            self.slice_paths = slice_paths
            n_slices = len(self.slice_paths)
            for i in range(0, n_slices - 2, 1):
                if self._keep_for_split(i):
                    self.triplets.append(("slices", None, i))

    def _find_slice_files(self, root_dir):
        # Case-insensitive scan is more robust on mixed cloud exports.
        valid_ext = {".tif", ".tiff", ".tiif"}  # '.tiif' handles common typo.
        paths = []
        for dirpath, _, filenames in os.walk(root_dir):
            for fname in filenames:
                stem, ext = os.path.splitext(fname)
                _ = stem
                if ext.lower() in valid_ext and fname.lower() != "volume_rgb.tif":
                    paths.append(os.path.join(dirpath, fname))

        def numeric_key(path):
            stem = os.path.splitext(os.path.basename(path))[0]
            parent = os.path.dirname(path)
            try:
                return (parent, 0, int(stem))
            except ValueError:
                # Fallback keeps deterministic ordering for non-numeric names.
                return (parent, 1, stem)

        return sorted(paths, key=numeric_key)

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

    def _load_triplet_slices(self, idx_a, idx_k, idx_b):
        ia_np = tifffile.imread(self.slice_paths[idx_a])
        igt_np = tifffile.imread(self.slice_paths[idx_k])
        ib_np = tifffile.imread(self.slice_paths[idx_b])
        return ia_np, igt_np, ib_np

    def __getitem__(self, idx):
        # Curriculum gap scheduling.
        if self.gap_curriculum and self.split == "train":
            e = self._current_epoch
            if e <= 15:
                gap_limit = 1
            elif e <= 30:
                gap_limit = min(4, self.max_gap)
            elif e <= 50:
                gap_limit = min(12, self.max_gap)
            else:
                gap_limit = self.max_gap
        else:
            # val/test keep adjacent-slice protocol for metric consistency.
            gap_limit = 1

        gap = random.randint(1, gap_limit)

        source_type, source_path, i = self.triplets[idx]
        idx_a = i

        if source_type == "volume":
            vol = self._load_volume(source_path)
            n_slices = vol.shape[0]
            while idx_a + gap + 1 >= n_slices and gap > 1:
                gap -= 1
            if idx_a + gap + 1 >= n_slices:
                idx_a = max(0, n_slices - 3)
                gap = 1

            idx_b = idx_a + gap + 1
            if gap == 1:
                idx_k = idx_a + 1
            else:
                idx_k = random.randint(idx_a + 1, idx_b - 1)

            t_val = float(idx_k - idx_a) / float(idx_b - idx_a)

            ia_np = vol[idx_a]
            igt_np = vol[idx_k]
            ib_np = vol[idx_b]
        else:
            n_slices = len(self.slice_paths)
            while idx_a + gap + 1 >= n_slices and gap > 1:
                gap -= 1
            if idx_a + gap + 1 >= n_slices:
                idx_a = max(0, n_slices - 3)
                gap = 1

            idx_b = idx_a + gap + 1
            if gap == 1:
                idx_k = idx_a + 1
            else:
                idx_k = random.randint(idx_a + 1, idx_b - 1)

            t_val = float(idx_k - idx_a) / float(idx_b - idx_a)

            ia_np, igt_np, ib_np = self._load_triplet_slices(idx_a, idx_k, idx_b)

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
            "t": torch.tensor(t_val, dtype=torch.float32),
            "gap": torch.tensor(gap, dtype=torch.long),
        }

    def __len__(self):
        return len(self.triplets)
