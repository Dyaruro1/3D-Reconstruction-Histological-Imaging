import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from PIL import Image

from src.utils import get_slices_dir, build_pairs_for_patient
from src.config import ROOT_DIR, PACIENTES

class HEInterpolationDataset(Dataset):
    """
    Mezcla los pares de todos los pacientes y hace split train/test.
    Cada item devuelve (img_a, img_b, img_mid, step).
    """
    def __init__(self, root_dir, pacientes, steps, img_size,
                 split='train', train_ratio=0.8, seed=42):
        self.img_size = img_size

        all_pairs = []
        for pac in pacientes:
            slices_dir = get_slices_dir(pac)
            if not os.path.exists(slices_dir):
                print(f"  [AVISO] No encontrada: {slices_dir}")
                continue
            pares = build_pairs_for_patient(slices_dir, steps)
            all_pairs.extend(pares)
            print(f"  {pac}: {len(pares)} pares")

        print(f"  Total pares antes del split: {len(all_pairs)}")

        random.seed(seed)
        random.shuffle(all_pairs)
        n_train = int(len(all_pairs) * train_ratio)

        if split == 'train':
            self.pairs = all_pairs[:n_train]
        else:
            self.pairs = all_pairs[n_train:]

        print(f"  [{split}] {len(self.pairs)} pares")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path_a, path_b, path_mid, step = self.pairs[idx]
        img_a   = self._load(path_a)
        img_b   = self._load(path_b)
        img_mid = self._load(path_mid)
        return img_a, img_b, img_mid, step

    def _load(self, path):
        img = Image.open(path).convert('RGB').resize(
            (self.img_size, self.img_size), Image.BICUBIC)
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)


class HEDataModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def setup(self, stage=None):
        self.train_ds = HEInterpolationDataset(
            root_dir    = ROOT_DIR,
            pacientes   = PACIENTES,
            steps       = self.config['steps'],
            img_size    = self.config['img_size'],
            split       = 'train',
            train_ratio = self.config['train_split'],
            seed        = self.config['seed'],
        )
        self.val_ds = HEInterpolationDataset(
            root_dir    = ROOT_DIR,
            pacientes   = PACIENTES,
            steps       = self.config['steps'],
            img_size    = self.config['img_size'],
            split       = 'test',
            train_ratio = self.config['train_split'],
            seed        = self.config['seed'],
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size  = self.config['batch_size'],
            shuffle     = True,
            num_workers = self.config['num_workers'],
            pin_memory  = True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size  = self.config['batch_size'],
            shuffle     = False,
            num_workers = self.config['num_workers'],
            pin_memory  = True,
        )
