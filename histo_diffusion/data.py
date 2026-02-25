import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import lightning as L


class PairedPatchDataset(Dataset):
    def __init__(self, root, split):
        self.lr_dir = os.path.join(root, split, "LR")
        self.hr_dir = os.path.join(root, split, "HR")
        if not os.path.isdir(self.lr_dir) or not os.path.isdir(self.hr_dir):
            raise FileNotFoundError(f"Missing LR/HR folders in {root}/{split}")
        lr_files = sorted(os.listdir(self.lr_dir))
        hr_files = set(os.listdir(self.hr_dir))
        self.files = [f for f in lr_files if f in hr_files]

        self.to_tensor = T.ToTensor()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        lr_path = os.path.join(self.lr_dir, name)
        hr_path = os.path.join(self.hr_dir, name)
        lr = Image.open(lr_path).convert("RGB")
        hr = Image.open(hr_path).convert("RGB")
        lr = self.to_tensor(lr)
        hr = self.to_tensor(hr)
        return {"lr": lr, "hr": hr, "name": name}


class HistoSRDataModule(L.LightningDataModule):
    def __init__(self, root, batch_size=4, num_workers=4):
        super().__init__()
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        self.train_set = PairedPatchDataset(self.root, "train")
        self.val_set = PairedPatchDataset(self.root, "test")

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )