#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import torch
from torch.utils.data import Dataset

class IndustrialFeatureDataset(Dataset):
    """Датасет, загружающий предварительно извлечённые признаки и нормализующий их."""
    def __init__(self, feature_dir, vid_mean=None, vid_std=None, aud_mean=None, aud_std=None, augment=False):
        self.files = sorted(Path(feature_dir).glob("*.pt"))
        self.augment = augment
        if vid_mean is None and self.files:
            samples = [torch.load(f, map_location="cpu") for f in self.files[:200]]
            self.vid_mean = torch.stack([s["vid"] for s in samples]).mean(0)
            self.vid_std = torch.stack([s["vid"] for s in samples]).std(0) + 1e-6
            self.aud_mean = torch.stack([s["aud"] for s in samples]).mean(0)
            self.aud_std = torch.stack([s["aud"] for s in samples]).std(0) + 1e-6
        else:
            self.vid_mean, self.vid_std = vid_mean, vid_std
            self.aud_mean, self.aud_std = aud_mean, aud_std

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = torch.load(self.files[idx], map_location="cpu")
        vid = (data["vid"] - self.vid_mean) / self.vid_std
        aud = (data["aud"] - self.aud_mean) / self.aud_std
        return vid, aud