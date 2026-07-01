#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path

import torch

BASE_DIR = Path.cwd()
LOG_DIR = BASE_DIR / "logs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# основная конфигурация
CONFIG = {
    "seed": 42,
    "paths": {
        "raw_train_vid": str(BASE_DIR / "data/raw/train/video"),
        "raw_train_aud": str(BASE_DIR / "data/raw/train/audio"),
        "raw_val_vid": str(BASE_DIR / "data/raw/val/video"),
        "raw_val_aud": str(BASE_DIR / "data/raw/val/audio"),
        "raw_test_normal_vid": str(BASE_DIR / "data/raw/test_normal/video"),
        "raw_test_normal_aud": str(BASE_DIR / "data/raw/test_normal/audio"),
        "raw_test_anomaly_vid": str(BASE_DIR / "data/raw/test_anomaly/video"),
        "raw_test_anomaly_aud": str(BASE_DIR / "data/raw/test_anomaly/audio"),
        "clips_dir": str(BASE_DIR / "data/clips"),
        "features_dir": str(BASE_DIR / "features"),
        "models_dir": str(BASE_DIR / "models"),
        "logs_dir": str(LOG_DIR),
        "metadata_dir": str(BASE_DIR / "data/metadata"),
        "val_anomaly_features": str(BASE_DIR / "features/val_anomaly")
        if False
        else None,
    },
    "clip": {
        "duration": 5,
        "step": 2,
        "fps": 30,
        "sample_rate": 16000,
        "vid_frames": 16,
        "vid_size": 224,
    },
    "model": {
        "vid_backbone": "MCG-NJU/videomae-base",
        "aud_backbone": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "latent_dim": 128,
        "freeze_backbone": True,
        "unfreeze_layers": 2,
    },
    "augmentation": {
        # Усиленные аугментации
        "vid_brightness": 0.30,  # было 0.15
        "vid_contrast": 0.30,  # было 0.15
        "vid_noise_sigma": 0.03,  # было 0.01
        "aud_noise_sigma": 0.01,  # было 0.005
        "aud_gain_range": (0.6, 1.4),  # было (0.8, 1.2)
        "aud_shift_ms": 150,  # было 100
        "prob_augment": 0.8,  # было 0.7
        "augment_count": 3,
    },
    "training": {
        "epochs": 30,
        "batch_size": 16,
        "lr_backbone": 1e-5,
        "lr_head": 2e-4,
        "weight_decay": 1e-4,
        "patience": 7,
        "mixed_precision": True,
        "contrastive_margin": 0.5,
        "contrastive_weight": 0.1,
    },
    "inference": {
        "ensemble_types": ["normal", "no_ppe", "smoking", "smoke", "fall", "fire"],
        "initial_percentile": 95,  # было 95 – понижен порог для повышения Recall
        "adaptive_alpha": 0.02,
        "sliding_window_size": 100,
        "quantile": 0.95,  # также понижен до 90%
        "update_every": 10,
    },
    "offline_fallback": True,
}

# Создание всех необходимых директорий
dirs_to_create = [
    "data/raw/train/video",
    "data/raw/train/audio",
    "data/raw/val/video",
    "data/raw/val/audio",
    "data/raw/test_normal/video",
    "data/raw/test_normal/audio",
    "data/raw/test_anomaly/video",
    "data/raw/test_anomaly/audio",
    "data/clips/train/video",
    "data/clips/train/audio",
    "data/clips/val/video",
    "data/clips/val/audio",
    "data/clips/test_normal/video",
    "data/clips/test_normal/audio",
    "data/clips/test_anomaly/video",
    "data/clips/test_anomaly/audio",
    "features/train",
    "features/val",
    "features/val_anomaly",
    "features/test_normal",
    "features/test_anomaly",
    "models",
    "logs",
    "data/metadata",
]
for d in dirs_to_create:
    (BASE_DIR / d).mkdir(parents=True, exist_ok=True)
