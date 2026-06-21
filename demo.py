#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
from pathlib import Path
import numpy as np
import torch
from config import CONFIG

def generate_demo_features():
    """Генерирует синтетические признаки для демонстрации (случайные векторы)."""
    np.random.seed(42)
    torch.manual_seed(42)
    for split, n_norm, n_anom in [("train",200,0), ("val",50,0), ("test_normal",50,0), ("test_anomaly",0,30)]:
        out_dir = Path(CONFIG["paths"]["features_dir"]) / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_norm):
            torch.save({"vid": torch.randn(768)*0.3+1.0, "aud": torch.randn(768)*0.3+0.8, "name": f"n_{i}"}, out_dir / f"n_{i:04d}.pt")
        for i in range(n_anom):
            torch.save({"vid": torch.randn(768)*1.5+2.0, "aud": torch.randn(768)*1.5+3.0, "name": f"a_{i}"}, out_dir / f"a_{i:04d}.pt")
        logging.info(f"{split}: {n_norm+n_anom} демо-фичей")