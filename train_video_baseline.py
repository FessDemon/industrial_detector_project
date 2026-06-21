#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import logging
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
from sklearn.metrics import roc_auc_score, f1_score

sys.path.append(str(Path(__file__).parent))
from config import CONFIG, DEVICE
from dataset import IndustrialFeatureDataset
from baseline_models import VideoAutoencoder
from utils import set_seed, seed_worker  

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_video_ae(cfg, norm_stats):
    logging.info("Запуск обучения видео-автоэнкодера (Baseline 1)")
    # Фиксация seed
    set_seed(cfg.get("seed", 42))   

    train_ds = IndustrialFeatureDataset(f"{cfg['paths']['features_dir']}/train", **norm_stats, augment=False)
    val_ds = IndustrialFeatureDataset(f"{cfg['paths']['features_dir']}/val", **norm_stats, augment=False)
    
    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, 
                              num_workers=2, pin_memory=True, worker_init_fn=seed_worker)  
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], num_workers=2, 
                            pin_memory=True, worker_init_fn=seed_worker)

    model = VideoAutoencoder(input_dim=768, latent_dim=cfg["model"]["latent_dim"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr_head"], weight_decay=cfg["training"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])
    scaler = GradScaler(enabled=cfg["training"]["mixed_precision"])

    best_loss = float('inf')
    patience = 0

    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        epoch_loss = 0.0
        for vid, _ in train_loader:
            vid = vid.to(DEVICE)
            optimizer.zero_grad()
            with autocast(enabled=cfg["training"]["mixed_precision"]):
                recon, _ = model(vid)
                loss = F.mse_loss(recon, vid)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()
        scheduler.step()
        avg_train = epoch_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for vid, _ in val_loader:
                vid = vid.to(DEVICE)
                recon, _ = model(vid)
                val_loss += F.mse_loss(recon, vid).item()
        avg_val = val_loss / len(val_loader)
        logging.info(f"Ep {epoch+1:02d} | TrLoss: {avg_train:.4f} | ValLoss: {avg_val:.4f}")

        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), cfg['paths']['models_dir'] + '/video_baseline_best.pth')
            patience = 0
        else:
            patience += 1
        if patience >= cfg["training"]["patience"]:
            logging.info("Early stopping")
            break
    return model

def evaluate_video_baseline(cfg, norm_stats):
    logging.info("Оценка видео-автоэнкодера (Baseline 1)")
    model = VideoAutoencoder(input_dim=768, latent_dim=cfg["model"]["latent_dim"]).to(DEVICE)
    model.load_state_dict(torch.load(cfg['paths']['models_dir'] + '/video_baseline_best.pth'))
    model.eval()

    normal_ds = IndustrialFeatureDataset(cfg['paths']['features_dir'] + '/test_normal', **norm_stats)
    anomaly_ds = IndustrialFeatureDataset(cfg['paths']['features_dir'] + '/test_anomaly', **norm_stats)
    normal_loader = DataLoader(normal_ds, batch_size=16, pin_memory=True, worker_init_fn=seed_worker)
    anomaly_loader = DataLoader(anomaly_ds, batch_size=16, pin_memory=True, worker_init_fn=seed_worker)

    scores = []
    labels = []
    with torch.no_grad():
        for vid, _ in normal_loader:
            vid = vid.to(DEVICE)
            recon, _ = model(vid)
            err = ((recon - vid) ** 2).mean(dim=1).cpu().numpy()
            scores.extend(err)
            labels.extend([0] * len(err))
        for vid, _ in anomaly_loader:
            vid = vid.to(DEVICE)
            recon, _ = model(vid)
            err = ((recon - vid) ** 2).mean(dim=1).cpu().numpy()
            scores.extend(err)
            labels.extend([1] * len(err))

    scores = np.array(scores)
    labels = np.array(labels)
    auc = roc_auc_score(labels, scores)
    normal_scores = scores[labels == 0]
    threshold = np.percentile(normal_scores, 95)
    f1 = f1_score(labels, (scores > threshold).astype(int))
    fpr = np.mean((scores[labels == 0] > threshold).astype(int))
    logging.info(f"Видео-базлайн: AUC={auc:.4f}, F1={f1:.4f}, FPR={fpr:.4f}, Threshold={threshold:.4f}")
    return auc, f1, fpr, threshold

if __name__ == "__main__":
    from config import CONFIG
    train_ds = IndustrialFeatureDataset(CONFIG['paths']['features_dir'] + '/train', augment=False)
    norm_stats = {
        'vid_mean': train_ds.vid_mean,
        'vid_std': train_ds.vid_std,
        'aud_mean': train_ds.aud_mean,
        'aud_std': train_ds.aud_std
    }
    set_seed(CONFIG.get("seed", 42))   
    train_video_ae(CONFIG, norm_stats)
    evaluate_video_baseline(CONFIG, norm_stats)