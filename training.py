#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.amp import autocast
from torch.utils.data import DataLoader

from config import CONFIG, DEVICE
from dataset import IndustrialFeatureDataset
from model import MultimodalFeatureAE, save_model_compatible
from utils import seed_worker, set_seed

IS_WINDOWS = sys.platform == "win32"

# Фиксация seed при импорте модуля
set_seed(CONFIG.get("seed", 42))


def compute_metrics(model, normal_loader, anomaly_loader, device, norm_stats=None):
    model.eval()
    scores = []
    labels = []
    with torch.no_grad():
        for vid, aud in normal_loader:
            vid, aud = vid.to(device), aud.to(device)
            recon, _ = model(vid, aud)
            target = torch.cat([vid, aud], dim=1)
            err = ((recon - target).abs()).mean(dim=1).cpu().numpy()
            scores.extend(err)
            labels.extend([0] * len(err))
        for vid, aud in anomaly_loader:
            vid, aud = vid.to(device), aud.to(device)
            recon, _ = model(vid, aud)
            target = torch.cat([vid, aud], dim=1)
            err = ((recon - target).abs()).mean(dim=1).cpu().numpy()
            scores.extend(err)
            labels.extend([1] * len(err))
    scores = np.array(scores)
    labels = np.array(labels)
    if len(np.unique(labels)) < 2:
        return 0.5, 0.0
    normal_scores = scores[labels == 0]
    thr = np.percentile(normal_scores, 95) if len(normal_scores) > 0 else 0.5
    auc = roc_auc_score(labels, scores)
    f1 = f1_score(labels, (scores > thr).astype(int))
    return auc, f1


def train_model(cfg, norm_stats):
    logging.info("Запуск обучения...")
    train_ds = IndustrialFeatureDataset(
        f"{cfg['paths']['features_dir']}/train", **norm_stats, augment=False
    )
    val_ds = IndustrialFeatureDataset(
        f"{cfg['paths']['features_dir']}/val", **norm_stats, augment=False
    )

    # Настройка DataLoader с учётом Windows
    if IS_WINDOWS:
        num_workers = 0
        persistent_workers = False
    else:
        num_workers = min(2, cfg["training"]["batch_size"] // 2)
        persistent_workers = True

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        num_workers=0,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    val_anomaly_path = cfg["paths"].get("val_anomaly_features")
    val_anomaly_loader = None
    if (
        val_anomaly_path
        and Path(val_anomaly_path).exists()
        and list(Path(val_anomaly_path).glob("*.pt"))
    ):
        anomaly_ds = IndustrialFeatureDataset(
            val_anomaly_path, **norm_stats, augment=False
        )
        val_anomaly_loader = DataLoader(
            anomaly_ds,
            batch_size=cfg["training"]["batch_size"],
            num_workers=0,
            pin_memory=True,
            worker_init_fn=seed_worker,
        )
        logging.info(f"Валидационные аномалии загружены из {val_anomaly_path}")
    else:
        logging.info(
            "Валидационные аномалии не найдены – метрики AUC/F1 не отслеживаются"
        )

    model = MultimodalFeatureAE(latent_dim=cfg["model"]["latent_dim"]).to(DEVICE)

    # Отключаем torch.compile для воспроизводимости
    # if not IS_WINDOWS and torch.__version__ >= "2.0":
    #     try:
    #         model = torch.compile(model)
    #         logging.info("torch.compile активирован")
    #     except Exception as e:
    #         logging.warning(f"torch.compile не удался: {e}. Работаем в обычном режиме.")
    # else:
    #     logging.info(f"torch.compile пропущен (причина: {'Windows' if IS_WINDOWS else 'старая версия PyTorch'})")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr_head"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs"]
    )

    if cfg["training"]["mixed_precision"]:
        scaler = torch.amp.GradScaler("cuda")
    else:
        scaler = None

    best_loss = float("inf")
    best_auc = 0.0
    best_f1 = 0.0
    patience = 0
    history = {"train": [], "val": [], "auc": [], "f1": []}
    margin = cfg["training"]["contrastive_margin"]

    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        epoch_loss = 0.0
        for vid, aud in train_loader:
            vid, aud = (
                vid.to(DEVICE, non_blocking=True),
                aud.to(DEVICE, non_blocking=True),
            )
            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=cfg["training"]["mixed_precision"]):
                recon, fused = model(vid, aud)
                target = torch.cat([vid, aud], dim=1)
                mae_loss = F.l1_loss(recon, target)
                if fused.shape[0] > 1:
                    dist = torch.pdist(fused, p=2)
                    contr_loss = torch.mean(F.relu(dist - margin))
                else:
                    contr_loss = torch.tensor(0.0, device=DEVICE)
                    loss = (
                        mae_loss  # + cfg["training"]["contrastive_weight"] * contr_loss
                    )

            if scaler is not None:
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        avg_train = epoch_loss / len(train_loader)
        history["train"].append(avg_train)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for vid, aud in val_loader:
                vid, aud = vid.to(DEVICE), aud.to(DEVICE)
                recon, _ = model(vid, aud)
                val_loss += F.l1_loss(recon, torch.cat([vid, aud], dim=1)).item()
        avg_val = val_loss / len(val_loader)
        history["val"].append(avg_val)

        auc_score, f1_score_val = 0.5, 0.0
        if val_anomaly_loader is not None:
            auc_score, f1_score_val = compute_metrics(
                model, val_loader, val_anomaly_loader, DEVICE
            )
            history["auc"].append(auc_score)
            history["f1"].append(f1_score_val)
            logging.info(
                f"Ep {epoch + 1:02d} | TrLoss: {avg_train:.4f} | ValLoss: {avg_val:.4f} | AUC: {auc_score:.4f} | F1: {f1_score_val:.4f}"
            )
        else:
            logging.info(
                f"Ep {epoch + 1:02d} | TrLoss: {avg_train:.4f} | ValLoss: {avg_val:.4f}"
            )

        save = False
        if val_anomaly_loader:
            if f1_score_val > best_f1:
                best_f1 = f1_score_val
                best_auc = auc_score
                save = True
                patience = 0
            else:
                patience += 1
        else:
            if avg_val < best_loss:
                best_loss = avg_val
                save = True
                patience = 0
            else:
                patience += 1

        if save:
            save_model_compatible(
                model,
                f"{cfg['paths']['models_dir']}/best_ae.pth",
                {
                    "epoch": epoch,
                    "val_loss": avg_val,
                    "auc": auc_score,
                    "f1": f1_score_val,
                    "norm_stats": norm_stats,
                },
            )
            logging.info("Лучшая модель сохранена")
        if patience >= cfg["training"]["patience"]:
            logging.info("Early stopping")
            break

    # Построение графиков
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train"], label="Train Loss")
    plt.plot(history["val"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MAE)")
    plt.legend()
    plt.grid(alpha=0.3)
    if history["auc"]:
        plt.subplot(1, 2, 2)
        plt.plot(history["auc"], label="AUC", color="green")
        plt.plot(history["f1"], label="F1", color="orange")
        plt.xlabel("Epoch")
        plt.ylabel("Metric")
        plt.legend()
        plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{cfg['paths']['logs_dir']}/training_curves.png", dpi=150)
    plt.show()
    logging.info(
        f"Обучение завершено. Лучший val_loss: {best_loss:.4f}, лучший AUC: {best_auc:.4f}, лучший F1: {best_f1:.4f}"
    )
    return model
