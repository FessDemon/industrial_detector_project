#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
av_evaluate.py
Оценка качества AV-SafeGAN на тестовых нормальных и аномальных клипах.
Вычисляет AUC, F1, порог, строит гистограмму ошибок и t-SNE.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

from av_config import AV_CONFIG, TEST_NORMAL_CLIPS_VIDEO, TEST_NORMAL_CLIPS_AUDIO, \
    TEST_ANOMALY_CLIPS_VIDEO, TEST_ANOMALY_CLIPS_AUDIO, MODELS_DIR, LOGS_DIR, DEVICE
from av_dataset import AVNormalDataset
from av_model import AVSafeGAN


def get_errors(model, loader):
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in loader:
            video = batch["video"].to(DEVICE)
            audio = batch["audio"].to(DEVICE)
            video = video.permute(0, 2, 1, 3, 4)
            score, _, _ = model.compute_anomaly_score(video, audio)
            errors.append(score)
    return np.array(errors)


def extract_latent_features(model, loader):
    model.eval()
    feats = []
    with torch.no_grad():
        for batch in loader:
            video = batch["video"].to(DEVICE)
            audio = batch["audio"].to(DEVICE)
            video = video.permute(0, 2, 1, 3, 4)
            outputs = model(video, audio)
            feats.append(outputs["fused_features"].cpu().numpy())
    if not feats:
        return np.array([])
    return np.concatenate(feats, axis=0)


def main():
    # Загрузка модели
    model_path = MODELS_DIR / "av_safegan_model.pth"
    if not model_path.exists():
        print(f"Модель не найдена: {model_path}")
        return
    checkpoint = torch.load(model_path, map_location="cpu")
    model = AVSafeGAN(AV_CONFIG)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    # Датасеты
    normal_ds = AVNormalDataset(TEST_NORMAL_CLIPS_VIDEO, TEST_NORMAL_CLIPS_AUDIO, AV_CONFIG, augment=False)
    anomaly_ds = AVNormalDataset(TEST_ANOMALY_CLIPS_VIDEO, TEST_ANOMALY_CLIPS_AUDIO, AV_CONFIG, augment=False)

    normal_loader = DataLoader(normal_ds, batch_size=1, shuffle=False)
    anomaly_loader = DataLoader(anomaly_ds, batch_size=1, shuffle=False)

    print(f"Тестовых нормальных клипов: {len(normal_ds)}, аномальных: {len(anomaly_ds)}")

    # Ошибки
    norm_err = get_errors(model, normal_loader)
    anom_err = get_errors(model, anomaly_loader)
    if len(norm_err) == 0 or len(anom_err) == 0:
        print("Недостаточно тестовых данных")
        return

    y_true = np.concatenate([np.zeros(len(norm_err)), np.ones(len(anom_err))])
    scores = np.concatenate([norm_err, anom_err])
    auc = roc_auc_score(y_true, scores)
    threshold = np.percentile(norm_err, 95)
    y_pred = (scores > threshold).astype(int)
    f1 = f1_score(y_true, y_pred)
    fpr = np.mean(y_pred[:len(norm_err)])

    print("\n=== Оценка AV-SafeGAN ===")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"F1-мера: {f1:.4f}")
    print(f"Порог (95%): {threshold:.4f}")
    print(f"FPR: {fpr:.4f}")

    # Сохранение метрик
    metrics = {"ROC-AUC": auc, "F1-Score": f1, "Threshold": threshold, "FPR": fpr}
    (LOGS_DIR / "av_eval_metrics.json").write_text(json.dumps(metrics, indent=2))

    # Гистограмма
    plt.figure(figsize=(10,6))
    plt.hist(norm_err, bins=30, alpha=0.7, label="Normal", color="green")
    plt.hist(anom_err, bins=30, alpha=0.7, label="Anomaly", color="red")
    plt.axvline(threshold, color="blue", linestyle="--", label=f"Threshold = {threshold:.3f}")
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Frequency")
    plt.title("AV-SafeGAN – Distribution of Errors")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(LOGS_DIR / "av_error_hist.png", dpi=150)
    plt.close()

    # t-SNE (если достаточно данных)
    if len(norm_err) > 10 and len(anom_err) > 10:
        norm_feats = extract_latent_features(model, normal_loader)[:200]
        anom_feats = extract_latent_features(model, anomaly_loader)[:200]
        if len(norm_feats) > 0 and len(anom_feats) > 0:
            feats = np.vstack([norm_feats, anom_feats])
            labels = np.concatenate([np.zeros(len(norm_feats)), np.ones(len(anom_feats))])
            tsne = TSNE(n_components=2, perplexity=min(30, len(feats)//3), random_state=42)
            embed = tsne.fit_transform(feats)
            plt.figure(figsize=(10,8))
            plt.scatter(embed[labels==0,0], embed[labels==0,1], c="green", alpha=0.7, label="Normal")
            plt.scatter(embed[labels==1,0], embed[labels==1,1], c="red", alpha=0.7, label="Anomaly")
            plt.title(f"t-SNE of AV-SafeGAN features (AUC={auc:.3f})")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.savefig(LOGS_DIR / "av_tsne.png", dpi=150)
            plt.close()

    print("Графики сохранены в logs/")


if __name__ == "__main__":
    main()