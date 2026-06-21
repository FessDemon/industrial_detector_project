#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import logging
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
from config import CONFIG
from dataset import IndustrialFeatureDataset
from train_video_baseline import train_video_ae, evaluate_video_baseline
from train_audio_baseline import train_audio_ae, evaluate_audio_baseline

logging.basicConfig(level=logging.INFO)

def main():
    # Подготовка нормализационных статистик
    train_ds = IndustrialFeatureDataset(CONFIG['paths']['features_dir'] + '/train', augment=False)
    norm_stats = {
        'vid_mean': train_ds.vid_mean,
        'vid_std': train_ds.vid_std,
        'aud_mean': train_ds.aud_mean,
        'aud_std': train_ds.aud_std
    }

    # Baseline 1: видео
    logging.info("=== Baseline 1: Видео-автоэнкодер ===")
    train_video_ae(CONFIG, norm_stats)
    video_metrics = evaluate_video_baseline(CONFIG, norm_stats)  # (auc, f1, fpr, threshold)

    # Baseline 2: аудио
    logging.info("=== Baseline 2: Аудио-автоэнкодер ===")
    train_audio_ae(CONFIG, norm_stats)
    audio_metrics = evaluate_audio_baseline(CONFIG, norm_stats)

    # Сохраняем метрики
    results = {
        "video_baseline": {
            "AUC": float(video_metrics[0]),
            "F1": float(video_metrics[1]),
            "FPR": float(video_metrics[2]),
            "Threshold": float(video_metrics[3])
        },
        "audio_baseline": {
            "AUC": float(audio_metrics[0]),
            "F1": float(audio_metrics[1]),
            "FPR": float(audio_metrics[2]),
            "Threshold": float(audio_metrics[3])
        }
    }
    with open("baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=4)
    logging.info("Метрики сохранены в baseline_metrics.json")

if __name__ == "__main__":
    main()