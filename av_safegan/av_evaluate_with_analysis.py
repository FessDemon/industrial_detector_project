#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
av_evaluate_with_analysis.py
Расширенная оценка модели AV-SafeGAN с анализом ошибок и визуализацией.
Выявляет конкретные файлы, которые модель плохо разделяет.
"""

import sys
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from pathlib import Path

# Добавляем корень проекта в путь
sys.path.append(str(Path(__file__).parent.parent))

from av_safegan.av_config import AV_CONFIG, TEST_NORMAL_CLIPS_VIDEO, TEST_NORMAL_CLIPS_AUDIO, \
    TEST_ANOMALY_CLIPS_VIDEO, TEST_ANOMALY_CLIPS_AUDIO, MODELS_DIR, LOGS_DIR, DEVICE
from av_safegan.av_model import AVSafeGAN
from av_safegan.av_dataset import AVNormalDataset   # предполагаем, что он уже возвращает имена


def get_file_names(dataset):
    """Возвращает список имён файлов (без расширения) из датасета."""
    if hasattr(dataset, 'video_paths'):
        return [p.stem for p in dataset.video_paths]
    else:
        # fallback: если датасет не содержит video_paths, попробуем получить имена через атрибут
        return [str(i) for i in range(len(dataset))]


def compute_errors(model, loader):
    """Вычисляет ошибки реконструкции для всех элементов загрузчика."""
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
    """Извлекает объединённые признаки (fused_features) для t-SNE."""
    model.eval()
    features = []
    with torch.no_grad():
        for batch in loader:
            video = batch["video"].to(DEVICE)
            audio = batch["audio"].to(DEVICE)
            video = video.permute(0, 2, 1, 3, 4)
            outputs = model(video, audio)
            fused = outputs["fused_features"].cpu().numpy()
            features.append(fused)
    if not features:
        return np.array([])
    return np.concatenate(features, axis=0)


def main():
    # Загрузка модели
    model_path = MODELS_DIR / "av_safegan_model.pth"
    if not model_path.exists():
        print(f"Модель не найдена: {model_path}")
        return

    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"Не удалось загрузить модель: {e}")
        return

    model = AVSafeGAN(AV_CONFIG)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    # Датасеты (должны возвращать имена файлов)
    normal_ds = AVNormalDataset(
        TEST_NORMAL_CLIPS_VIDEO, TEST_NORMAL_CLIPS_AUDIO,
        config=AV_CONFIG, augment=False
    )
    anomaly_ds = AVNormalDataset(
        TEST_ANOMALY_CLIPS_VIDEO, TEST_ANOMALY_CLIPS_AUDIO,
        config=AV_CONFIG, augment=False
    )

    # Получаем имена файлов (предполагаем, что в датасете есть атрибут video_paths)
    normal_names = [p.stem for p in normal_ds.video_paths]
    anomaly_names = [p.stem for p in anomaly_ds.video_paths]

    # Загрузчики (batch_size=1 для t‑SNE, но для ошибок можно и больше)
    normal_loader = DataLoader(normal_ds, batch_size=1, shuffle=False)
    anomaly_loader = DataLoader(anomaly_ds, batch_size=1, shuffle=False)

    print(f"Нормальных тестовых клипов: {len(normal_ds)}")
    print(f"Аномальных тестовых клипов: {len(anomaly_ds)}")

    # Ошибки реконструкции
    norm_err = compute_errors(model, normal_loader)
    anom_err = compute_errors(model, anomaly_loader)

    if len(norm_err) == 0 or len(anom_err) == 0:
        print("Недостаточно тестовых данных")
        return

    # Метрики и порог
    y_true = np.concatenate([np.zeros(len(norm_err)), np.ones(len(anom_err))])
    y_scores = np.concatenate([norm_err, anom_err])
    auc = roc_auc_score(y_true, y_scores)
    threshold = np.percentile(norm_err, 95)  # 95-й перцентиль нормальных ошибок
    y_pred = (y_scores > threshold).astype(int)
    f1 = f1_score(y_true, y_pred)
    fpr = np.mean(y_pred[:len(norm_err)])

    print("\n=== Метрики ===")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"Порог (95% нормальных): {threshold:.4f}")
    print(f"FPR: {fpr:.4f}")

    # === Анализ ошибок ===
    # Нормальные клипы, ошибочно классифицированные как аномалии (FP)
    fp_indices = np.where(y_pred[:len(norm_err)] == 1)[0]
    fp_files = [normal_names[i] for i in fp_indices]

    # Аномальные клипы, пропущенные (FN)
    fn_indices = np.where(y_pred[len(norm_err):] == 0)[0]
    fn_files = [anomaly_names[i] for i in fn_indices]

    print("\n=== Ошибки классификации ===")
    print(f"Ложные срабатывания (FP): {len(fp_files)}")
    for f in fp_files:
        print(f"  NORMAL файл (FP): {f}")
    print(f"\nПропуски (FN): {len(fn_files)}")
    for f in fn_files:
        print(f"  ANOMALY файл (FN): {f}")

    # Сохраняем имена проблемных файлов в текстовый файл
    report_path = LOGS_DIR / "av_error_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== ОТЧЁТ ОБ ОШИБКАХ КЛАССИФИКАЦИИ ===\n\n")
        f.write(f"ROC-AUC: {auc:.4f}\n")
        f.write(f"F1: {f1:.4f}\n")
        f.write(f"Порог: {threshold:.4f}\n\n")
        f.write(f"Ложные срабатывания (NORMAL клипы, предсказаны как ANOMALY):\n")
        for name in fp_files:
            f.write(f"  {name}\n")
        f.write(f"\nПропуски (ANOMALY клипы, предсказаны как NORMAL):\n")
        for name in fn_files:
            f.write(f"  {name}\n")
    print(f"\nОтчёт сохранён: {report_path}")

    # === t‑SNE визуализация с выделением ошибок ===
    # Извлекаем латентные признаки (первые 200 нормальных и 200 аномальных, чтобы t‑SNE не тормозил)
    n_norm = min(200, len(norm_err))
    n_anom = min(200, len(anom_err))

    # Для t‑SNE нужны признаки только для ограниченного количества точек, иначе будет долго
    # Загружаем признаки для первых n_norm нормальных и n_anom аномальных
    small_normal_loader = DataLoader(normal_ds, batch_size=1, shuffle=False)
    small_anomaly_loader = DataLoader(anomaly_ds, batch_size=1, shuffle=False)

    norm_feats = extract_latent_features(model, small_normal_loader)[:n_norm]
    anom_feats = extract_latent_features(model, small_anomaly_loader)[:n_anom]

    if len(norm_feats) > 0 and len(anom_feats) > 0:
        all_feats = np.vstack([norm_feats, anom_feats])
        labels = np.concatenate([np.zeros(n_norm), np.ones(n_anom)])

        # Индексы, соответствующие FP и FN среди выбранных точек
        # Сопоставляем исходные имена с индексами в выборке для t‑SNE
        # Для простоты: создадим списки истинных меток для каждого из первых n_norm нормальных и n_anom аномальных
        true_labels = [0] * n_norm + [1] * n_anom
        pred_labels = [1 if i in fp_indices[:n_norm] else 0 for i in range(n_norm)] + \
                      [0 if (i + len(norm_err)) in fn_indices else 1 for i in range(n_anom)]

        # Определяем типы точек для раскраски
        point_types = []
        for i in range(len(true_labels)):
            if true_labels[i] == 0 and pred_labels[i] == 1:
                point_types.append("FP")
            elif true_labels[i] == 1 and pred_labels[i] == 0:
                point_types.append("FN")
            elif true_labels[i] == 0 and pred_labels[i] == 0:
                point_types.append("TN")
            else:
                point_types.append("TP")

        print("\nВыполняется t-SNE (может занять время)...")
        tsne = TSNE(n_components=2, perplexity=min(30, all_feats.shape[0] // 3), random_state=42)
        embed = tsne.fit_transform(all_feats)

        plt.figure(figsize=(12, 10))

        # Определяем цвета и маркеры
        colors = {
            "TN": "green",
            "TP": "red",
            "FP": "orange",
            "FN": "blue"
        }
        markers = {
            "TN": "o",
            "TP": "o",
            "FP": "^",
            "FN": "s"
        }
        for pt_type in ["TN", "TP", "FP", "FN"]:
            idx = [i for i, t in enumerate(point_types) if t == pt_type]
            if idx:
                plt.scatter(embed[idx, 0], embed[idx, 1],
                            c=colors[pt_type], marker=markers[pt_type],
                            alpha=0.7, label=pt_type, s=50)

        plt.title(f"t-SNE проекция латентного пространства AV-SafeGAN\nAUC={auc:.3f}, F1={f1:.3f}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(LOGS_DIR / "av_tsne_with_errors.png", dpi=150)
        plt.close()
        print(f"t-SNE график с выделением ошибок сохранён: {LOGS_DIR / 'av_tsne_with_errors.png'}")

        # Сохраняем также обычный t‑SNE без выделения (для сравнения)
        plt.figure(figsize=(10, 8))
        plt.scatter(embed[labels==0, 0], embed[labels==0, 1], c='green', alpha=0.5, label='Normal')
        plt.scatter(embed[labels==1, 0], embed[labels==1, 1], c='red', alpha=0.5, label='Anomaly')
        plt.title(f"t-SNE of AV-SafeGAN features (AUC={auc:.3f})")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(LOGS_DIR / "av_tsne.png", dpi=150)
        plt.close()
    else:
        print("Недостаточно данных для t-SNE")

    # === Альтернативный подход: гистограмма ошибок с аннотациями ===
    plt.figure(figsize=(10, 6))
    plt.hist(norm_err, bins=30, alpha=0.7, label='Normal', color='green')
    plt.hist(anom_err, bins=30, alpha=0.7, label='Anomaly', color='red')
    plt.axvline(threshold, color='blue', linestyle='--', label=f'Threshold = {threshold:.3f}')
    plt.xlabel('Reconstruction Error')
    plt.ylabel('Frequency')
    plt.title('Distribution of Reconstruction Errors')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(LOGS_DIR / "av_error_hist.png", dpi=150)
    plt.close()

    # Сохраняем метрики в JSON
    metrics = {
        "ROC-AUC": float(auc),
        "F1-Score": float(f1),
        "Threshold": float(threshold),
        "FPR": float(fpr),
        "FP_count": len(fp_files),
        "FN_count": len(fn_files),
        "FP_files": fp_files,
        "FN_files": fn_files
    }
    with open(LOGS_DIR / "av_eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nАнализ завершён. Результаты сохранены в папке logs/")


if __name__ == "__main__":
    main()