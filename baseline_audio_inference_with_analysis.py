#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
baseline_audio_inference_with_analysis.py
Оценка аудио-автоэнкодера (Baseline 2) на тестовых данных с анализом ошибок (FP/FN),
построением t-SNE с выделением проблемных точек и сохранением отчётов.
Аналог inference_with_analysis.py для мультимодальной модели.
"""

import sys
import json
import logging
from pathlib import Path
from collections import deque
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, f1_score

# Добавляем корень проекта в путь
sys.path.append(str(Path(__file__).parent))

from config import CONFIG, DEVICE
from dataset import IndustrialFeatureDataset
from baseline_models import AudioAutoencoder

# Флаг для Windows (triton не поддерживается)
IS_WINDOWS = sys.platform == 'win32'

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class ThresholdEnsemble:
    """
    Ансамбль порогов: для каждого типа инцидента свой множитель.
    В базлайне используется только один порог, но оставлено для совместимости.
    """
    def __init__(self, types, base_thr):
        self.base = base_thr
        multipliers = {"normal": 1.0}
        self.thresholds = {t: base_thr * multipliers.get(t, 1.3) for t in types}
        logging.info(f"Пороги: { {t: f'{v:.4f}' for t,v in self.thresholds.items()} }")

    def get_alert(self, score, hint="normal"):
        return score > self.thresholds.get(hint, self.base * 1.3)


def evaluate_baseline_audio(cfg, norm_stats):
    """
    Оценивает аудио-автоэнкодер (Baseline 2) на тестовых данных.
    Вычисляет порог, метрики (AUC, F1, FPR), строит t-SNE с выделением ошибок,
    сохраняет отчёты и JSON с метриками.
    """
    from utils import set_seed
    set_seed(cfg.get("seed", 42))
    
    logging.info("Оценка аудио-автоэнкодера (Baseline 2) + анализ ошибок...")

    # Пути к данным
    test_normal_dir = Path(cfg["paths"]["features_dir"]) / "test_normal"
    test_anomaly_dir = Path(cfg["paths"]["features_dir"]) / "test_anomaly"

    if not test_normal_dir.exists() or not test_anomaly_dir.exists():
        logging.error(f"Тестовые папки не найдены: {test_normal_dir} или {test_anomaly_dir}")
        return 1.0, None

    # Загрузка модели
    model_path = Path(cfg["paths"]["models_dir"]) / "audio_baseline_best.pth"
    if not model_path.exists():
        logging.error(f"Модель не найдена: {model_path}")
        return 1.0, None

    model = AudioAutoencoder(input_dim=768, latent_dim=cfg["model"]["latent_dim"]).to(DEVICE)
    try:
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        logging.info("Модель аудио-базлайна загружена")
    except Exception as e:
        logging.error(f"Не удалось загрузить модель: {e}")
        return 1.0, None

    model.eval()
    if not IS_WINDOWS and torch.__version__ >= "2.0":
        try:
            model = torch.compile(model)
            logging.info("torch.compile активирован для аудио-базлайна")
        except Exception as e:
            logging.warning(f"torch.compile не удался: {e}")
    else:
        logging.info(f"torch.compile пропущен (причина: {'Windows' if IS_WINDOWS else 'старая версия PyTorch'})")

    # Функция для получения ошибок, латентных векторов и имён файлов
    def get_errors_latents_names(split_path, max_samples=None):
        ds = IndustrialFeatureDataset(split_path, **norm_stats, augment=False)
        loader = DataLoader(ds, batch_size=16, pin_memory=True)

        errors = []
        latents = []
        file_names = [Path(f).stem for f in ds.files]

        count = 0
        with torch.no_grad():
            for vid, aud in loader:
                if max_samples and count >= max_samples:
                    break
                aud = aud.to(DEVICE)
                recon, z = model(aud)               # z – латентный вектор
                err = ((recon - aud) ** 2).mean(dim=1).cpu().numpy()
                errors.extend(err)
                latents.extend(z.cpu().numpy())
                count += len(aud)
                if max_samples and count >= max_samples:
                    break

        if max_samples:
            errors = errors[:max_samples]
            latents = latents[:max_samples]
            file_names = file_names[:max_samples]

        return np.array(errors), np.array(latents), file_names

    # Получаем данные для нормальных и аномальных клипов
    logging.info("Загрузка нормальных тестовых данных...")
    norm_err, norm_latents, norm_names = get_errors_latents_names(str(test_normal_dir))
    logging.info("Загрузка аномальных тестовых данных...")
    anom_err, anom_latents, anom_names = get_errors_latents_names(str(test_anomaly_dir))

    if len(norm_err) == 0 or len(anom_err) == 0:
        logging.error("Недостаточно тестовых данных")
        return 1.0, None

    # Метрики и порог
    y_true = np.concatenate([np.zeros(len(norm_err)), np.ones(len(anom_err))])
    scores = np.concatenate([norm_err, anom_err])
    auc = roc_auc_score(y_true, scores)
    threshold = float(np.percentile(norm_err, 95))  # 95-й перцентиль нормальных ошибок
    y_pred = (scores > threshold).astype(int)
    f1 = f1_score(y_true, y_pred)
    fpr = np.mean(y_pred[:len(norm_err)])

    logging.info(f"Метрики: AUC={auc:.4f} | F1={f1:.4f} | Threshold={threshold:.4f} | FPR={fpr:.4f}")

    # Анализ ошибок
    fp_indices = np.where(y_pred[:len(norm_err)] == 1)[0]
    fn_indices = np.where(y_pred[len(norm_err):] == 0)[0]
    fp_files = [norm_names[i] for i in fp_indices]
    fn_files = [anom_names[i] for i in fn_indices]

    print("\n=== Анализ ошибок классификации (аудио-базлайн) ===")
    print(f"Ложные срабатывания (FP): {len(fp_files)}")
    for f in fp_files:
        print(f"  NORMAL -> ANOMALY: {f}")
    print(f"\nПропуски (FN): {len(fn_files)}")
    for f in fn_files:
        print(f"  ANOMALY -> NORMAL: {f}")

    # Сохраняем отчёт об ошибках
    logs_dir = Path(cfg["paths"]["logs_dir"])
    report_path = logs_dir / "audio_baseline_classification_errors.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== ОТЧЁТ ОБ ОШИБКАХ КЛАССИФИКАЦИИ (аудио-базлайн) ===\n\n")
        f.write(f"ROC-AUC: {auc:.4f}\n")
        f.write(f"F1: {f1:.4f}\n")
        f.write(f"Threshold: {threshold:.4f}\n")
        f.write(f"FPR: {fpr:.4f}\n\n")
        f.write(f"Ложные срабатывания (NORMAL -> ANOMALY):\n")
        for name in fp_files:
            f.write(f"  {name}\n")
        f.write(f"\nПропуски (ANOMALY -> NORMAL):\n")
        for name in fn_files:
            f.write(f"  {name}\n")
    logging.info(f"Отчёт об ошибках сохранён в {report_path}")

    # Визуализация t-SNE с выделением ошибок
    try:
        n_norm = len(norm_latents)
        n_anom = len(anom_latents)
        if n_norm > 0 and n_anom > 0:
            vis = np.vstack([norm_latents, anom_latents])
            labels = np.concatenate([np.zeros(n_norm), np.ones(n_anom)])

            # Определяем типы точек для раскраски
            point_types = []
            for i in range(len(labels)):
                if i < n_norm:
                    if y_pred[i] == 1:
                        point_types.append("FP")
                    else:
                        point_types.append("TN")
                else:
                    if y_pred[i] == 1:
                        point_types.append("TP")
                    else:
                        point_types.append("FN")

            logging.info("Выполняется t-SNE (может занять некоторое время)...")
            tsne = TSNE(n_components=2, perplexity=min(30, len(vis)//3), random_state=42)
            embed = tsne.fit_transform(vis)

            plt.figure(figsize=(12, 10))
            colors = {"TN": "green", "TP": "red", "FP": "orange", "FN": "blue"}
            markers = {"TN": "o", "TP": "o", "FP": "^", "FN": "s"}
            for pt_type in ["TN", "TP", "FP", "FN"]:
                idx = [i for i, t in enumerate(point_types) if t == pt_type]
                if idx:
                    plt.scatter(embed[idx, 0], embed[idx, 1],
                                c=colors[pt_type], marker=markers[pt_type],
                                alpha=0.7, label=pt_type, s=50)
            plt.title(f"t-SNE латентного пространства аудио-базлайна | AUC={auc:.3f} | F1={f1:.3f}")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.savefig(logs_dir / "audio_baseline_tsne_with_errors.png", dpi=150)
            plt.close()
            logging.info(f"t-SNE с выделением ошибок сохранён в {logs_dir / 'audio_baseline_tsne_with_errors.png'}")

            # Обычный t-SNE для сравнения
            plt.figure(figsize=(10, 8))
            plt.scatter(embed[labels==0, 0], embed[labels==0, 1], c='green', alpha=0.7, label='Normal')
            plt.scatter(embed[labels==1, 0], embed[labels==1, 1], c='red', alpha=0.7, label='Anomaly')
            plt.title(f"t-SNE аудио-базлайна | AUC={auc:.3f}")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.savefig(logs_dir / "audio_baseline_tsne.png", dpi=150)
            plt.close()

        # Гистограмма ошибок (всегда рисуем)
        plt.figure(figsize=(8,4))
        if len(norm_err):
            plt.hist(norm_err, bins=30, alpha=0.7, label='Normal', color='green')
        if len(anom_err):
            plt.hist(anom_err, bins=30, alpha=0.7, label='Anomaly', color='red')
        plt.axvline(threshold, color='blue', linestyle='--', label=f'Threshold = {threshold:.3f}')
        plt.xlabel('Reconstruction Error (MSE)')
        plt.ylabel('Frequency')
        plt.title('Аудио-базлайн – Distribution of Errors')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(logs_dir / "audio_baseline_error_hist.png", dpi=150)
        plt.close()
        logging.info(f"Гистограмма ошибок сохранена в {logs_dir / 'audio_baseline_error_hist.png'}")

    except Exception as e:
        logging.warning(f"Ошибка визуализации: {e}")

    # Сохраняем метрики и списки FP/FN в JSON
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
    with open(logs_dir / "audio_baseline_eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logging.info("Анализ аудио-базлайна завершён. Результаты сохранены в папке logs/")
    return threshold, None


if __name__ == "__main__":
    from utils import set_seed   
    set_seed(CONFIG.get("seed", 42))
    
    # Если запускаем как скрипт, выполняем оценку
    # Загружаем нормализационные статистики из тренировочных данных
    train_ds = IndustrialFeatureDataset(CONFIG["paths"]["features_dir"] + "/train", augment=False)
    norm_stats = {
        "vid_mean": train_ds.vid_mean,
        "vid_std": train_ds.vid_std,
        "aud_mean": train_ds.aud_mean,
        "aud_std": train_ds.aud_std
    }
    threshold, _ = evaluate_baseline_audio(CONFIG, norm_stats)
    print(f"\nПорог аномалии аудио-базлайна: {threshold:.4f}")