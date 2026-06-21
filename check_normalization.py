#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Скрипт для проверки нормализации признаков и анализа ошибок модели.
Использование: python check_normalization.py
"""

import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Добавьте путь к модулям проекта при необходимости
sys.path.insert(0, str(Path(__file__).parent / "industrial_detector"))

# Импорт модулей проекта
from model import MultimodalFeatureAE, strip_compile_prefix
from dataset import IndustrialFeatureDataset

# Конфигурация
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = Path("models/best_ae.pth")
FEATURES_DIR = Path("features")

def load_model_and_stats():
    """Загружает модель и статистики нормализации из чекпоинта."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")
    
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    
    # Загрузка модели
    model = MultimodalFeatureAE(latent_dim=128).to(DEVICE)
    model.load_state_dict(strip_compile_prefix(checkpoint["state"]), strict=True)
    model.eval()
    
    # Извлечение статистик нормализации
    if "meta" in checkpoint and "norm_stats" in checkpoint["meta"]:
        norm_stats = checkpoint["meta"]["norm_stats"]
        print("Статистики нормализации загружены из чекпоинта.")
    else:
        print("Статистики нормализации в чекпоинте не найдены!")
        norm_stats = None
    return model, norm_stats

def compute_raw_stats(feature_dir, max_files=200):
    """Вычисляет среднее и стандартное отклонение признаков (видео, аудио) до нормализации."""
    files = sorted(Path(feature_dir).glob("*.pt"))[:max_files]
    if not files:
        print(f"Нет файлов в {feature_dir}")
        return None, None
    
    vid_all = []
    aud_all = []
    for f in files:
        data = torch.load(f, map_location="cpu")
        vid_all.append(data["vid"])
        aud_all.append(data["aud"])
    
    vid_stack = torch.stack(vid_all)  # (N, 768)
    aud_stack = torch.stack(aud_all)
    
    vid_mean = vid_stack.mean(0)
    vid_std = vid_stack.std(0)
    aud_mean = aud_stack.mean(0)
    aud_std = aud_stack.std(0)
    
    return vid_mean, vid_std, aud_mean, aud_std

def compute_scores(dataset, model):
    """Вычисляет ошибки реконструкции MSE для датасета."""
    scores = []
    for i in range(len(dataset)):
        vid, aud = dataset[i]
        vid = vid.unsqueeze(0).to(DEVICE)
        aud = aud.unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            recon, _ = model(vid, aud)
            target = torch.cat([vid, aud], dim=1)
            mse = ((recon - target) ** 2).mean().item()
        scores.append(mse)
    return np.array(scores)

def main():
    print("=" * 60)
    print("ПРОВЕРКА НОРМАЛИЗАЦИИ И АНАЛИЗ МОДЕЛИ")
    print("=" * 60)
    
    # 1. Загрузка модели и статистик
    model, norm_stats = load_model_and_stats()
    
    # 2. Проверка статистик на тренировочных данных (если есть)
    train_dir = FEATURES_DIR / "train"
    if train_dir.exists():
        print("\n--- Статистики тренировочных признаков (до нормализации) ---")
        train_vid_mean, train_vid_std, train_aud_mean, train_aud_std = compute_raw_stats(train_dir)
        if train_vid_mean is not None:
            print(f"Видео: среднее = {train_vid_mean.mean().item():.4f} ± {train_vid_std.mean().item():.4f} (по всем размерностям)")
            print(f"Аудио: среднее = {train_aud_mean.mean().item():.4f} ± {train_aud_std.mean().item():.4f} (по всем размерностям)")
            
            if norm_stats is not None:
                print("\n--- Статистики, сохранённые в модели ---")
                print(f"Видео: среднее = {norm_stats['vid_mean'].mean().item():.4f}, std = {norm_stats['vid_std'].mean().item():.4f}")
                print(f"Аудио: среднее = {norm_stats['aud_mean'].mean().item():.4f}, std = {norm_stats['aud_std'].mean().item():.4f}")
                
                # Проверка соответствия
                diff_vid_mean = (train_vid_mean - norm_stats['vid_mean']).abs().max().item()
                diff_vid_std = (train_vid_std - norm_stats['vid_std']).abs().max().item()
                print(f"\nМакс. разница для видео: mean={diff_vid_mean:.6f}, std={diff_vid_std:.6f}")
                if diff_vid_mean < 0.01 and diff_vid_std < 0.01:
                    print("Статистики совпадают с тренировочными данными.")
                else:
                    print("Статистики отличаются! Возможно, нормализация применяется неверно.")
    else:
        print(f"Директория {train_dir} не найдена.")
    
    # 3. Проверка нормализации на тестовых данных (если есть)
    test_norm_dir = FEATURES_DIR / "test_normal"
    if test_norm_dir.exists() and norm_stats is not None:
        print("\n--- Проверка нормализации на тестовых нормальных данных ---")
        ds_test_norm = IndustrialFeatureDataset(
            test_norm_dir,
            vid_mean=norm_stats['vid_mean'],
            vid_std=norm_stats['vid_std'],
            aud_mean=norm_stats['aud_mean'],
            aud_std=norm_stats['aud_std']
        )
        # Вычисляем средние и std после нормализации
        vid_norm_all = []
        aud_norm_all = []
        for i in range(min(200, len(ds_test_norm))):
            vid, aud = ds_test_norm[i]
            vid_norm_all.append(vid)
            aud_norm_all.append(aud)
        vid_norm_stack = torch.stack(vid_norm_all)
        aud_norm_stack = torch.stack(aud_norm_all)
        
        print(f"После нормализации (должны быть ~0 и ~1):")
        print(f"Видео: среднее = {vid_norm_stack.mean().item():.4f}, std = {vid_norm_stack.std().item():.4f}")
        print(f"Аудио: среднее = {aud_norm_stack.mean().item():.4f}, std = {aud_norm_stack.std().item():.4f}")
        
        if abs(vid_norm_stack.mean().item()) < 0.1 and abs(vid_norm_stack.std().item() - 1.0) < 0.1:
            print("Нормализация на тестовых данных выполнена корректно.")
        else:
            print("Нормализация даёт значения далёкие от (0,1) – проверьте статистики.")
    
    # 4. Вычисление ошибок и построение гистограмм
    if norm_stats is not None:
        print("\n--- Вычисление ошибок реконструкции ---")
        test_norm_dir = FEATURES_DIR / "test_normal"
        test_anom_dir = FEATURES_DIR / "test_anomaly"
        
        if test_norm_dir.exists() and test_anom_dir.exists():
            ds_norm = IndustrialFeatureDataset(test_norm_dir, **norm_stats)
            ds_anom = IndustrialFeatureDataset(test_anom_dir, **norm_stats)
            
            print(f"Нормальных тестовых клипов: {len(ds_norm)}")
            print(f"Аномальных тестовых клипов: {len(ds_anom)}")
            
            scores_norm = compute_scores(ds_norm, model)
            scores_anom = compute_scores(ds_anom, model)
            
            # Статистики ошибок
            print(f"\nОшибки нормальных клипов: mean={scores_norm.mean():.4f}, std={scores_norm.std():.4f}")
            print(f"Ошибки аномальных клипов: mean={scores_anom.mean():.4f}, std={scores_anom.std():.4f}")
            
            # Порог (95-й перцентиль нормальных)
            threshold = np.percentile(scores_norm, 95)
            print(f"95-й перцентиль нормальных ошибок (порог): {threshold:.4f}")
            
            # Простой расчёт F1 при этом пороге
            y_true = np.array([0]*len(scores_norm) + [1]*len(scores_anom))
            y_pred = np.concatenate([scores_norm > threshold, scores_anom > threshold])
            tp = np.sum((y_true == 1) & (y_pred == 1))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            fn = np.sum((y_true == 1) & (y_pred == 0))
            precision = tp / (tp + fp) if (tp+fp) > 0 else 0
            recall = tp / (tp + fn) if (tp+fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision+recall) > 0 else 0
            print(f"Точность (Precision): {precision:.4f}, Полнота (Recall): {recall:.4f}, F1: {f1:.4f}")
            
            # Построение гистограмм
            plt.figure(figsize=(12,5))
            plt.hist(scores_norm, bins=30, alpha=0.7, label='Normal', color='green', density=True)
            plt.hist(scores_anom, bins=30, alpha=0.7, label='Anomaly', color='red', density=True)
            plt.axvline(threshold, color='blue', linestyle='--', label=f'Threshold (95th percentile) = {threshold:.2f}')
            plt.xlabel('Reconstruction Error (MSE)')
            plt.ylabel('Density')
            plt.title('Distribution of Reconstruction Errors')
            plt.legend()
            plt.grid(alpha=0.3)
            # Сохраняем в файл в папку logs
            logs_dir = Path("industrial_detector/logs")
            logs_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(logs_dir / "manual_error_hist.png", dpi=150)
            plt.show()
            print(f"\nГистограмма сохранена: {logs_dir / 'manual_error_hist.png'}")
        else:
            print("Не найдены тестовые папки test_normal или test_anomaly.")
    else:
        print("Невозможно провести анализ – нет статистик нормализации.")

if __name__ == "__main__":
    main()