# -*- coding: utf-8 -*-
"""
Конфигурация приложения: пути, параметры модели, инференса и т.д.
"""

import os
from pathlib import Path
import torch

# Устройство для вычислений
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используется устройство: {DEVICE}")

# Корневая директория проекта
try:
    if '__file__' in globals():
        PROJECT_ROOT = Path(__file__).parent.parent
    else:
        PROJECT_ROOT = Path.cwd()
except NameError:
    PROJECT_ROOT = Path.cwd()

# Директории для моделей, логов и инцидентов
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs_detector"
INCIDENTS_DIR = LOGS_DIR / "incidents"

# Создаём директории
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)

# Основной конфиг
CONFIG = {
    "clip": {
        "duration": 5,          # длительность клипа в секундах
        "step": 2,              # шаг перекрытия в секундах (для файлов)
        "fps": 30,              # частота кадров по умолчанию
        "sample_rate": 16000,   # частота дискретизации аудио
        "vid_frames": 16,       # количество кадров, подаваемых в VideoMAE
        "vid_size": 224,        # размер кадра для модели
        "webcam_step": 3        # обрабатывать каждый N-й кадр с веб-камеры
    },
    "model": {
        "vid_backbone": "MCG-NJU/videomae-base",
        "aud_backbone": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "latent_dim": 128,
        "freeze_backbone": True
    },
    "inference": {
        "initial_percentile": 90,          # не используется, но оставлено
        "sliding_window_size": 100,        # размер буфера для обновления порога
        "quantile": 0.90,                  # квантиль для расчёта порога
        "update_every": 10,                # обновлять порог каждые N клипов
        "alpha": 0.3,                      # коэффициент плавного обновления (EMA)
        "consecutive_normal_limit": 30     # после N нормальных клипов понижаем порог
    }
}