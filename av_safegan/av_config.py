#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
av_config.py
Конфигурационный файл для модели AV-SafeGAN.
Содержит гиперпараметры, пути к данным, параметры обработки.
"""

from pathlib import Path

import torch

# Базовые пути (корень проекта – на два уровня выше, если файл лежит в подпапке)
# Предполагается, что av_config.py лежит в av_safegan/ внутри industrial_detector
PROJECT_ROOT = Path(__file__).parent.parent

# Пути к данным (используем те же, что и в мультимодальной модели)
DATA_RAW = PROJECT_ROOT / "data/raw"
DATA_CLIPS = PROJECT_ROOT / "data/clips"

# Пути для тренировочных, валидационных и тестовых клипов (используем те же, что и в мультимодальной модели)
TRAIN_CLIPS_VIDEO = DATA_CLIPS / "train/video"
TRAIN_CLIPS_AUDIO = DATA_CLIPS / "train/audio"
VAL_CLIPS_VIDEO = DATA_CLIPS / "val/video"
VAL_CLIPS_AUDIO = DATA_CLIPS / "val/audio"
TEST_NORMAL_CLIPS_VIDEO = DATA_CLIPS / "test_normal/video"
TEST_NORMAL_CLIPS_AUDIO = DATA_CLIPS / "test_normal/audio"
TEST_ANOMALY_CLIPS_VIDEO = DATA_CLIPS / "test_anomaly/video"
TEST_ANOMALY_CLIPS_AUDIO = DATA_CLIPS / "test_anomaly/audio"

# Папки для сохранения модели и логов
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Устройство
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Гиперпараметры модели AV-SafeGAN
AV_CONFIG = {
    "video_seq_len": 32,  # количество кадров в видеопоследовательности
    "video_height": 224,
    "video_width": 224,
    "video_fps": 15,  # частота кадров (для инференса)
    "audio_sample_rate": 16000,
    "audio_duration": 2.0,  # длительность аудиофрагмента (сек)
    "n_mels": 64,
    "audio_time_frames": 128,
    "d_model": 512,  # размерность скрытого представления
    "fusion_dim": 512,  # размерность после слияния
    "batch_size": 8,
    "learning_rate": 0.0001,
    "epochs": 150,
    "patience": 10,  # для ранней остановки
    "min_delta": 1e-4,
    "anomaly_threshold_percentile": 99.0,  # процентиль для порога аномалии
    "reconstruction_weight_video": 1.0,
    "reconstruction_weight_audio": 0.5,
    "inference_window_size": 5,
    "inference_queue_size": 32,
    "offline_fallback": True,
}
