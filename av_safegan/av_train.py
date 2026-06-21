#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
av_train.py
Обучение модели AV-SafeGAN на нормальных данных.
Использует предварительно подготовленные клипы из data/clips/.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import torch
from torch.utils.data import DataLoader

from av_config import AV_CONFIG, TRAIN_CLIPS_VIDEO, TRAIN_CLIPS_AUDIO, VAL_CLIPS_VIDEO, VAL_CLIPS_AUDIO, MODELS_DIR
from av_dataset import AVNormalDataset
from av_model import AVSafeGAN
from av_trainer import AVSafeGANTrainer


def main():
    print("Загрузка данных для AV-SafeGAN...")
    # Тренировочный датасет (с аугментацией)
    train_dataset = AVNormalDataset(
        video_dir=TRAIN_CLIPS_VIDEO,
        audio_dir=TRAIN_CLIPS_AUDIO,
        config=AV_CONFIG,
        augment=True      # аугментация на лету
    )
    # Валидационный датасет (без аугментации)
    val_dataset = AVNormalDataset(
        video_dir=VAL_CLIPS_VIDEO,
        audio_dir=VAL_CLIPS_AUDIO,
        config=AV_CONFIG,
        augment=False
    )

    train_loader = DataLoader(train_dataset, batch_size=AV_CONFIG["batch_size"],
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=AV_CONFIG["batch_size"],
                            shuffle=False, num_workers=2, pin_memory=True)

    print(f"Тренировочных клипов: {len(train_dataset)}, валидационных: {len(val_dataset)}")
    print(f"Батчей: {len(train_loader)} (train), {len(val_loader)} (val)")

    # Модель
    model = AVSafeGAN(AV_CONFIG)

    # Тренер
    trainer = AVSafeGANTrainer(model, AV_CONFIG, train_loader, val_loader)

    # Обучение
    trainer.train(epochs=AV_CONFIG["epochs"], patience=AV_CONFIG["patience"], min_delta=AV_CONFIG["min_delta"])

    # Вычисление порога аномалии
    threshold, stats = trainer.compute_threshold()

    # Сохранение модели
    trainer.save_final_model(str(MODELS_DIR / "av_safegan_model.pth"), threshold=threshold)

    print("\nОбучение AV-SafeGAN завершено.")


if __name__ == "__main__":
    main()