#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
av_dataset.py
Датасет для загрузки видео- и аудио-клипов (из data/clips/), подготовленных
мультимодальной моделью на основе VideoMAE+AST.
Преобразует аудио в mel-спектрограмму.
"""

import os
import sys

# Добавляем директорию уровнем выше в пути поиска
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import warnings
from pathlib import Path

import librosa
import numpy as np
import torch
from av_config import AV_CONFIG
from torch.utils.data import Dataset

# Импорт аугментатора из основной модели
from data_preprocessing import RawAugmenter


class AVNormalDataset(Dataset):
    """
    Датасет для нормальных (и аномальных) клипов.
    Загружает предварительно сохранённые видео- и аудио-фрагменты из папок data/clips/.
    Аудио преобразуется в mel-спектрограмму.
    """

    def __init__(
        self,
        video_dir: Path,
        audio_dir: Path,
        config: dict | None = None,  # <-- Изменено здесь
        augment: bool = False,
    ):
        """
        Args:
            video_dir: папка с видео-файлами клипов (.pt)
            audio_dir: папка с аудио-файлами клипов (.pt)
            config: словарь с параметрами (используется AV_CONFIG)
            augment: применять ли аугментации (на уровне видео-кадров)
        """
        self.config = config if config else AV_CONFIG
        self.video_dir = Path(video_dir)
        self.audio_dir = Path(audio_dir)
        self.augment = augment

        # Если нужна аугментация, создаём экземпляр RawAugmenter
        if self.augment:
            # Передаём конфиг, как это сделано в BackboneFeatureExtractor
            from config import CONFIG

            self.augmenter = RawAugmenter(CONFIG)
        else:
            self.augmenter = None

        # Получаем список синхронизированных клипов (по общему stem)
        video_files = {f.stem: f for f in self.video_dir.glob("*.pt")}
        audio_files = {f.stem: f for f in self.audio_dir.glob("*.pt")}
        common_stems = video_files.keys() & audio_files.keys()
        self.video_paths = [video_files[stem] for stem in common_stems]
        self.audio_paths = [audio_files[stem] for stem in common_stems]
        if not self.video_paths:
            warnings.warn(f"Нет синхронизированных клипов в {video_dir} и {audio_dir}")

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, idx: int) -> dict:
        # Загружаем видео-тензор (T, C, H, W)
        video = torch.load(self.video_paths[idx], map_location="cpu")
        # Применяем аугментацию через RawAugmenter, если нужно
        if self.augment and self.augmenter is not None:
            video = self.augmenter.augment_video(video)

        # Загружаем аудио-тензор (1, samples)
        audio_wave = torch.load(self.audio_paths[idx], map_location="cpu")
        # Преобразуем в mel-спектрограмму
        audio_spec = self._waveform_to_spectrogram(audio_wave.squeeze().numpy())

        # Приводим видео к нужной длине (если отличается от config.video_seq_len)
        if video.shape[0] != self.config["video_seq_len"]:
            video = self._resize_video(video)

        return {
            "video": video.float(),  # (T, C, H, W)
            "audio": torch.tensor(
                audio_spec, dtype=torch.float32
            ),  # (time_frames, n_mels)
        }

    def _waveform_to_spectrogram(self, waveform: np.ndarray) -> np.ndarray:
        """Преобразует одномерный аудиосигнал в mel-спектрограмму."""
        required_length = int(
            self.config["audio_sample_rate"] * self.config["audio_duration"]
        )
        if len(waveform) < required_length:
            waveform = np.pad(waveform, (0, required_length - len(waveform)))
        else:
            waveform = waveform[:required_length]

        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=self.config["audio_sample_rate"],
            n_mels=self.config["n_mels"],
            hop_length=512,
            n_fft=2048,
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (
            mel_spec_db.max() - mel_spec_db.min() + 1e-8
        )
        result = mel_spec_db.T  # (time_frames, n_mels)

        if result.shape[0] < self.config["audio_time_frames"]:
            pad_len = self.config["audio_time_frames"] - result.shape[0]
            result = np.pad(result, ((0, pad_len), (0, 0)), mode="constant")
        else:
            result = result[: self.config["audio_time_frames"]]
        return result.astype(np.float32)

    def _resize_video(self, video: torch.Tensor) -> torch.Tensor:
        """Изменяет длительность видео до требуемой с помощью интерполяции."""
        T = video.shape[0]
        target_T = self.config["video_seq_len"]
        if T == target_T:
            return video
        # Простая интерполяция: выбираем равномерные индексы
        indices = torch.linspace(0, T - 1, target_T, dtype=torch.long)
        return video[indices]


class AVTestDataset(AVNormalDataset):
    """Датасет для тестовых (нормальных и аномальных) данных."""

    pass
