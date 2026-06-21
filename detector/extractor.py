## -*- coding: utf-8 -*-
"""
Извлечение признаков с помощью предобученных бэкбонов VideoMAE и AST.
"""

import logging
import torch
import torchaudio
import torch.nn.functional as F
import numpy as np
from transformers import AutoImageProcessor, AutoFeatureExtractor, VideoMAEModel, ASTModel

from .config import CONFIG, DEVICE


class FeatureExtractor:
    """
    Извлекает видео- и аудио-признаки с использованием моделей из Hugging Face.
    """

    def __init__(self):
        """
        Инициализирует процессоры и бэкбоны.
        """
        logging.info("Загрузка бэкбонов VideoMAE и AST...")
        self.vid_processor = AutoImageProcessor.from_pretrained(CONFIG["model"]["vid_backbone"])
        self.aud_processor = AutoFeatureExtractor.from_pretrained(CONFIG["model"]["aud_backbone"])

        self.vid_backbone = VideoMAEModel.from_pretrained(CONFIG["model"]["vid_backbone"]).to(DEVICE)
        self.aud_backbone = ASTModel.from_pretrained(CONFIG["model"]["aud_backbone"]).to(DEVICE)

        # Переводим в режим оценки
        self.vid_backbone.eval()
        self.aud_backbone.eval()

        logging.info("Бэкбоны VideoMAE и AST загружены")

    def extract_video_features(self, frames_tensor: torch.Tensor) -> torch.Tensor:
        """
        Извлекает видео-признаки из тензора кадров.

        Args:
            frames_tensor: Тензор формы (C, T, H, W) или (T, C, H, W).
                           Ожидается, что каналы уже в формате RGB.

        Returns:
            Признаки размерности 768 (усреднённые по пространству).
        """
        # Приводим к (1, T, H, W, C) для процессора
        if frames_tensor.ndim == 4:
            frames_tensor = frames_tensor.unsqueeze(0)
        frames_np = frames_tensor[0].permute(0, 2, 3, 1).cpu().numpy()
        inputs = self.vid_processor(list(frames_np), return_tensors="pt")["pixel_values"].to(DEVICE)
        with torch.no_grad():
            feat = self.vid_backbone(inputs).last_hidden_state.mean(dim=1)
        return feat.cpu().squeeze()

    def extract_audio_features(self, waveform: torch.Tensor, orig_sr: int = None) -> torch.Tensor:
        """
        Извлекает аудио-признаки из звукового сигнала.

        Args:
            waveform: Тензор формы (1, samples) или (samples,)
            orig_sr: Исходная частота дискретизации (если не указана, используется из конфига)

        Returns:
            Признаки размерности 768 (усреднённые по времени).
        """
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        sr = orig_sr if orig_sr else CONFIG["clip"]["sample_rate"]

        # Ресемплинг до целевой частоты
        if sr != CONFIG["clip"]["sample_rate"]:
            waveform = torchaudio.functional.resample(waveform, sr, CONFIG["clip"]["sample_rate"])

        # Обрезаем или дополняем до длительности клипа
        target_len = CONFIG["clip"]["duration"] * CONFIG["clip"]["sample_rate"]
        if waveform.shape[1] < target_len:
            waveform = F.pad(waveform, (0, target_len - waveform.shape[1]))
        else:
            waveform = waveform[:, :target_len]

        # Подготовка для AST
        inputs = self.aud_processor(
            waveform.squeeze().numpy(),
            sampling_rate=CONFIG["clip"]["sample_rate"],
            return_tensors="pt"
        )["input_values"].to(DEVICE)

        with torch.no_grad():
            feat = self.aud_backbone(inputs).last_hidden_state.mean(dim=1)
        return feat.cpu().squeeze()