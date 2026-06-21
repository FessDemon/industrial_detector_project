#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
av_model.py
Архитектура модели AV-SafeGAN: видеоэнкодер, аудиоэнкодер, кросс-модальное слияние,
декодеры и дискриминаторы.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class VideoEncoder(nn.Module):
    """3D-свёрточный энкодер для видео, возвращает последовательность признаков."""
    def __init__(self, config: dict):
        super().__init__()
        self.seq_len = config["video_seq_len"]
        self.d_model = config["d_model"]

        self.conv1 = nn.Conv3d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm3d(32)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm3d(64)
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

        self.conv3 = nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm3d(128)
        self.pool3 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

        self.conv4 = nn.Conv3d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm3d(256)

        self.relu = nn.ReLU(inplace=True)
        self.adaptive_pool = nn.AdaptiveAvgPool3d((self.seq_len, 7, 7))

        self.projection = nn.Linear(256 * 7 * 7, self.d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, self.seq_len, self.d_model) * 0.1)

        self.attention = nn.MultiheadAttention(self.d_model, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: (B, 3, T, H, W)
        Returns:
            features: (B, T, d_model)
        """
        x = self.relu(self.bn1(self.conv1(frames)))
        x = self.pool1(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.adaptive_pool(x)                     # (B, 256, T, 7, 7)

        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(B, T, C * H * W)
        features = self.projection(x)                 # (B, T, d_model)
        features = features + self.positional_encoding[:, :T, :]

        attended, _ = self.attention(features, features, features)
        features = self.norm(features + attended)
        return features


class AudioEncoder(nn.Module):
    """2D-свёрточный энкодер для mel-спектрограммы."""
    def __init__(self, config: dict):
        super().__init__()
        self.n_mels = config["n_mels"]
        self.d_model = config["d_model"]
        self.time_frames = config["audio_time_frames"]

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)

        self.projection = nn.Linear(128 * (self.n_mels // 4), self.d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, self.time_frames, self.d_model) * 0.1)

        self.attention = nn.MultiheadAttention(self.d_model, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spectrogram: (B, time_frames, n_mels)
        Returns:
            features: (B, time_frames, d_model)
        """
        x = spectrogram.unsqueeze(1)                  # (B, 1, T, M)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))                     # (B, 128, T/4, M/4)

        B, C, T, M = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, -1)
        x = self.projection(x)                        # (B, T, d_model)
        x = x + self.positional_encoding[:, :T, :]

        attended, _ = self.attention(x, x, x)
        x = self.norm(x + attended)
        return x


class CrossModalFusion(nn.Module):
    """Модуль слияния видео- и аудио-признаков с гейтированием."""
    def __init__(self, config: dict):
        super().__init__()
        self.video_proj = nn.Linear(config["d_model"], config["fusion_dim"])
        self.audio_proj = nn.Linear(config["d_model"], config["fusion_dim"])

        self.gate = nn.Sequential(
            nn.Linear(config["fusion_dim"] * 2, config["fusion_dim"]),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(config["fusion_dim"])

    def forward(self, video_feat: torch.Tensor, audio_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video_feat: (B, T_v, d_model)
            audio_feat: (B, T_a, d_model)
        Returns:
            fused: (B, fusion_dim)
        """
        v_global = video_feat.mean(dim=1)             # (B, d_model)
        a_global = audio_feat.mean(dim=1)
        v_proj = self.video_proj(v_global)            # (B, fusion_dim)
        a_proj = self.audio_proj(a_global)

        combined = torch.cat([v_proj, a_proj], dim=1)  # (B, 2*fusion_dim)
        weights = self.gate(combined)                  # (B, fusion_dim)
        fused = weights * v_proj + (1 - weights) * a_proj
        fused = self.norm(fused)
        return fused


class VideoDecoder(nn.Module):
    """Декодер для видео: из латентного вектора восстанавливает последовательность."""
    def __init__(self, config: dict):
        super().__init__()
        self.seq_len = config["video_seq_len"]
        self.d_model = config["d_model"]

        self.fc = nn.Sequential(
            nn.Linear(config["fusion_dim"], config["fusion_dim"] * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(config["fusion_dim"] * 2, self.d_model * self.seq_len)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Возвращает (B, seq_len, d_model)"""
        B = z.shape[0]
        x = self.fc(z)
        return x.view(B, self.seq_len, self.d_model)


class AudioDecoder(nn.Module):
    """Декодер для аудио: из латентного вектора восстанавливает последовательность."""
    def __init__(self, config: dict):
        super().__init__()
        self.time_frames = config["audio_time_frames"]
        self.d_model = config["d_model"]

        self.fc = nn.Sequential(
            nn.Linear(config["fusion_dim"], config["fusion_dim"] * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(config["fusion_dim"] * 2, self.d_model * self.time_frames)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        x = self.fc(z)
        return x.view(B, self.time_frames, self.d_model)


class Discriminator(nn.Module):
    """Дискриминатор для оценки реальности признаков."""
    def __init__(self, input_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AVSafeGAN(nn.Module):
    """
    Основная модель AV-SafeGAN для детекции аномалий.
    Состоит из видео- и аудио-энкодеров, кросс-модального слияния,
    декодеров и дискриминаторов.
    """
    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        self.video_encoder = VideoEncoder(config)
        self.audio_encoder = AudioEncoder(config)
        self.fusion = CrossModalFusion(config)
        self.video_decoder = VideoDecoder(config)
        self.audio_decoder = AudioDecoder(config)
        self.disc_video = Discriminator(input_dim=config["d_model"])
        self.disc_audio = Discriminator(input_dim=config["d_model"])

    def forward(self, video_frames: torch.Tensor, audio_spec: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Прямой проход.
        Возвращает словарь с реконструкциями и промежуточными признаками.
        """
        video_feat = self.video_encoder(video_frames)   # (B, T_v, d_model)
        audio_feat = self.audio_encoder(audio_spec)     # (B, T_a, d_model)
        fused = self.fusion(video_feat, audio_feat)     # (B, fusion_dim)
        recon_video = self.video_decoder(fused)         # (B, T_v, d_model)
        recon_audio = self.audio_decoder(fused)         # (B, T_a, d_model)

        return {
            "recon_video": recon_video,
            "recon_audio": recon_audio,
            "video_feat": video_feat,
            "audio_feat": audio_feat,
            "fused_features": fused
        }

    def discriminate_video(self, video_feat: torch.Tensor) -> torch.Tensor:
        """Дискриминатор видео-признаков (усреднение по времени)."""
        return self.disc_video(video_feat.mean(dim=1))

    def discriminate_audio(self, audio_feat: torch.Tensor) -> torch.Tensor:
        """Дискриминатор аудио-признаков."""
        return self.disc_audio(audio_feat.mean(dim=1))

    def compute_anomaly_score(self, video_frames: torch.Tensor, audio_spec: torch.Tensor) -> Tuple[float, float, float]:
        """
        Вычисляет аномальный скор (взвешенная ошибка реконструкции) и ошибки по модальностям.
        Возвращает (total_score, video_error, audio_error).
        """
        with torch.no_grad():
            outputs = self.forward(video_frames, audio_spec)
            video_orig = outputs["video_feat"]
            audio_orig = outputs["audio_feat"]
            video_recon = outputs["recon_video"]
            audio_recon = outputs["recon_audio"]

            # Приведение размеров на случай несовпадения
            if video_recon.shape != video_orig.shape:
                video_recon = video_recon.permute(0, 2, 1)
                video_recon = F.interpolate(video_recon, size=video_orig.shape[1], mode="linear", align_corners=False)
                video_recon = video_recon.permute(0, 2, 1)
            if audio_recon.shape != audio_orig.shape:
                audio_recon = audio_recon.permute(0, 2, 1)
                audio_recon = F.interpolate(audio_recon, size=audio_orig.shape[1], mode="linear", align_corners=False)
                audio_recon = audio_recon.permute(0, 2, 1)

            video_error = F.mse_loss(video_recon, video_orig).item()
            audio_error = F.mse_loss(audio_recon, audio_orig).item()
            total_score = (self.config["reconstruction_weight_video"] * video_error +
                           self.config["reconstruction_weight_audio"] * audio_error)
        return total_score, video_error, audio_error