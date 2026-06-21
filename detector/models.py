# -*- coding: utf-8 -*-
"""
Архитектура мультимодального автоэнкодера.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultimodalFeatureAE(nn.Module):
    """
    Мультимодальный автоэнкодер для объединения признаков видео и аудио.

    Архитектура:
        - Проекция видео- и аудио-признаков в скрытое пространство (latent_dim)
        - Конкатенация проекций
        - Кодировщик: два линейных слоя с BatchNorm и Dropout
        - Декодер: восстанавливает исходную размерность (vid_dim + aud_dim)
    """

    def __init__(self, vid_dim: int = 768, aud_dim: int = 768, latent_dim: int = 128):
        """
        Args:
            vid_dim: Размерность видео-признаков (обычно 768 для VideoMAE)
            aud_dim: Размерность аудио-признаков (обычно 768 для AST)
            latent_dim: Размерность скрытого представления
        """
        super().__init__()
        self.input_dim = vid_dim + aud_dim
        self.vid_proj = nn.Linear(vid_dim, latent_dim)
        self.aud_proj = nn.Linear(aud_dim, latent_dim)

        self.encoder = nn.Sequential(
            nn.Linear(2 * latent_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(latent_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.BatchNorm1d(latent_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(latent_dim * 2, self.input_dim)
        )

        self._init_weights()

    def _init_weights(self):
        """Инициализация весов слоёв Xavier."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, vid: torch.Tensor, aud: torch.Tensor):
        """
        Прямой проход.

        Args:
            vid: Видео-признаки, форма (batch, vid_dim)
            aud: Аудио-признаки, форма (batch, aud_dim)

        Returns:
            recon: Восстановленные признаки (batch, input_dim)
            fused: Конкатенированные проекции (batch, 2*latent_dim)
        """
        v = self.vid_proj(vid)
        a = self.aud_proj(aud)
        fused = torch.cat([v, a], dim=1)
        z = self.encoder(fused)
        recon = self.decoder(z)
        return recon, fused


def strip_compile_prefix(state_dict: dict) -> dict:
    """
    Удаляет префикс "_orig_mod.", который может появиться при использовании torch.compile.

    Args:
        state_dict: Словарь весов модели.

    Returns:
        Словарь с очищенными ключами.
    """
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}