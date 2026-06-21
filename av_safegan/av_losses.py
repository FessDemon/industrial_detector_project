#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
av_losses.py
Функции потерь для GAN: потеря дискриминатора, генератора, реконструкционная потеря.
"""

import torch
import torch.nn.functional as F


def gan_loss(pred: torch.Tensor, is_real: bool) -> torch.Tensor:
    """Бинарная кросс-энтропия для дискриминатора."""
    target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
    return F.binary_cross_entropy_with_logits(pred, target)


def reconstruction_loss(recon: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """
    MSE-потеря между реконструкцией и оригинальными признаками.
    Если размерности не совпадают, выполняется интерполяция.
    """
    if recon.shape != original.shape:
        recon = recon.permute(0, 2, 1)
        recon = F.interpolate(recon, size=original.shape[1], mode="linear", align_corners=False)
        recon = recon.permute(0, 2, 1)
    return F.mse_loss(recon, original)