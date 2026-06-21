#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import logging

class MultimodalFeatureAE(nn.Module):
    def __init__(self, vid_dim=768, aud_dim=768, latent_dim=128):
        super().__init__()
        self.input_dim = vid_dim + aud_dim
        self.vid_proj = nn.Linear(vid_dim, latent_dim)
        self.aud_proj = nn.Linear(aud_dim, latent_dim)
        # Энкодер с BatchNorm и Dropout
        self.encoder = nn.Sequential(
            nn.Linear(2*latent_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(latent_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU()
        )
        # Декодер с BatchNorm и Dropout
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim*2),
            nn.BatchNorm1d(latent_dim*2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(latent_dim*2, self.input_dim)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, vid, aud):
        v = self.vid_proj(vid)
        a = self.aud_proj(aud)
        fused = torch.cat([v, a], dim=1)
        z = self.encoder(fused)
        recon = self.decoder(z)
        return recon, fused

def strip_compile_prefix(state_dict):
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

def save_model_compatible(model, path, meta):
    sd = model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()
    torch.save({"state": strip_compile_prefix(sd), "meta": meta}, path)
    logging.info(f"Модель сохранена: {path}")