#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import logging
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoFeatureExtractor, VideoMAEModel, ASTModel
from config import CONFIG, DEVICE
from data_preprocessing import RawAugmenter

class BackboneFeatureExtractor:
    """Загружает модели VideoMAE и AST, извлекает эмбеддинги для клипов."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.raw_augmenter = RawAugmenter(cfg)
        if self._try_load_backbones(cfg):
            logging.info("Бэкбоны загружены")
        elif cfg.get("offline_fallback", True):
            logging.warning("Оффлайн-режим: используются заглушки")
            self._init_fallback_backbones(cfg)
        else:
            raise RuntimeError("Не удалось загрузить модели")

    def _try_load_backbones(self, cfg):
        try:
            from huggingface_hub import model_info
            model_info(cfg["model"]["vid_backbone"])
            model_info(cfg["model"]["aud_backbone"])
            self.vid_proc = AutoImageProcessor.from_pretrained(cfg["model"]["vid_backbone"])
            self.aud_proc = AutoFeatureExtractor.from_pretrained(cfg["model"]["aud_backbone"])
            self.vid_model = VideoMAEModel.from_pretrained(cfg["model"]["vid_backbone"]).to(DEVICE)
            self.aud_model = ASTModel.from_pretrained(cfg["model"]["aud_backbone"]).to(DEVICE)
            if cfg["model"]["freeze_backbone"]:
                for p in self.vid_model.parameters():
                    p.requires_grad = False
                for p in self.aud_model.parameters():
                    p.requires_grad = False
            self.vid_model.eval()
            self.aud_model.eval()
            return True
        except Exception as e:
            logging.warning(f"Не удалось загрузить модели: {e}")
            return False

    def _init_fallback_backbones(self, cfg):
        class DummyProcessor:
            def __call__(self, *args, **kwargs):
                if "pixel_values" in kwargs or (args and isinstance(args[0], (list, np.ndarray))):
                    return {"pixel_values": torch.randn(1,16,3,224,224).to(DEVICE)}
                return {"input_values": torch.randn(1,1,128,128).to(DEVICE)}
        class DummyModel(nn.Module):
            def __init__(self, out_dim=768):
                super().__init__()
                self.out_dim = out_dim
            def forward(self, x):
                B = x.shape[0] if x.ndim > 1 else 1
                return type('obj', (object,), {'last_hidden_state': torch.randn(B, 1, self.out_dim).to(DEVICE)})()
        self.vid_proc = DummyProcessor()
        self.aud_proc = DummyProcessor()
        self.vid_model = DummyModel(768).to(DEVICE)
        self.aud_model = DummyModel(768).to(DEVICE)

    def extract_features(self, vid_clip_path, aud_clip_path, augment=False):
        try:
            frames = torch.load(vid_clip_path, map_location="cpu")
            wave = torch.load(aud_clip_path, map_location="cpu")
            if augment:
                frames = self.raw_augmenter.augment_video(frames)
                wave = self.raw_augmenter.augment_audio(wave, self.cfg["clip"]["sample_rate"])
            
            # ИСПРАВЛЕННЫЙ БЛОК ИЗВЛЕЧЕНИЯ ВИДЕО-ПРИЗНАКОВ
            if frames.ndim == 4:
                # frames: (16, 3, 224, 224)
                # Преобразуем в (16, 224, 224, 3) и передаём как список отдельных кадров
                frames_np = frames.permute(0, 2, 3, 1).numpy()  # (16, 224, 224, 3)
                vid_input = self.vid_proc(list(frames_np), return_tensors="pt")["pixel_values"].to(DEVICE)
            else:
                # если уже с батчем (редко)
                frames_np = frames[0].permute(0, 2, 3, 1).numpy()
                vid_input = self.vid_proc(list(frames_np), return_tensors="pt")["pixel_values"].to(DEVICE)
            
            # Аудио-признаки (без изменений)
            try:
                aud_input = self.aud_proc(wave.squeeze().numpy(), 
                                          sampling_rate=self.cfg["clip"]["sample_rate"], 
                                          return_tensors="pt")["input_values"].to(DEVICE)
            except:
                aud_input = torch.randn(1, 1, 128, 128).to(DEVICE)
            
            with torch.no_grad():
                vid_feat = self.vid_model(vid_input).last_hidden_state.mean(dim=1)
                aud_feat = self.aud_model(aud_input).last_hidden_state.mean(dim=1)
            
            return vid_feat.cpu().squeeze(), aud_feat.cpu().squeeze()
        except Exception as e:
            logging.warning(f"Ошибка извлечения: {e}")
            return torch.randn(768), torch.randn(768)

    def extract_batch_from_metadata(self, metadata_path, output_dir, split_name):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        clips = []
        with open(metadata_path, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if row[0] == split_name and len(row) >= 4:
                    clips.append((row[2], row[3], row[1]))
        if not clips:
            logging.warning(f"Нет клипов для {split_name}")
            return 0
        logging.info(f"Извлечение фичей для {split_name}: {len(clips)} клипов")
        extracted = 0
        augment_count = CONFIG["augmentation"]["augment_count"] if split_name == "train" else 0
        for i, (vid_path, aud_path, name) in enumerate(clips):
            try:
                vid_feat, aud_feat = self.extract_features(vid_path, aud_path, augment=False)
                torch.save({"vid": vid_feat, "aud": aud_feat, "name": f"{name}_orig"}, output_dir / f"{name}_orig.pt")
                extracted += 1
                for aug_idx in range(augment_count):
                    vid_feat_a, aud_feat_a = self.extract_features(vid_path, aud_path, augment=True)
                    torch.save({"vid": vid_feat_a, "aud": aud_feat_a, "name": f"{name}_aug{aug_idx}"}, output_dir / f"{name}_aug{aug_idx}.pt")
                    extracted += 1
                if (i+1) % 10 == 0:
                    logging.info(f"{split_name}: обработано {i+1}/{len(clips)}")
            except Exception as e:
                logging.warning(f"Пропущен {name}: {e}")
        logging.info(f"{split_name}: извлечено {extracted} фичей")
        return extracted