#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
av_trainer.py
Тренер для AV-SafeGAN с валидацией, ранней остановкой и логированием.
Добавлена поддержка смешанной точности (mixed precision) и построение графиков.
"""

import time
import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Tuple, Optional

import matplotlib.pyplot as plt   
from av_config import AV_CONFIG, MODELS_DIR, LOGS_DIR, DEVICE
from av_model import AVSafeGAN
from av_losses import gan_loss, reconstruction_loss


class AVSafeGANTrainer:
    def __init__(self, model: AVSafeGAN, config: dict = None,
                 train_loader: DataLoader = None, val_loader: DataLoader = None):
        self.model = model.to(DEVICE)
        self.config = config if config else AV_CONFIG
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Оптимизаторы
        self.optimizer_G = optim.Adam([
            {"params": model.video_encoder.parameters()},
            {"params": model.audio_encoder.parameters()},
            {"params": model.fusion.parameters()},
            {"params": model.video_decoder.parameters()},
            {"params": model.audio_decoder.parameters()}
        ], lr=self.config["learning_rate"], betas=(0.5, 0.999))

        self.optimizer_D_video = optim.Adam(model.disc_video.parameters(),
                                             lr=self.config["learning_rate"], betas=(0.5, 0.999))
        self.optimizer_D_audio = optim.Adam(model.disc_audio.parameters(),
                                             lr=self.config["learning_rate"], betas=(0.5, 0.999))

        self.scaler = GradScaler()

        self.train_losses = {"G": [], "D_video": [], "D_audio": [], "recon": []}
        self.val_losses = []
        self.anomaly_scores = []

        # Параметры ранней остановки
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.patience_counter = 0

        self.start_time = None

    def _compute_val_loss(self) -> float:
        """Вычисляет средний loss_recon на валидационном загрузчике."""
        if self.val_loader is None:
            return float("inf")
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for batch in self.val_loader:
                video = batch["video"].to(DEVICE)
                audio = batch["audio"].to(DEVICE)
                video = video.permute(0, 2, 1, 3, 4)   # (B, 3, T, H, W)
                outputs = self.model(video, audio)
                loss_recon = reconstruction_loss(outputs["recon_video"], outputs["video_feat"]) + \
                             reconstruction_loss(outputs["recon_audio"], outputs["audio_feat"])
                total_loss += loss_recon.item()
                n_batches += 1
        self.model.train()
        return total_loss / n_batches if n_batches > 0 else float("inf")

    def train_epoch(self, epoch: int, total_epochs: int) -> Tuple[float, Dict]:
        self.model.train()
        epoch_loss_G = 0.0
        epoch_loss_Dv = 0.0
        epoch_loss_Da = 0.0
        epoch_recon_loss = 0.0
        n_batches = 0
        start = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            video = batch["video"].to(DEVICE)
            audio = batch["audio"].to(DEVICE)
            video = video.permute(0, 2, 1, 3, 4)

            # Обнуляем градиенты всех оптимизаторов
            self.optimizer_G.zero_grad()
            self.optimizer_D_video.zero_grad()
            self.optimizer_D_audio.zero_grad()

            # --- Дискриминаторы (смешанная точность) ---
            with autocast():
                with torch.no_grad():
                    outputs = self.model(video, audio)
                    vid_feat = outputs["video_feat"]
                    aud_feat = outputs["audio_feat"]

                real_pred_v = self.model.discriminate_video(vid_feat)
                loss_Dv = gan_loss(real_pred_v, is_real=True)

                real_pred_a = self.model.discriminate_audio(aud_feat)
                loss_Da = gan_loss(real_pred_a, is_real=True)

            self.scaler.scale(loss_Dv).backward()
            self.scaler.scale(loss_Da).backward()

            # --- Генератор (смешанная точность) ---
            with autocast():
                outputs = self.model(video, audio)
                loss_recon_v = reconstruction_loss(outputs["recon_video"], outputs["video_feat"])
                loss_recon_a = reconstruction_loss(outputs["recon_audio"], outputs["audio_feat"])
                loss_recon = loss_recon_v + loss_recon_a

                fake_pred_v = self.model.discriminate_video(outputs["video_feat"])
                fake_pred_a = self.model.discriminate_audio(outputs["audio_feat"])
                loss_adv = gan_loss(fake_pred_v, is_real=True) + gan_loss(fake_pred_a, is_real=True)

                loss_G = loss_recon + 0.1 * loss_adv

            self.scaler.scale(loss_G).backward()

            # Шаг оптимизаторов и обновление скалера
            self.scaler.step(self.optimizer_G)
            self.scaler.step(self.optimizer_D_video)
            self.scaler.step(self.optimizer_D_audio)
            self.scaler.update()

            epoch_loss_G += loss_G.item()
            epoch_loss_Dv += loss_Dv.item()
            epoch_loss_Da += loss_Da.item()
            epoch_recon_loss += loss_recon.item()
            n_batches += 1

            with torch.no_grad():
                total_score, _, _ = self.model.compute_anomaly_score(video, audio)
                self.anomaly_scores.append(total_score)

            if batch_idx % 5 == 0 or batch_idx == len(self.train_loader)-1:
                progress = (batch_idx+1)/len(self.train_loader)*100
                print(f"\r[Эпоха {epoch}/{total_epochs}] Батч [{batch_idx+1:3d}/{len(self.train_loader)}] {progress:3.0f}% | "
                      f"Loss_G: {loss_G.item():.4f} | Loss_recon: {loss_recon.item():.4f}", end="")

        epoch_time = time.time() - start
        avg_losses = {
            "G": epoch_loss_G / n_batches,
            "D_video": epoch_loss_Dv / n_batches,
            "D_audio": epoch_loss_Da / n_batches,
            "recon": epoch_recon_loss / n_batches
        }
        for k in self.train_losses:
            self.train_losses[k].append(avg_losses[k])

        return epoch_time, avg_losses

    def train(self, epochs: int, patience: int = None, min_delta: float = None):
        if patience is None:
            patience = self.config["patience"]
        if min_delta is None:
            min_delta = self.config["min_delta"]

        self.start_time = time.time()
        cumulative_time = 0

        print("\n" + "="*70)
        print("НАЧАЛО ОБУЧЕНИЯ AV-SafeGAN (mixed precision включена)")
        print(f"Всего эпох: {epochs}, батчей: {len(self.train_loader)}")
        print(f"Устройство: {DEVICE}, Patience: {patience}, Batch size: {self.config['batch_size']}")
        print("="*70)

        for epoch in range(1, epochs+1):
            epoch_time, avg_losses = self.train_epoch(epoch, epochs)
            cumulative_time += epoch_time

            # Валидация
            val_loss = self._compute_val_loss()
            self.val_losses.append(val_loss)

            print(f"\n\nЭпоха {epoch}/{epochs} завершена за {epoch_time:.1f} сек")
            print(f"  Train Loss_recon: {avg_losses['recon']:.6f}, Val Loss_recon: {val_loss:.6f}")
            print(f"  Loss_G: {avg_losses['G']:.6f}, Loss_D_v: {avg_losses['D_video']:.6f}, Loss_D_a: {avg_losses['D_audio']:.6f}")

            # Ранняя остановка
            if self.val_loader is not None:
                if val_loss < self.best_val_loss - min_delta:
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch
                    self.patience_counter = 0
                    self.save_checkpoint("best_av_model.pth", is_best=True)
                    print(f"Новая лучшая модель! Val Loss = {val_loss:.6f}")
                else:
                    self.patience_counter += 1
                    print(f"Нет улучшения ({self.patience_counter}/{patience})")

                if self.patience_counter >= patience:
                    print(f"\nРанняя остановка на эпохе {epoch}. Лучшая эпоха: {self.best_epoch} с Val Loss = {self.best_val_loss:.6f}")
                    break
            else:
                print("Валидация не используется, ранняя остановка отключена.")

        total_time = time.time() - self.start_time
        print("\n" + "="*70)
        print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
        if self.val_loader:
            print(f"Лучшая эпоха: {self.best_epoch}, Val Loss = {self.best_val_loss:.6f}")
        print(f"Общее время: {total_time:.1f} сек")
        print("="*70)

        # ===== ПОСТРОЕНИЕ ГРАФИКОВ =====
        self._plot_training_curves()

    def _plot_training_curves(self):
        """Строит и сохраняет графики потерь (train_loss, val_loss)."""
        if not self.train_losses["recon"] or not self.val_losses:
            print("Недостаточно данных для построения графиков.")
            return

        epochs = range(1, len(self.train_losses["recon"]) + 1)

        plt.figure(figsize=(12, 5))

        # График 1: потери реконструкции
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.train_losses["recon"], label="Train Loss (Recon)", color="blue", marker="o")
        if self.val_loader is not None:
            plt.plot(epochs, self.val_losses, label="Val Loss (Recon)", color="red", marker="s")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Reconstruction Loss")
        plt.legend()
        plt.grid(alpha=0.3)

        # График 2: потери GAN
        plt.subplot(1, 2, 2)
        if self.train_losses["G"]:
            plt.plot(epochs, self.train_losses["G"], label="Generator Loss", color="green", marker="^")
        if self.train_losses["D_video"]:
            plt.plot(epochs, self.train_losses["D_video"], label="Discriminator Video", color="orange", marker="v")
        if self.train_losses["D_audio"]:
            plt.plot(epochs, self.train_losses["D_audio"], label="Discriminator Audio", color="purple", marker="d")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("GAN Losses")
        plt.legend()
        plt.grid(alpha=0.3)

        plt.tight_layout()
        save_path = LOGS_DIR / "av_training_curves.png"
        plt.savefig(save_path, dpi=150)
        print(f"Графики сохранены в {save_path}")
        plt.show()

    def compute_threshold(self, percentile: float = None) -> Tuple[float, dict]:
        if percentile is None:
            percentile = self.config["anomaly_threshold_percentile"]
        threshold = np.percentile(self.anomaly_scores, percentile)
        stats = {
            "mean": float(np.mean(self.anomaly_scores)),
            "std": float(np.std(self.anomaly_scores)),
            "min": float(np.min(self.anomaly_scores)),
            "max": float(np.max(self.anomaly_scores)),
            "samples": len(self.anomaly_scores)
        }
        print(f"\nПорог аномалии (процентиль {percentile}%): {threshold:.4f}")
        return threshold, stats

    def save_checkpoint(self, filename: str, is_best: bool = False):
        path = MODELS_DIR / filename
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_G_state_dict": self.optimizer_G.state_dict(),
            "optimizer_D_video_state_dict": self.optimizer_D_video.state_dict(),
            "optimizer_D_audio_state_dict": self.optimizer_D_audio.state_dict(),
            "config": self.config,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "anomaly_scores": self.anomaly_scores[:1000],
            "best_val_loss": self.best_val_loss if is_best else None,
            "best_epoch": self.best_epoch if is_best else None
        }
        torch.save(checkpoint, path)
        if is_best:
            print(f"Лучшая модель сохранена в {path}")

    def save_final_model(self, path: str, threshold: float = None):
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_G_state_dict": self.optimizer_G.state_dict(),
            "optimizer_D_video_state_dict": self.optimizer_D_video.state_dict(),
            "optimizer_D_audio_state_dict": self.optimizer_D_audio.state_dict(),
            "config": self.config,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "anomaly_scores": self.anomaly_scores[:1000],
            "threshold": threshold,
            "training_time": time.time() - self.start_time if self.start_time else None
        }
        torch.save(checkpoint, path)
        print(f"Финальная модель сохранена в {path}")