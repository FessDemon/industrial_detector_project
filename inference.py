#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
import json
from pathlib import Path
from collections import deque
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, f1_score
from config import CONFIG, DEVICE
from dataset import IndustrialFeatureDataset
from model import MultimodalFeatureAE, strip_compile_prefix

class ThresholdEnsemble:
    """Ансамбль порогов: для каждого типа инцидента свой множитель."""
    def __init__(self, types, base_thr):
        self.base = base_thr
        multipliers = {"normal":1.0, "no_ppe":1.2, "smoking":1.3, "smoke":1.4, "fall":1.5, "fire":1.6}
        self.thresholds = {t: base_thr * multipliers.get(t, 1.3) for t in types}
        logging.info(f"Пороги: { {t: f'{v:.4f}' for t,v in self.thresholds.items()} }")

    def get_alert(self, score, hint="normal"):
        return score > self.thresholds.get(hint, self.base * 1.3)

def evaluate_and_ensemble(cfg, norm_stats):
    """Оценивает модель на тестовых данных, вычисляет порог, строит t-SNE и гистограммы."""
    logging.info("Оценка + ансамблирование...")
    checkpoint_path = f"{cfg['paths']['models_dir']}/best_ae.pth"
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model = MultimodalFeatureAE(latent_dim=cfg["model"]["latent_dim"]).to(DEVICE)
    model.load_state_dict(strip_compile_prefix(ckpt["state"]), strict=True)
    model.eval()
    if torch.__version__ >= "2.0":
        try:
            model = torch.compile(model)
        except:
            pass

    def get_errors_and_latents(split_path, max_samples=None):
        ds = IndustrialFeatureDataset(split_path, **norm_stats, augment=False)
        loader = DataLoader(ds, batch_size=16, pin_memory=True)
        errors, fused_vecs = [], []
        count = 0
        with torch.no_grad():
            for vid, aud in loader:
                if max_samples and count >= max_samples:
                    break
                vid, aud = vid.to(DEVICE), aud.to(DEVICE)
                recon, fused = model(vid, aud)
                err = ((recon - torch.cat([vid, aud], dim=1))**2).mean(dim=1).cpu().numpy()
                errors.extend(err)
                fused_vecs.extend(fused.cpu().numpy())
                count += len(vid)
                if max_samples and count >= max_samples:
                    break
        return np.array(errors[:max_samples]), np.array(fused_vecs[:max_samples])

    norm_err, norm_fused = get_errors_and_latents(f"{cfg['paths']['features_dir']}/test_normal", max_samples=200)
    anom_err, anom_fused = get_errors_and_latents(f"{cfg['paths']['features_dir']}/test_anomaly", max_samples=200)

    if len(norm_err) == 0 or len(anom_err) == 0:
        logging.error("Нет тестовых данных")
        return 1.0, ThresholdEnsemble(cfg["inference"]["ensemble_types"], 1.0)

    y_true = np.concatenate([np.zeros(len(norm_err)), np.ones(len(anom_err))])
    scores = np.concatenate([norm_err, anom_err])
    auc = roc_auc_score(y_true, scores)
    threshold = float(np.percentile(norm_err, cfg["inference"]["initial_percentile"]))
    f1 = f1_score(y_true, (scores > threshold).astype(int))
    ensemble = ThresholdEnsemble(cfg["inference"]["ensemble_types"], threshold)
    logging.info(f"Метрики: AUC={auc:.4f} | F1={f1:.4f} | Threshold={threshold:.4f}")

    try:
        n_norm = min(len(norm_fused), 200)
        n_anom = min(len(anom_fused), 200)
        if n_norm > 0 and n_anom > 0:
            vis = np.vstack([norm_fused[:n_norm], anom_fused[:n_anom]])
            labels = np.concatenate([np.zeros(n_norm), np.ones(n_anom)])
            tsne = TSNE(n_components=2, perplexity=min(30, len(vis)//3), random_state=42)
            embed = tsne.fit_transform(vis)
            plt.figure(figsize=(10,8))
            plt.scatter(embed[labels==0,0], embed[labels==0,1], c='green', alpha=0.7, label='Normal')
            plt.scatter(embed[labels==1,0], embed[labels==1,1], c='red', alpha=0.7, label='Anomaly')
            plt.title(f"t-SNE | AUC={auc:.3f} | F1={f1:.3f}")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.savefig(f"{cfg['paths']['logs_dir']}/tsne_latent.png", dpi=150)
            plt.show()
        else:
            plt.figure(figsize=(8,4))
            if len(norm_err):
                plt.hist(norm_err, bins=30, alpha=0.7, label='Normal', color='green')
            if len(anom_err):
                plt.hist(anom_err, bins=30, alpha=0.7, label='Anomaly', color='red')
            plt.axvline(threshold, color='blue', linestyle='--', label=f'Threshold ({cfg["inference"]["initial_percentile"]}%)')
            plt.legend()
            plt.grid(alpha=0.3)
            plt.savefig(f"{cfg['paths']['logs_dir']}/error_hist.png", dpi=150)
            plt.show()
    except Exception as e:
        logging.warning(f"Ошибка визуализации: {e}")

    metrics = {"ROC-AUC": float(auc), "F1-Score": float(f1), "Threshold": float(threshold)}
    with open(f"{cfg['paths']['logs_dir']}/eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return threshold, ensemble

class RealTimeDetector:
    """Детектор аномалий с динамическим порогом (скользящий квантиль)."""
    def __init__(self, cfg, threshold, ensemble, norm_stats):
        self.cfg = cfg
        self.base_threshold = threshold
        self.threshold = threshold
        self.ensemble = ensemble
        self.norm_stats = norm_stats
        self.normal_scores_buffer = deque(maxlen=cfg["inference"]["sliding_window_size"])
        self.update_counter = 0
        self.update_every = cfg["inference"]["update_every"]
        self.quantile = cfg["inference"]["quantile"]
        ckpt = torch.load(f"{cfg['paths']['models_dir']}/best_ae.pth", map_location=DEVICE)
        self.model = MultimodalFeatureAE(latent_dim=cfg["model"]["latent_dim"]).to(DEVICE)
        self.model.load_state_dict(strip_compile_prefix(ckpt["state"]), strict=True)
        self.model.eval()
        if torch.__version__ >= "2.0":
            try:
                self.model = torch.compile(self.model)
            except:
                pass
        logging.info("Детектор инициализирован (скользящий квантиль)")

    def _score(self, vid_feat, aud_feat):
        vid_norm = (vid_feat.to(DEVICE) - self.norm_stats["vid_mean"].to(DEVICE)) / self.norm_stats["vid_std"].to(DEVICE)
        aud_norm = (aud_feat.to(DEVICE) - self.norm_stats["aud_mean"].to(DEVICE)) / self.norm_stats["aud_std"].to(DEVICE)
        with torch.no_grad():
            recon, _ = self.model(vid_norm.unsqueeze(0), aud_norm.unsqueeze(0))
            target = torch.cat([vid_norm.unsqueeze(0), aud_norm.unsqueeze(0)], dim=1)
            mse = ((recon - target) ** 2).mean().item()
        return mse

    def _update_threshold(self, score, is_normal):
        if is_normal:
            self.normal_scores_buffer.append(score)
            self.update_counter += 1
            if self.update_counter >= self.update_every and len(self.normal_scores_buffer) >= 10:
                self.threshold = float(np.percentile(list(self.normal_scores_buffer), self.quantile * 100))
                self.update_counter = 0
                logging.debug(f"Порог обновлён: {self.threshold:.4f} (буфер={len(self.normal_scores_buffer)})")

    def detect_clip(self, vid_feat, aud_feat, hint="normal"):
        score = self._score(vid_feat, aud_feat)
        alert = self.ensemble.get_alert(score, hint)
        self._update_threshold(score, is_normal=(not alert))
        status = "INCIDENT" if alert else "NORMAL"
        logging.info(f"{status} Score:{score:.3f} | Thr:{self.threshold:.3f} | Type:{hint}")
        return alert, score

    def detect_from_features(self, feature_path, hint="normal"):
        try:
            data = torch.load(feature_path, map_location="cpu")
            return self.detect_clip(data["vid"], data["aud"], hint)
        except Exception as e:
            logging.warning(f"Ошибка {Path(feature_path).name}: {e}")
            return False, None

    def detect_batch_from_dir(self, feature_dir, hint="normal", max_samples=None):
        feature_dir = Path(feature_dir)
        if not feature_dir.exists():
            logging.error(f"Директория не найдена: {feature_dir}")
            return []
        feature_files = sorted(feature_dir.glob("*.pt"))
        if max_samples:
            feature_files = feature_files[:max_samples]
        if not feature_files:
            logging.warning(f"Нет .pt файлов в {feature_dir}")
            return []
        logging.info(f"Детекция: {len(feature_files)} клипов из {feature_dir}")
        results = []
        for i, fpath in enumerate(feature_files):
            alert, score = self.detect_from_features(fpath, hint)
            results.append({"file": fpath.name, "alert": alert, "score": score})
            if (i+1) % 20 == 0:
                triggered = sum(1 for r in results if r["alert"])
                logging.info(f"Прогресс: {i+1}/{len(feature_files)} | Алертов: {triggered}")
        total = len(results)
        triggered = sum(1 for r in results if r["alert"])
        logging.info(f"Завершено: {triggered}/{total} алертов ({100*triggered/total if total else 0:.1f}%)")
        return results

    def detect_video_file(self, video_path, audio_path, hint="normal"):
        logging.info(f"Инференс для {Path(video_path).name}")
        prefix = Path(video_path).stem
        feature_base = Path(self.cfg["paths"]["features_dir"]) / "test_normal"
        clip_files = list(feature_base.glob(f"{prefix}_clip_*.pt"))
        if not clip_files:
            for split in ["train", "val", "test_anomaly"]:
                alt_path = Path(self.cfg["paths"]["features_dir"]) / split
                clip_files = list(alt_path.glob(f"{prefix}_clip_*.pt"))
                if clip_files:
                    logging.info(f"Найдено в {split}/")
                    break
        if not clip_files:
            logging.warning(f"Не найдены фичи для {video_path.name}")
            return []
        results = []
        for clip_path in clip_files:
            alert, score = self.detect_from_features(clip_path, hint)
            results.append({"clip": clip_path.name, "alert": alert, "score": score})
        triggered = sum(1 for r in results if r["alert"])
        logging.info(f"{Path(video_path).name}: {triggered}/{len(results)} алертов")
        return results