#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
import sys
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

# Флаг для Windows (triton не поддерживается)
IS_WINDOWS = sys.platform == 'win32'

class ThresholdEnsemble:
    """Ансамбль порогов: для каждого типа инцидента свой множитель."""
    def __init__(self, types, base_thr):
        self.base = base_thr
        multipliers = {"normal":1.0}
        self.thresholds = {t: base_thr * multipliers.get(t, 1.3) for t in types}
        logging.info(f"Пороги: { {t: f'{v:.4f}' for t,v in self.thresholds.items()} }")

    def get_alert(self, score, hint="normal"):
        return score > self.thresholds.get(hint, self.base * 1.3)

def evaluate_and_ensemble(cfg, norm_stats):
    """Оценивает модель на тестовых данных, вычисляет порог, строит t-SNE и гистограммы,
       а также выполняет детальный анализ ошибок (FP/FN) с выводом имён проблемных файлов."""
    from utils import set_seed
    set_seed(cfg.get("seed", 42))
    
    logging.info("Оценка + ансамблирование...")
    checkpoint_path = f"{cfg['paths']['models_dir']}/best_ae.pth"
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model = MultimodalFeatureAE(latent_dim=cfg["model"]["latent_dim"]).to(DEVICE)
    model.load_state_dict(strip_compile_prefix(ckpt["state"]), strict=True)
    model.eval()
    # Включаем torch.compile только если не Windows и версия PyTorch >= 2.0
    if not IS_WINDOWS and torch.__version__ >= "2.0":
        try:
            model = torch.compile(model)
        except Exception as e:
            logging.warning(f"torch.compile не удался: {e}")
    else:
        logging.info(f"torch.compile пропущен (причина: {'Windows' if IS_WINDOWS else 'старая версия PyTorch'})")

    # Функция для получения ошибок, латентных векторов и имён файлов
    def get_errors_latents_names(split_path, max_samples=None):
        ds = IndustrialFeatureDataset(split_path, **norm_stats, augment=False)
        loader = DataLoader(ds, batch_size=16, pin_memory=True)
        errors, fused_vecs = [], []
        # Получаем имена файлов (порядок соответствует датасету)
        file_names = [Path(f).stem for f in ds.files]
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
        # Обрезаем до max_samples, если задано
        if max_samples:
            errors = errors[:max_samples]
            fused_vecs = fused_vecs[:max_samples]
            file_names = file_names[:max_samples]
        return np.array(errors), np.array(fused_vecs), file_names

    # Получаем данные для всех клипов (без ограничения)
    norm_err, norm_fused, norm_names = get_errors_latents_names(f"{cfg['paths']['features_dir']}/test_normal")
    anom_err, anom_fused, anom_names = get_errors_latents_names(f"{cfg['paths']['features_dir']}/test_anomaly")

    if len(norm_err) == 0 or len(anom_err) == 0:
        logging.error("Нет тестовых данных")
        return 1.0, ThresholdEnsemble(cfg["inference"]["ensemble_types"], 1.0)

    # Метрики и порог
    y_true = np.concatenate([np.zeros(len(norm_err)), np.ones(len(anom_err))])
    scores = np.concatenate([norm_err, anom_err])
    auc = roc_auc_score(y_true, scores)
    threshold = float(np.percentile(norm_err, cfg["inference"]["initial_percentile"]))
    y_pred = (scores > threshold).astype(int)
    f1 = f1_score(y_true, y_pred)
    ensemble = ThresholdEnsemble(cfg["inference"]["ensemble_types"], threshold)
    logging.info(f"Метрики: AUC={auc:.4f} | F1={f1:.4f} | Threshold={threshold:.4f}")

    # Анализ ошибок
    fp_indices = np.where(y_pred[:len(norm_err)] == 1)[0]
    fn_indices = np.where(y_pred[len(norm_err):] == 0)[0]
    fp_files = [norm_names[i] for i in fp_indices]
    fn_files = [anom_names[i] for i in fn_indices]

    print("\n=== Анализ ошибок классификации ===")
    print(f"Ложные срабатывания (FP): {len(fp_files)}")
    for f in fp_files:
        print(f"  NORMAL -> INCIDENT: {f}")
    print(f"\nПропуски (FN): {len(fn_files)}")
    for f in fn_files:
        print(f"  ANOMALY -> NORMAL: {f}")

    # Сохраняем отчёт об ошибках
    logs_dir = Path(cfg['paths']['logs_dir'])
    report_path = logs_dir / "classification_errors.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== ОТЧЁТ ОБ ОШИБКАХ КЛАССИФИКАЦИИ ===\n\n")
        f.write(f"ROC-AUC: {auc:.4f}\n")
        f.write(f"F1: {f1:.4f}\n")
        f.write(f"Threshold: {threshold:.4f}\n\n")
        f.write(f"Ложные срабатывания (NORMAL -> INCIDENT):\n")
        for name in fp_files:
            f.write(f"  {name}\n")
        f.write(f"\nПропуски (ANOMALY -> NORMAL):\n")
        for name in fn_files:
            f.write(f"  {name}\n")
    logging.info(f"Отчёт об ошибках сохранён в {report_path}")

    # Визуализация
    try:
        # Используем все точки для t-SNE (если их не слишком много)
        n_norm = len(norm_fused)
        n_anom = len(anom_fused)
        if n_norm > 0 and n_anom > 0:
            # Объединяем признаки для t-SNE
            vis = np.vstack([norm_fused, anom_fused])
            labels = np.concatenate([np.zeros(n_norm), np.ones(n_anom)])
            # Определяем типы точек для раскраски
            point_types = []
            for i in range(len(labels)):
                if i < n_norm:
                    if y_pred[i] == 1:
                        point_types.append("FP")
                    else:
                        point_types.append("TN")
                else:
                    if y_pred[i] == 1:
                        point_types.append("TP")
                    else:
                        point_types.append("FN")

            print("Выполняется t-SNE (может занять некоторое время)...")
            tsne = TSNE(n_components=2, perplexity=min(30, len(vis)//3), random_state=42)
            embed = tsne.fit_transform(vis)

            plt.figure(figsize=(12, 10))
            colors = {"TN": "green", "TP": "red", "FP": "orange", "FN": "blue"}
            markers = {"TN": "o", "TP": "o", "FP": "^", "FN": "s"}
            for pt_type in ["TN", "TP", "FP", "FN"]:
                idx = [i for i, t in enumerate(point_types) if t == pt_type]
                if idx:
                    plt.scatter(embed[idx, 0], embed[idx, 1],
                                c=colors[pt_type], marker=markers[pt_type],
                                alpha=0.7, label=pt_type, s=50)
            plt.title(f"t-SNE латентного пространства | AUC={auc:.3f} | F1={f1:.3f}")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.savefig(logs_dir / "tsne_latent_with_errors.png", dpi=150)
            plt.close()
            logging.info(f"t-SNE с выделением ошибок сохранён в {logs_dir / 'tsne_latent_with_errors.png'}")

            # Также сохраняем обычный t-SNE (без выделения) для сравнения
            plt.figure(figsize=(10, 8))
            plt.scatter(embed[labels==0,0], embed[labels==0,1], c='green', alpha=0.7, label='Normal')
            plt.scatter(embed[labels==1,0], embed[labels==1,1], c='red', alpha=0.7, label='Anomaly')
            plt.title(f"t-SNE | AUC={auc:.3f} | F1={f1:.3f}")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.savefig(logs_dir / "tsne_latent.png", dpi=150)
            plt.close()
       
        # Если недостаточно точек для t-SNE, строим только гистограмму
        plt.figure(figsize=(8,4))
        if len(norm_err):
            plt.hist(norm_err, bins=30, alpha=0.7, label='Normal', color='green')
        if len(anom_err):
            plt.hist(anom_err, bins=30, alpha=0.7, label='Anomaly', color='red')
        plt.axvline(threshold, color='blue', linestyle='--', label=f'Threshold ({cfg["inference"]["initial_percentile"]}%)')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(logs_dir / "error_hist.png", dpi=150)
        plt.close()
    except Exception as e:
        logging.warning(f"Ошибка визуализации: {e}")

    # Сохраняем метрики и списки FP/FN в JSON
    metrics = {
        "ROC-AUC": float(auc),
        "F1-Score": float(f1),
        "Threshold": float(threshold),
        "FPR": float(np.mean(y_pred[:len(norm_err)])),
        "FP_count": len(fp_files),
        "FN_count": len(fn_files),
        "FP_files": fp_files,
        "FN_files": fn_files
    }
    with open(logs_dir / "eval_metrics.json", "w") as f:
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
        # Включаем torch.compile только если не Windows и версия PyTorch >= 2.0
        if not IS_WINDOWS and torch.__version__ >= "2.0":
            try:
                self.model = torch.compile(self.model)
            except Exception as e:
                logging.warning(f"torch.compile не удался: {e}")
        else:
            logging.info(f"torch.compile пропущен (причина: {'Windows' if IS_WINDOWS else 'старая версия PyTorch'})")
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
    
if __name__ == "__main__":
    from utils import set_seed   
    set_seed(CONFIG.get("seed", 42))   
    
    # Если запускаем как скрипт, выполняем оценку
    # Загружаем нормализационные статистики из тренировочных данных
    train_ds = IndustrialFeatureDataset(CONFIG["paths"]["features_dir"] + "/train", augment=False)
    norm_stats = {
        "vid_mean": train_ds.vid_mean,
        "vid_std": train_ds.vid_std,
        "aud_mean": train_ds.aud_mean,
        "aud_std": train_ds.aud_std
    }
    threshold, _ = evaluate_and_ensemble(CONFIG, norm_stats)
    print(f"\nПорог аномалии: {threshold:.4f}")