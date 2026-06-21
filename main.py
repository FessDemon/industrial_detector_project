#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Инициализация логирования должна быть первой
import logging_setup

import logging
import csv
from pathlib import Path

from config import CONFIG, BASE_DIR
from data_preprocessing import process_raw_files
from feature_extraction import BackboneFeatureExtractor
from dataset import IndustrialFeatureDataset
from training import train_model
from inference_with_analysis import evaluate_and_ensemble, RealTimeDetector, ThresholdEnsemble
from demo import generate_demo_features
from utils import set_seed

def main():
    # Фиксация seed (дополнительно, на случай, если логирование не вызвало)
    set_seed(CONFIG.get("seed", 42))

    logging.info("Запуск полного пайплайна")
    raw_dirs = {
        "train": (CONFIG["paths"]["raw_train_vid"], CONFIG["paths"]["raw_train_aud"]),
        "val": (CONFIG["paths"]["raw_val_vid"], CONFIG["paths"]["raw_val_aud"]),
        "test_normal": (CONFIG["paths"]["raw_test_normal_vid"], CONFIG["paths"]["raw_test_normal_aud"]),
        "test_anomaly": (CONFIG["paths"]["raw_test_anomaly_vid"], CONFIG["paths"]["raw_test_anomaly_aud"])
    }

    def has_raw(v, a):
        return Path(v).exists() and Path(a).exists() and (list(Path(v).glob("*.mp4")) or list(Path(a).glob("*.wav")))

    raw_exists = {s: has_raw(v, a) for s, (v, a) in raw_dirs.items()}
    logging.info(f"Сырые данные: { {s:'OK' if v else 'Error' for s,v in raw_exists.items()} }")
    any_raw = any(raw_exists.values())

    if any_raw:
        logging.info("Шаг 1: Разбиение на клипы")
        for split, (vdir, adir) in raw_dirs.items():
            if raw_exists[split]:
                process_raw_files(vdir, adir, CONFIG["paths"]["clips_dir"], split)
        logging.info("Шаг 2: Извлечение признаков (с аугментациями для train)")
        extractor = BackboneFeatureExtractor(CONFIG)
        meta_path = Path(CONFIG["paths"]["metadata_dir"]) / "file_index.csv"
        if not meta_path.exists():
            logging.error("Метафайл не создан")
            return
        with open(meta_path, "r") as f:
            splits_in_meta = {row[0] for row in csv.reader(f) if len(row) >= 4}
        for split in ["train", "val", "test_normal", "test_anomaly"]:
            if split in splits_in_meta:
                extractor.extract_batch_from_metadata(str(meta_path), f"{CONFIG['paths']['features_dir']}/{split}", split)
    else:
        logging.info("Демо-режим: генерация синтетических фичей")
        generate_demo_features()

    train_feat_dir = Path(CONFIG["paths"]["features_dir"]) / "train"
    if not train_feat_dir.exists() or not list(train_feat_dir.glob("*.pt")):
        logging.error("Нет тренировочных фичей")
        return

    logging.info("Вычисление статистики нормализации")
    train_ds = IndustrialFeatureDataset(str(train_feat_dir), augment=False)
    norm_stats = {"vid_mean": train_ds.vid_mean, "vid_std": train_ds.vid_std,
                  "aud_mean": train_ds.aud_mean, "aud_std": train_ds.aud_std}

    logging.info("Обучение модели")
    model = train_model(CONFIG, norm_stats)

    test_norm_dir = Path(CONFIG["paths"]["features_dir"]) / "test_normal"
    test_anom_dir = Path(CONFIG["paths"]["features_dir"]) / "test_anomaly"
    if test_norm_dir.exists() and test_anom_dir.exists() and list(test_norm_dir.glob("*.pt")) and list(test_anom_dir.glob("*.pt")):
        threshold, ensemble = evaluate_and_ensemble(CONFIG, norm_stats)
    else:
        logging.warning("Недостаточно тестовых данных, порог по умолчанию")
        threshold, ensemble = 1.0, ThresholdEnsemble(CONFIG["inference"]["ensemble_types"], 1.0)

    logging.info("Запуск детектора")
    detector = RealTimeDetector(CONFIG, threshold, ensemble, norm_stats)
    if test_norm_dir.exists() and list(test_norm_dir.glob("*.pt")):
        detector.detect_batch_from_dir(str(test_norm_dir), hint="normal", max_samples=20)

    raw_test_vid = Path(CONFIG["paths"]["raw_test_normal_vid"])
    if raw_test_vid.exists() and list(raw_test_vid.glob("*.mp4")):
        vid_path = list(raw_test_vid.glob("*.mp4"))[0]
        feature_dir = Path(CONFIG["paths"]["features_dir"]) / "test_normal"
        prefix = vid_path.stem
        feature_files = list(feature_dir.glob(f"{prefix}_clip_*.pt"))
        if feature_files:
            logging.info(f"Инференс по видео {vid_path.name}")
            for fpath in feature_files[:5]:
                detector.detect_from_features(fpath, hint="normal")

    logging.info("Пайплайн завершён")

if __name__ == "__main__":
    main()