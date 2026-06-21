# -*- coding: utf-8 -*-
"""
Основной класс детектора реального времени.
Содержит логику обработки клипов, обновления порога, логирования инцидентов.
"""

import os
import csv
import time
import logging
import numpy as np
from pathlib import Path
from collections import deque
from datetime import datetime
from typing import Optional, List, Dict, Tuple, Callable

import torch
import cv2
from .config import CONFIG, DEVICE, MODELS_DIR, LOGS_DIR, INCIDENTS_DIR
from .models import MultimodalFeatureAE, strip_compile_prefix
from .extractor import FeatureExtractor
from .utils import play_beep, archive_log_file

# Попытка импорта decord и librosa (опционально)
try:
    import decord
    HAS_DECORD = True
except ImportError:
    HAS_DECORD = False
    logging.warning("decord не установлен. Установите: pip install decord")

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    logging.warning("librosa не установлен. Установите: pip install librosa")


class RealTimeDetector:
    """
    Детектор аномалий в реальном времени.

    Обрабатывает видео (и опционально аудио) клипами, вычисляет ошибку восстановления
    автоэнкодером и сравнивает с динамическим порогом.

    Атрибуты:
        threshold (float): Текущий порог аномальности.
        initial_phase (bool): Флаг начальной фазы сбора статистики (первые 10 сек).
        reference_mean (float): Медиана ошибок на нормальных данных.
        manual_update_needed (bool): Нужно ли ручное обновление порога.
        incidents (List[Dict]): Список зафиксированных инцидентов.
        log_file (Path): Путь к CSV-файлу лога.
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Инициализирует детектор, загружает модель и настраивает буферы.

        Args:
            model_path: Путь к файлу модели (.pth). Если None, ищет в models/best_ae.pth.

        Raises:
            FileNotFoundError: Если модель не найдена.
        """
        self.cfg = CONFIG
        self.device = DEVICE
        self.extractor = FeatureExtractor()

        if model_path is None:
            model_path = MODELS_DIR / "best_ae.pth"
        else:
            model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Модель не найдена: {model_path}")

        checkpoint = torch.load(str(model_path), map_location=self.device)

        # Инициализация модели
        self.model = MultimodalFeatureAE(
            latent_dim=CONFIG["model"]["latent_dim"]
        ).to(self.device)
        self.model.load_state_dict(strip_compile_prefix(checkpoint["state"]), strict=False)
        self.model.eval()
        logging.info("Автоэнкодер загружен")

        # Загрузка статистик нормализации (если есть)
        if "meta" in checkpoint and "norm_stats" in checkpoint["meta"]:
            ns = checkpoint["meta"]["norm_stats"]
            self.vid_mean = ns["vid_mean"].to(self.device)
            self.vid_std = ns["vid_std"].to(self.device)
            self.aud_mean = ns["aud_mean"].to(self.device)
            self.aud_std = ns["aud_std"].to(self.device)
        else:
            logging.warning("Статистики нормализации не найдены, используются заглушки")
            self.vid_mean = torch.zeros(768).to(self.device)
            self.vid_std = torch.ones(768).to(self.device)
            self.aud_mean = torch.zeros(768).to(self.device)
            self.aud_std = torch.ones(768).to(self.device)

        # Порог из модели или начальное значение
        if "meta" in checkpoint and "threshold" in checkpoint["meta"]:
            self.threshold = checkpoint["meta"]["threshold"]
            logging.info(f"Загружен начальный порог из модели: {self.threshold:.4f}")
        else:
            self.threshold = 1.0
            logging.warning("Порог не найден в модели, используется 1.0")

        # Буферы для адаптивного порога
        self.normal_scores_buffer = deque(maxlen=CONFIG["inference"]["sliding_window_size"])
        self.update_counter = 0

        # Состояние инициализации
        self.initial_phase = True
        self.initial_scores = []
        self.reference_mean = None
        self.manual_update_needed = False
        self.initial_duration = 10.0  # секунд

        # Счётчик нормальных клипов для автоматического понижения порога
        self.consecutive_normal = 0

        # Лог инцидентов
        self.incidents: List[Dict] = []
        self.log_file = LOGS_DIR / "incidents_log.csv"

        # Защита от частых оповещений
        self.last_alert_time = 0
        self.alert_cooldown = 2.0

        # Флаг остановки для потоков
        self._stop_flag = False

    def _normalize(self, vid_feat: torch.Tensor, aud_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Нормализует признаки с использованием сохранённых средних и стандартных отклонений."""
        vid = (vid_feat.to(self.device) - self.vid_mean) / self.vid_std
        aud = (aud_feat.to(self.device) - self.aud_mean) / self.aud_std
        return vid, aud

    def compute_score(self, vid_feat: torch.Tensor, aud_feat: torch.Tensor) -> float:
        """
        Вычисляет ошибку восстановления (MAE) для пары признаков.

        Returns:
            Средняя абсолютная ошибка (скаляр).
        """
        vid_norm, aud_norm = self._normalize(vid_feat, aud_feat)
        with torch.no_grad():
            recon, _ = self.model(vid_norm.unsqueeze(0), aud_norm.unsqueeze(0))
            target = torch.cat([vid_norm.unsqueeze(0), aud_norm.unsqueeze(0)], dim=1)
            mae = (recon - target).abs().mean().item()
        return mae

    def _update_manual_flag(self):
        """
        Обновляет флаг необходимости ручного обновления порога.
        Если порог значительно ниже медианы, требуется ручное обновление.
        """
        if self.reference_mean is not None:
            # Если порог > среднего*1.03 – автоматически снижаем до среднего
            if self.threshold > self.reference_mean * 1.03:
                self.manual_update_needed = False
                self.threshold = self.reference_mean
            # Если порог < среднего*0.99 – требуется ручное обновление
            elif self.threshold < self.reference_mean * 0.99:
                self.manual_update_needed = True
            else:
                self.manual_update_needed = False

    def _smooth_update_threshold(self, candidate: float):
        """
        Плавно обновляет порог с использованием экспоненциального скользящего среднего.

        Args:
            candidate: Новое значение порога (например, квантиль).
        """
        alpha = CONFIG["inference"]["alpha"]
        new_thr = alpha * self.threshold + (1 - alpha) * candidate
        self.threshold = new_thr
        logging.debug(f"Плавное обновление порога: {new_thr:.4f} (candidate={candidate:.4f})")

    def detect_clip(self, vid_feat: torch.Tensor, aud_feat: torch.Tensor,
                    current_time_sec: float) -> Tuple[bool, float]:
        """
        Обрабатывает один клип: вычисляет ошибку, обновляет порог и определяет аномалию.

        Args:
            vid_feat: Видео-признаки.
            aud_feat: Аудио-признаки.
            current_time_sec: Текущее время от начала обработки (для инициализации).

        Returns:
            (alert, score): флаг аномалии и значение ошибки.
        """
        score = self.compute_score(vid_feat, aud_feat)

        # Начальная фаза сбора статистики
        if self.initial_phase:
            self.initial_scores.append(score)
            if current_time_sec >= self.initial_duration:
                self.initial_phase = False
                # Используем медиану для устойчивости
                mean_init = np.median(self.initial_scores)
                self.reference_mean = mean_init
                # Устанавливаем порог как квантиль собранных данных
                quantile = CONFIG["inference"]["quantile"]
                candidate = np.percentile(self.initial_scores, quantile * 100)
                self.threshold = candidate
                # Заполняем буфер нормальными скорами
                self.normal_scores_buffer.extend(self.initial_scores)
                self._update_manual_flag()
                logging.info(f"Инициализация завершена. median={mean_init:.4f}, порог={self.threshold:.4f}")
            return False, score

        # Обычный режим
        alert = score > self.threshold

        if not alert:
            # Нормальный клип – добавляем в буфер
            self.normal_scores_buffer.append(score)
            self.update_counter += 1
            self.consecutive_normal += 1

            # Автоматическое понижение порога при длительном отсутствии аномалий
            if self.consecutive_normal >= CONFIG["inference"]["consecutive_normal_limit"]:
                if len(self.normal_scores_buffer) >= 10:
                    percentile_95 = np.percentile(list(self.normal_scores_buffer), 95)
                    if percentile_95 < self.threshold:
                        self._smooth_update_threshold(percentile_95)
                        self.consecutive_normal = 0
                        logging.info(f"Автоматическое понижение порога до {self.threshold:.4f}")

            # Обновление порога по стандартному правилу (если порог > среднего*1.3)
            if self.update_counter >= CONFIG["inference"]["update_every"] and len(self.normal_scores_buffer) >= 10:
                if self.threshold > self.reference_mean * 1.3:
                    candidate = np.percentile(list(self.normal_scores_buffer),
                                              CONFIG["inference"]["quantile"] * 100)
                    self._smooth_update_threshold(candidate)
                    self.update_counter = 0
                    self._update_manual_flag()
                    logging.debug(f"Автообновление порога (повышение): {self.threshold:.4f}")
                else:
                    self._update_manual_flag()
        else:
            # Аномалия – сбрасываем счётчик нормальных клипов
            self.consecutive_normal = 0
            self._update_manual_flag()

        return alert, score

    def manual_update(self) -> bool:
        """
        Ручное обновление порога (вызывается по кнопке "Норма").

        Returns:
            True если обновление выполнено, иначе False.
        """
        if self.manual_update_needed:
            if len(self.normal_scores_buffer) >= 10:
                candidate = np.percentile(list(self.normal_scores_buffer),
                                          CONFIG["inference"]["quantile"] * 100)
                self._smooth_update_threshold(candidate)
                self.manual_update_needed = False
                logging.info(f"Ручное обновление порога: {self.threshold:.4f}")
                return True
            else:
                logging.warning("Недостаточно данных для ручного обновления")
                return False
        return False

    def save_screenshot(self, frame: np.ndarray, prefix: str = "incident") -> Optional[str]:
        """
        Сохраняет скриншот кадра в папку incidents.

        Args:
            frame: Кадр в формате BGR (np.ndarray).
            prefix: Префикс имени файла.

        Returns:
            Путь к сохранённому файлу или None в случае ошибки.
        """
        try:
            INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"{prefix}_{timestamp}.jpg"
            filepath = INCIDENTS_DIR / filename

            if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                logging.error("Невалидный кадр для сохранения")
                return None

            success, encoded = cv2.imencode('.jpg', frame)
            if not success:
                logging.error("Ошибка кодирования JPEG")
                return None

            with open(str(filepath), 'wb') as f:
                f.write(encoded.tobytes())
            logging.info(f"Скриншот сохранён: {filepath}")
            return str(filepath)
        except Exception as e:
            logging.error(f"Исключение при сохранении скриншота: {e}")
            return None

    def log_incident(self, score: float, frame: Optional[np.ndarray] = None):
        """
        Логирует инцидент: сохраняет в список, записывает в CSV и сохраняет скриншот.

        Args:
            score: Значение ошибки.
            frame: Кадр для скриншота (опционально).
        """
        screenshot_path = self.save_screenshot(frame) if frame is not None else None

        incident = {
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "score": round(score, 4),
            "threshold": round(self.threshold, 4),
            "screenshot": screenshot_path if screenshot_path else "ошибка сохранения"
        }
        self.incidents.insert(0, incident)

        # Запись в CSV
        with open(self.log_file, "a", newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([incident["datetime"], "INCIDENT",
                             incident["score"], incident["threshold"],
                             incident["screenshot"]])
        logging.info(f"ИНЦИДЕНТ | ошибка={score:.4f} | порог={self.threshold:.4f}")
        play_beep()

    def load_audio(self, audio_path: str) -> Tuple[torch.Tensor, int]:
        """
        Загружает аудиофайл с помощью librosa (поддерживает большинство форматов).

        Args:
            audio_path: Путь к аудиофайлу.

        Returns:
            (audio_tensor, sample_rate) – тензор формы (1, samples) и частота.

        Raises:
            ImportError: Если librosa не установлен.
            ValueError: Если не удалось загрузить файл.
        """
        if not HAS_LIBROSA:
            raise ImportError("librosa не установлен. Установите: pip install librosa")
        try:
            audio_np, sr = librosa.load(audio_path, sr=None, mono=True)
            audio_tensor = torch.from_numpy(audio_np).float().unsqueeze(0)
            return audio_tensor, sr
        except Exception as e:
            logging.error(f"Ошибка загрузки аудио через librosa: {e}")
            raise ValueError(f"Не удалось загрузить аудиофайл {audio_path}: {e}")

    def process_video_file(self, video_path: str, audio_path: Optional[str] = None,
                           frame_callback: Optional[Callable] = None,
                           stop_flag: Optional[Callable] = None) -> List[Dict]:
        """
        Обрабатывает видеофайл с использованием decord.VideoReader.

        Args:
            video_path: Путь к видеофайлу.
            audio_path: Путь к аудиофайлу (опционально).
            frame_callback: Функция для обновления GUI (frame, alert, score, thr, proc_time).
            stop_flag: Функция, возвращающая True для остановки обработки.

        Returns:
            Список словарей с результатами по каждому клипу.
        """
        if not HAS_DECORD:
            raise ImportError("decord не установлен. Установите: pip install decord")

        try:
            vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
        except Exception as e:
            raise ValueError(f"Не удалось открыть видео через decord: {video_path}\nОшибка: {e}")

        fps = vr.get_avg_fps() or CONFIG["clip"]["fps"]
        total_frames = len(vr)
        frame_width = CONFIG["clip"]["vid_size"]
        frame_height = CONFIG["clip"]["vid_size"]
        clip_duration = CONFIG["clip"]["duration"]
        clip_frames = int(clip_duration * fps)
        step_frames = int(CONFIG["clip"]["step"] * fps)

        # Загрузка аудио
        audio_data = None
        orig_sr = None
        if audio_path and Path(audio_path).exists():
            try:
                audio_data, orig_sr = self.load_audio(audio_path)
            except Exception as e:
                logging.error(f"Ошибка загрузки аудио: {e}")
                raise

        results = []
        frame_buffer = []
        frame_idx = 0

        for i in range(total_frames):
            if self._stop_flag or (stop_flag and stop_flag()):
                break

            try:
                frame_rgb = vr[i].asnumpy()  # RGB
            except Exception as e:
                logging.error(f"Ошибка чтения кадра {i}: {e}")
                frame_idx += 1
                continue

            display_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            frame_resized = cv2.resize(frame_rgb, (frame_width, frame_height))
            frame_buffer.append(frame_resized)

            if len(frame_buffer) >= clip_frames:
                try:
                    start_proc = time.perf_counter()

                    # Выборка кадров для VideoMAE
                    indices = np.linspace(0, clip_frames - 1, CONFIG["clip"]["vid_frames"], dtype=int)
                    selected_frames = [frame_buffer[i] for i in indices]
                    frames_np = np.stack(selected_frames, axis=0) / 255.0
                    frames_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float()
                    vid_feat = self.extractor.extract_video_features(frames_tensor)

                    # Аудио-сегмент
                    if audio_data is not None:
                        start_sample = int(frame_idx / fps * orig_sr)
                        end_sample = start_sample + int(clip_duration * orig_sr)
                        if end_sample <= audio_data.shape[1]:
                            aud_segment = audio_data[:, start_sample:end_sample]
                            aud_feat = self.extractor.extract_audio_features(aud_segment, orig_sr)
                        else:
                            aud_feat = self.aud_mean.cpu()
                    else:
                        aud_feat = self.aud_mean.cpu()

                    current_time = frame_idx / fps
                    alert, score = self.detect_clip(vid_feat, aud_feat, current_time)
                    thr = self.threshold

                    if alert:
                        self.log_incident(score, display_frame)

                    proc_time = time.perf_counter() - start_proc

                    results.append({
                        "time": round(current_time, 2),
                        "alert": alert,
                        "score": round(score, 4),
                        "threshold": round(thr, 4)
                    })

                    if frame_callback and not self.initial_phase:
                        frame_callback(display_frame, alert, score, thr, proc_time)

                    # Сдвиг буфера
                    if step_frames < len(frame_buffer):
                        frame_buffer = frame_buffer[step_frames:]

                except Exception as e:
                    logging.error(f"Ошибка при обработке клипа на кадре {frame_idx}: {e}")
                    results.append({
                        "time": round(frame_idx / fps, 2),
                        "alert": False,
                        "score": 0.0,
                        "threshold": round(self.threshold, 4),
                        "error": str(e)
                    })
                    if step_frames < len(frame_buffer):
                        frame_buffer = frame_buffer[step_frames:]

            frame_idx += 1

        return results

    def get_incidents(self) -> List[Dict]:
        """Возвращает список инцидентов."""
        return self.incidents

    def archive_log(self):
        """Архивирует текущий лог-файл и создаёт новый пустой."""
        archive_log_file(self.log_file)
        self.log_file = LOGS_DIR / "incidents_log.csv"
        if self.log_file.exists():
            try:
                self.log_file.unlink()
            except Exception as e:
                logging.error(f"Ошибка удаления старого лога: {e}")

    def clear_incidents(self):
        """Очищает список инцидентов и архивирует лог."""
        self.archive_log()
        self.incidents.clear()

    def stop(self):
        """Устанавливает флаг остановки для внутренних циклов."""
        self._stop_flag = True

    def cleanup(self):
        """Освобождает ресурсы модели и очищает кэш GPU."""
        logging.info("Освобождение ресурсов модели...")
        if hasattr(self, 'model'):
            del self.model
        if hasattr(self, 'extractor'):
            if hasattr(self.extractor, 'vid_backbone'):
                del self.extractor.vid_backbone
            if hasattr(self.extractor, 'aud_backbone'):
                del self.extractor.aud_backbone
            del self.extractor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info("Ресурсы освобождены")