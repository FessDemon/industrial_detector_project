#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
av_inference.py
Класс для инференса AV-SafeGAN на видеофайлах или веб-камере.
"""

import time
import numpy as np
import torch
import cv2
import librosa
import pyaudio
import threading
from collections import deque
from pathlib import Path
from typing import Optional

from av_config import AV_CONFIG, DEVICE, MODELS_DIR
from av_model import AVSafeGAN


class AVSafeGANInference:
    def __init__(self, model: AVSafeGAN, threshold: float, config: dict = None):
        self.model = model.to(DEVICE)
        self.model.eval()
        self.config = config if config else AV_CONFIG
        self.threshold = threshold

        self.video_buffer = deque(maxlen=self.config["video_seq_len"])
        self.audio_buffer = deque(maxlen=self.config["inference_queue_size"])
        self.score_history = deque(maxlen=self.config["inference_window_size"])

    def preprocess_video_frame(self, frame: np.ndarray) -> np.ndarray:
        frame = cv2.resize(frame, (self.config["video_width"], self.config["video_height"]))
        frame = frame / 255.0
        frame = frame.transpose(2, 0, 1)
        return frame

    def add_frame(self, frame: np.ndarray):
        processed = self.preprocess_video_frame(frame)
        self.video_buffer.append(processed)

    def add_audio_chunk(self, audio_chunk: np.ndarray):
        self.audio_buffer.append(audio_chunk)

    def _audio_to_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        required = int(self.config["audio_sample_rate"] * self.config["audio_duration"])
        if len(audio) < required:
            audio = np.pad(audio, (0, required - len(audio)))
        else:
            audio = audio[:required]
        mel = librosa.feature.melspectrogram(y=audio, sr=self.config["audio_sample_rate"],
                                             n_mels=self.config["n_mels"], hop_length=512, n_fft=2048)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
        result = mel_db.T
        if result.shape[0] < self.config["audio_time_frames"]:
            pad = self.config["audio_time_frames"] - result.shape[0]
            result = np.pad(result, ((0, pad), (0, 0)), mode="constant")
        else:
            result = result[:self.config["audio_time_frames"]]
        return result.astype(np.float32)

    def detect(self) -> Optional[dict]:
        if len(self.video_buffer) < self.config["video_seq_len"]:
            return None

        video = np.array(list(self.video_buffer))
        video_tensor = torch.tensor(video, dtype=torch.float32).unsqueeze(0)
        video_tensor = video_tensor.permute(0, 2, 1, 3, 4).to(DEVICE)

        if len(self.audio_buffer) > 0:
            audio = np.mean(list(self.audio_buffer), axis=0) if len(self.audio_buffer) > 1 else self.audio_buffer[-1]
            audio_spec = self._audio_to_spectrogram(audio)
        else:
            audio_spec = np.zeros((self.config["audio_time_frames"], self.config["n_mels"]), dtype=np.float32)

        audio_tensor = torch.tensor(audio_spec, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        score, v_err, a_err = self.model.compute_anomaly_score(video_tensor, audio_tensor)
        self.score_history.append(score)
        smoothed = np.mean(self.score_history)
        is_anomaly = smoothed > self.threshold

        return {
            "is_anomaly": is_anomaly,
            "score": smoothed,
            "video_error": v_err,
            "audio_error": a_err
        }

    def run_webcam(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Не удалось открыть веб-камеру")
            return

        # Аудио-захват (опционально)
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paFloat32, channels=1, rate=self.config["audio_sample_rate"],
                        input=True, frames_per_buffer=1024)
        chunk_size = int(self.config["audio_sample_rate"] * 0.5)
        audio_chunk_buffer = []

        print("Запуск детекции. Нажмите 'q' для выхода.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Аудио
            try:
                data = np.frombuffer(stream.read(chunk_size, exception_on_overflow=False), dtype=np.float32)
                audio_chunk_buffer.extend(data)
                required_samples = int(self.config["audio_sample_rate"] * self.config["audio_duration"])
                if len(audio_chunk_buffer) >= required_samples:
                    self.add_audio_chunk(np.array(audio_chunk_buffer[:required_samples]))
                    audio_chunk_buffer = audio_chunk_buffer[required_samples:]
            except:
                pass

            self.add_frame(frame)
            res = self.detect()
            if res and res["is_anomaly"]:
                cv2.rectangle(frame, (0,0), (frame.shape[1], frame.shape[0]), (0,0,255), 3)
                cv2.putText(frame, "ANOMALY", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            if res:
                cv2.putText(frame, f"Score: {res['score']:.3f} / Thr: {self.threshold:.3f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.imshow("AV-SafeGAN Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        stream.stop_stream()
        stream.close()
        p.terminate()
        cv2.destroyAllWindows()