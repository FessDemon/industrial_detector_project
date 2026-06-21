#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import random
import csv
from pathlib import Path
import numpy as np
import torch
import decord
import torchaudio
import logging
from config import CONFIG

# Настройка Decord для работы с тензорами PyTorch
decord.bridge.set_bridge('torch')

class RawAugmenter:
    """Выполняет аугментации видео и аудио на уровне тензоров."""
    def __init__(self, cfg):
        self.cfg = cfg["augmentation"]
        self.prob = self.cfg["prob_augment"]
        self.vid_brightness = self.cfg["vid_brightness"]
        self.vid_contrast = self.cfg["vid_contrast"]
        self.vid_noise = self.cfg["vid_noise_sigma"]
        self.aud_noise = self.cfg["aud_noise_sigma"]
        self.aud_gain_min, self.aud_gain_max = self.cfg["aud_gain_range"]
        self.aud_shift_ms = self.cfg["aud_shift_ms"]

    def augment_video(self, frames):
        if random.random() > self.prob:
            return frames
        T, C, H, W = frames.shape
        if random.random() > 0.5:
            factor = random.uniform(1 - self.vid_brightness, 1 + self.vid_brightness)
            frames = frames * factor
        if random.random() > 0.5:
            mean = frames.mean(dim=(1,2,3), keepdim=True)
            factor = random.uniform(1 - self.vid_contrast, 1 + self.vid_contrast)
            frames = mean + (frames - mean) * factor
        if random.random() > 0.5:
            frames = frames + torch.randn_like(frames) * self.vid_noise
        if random.random() > 0.5 and T > 2:
            idx = random.randint(1, T-2)
            frames[idx] = (frames[idx-1] + frames[idx+1]) / 2
        return torch.clamp(frames, 0, 1)

    def augment_audio(self, waveform, sample_rate):
        if random.random() > self.prob:
            return waveform
        if random.random() > 0.5:
            gain = random.uniform(self.aud_gain_min, self.aud_gain_max)
            waveform = waveform * gain
        if random.random() > 0.5:
            waveform = waveform + torch.randn_like(waveform) * self.aud_noise
        if random.random() > 0.5:
            shift_samples = int(random.uniform(-self.aud_shift_ms, self.aud_shift_ms) * sample_rate / 1000)
            if shift_samples > 0:
                waveform = torch.cat([torch.zeros(1, shift_samples), waveform[:, :-shift_samples]], dim=1)
            elif shift_samples < 0:
                waveform = torch.cat([waveform[:, -shift_samples:], torch.zeros(1, -shift_samples)], dim=1)
        return waveform

def find_matching_pairs(video_dir, audio_dir):
    video_dir, audio_dir = Path(video_dir), Path(audio_dir)
    vid_files = {f.stem: f for f in video_dir.glob("*.mp4")}
    aud_files = {f.stem: f for f in audio_dir.glob("*.wav")}
    pairs = [(vid_files[k], aud_files[k]) for k in vid_files.keys() & aud_files.keys()]
    logging.info(f"Найдено {len(pairs)} синхронизированных пар")
    return pairs

def split_video_to_clips(video_path, output_dir, duration=5, step=2, fps=30, size=224, vid_frames=16):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0), width=size, height=size)
    except Exception as e:
        logging.error(f"Ошибка {video_path.name}: {e}")
        return []
    total_frames = len(vr)
    total_duration = total_frames / fps
    clips = []
    for start_sec in np.arange(0, total_duration - duration + 0.1, step):
        start_frame = int(start_sec * fps)
        end_frame = min(start_frame + int(duration * fps), total_frames)
        if end_frame - start_frame < vid_frames:
            continue
        indices = torch.linspace(start_frame, end_frame - 1, vid_frames, dtype=torch.long)
        try:
            frames = vr.get_batch(indices).permute(0, 3, 1, 2) / 255.0
            clip_name = f"{video_path.stem}_clip_{int(start_sec):04d}.pt"
            torch.save(frames, output_dir / clip_name)
            clips.append(output_dir / clip_name)
        except Exception as e:
            logging.warning(f"Пропущен клип {start_sec}s: {e}")
    logging.info(f"{video_path.name}: создано {len(clips)} клипов")
    return clips

def split_audio_to_clips(audio_path, output_dir, duration=5, step=2, sample_rate=16000):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        wave, sr = torchaudio.load(str(audio_path))
    except Exception as e:
        logging.error(f"Ошибка {audio_path.name}: {e}")
        return []
    if wave.shape[0] > 1:
        wave = wave.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        wave = torchaudio.functional.resample(wave, sr, sample_rate)
    total_samples = wave.shape[1]
    clip_samples = int(duration * sample_rate)
    step_samples = int(step * sample_rate)
    clips = []
    for start in range(0, total_samples - clip_samples + 1, step_samples):
        clip = wave[:, start:start + clip_samples]
        clip_name = f"{audio_path.stem}_clip_{int(start / sample_rate):04d}.pt"
        torch.save(clip, output_dir / clip_name)
        clips.append(output_dir / clip_name)
    return clips

def process_raw_files(video_dir, audio_dir, clips_output_dir, split_name="train"):
    logging.info(f"Обработка {split_name}")
    pairs = find_matching_pairs(video_dir, audio_dir)
    vid_clips_dir = Path(clips_output_dir) / split_name / "video"
    aud_clips_dir = Path(clips_output_dir) / split_name / "audio"
    meta_file = Path(CONFIG["paths"]["metadata_dir"]) / "file_index.csv"
    if split_name == "train" and meta_file.exists():
        meta_file.unlink()
    processed = 0
    for vid_path, aud_path in pairs:
        try:
            vid_clips = split_video_to_clips(
                vid_path, vid_clips_dir,
                duration=CONFIG["clip"]["duration"], step=CONFIG["clip"]["step"],
                fps=CONFIG["clip"]["fps"], size=CONFIG["clip"]["vid_size"],
                vid_frames=CONFIG["clip"]["vid_frames"]
            )
            aud_clips = split_audio_to_clips(
                aud_path, aud_clips_dir,
                duration=CONFIG["clip"]["duration"], step=CONFIG["clip"]["step"],
                sample_rate=CONFIG["clip"]["sample_rate"]
            )
            vid_names = {f.stem for f in vid_clips}
            aud_names = {f.stem for f in aud_clips}
            synced = vid_names & aud_names
            with open(meta_file, "a", newline='') as f:
                writer = csv.writer(f)
                for name in synced:
                    writer.writerow([split_name, name, str(vid_clips_dir/f"{name}.pt"), str(aud_clips_dir/f"{name}.pt")])
            processed += len(synced)
            if synced:
                logging.info(f"{vid_path.name}: {len(synced)} клипов")
        except Exception as e:
            logging.error(f"Ошибка {vid_path.name}: {e}")
    logging.info(f"{split_name}: всего {processed} клипов")
    return processed