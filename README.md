# Мультимодальное обнаружение аномалий в промышленном видео

## Описание проекта

Данный проект реализует систему обнаружения аномалий (инцидентов) на основе анализа видео- и аудиопотоков. В основе лежит мультимодальный автоэнкодер, который объединяет признаки, извлечённые из видео (через VideoMAE) и аудио (через AST), и обучается восстанавливать нормальные (без инцидентов) клипы.

Аномалии выявляются по величине ошибки реконструкции: чем выше ошибка, тем вероятнее инцидент.

Для сравнения используются два унимодальных базлайна:

- видео-автоэнкодер;
- аудио-автоэнкодер.

Все модели обучаются только на нормальных данных, а порог аномалии вычисляется на валидационной или тестовой выборке нормальных клипов.

---

## Основные возможности

1. Извлечение признаков с помощью предобученных бэкбонов:
   - Видео: VideoMAE-base
   - Аудио: AST

2. Мультимодальный автоэнкодер с контрастивным регуляризатором.

3. Гибкая настройка аугментаций.

4. Динамическая адаптация порога обнаружения.

5. Визуализация результатов:
   - графики обучения;
   - t-SNE проекция;
   - гистограммы ошибок.

6. Сохранение отчётов об ошибках.

7. Поддержка GPU (CUDA) и смешанной точности.

8. Кроссплатформенность.

---

## Структура проекта

```text
├── detector
├── models
├── av_safegan
├── data
├── features
├── config.py
├── data_preprocessing.py
├── dataset.py
├── feature_extraction.py
├── model.py
├── training.py
├── inference.py
├── inference_with_analysis.py
├── inference_with_analysis_script.py
├── baseline_models.py
├── train_video_baseline.py
├── train_audio_baseline.py
├── baseline_video_inference_with_analysis.py
├── baseline_audio_inference_with_analysis.py
├── collect_baseline_stats.py
├── check_normalization.py
├── logging_setup.py
├── utils.py
├── main.py
├── requirements.txt
└── README.md
```

## Установка

### Требования

- Python 3.8+
- PyTorch 2.0+
- CUDA (опционально)

### Клонирование

```bash
git clone <repository-url>
cd <project-folder>
```

### Создание окружения

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Установка FFmpeg

```text
Linux:   sudo apt install ffmpeg
macOS:   brew install ffmpeg
Windows: скачать с ffmpeg.org и добавить в PATH
```

---

## Структура данных

```text
data/
└── raw/
    ├── train/
    │   ├── video/
    │   └── audio/
    ├── val/
    │   ├── video/
    │   └── audio/
    ├── test_normal/
    │   ├── video/
    │   └── audio/
    └── test_anomaly/
        ├── video/
        └── audio/
```

---

## Запуск

### Полный пайплайн

```bash
python main.py
```

### Обучение базлайнов

```bash
python train_video_baseline.py
python train_audio_baseline.py
```

### Анализ мультимодальной модели

```bash
python inference_with_analysis_script.py
```

### Проверка нормализации

```bash
python check_normalization.py
```

---

## Выходные данные

Результаты сохраняются в каталоге `logs/`:

- training_curves.png
- tsne_latent.png
- tsne_latent_with_errors.png
- error_hist.png
- classification_errors.txt
- eval_metrics.json

Модели сохраняются в каталоге `models/`:

- best_ae.pth
- video_baseline_best.pth
- audio_baseline_best.pth

---

## Воспроизводимость

Используется фиксированный seed (`42`) и функция `set_seed()`. Также применяется `worker_init_fn=seed_worker` для DataLoader.

`torch.compile` отключён для повышения воспроизводимости результатов.

---

## Зависимости

Полный список библиотек приведён в файле `requirements.txt`.
