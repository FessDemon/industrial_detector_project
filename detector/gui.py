# -*- coding: utf-8 -*-
"""
Графический интерфейс на Tkinter.
Содержит главное окно, панели управления, видеопревью, график и лог.
"""

import os
import sys
import time
import threading
import logging
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

from .config import CONFIG
from .detector import RealTimeDetector
from .utils import logging


class ScrollableFrame(ttk.Frame):
    """
    Фрейм с вертикальной прокруткой для размещения большого количества виджетов.
    """

    def __init__(self, parent, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Поддержка колесика мыши
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class DetectorApp:
    """
    Главное окно приложения.
    Управляет выбором файлов, запуском анализа, отображением видео,
    графиком аномальности и логом инцидентов.
    """

    def __init__(self, root: tk.Tk, detector: RealTimeDetector):
        """
        Args:
            root: Корневой элемент Tk.
            detector: Экземпляр детектора.
        """
        self.root = root
        self.detector = detector
        self.root.title("Детектор промышленных инцидентов (реальное время)")
        self.root.geometry("1500x850")
        self.root.configure(bg='#f0f0f0')

        # Переменные для путей
        self.video_file_path = tk.StringVar()
        self.audio_file_path = tk.StringVar()
        self.mode_var = tk.StringVar(value="video")

        # Флаги состояния
        self.webcam_running = False
        self.processing = False
        self.analysis_stop_flag = False

        # Буферы для графика
        self.score_history = deque(maxlen=100)
        self.threshold_history = deque(maxlen=100)

        self.create_widgets()
        self.update_incidents_table()
        self.update_performance_monitor()
        self.update_ui_state()
        self.update_status()

        # Обработка закрытия окна
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    # -------------------- Построение интерфейса --------------------
    def create_widgets(self):
        """Создаёт все виджеты GUI."""
        main_container = ttk.Frame(self.root)
        main_container.pack(fill=tk.BOTH, expand=True)

        # Левая часть: видео + управление
        left_frame = ttk.Frame(main_container)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Правая часть: график + лог
        right_frame = ttk.Frame(main_container, width=600)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)
        right_frame.pack_propagate(False)

        # === ЛЕВАЯ ЧАСТЬ ===
        left_scroll = ScrollableFrame(left_frame)
        left_scroll.pack(fill=tk.BOTH, expand=True)
        main = left_scroll.scrollable_frame

        # Режим работы
        mode_frame = ttk.LabelFrame(main, text="Режим работы", padding="10")
        mode_frame.pack(fill=tk.X, pady=(0, 10))
        ttk.Radiobutton(mode_frame, text="📹 Только видео", variable=self.mode_var,
                        value="video", command=self.on_mode_change).pack(side=tk.LEFT, padx=10)
        ttk.Radiobutton(mode_frame, text="🎥+🎤 Видео + Аудио", variable=self.mode_var,
                        value="pair", command=self.on_mode_change).pack(side=tk.LEFT, padx=10)
        ttk.Radiobutton(mode_frame, text="📷 Веб-камера", variable=self.mode_var,
                        value="webcam", command=self.on_mode_change).pack(side=tk.LEFT, padx=10)

        # Выбор файлов
        file_frame = ttk.LabelFrame(main, text="Выбор файлов", padding="10")
        file_frame.pack(fill=tk.X, pady=(0, 10))

        # Видео
        ttk.Label(file_frame, text="Видеофайл:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        ttk.Entry(file_frame, textvariable=self.video_file_path, width=60).grid(row=0, column=1, padx=5, columnspan=3)
        ttk.Button(file_frame, text="Обзор...", command=self.select_video).grid(row=0, column=4, padx=5)
        ttk.Button(file_frame, text="Очистить", command=self.clear_video).grid(row=0, column=5, padx=5)

        # Аудио (скрыто по умолчанию)
        self.audio_label = ttk.Label(file_frame, text="Аудиофайл:")
        self.audio_entry = ttk.Entry(file_frame, textvariable=self.audio_file_path, width=60)
        self.audio_btn = ttk.Button(file_frame, text="Обзор...", command=self.select_audio)
        self.audio_clear = ttk.Button(file_frame, text="Очистить", command=self.clear_audio)
        self.audio_label.grid_remove()
        self.audio_entry.grid_remove()
        self.audio_btn.grid_remove()
        self.audio_clear.grid_remove()

        # Кнопки управления
        btn_frame = ttk.Frame(file_frame)
        btn_frame.grid(row=2, column=0, columnspan=6, pady=10)

        self.analyze_btn = ttk.Button(btn_frame, text="▶ Анализировать", command=self.start_analysis)
        self.analyze_btn.pack(side=tk.LEFT, padx=5)

        self.stop_btn = ttk.Button(btn_frame, text="⏹ Остановить", command=self.stop_analysis, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)

        self.clear_log_btn = ttk.Button(btn_frame, text="🗑 Очистить лог", command=self.clear_log)
        self.clear_log_btn.pack(side=tk.LEFT, padx=5)

        self.normal_btn = ttk.Button(btn_frame, text="✅ Норма", command=self.manual_update, state=tk.DISABLED)
        self.normal_btn.pack(side=tk.LEFT, padx=5)

        # Панель веб-камеры
        self.webcam_panel = ttk.Frame(main)
        self.webcam_start_btn = ttk.Button(self.webcam_panel, text="▶ Старт", command=self.start_webcam)
        self.webcam_stop_btn = ttk.Button(self.webcam_panel, text="⏹ Стоп", command=self.stop_webcam, state=tk.DISABLED)
        self.webcam_status = ttk.Label(self.webcam_panel, text="● Остановлена", foreground="red")
        self.webcam_start_btn.pack(side=tk.LEFT, padx=5)
        self.webcam_stop_btn.pack(side=tk.LEFT, padx=5)
        self.webcam_status.pack(side=tk.LEFT, padx=10)

        # Видеопревью
        video_frame = ttk.LabelFrame(main, text="Видеопоток", padding="10")
        video_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.video_label = ttk.Label(video_frame, text="Выберите файл и нажмите 'Анализировать'",
                                     background='#333', foreground='white', anchor=tk.CENTER)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Информационная панель (порог, время обработки, CPU)
        info_frame = ttk.LabelFrame(main, text="Информация", padding="10")
        info_frame.pack(fill=tk.X, pady=(0, 10))

        thr_frame = ttk.Frame(info_frame)
        thr_frame.pack(fill=tk.X, pady=2)
        ttk.Label(thr_frame, text="Текущий порог (аномальности):", font=('TkDefaultFont', 9, 'bold')).pack(side=tk.LEFT, padx=5)
        self.threshold_label = ttk.Label(thr_frame, text="0.0000", font=('TkDefaultFont', 9, 'bold'), foreground='blue')
        self.threshold_label.pack(side=tk.LEFT, padx=5)

        self.perf_frame = ttk.Frame(info_frame)
        self.perf_frame.pack(fill=tk.X, pady=2)
        ttk.Label(self.perf_frame, text="Время обработки клипа:", font=('TkDefaultFont', 9)).pack(side=tk.LEFT, padx=5)
        self.proc_time_label = ttk.Label(self.perf_frame, text="0.00 с", font=('TkDefaultFont', 9))
        self.proc_time_label.pack(side=tk.LEFT, padx=5)
        ttk.Label(self.perf_frame, text="Загрузка CPU:", font=('TkDefaultFont', 9)).pack(side=tk.LEFT, padx=20)
        self.cpu_label = ttk.Label(self.perf_frame, text="0%", font=('TkDefaultFont', 9))
        self.cpu_label.pack(side=tk.LEFT, padx=5)

        self.on_mode_change()

        # === ПРАВАЯ ЧАСТЬ ===
        # График
        plot_frame = ttk.LabelFrame(right_frame, text="График аномальности", padding="5")
        plot_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        self.fig = Figure(figsize=(6, 3), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("Клип #")
        self.ax.set_ylabel("Score")
        self.ax.set_title("Уровень аномальности")
        self.ax.grid(True, linestyle='--', alpha=0.6)
        self.line_score, = self.ax.plot([], [], 'b-', label='Score')
        self.line_thr, = self.ax.plot([], [], 'r--', label='Порог')
        self.ax.legend(loc='upper right')
        self.fig.tight_layout()

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Лог инцидентов
        log_frame = ttk.LabelFrame(right_frame, text="Лог инцидентов", padding="5")
        log_frame.pack(fill=tk.BOTH, expand=True)

        tree_frame = ttk.Frame(log_frame)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("datetime", "score", "threshold", "screenshot")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=12)
        self.tree.heading("datetime", text="Дата/время")
        self.tree.heading("score", text="Ошибка")
        self.tree.heading("threshold", text="Порог")
        self.tree.heading("screenshot", text="Скриншот")
        self.tree.column("datetime", width=150)
        self.tree.column("score", width=80)
        self.tree.column("threshold", width=80)
        self.tree.column("screenshot", width=200)

        v_scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        h_scroll = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)

        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree.pack(fill=tk.BOTH, expand=True)

        # Статусная строка
        self.status_var = tk.StringVar(value="✅ Готов к работе")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # Запуск периодических обновлений
        self.update_threshold_display()
        self.update_plot()

    # -------------------- Обработчики событий --------------------
    def on_mode_change(self):
        """Изменяет видимость полей аудио и кнопок в зависимости от выбранного режима."""
        mode = self.mode_var.get()
        self.webcam_panel.pack_forget()

        if mode == "pair":
            self.audio_label.grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
            self.audio_entry.grid(row=1, column=1, padx=5, pady=5, columnspan=3)
            self.audio_btn.grid(row=1, column=4, padx=5, pady=5)
            self.audio_clear.grid(row=1, column=5, padx=5, pady=5)
            self.analyze_btn.config(state=tk.NORMAL)
        elif mode == "video":
            self.audio_label.grid_remove()
            self.audio_entry.grid_remove()
            self.audio_btn.grid_remove()
            self.audio_clear.grid_remove()
            self.analyze_btn.config(state=tk.NORMAL)
        else:  # webcam
            self.audio_label.grid_remove()
            self.audio_entry.grid_remove()
            self.audio_btn.grid_remove()
            self.audio_clear.grid_remove()
            self.analyze_btn.config(state=tk.DISABLED)
            self.webcam_panel.pack(fill=tk.X, pady=(0, 10))

    def select_video(self):
        path = filedialog.askopenfilename(
            title="Выберите видеофайл",
            filetypes=[("Видео файлы", "*.mp4 *.avi *.mov"), ("Все файлы", "*.*")]
        )
        if path:
            self.video_file_path.set(path)
            self.status_var.set(f"Выбран видеофайл: {os.path.basename(path)}")

    def clear_video(self):
        self.video_file_path.set("")
        self.status_var.set("Видеофайл очищен")

    def select_audio(self):
        path = filedialog.askopenfilename(
            title="Выберите аудиофайл",
            filetypes=[("Аудио файлы", "*.wav *.mp3 *.flac *.m4a"), ("Все файлы", "*.*")]
        )
        if path:
            self.audio_file_path.set(path)
            self.status_var.set(f"Выбран аудиофайл: {os.path.basename(path)}")

    def clear_audio(self):
        self.audio_file_path.set("")
        self.status_var.set("Аудиофайл очищен")

    def clear_log(self):
        """Очищает лог инцидентов с подтверждением."""
        if messagebox.askyesno("Очистка лога", "Вы уверены, что хотите очистить лог инцидентов?\nТекущий лог будет архивирован."):
            self.detector.clear_incidents()
            for item in self.tree.get_children():
                self.tree.delete(item)
            self.status_var.set("✅ Лог инцидентов очищен и архивирован")

    def manual_update(self):
        """Вызывается при нажатии кнопки 'Норма'."""
        if self.detector.manual_update():
            self.status_var.set("✅ Порог обновлён вручную")
            self.normal_btn.config(state=tk.DISABLED)
        else:
            self.status_var.set("⚠️ Ручное обновление невозможно (недостаточно данных или не требуется)")

    # -------------------- Запуск анализа файла --------------------
    def start_analysis(self):
        """Запускает обработку видеофайла в отдельном потоке."""
        if self.processing:
            return

        video_path = self.video_file_path.get().strip()
        if not video_path or not os.path.exists(video_path):
            messagebox.showerror("Ошибка", "Выберите существующий видеофайл")
            return

        if self.mode_var.get() == "pair":
            audio_path = self.audio_file_path.get().strip()
            if not audio_path or not os.path.exists(audio_path):
                messagebox.showerror("Ошибка", "Выберите существующий аудиофайл")
                return
        else:
            audio_path = None

        self.processing = True
        self.analysis_stop_flag = False
        self.analyze_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set("Анализ видео...")
        self.score_history.clear()
        self.threshold_history.clear()

        # Сброс состояния детектора для нового анализа
        self.detector.initial_phase = True
        self.detector.initial_scores = []
        self.detector.reference_mean = None
        self.detector.manual_update_needed = False
        self.detector.normal_scores_buffer.clear()
        self.detector.update_counter = 0
        self.detector.consecutive_normal = 0
        self.detector._stop_flag = False

        thread = threading.Thread(target=self._process_video, args=(video_path, audio_path), daemon=True)
        thread.start()

    def _process_video(self, video_path, audio_path):
        """Целевая функция потока для обработки файла."""
        def frame_callback(frame, alert, score, thr, proc_time):
            self.root.after(0, self._update_gui, frame, alert, score, thr, proc_time)

        try:
            start_time = time.perf_counter()
            results = self.detector.process_video_file(
                video_path, audio_path,
                frame_callback=frame_callback,
                stop_flag=lambda: self.analysis_stop_flag
            )
            elapsed = time.perf_counter() - start_time
            self.root.after(0, self._on_analysis_complete, results, elapsed)
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Ошибка", f"Критическая ошибка: {str(e)}"))
            self.root.after(0, self._reset_analysis)
            self.status_var.set(f"❌ Ошибка: {str(e)}")

    def _update_gui(self, frame, alert, score, thr, proc_time):
        """Обновляет видеопревью, график и информацию."""
        # Отображение кадра
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img = img.resize((640, 360))
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.config(image=imgtk, text="")
        self.video_label.image = imgtk

        # Обновление графиков
        self.score_history.append(score)
        self.threshold_history.append(thr)

        # Добавление инцидента в таблицу
        if alert:
            self._add_incident_to_tree(self.detector.incidents[0])

        self.proc_time_label.config(text=f"{proc_time:.3f} с")
        self.status_var.set(f"Score: {score:.4f} | Порог: {thr:.4f}")

    def _add_incident_to_tree(self, incident):
        self.tree.insert("", 0, values=(
            incident["datetime"],
            incident["score"],
            incident["threshold"],
            incident["screenshot"] if incident.get("screenshot") else ""
        ))

    def _on_analysis_complete(self, results, elapsed):
        alerts = sum(1 for r in results if r.get("alert", False))
        errors = sum(1 for r in results if "error" in r)
        self._reset_analysis()
        if not self.analysis_stop_flag:
            msg = f"Анализ завершён\n\nОбработано клипов: {len(results)}\nОбнаружено инцидентов: {alerts}\nОшибок при обработке: {errors}\nВремя: {elapsed:.2f} с"
            self.status_var.set(f"✅ Анализ завершён. Инцидентов: {alerts}/{len(results)}. Время: {elapsed:.2f} с")
            messagebox.showinfo("Результат", msg)
        else:
            self.status_var.set(f"⏹ Анализ остановлен. Обработано {len(results)} клипов")

    def _reset_analysis(self):
        self.processing = False
        self.analysis_stop_flag = False
        self.analyze_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)

    def stop_analysis(self):
        if self.processing:
            self.analysis_stop_flag = True
            self.status_var.set("⏹ Анализ остановлен пользователем")

    # -------------------- Веб-камера --------------------
    def start_webcam(self):
        """Запускает поток веб-камеры."""
        self.webcam_running = True
        self.webcam_start_btn.config(state=tk.DISABLED)
        self.webcam_stop_btn.config(state=tk.NORMAL)
        self.webcam_status.config(text="● Работает", foreground="green")
        self.status_var.set("📷 Веб-камера запущена. Детекция активна.")
        self.score_history.clear()
        self.threshold_history.clear()

        # Сброс состояния детектора
        self.detector.initial_phase = True
        self.detector.initial_scores = []
        self.detector.reference_mean = None
        self.detector.manual_update_needed = False
        self.detector.normal_scores_buffer.clear()
        self.detector.update_counter = 0
        self.detector.consecutive_normal = 0
        self.detector._stop_flag = False

        thread = threading.Thread(target=self._webcam_process, daemon=True)
        thread.start()

    def _webcam_process(self):
        """Цикл обработки кадров с веб-камеры."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("Ошибка", "Не удалось открыть веб-камеру"))
            self.root.after(0, self.stop_webcam)
            return

        buffer = []
        frame_width = 640
        frame_height = 480
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        clip_frames = CONFIG["clip"]["vid_frames"]
        step = CONFIG["clip"]["webcam_step"]
        start_time = time.time()
        last_proc_time = 0.0
        frame_counter = 0

        while self.webcam_running and not self.detector._stop_flag:
            ret, frame = cap.read()
            if not ret:
                break

            frame_counter += 1
            # Пропускаем кадры согласно шагу
            if frame_counter % step != 0:
                # Отображаем текущий кадр без анализа
                display_frame = cv2.resize(frame, (frame_width, frame_height))
                rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img = img.resize((640, 360))
                imgtk = ImageTk.PhotoImage(image=img)
                self.root.after(0, lambda img=imgtk: self.video_label.config(image=img, text=""))
                self.video_label.image = imgtk
                continue

            display_frame = cv2.resize(frame, (frame_width, frame_height))
            frame_resized = cv2.resize(frame, (224, 224))
            buffer.append(frame_resized)

            if len(buffer) >= clip_frames:
                try:
                    start_proc = time.perf_counter()
                    frames_np = np.stack(buffer[:clip_frames], axis=0) / 255.0
                    frames_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float()
                    vid_feat = self.detector.extractor.extract_video_features(frames_tensor)
                    aud_feat = self.detector.aud_mean.cpu()  # без аудио

                    current_time = time.time() - start_time
                    alert, score = self.detector.detect_clip(vid_feat, aud_feat, current_time)
                    thr = self.detector.threshold

                    if alert:
                        self.detector.log_incident(score, display_frame)
                        inc = self.detector.incidents[0]
                        self.root.after(0, self._add_incident_to_tree, inc)

                    proc_time = time.perf_counter() - start_proc
                    last_proc_time = proc_time

                    if not self.detector.initial_phase:
                        self.root.after(0, self._update_gui, display_frame, alert, score, thr, proc_time)

                    buffer = buffer[step:]  # сдвиг на шаг
                except Exception as e:
                    logging.error(f"Ошибка в веб-камере: {e}")
                    self.root.after(0, lambda msg=str(e): self.status_var.set(f"⚠️ Ошибка обработки: {msg}"))
                    if step < len(buffer):
                        buffer = buffer[step:]

            self.root.after(0, lambda t=last_proc_time: self.proc_time_label.config(text=f"{t:.3f} с"))
            time.sleep(0.03)  # небольшая задержка для снижения нагрузки

        cap.release()

    def stop_webcam(self):
        """Останавливает веб-камеру."""
        self.webcam_running = False
        self.webcam_start_btn.config(state=tk.NORMAL)
        self.webcam_stop_btn.config(state=tk.DISABLED)
        self.webcam_status.config(text="● Остановлена", foreground="red")
        self.video_label.config(image="", text="Веб-камера остановлена")
        self.status_var.set("📷 Веб-камера остановлена.")

    # -------------------- Периодические обновления --------------------
    def update_threshold_display(self):
        """Обновляет отображение текущего порога."""
        thr = self.detector.threshold
        self.threshold_label.config(text=f"{thr:.4f}")
        self.root.after(1000, self.update_threshold_display)

    def update_plot(self):
        """Обновляет график аномальности."""
        scores = list(self.score_history)
        thresholds = list(self.threshold_history)
        if not scores:
            self.line_score.set_data([], [])
            self.line_thr.set_data([], [])
            self.ax.relim()
            self.ax.autoscale_view()
            self.canvas_plot.draw()
            self.root.after(500, self.update_plot)
            return

        x = list(range(len(scores)))
        self.line_score.set_data(x, scores)
        if thresholds:
            thr_vals = [thresholds[-1]] * len(scores)
            self.line_thr.set_data(x, thr_vals)
        else:
            self.line_thr.set_data([], [])

        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas_plot.draw()
        self.root.after(500, self.update_plot)

    def update_performance_monitor(self):
        """Обновляет загрузку CPU."""
        if HAS_PSUTIL:
            cpu = psutil.cpu_percent(interval=None)
            self.cpu_label.config(text=f"{cpu:.1f}%")
        self.root.after(2000, self.update_performance_monitor)

    def update_ui_state(self):
        """Обновляет состояние кнопки 'Норма'."""
        if self.detector.manual_update_needed:
            self.normal_btn.config(state=tk.NORMAL)
        else:
            self.normal_btn.config(state=tk.DISABLED)
        self.root.after(1000, self.update_ui_state)

    def update_status(self):
        """Обновляет статусную строку (отображение фазы инициализации)."""
        if self.detector.initial_phase:
            self.status_var.set("⏳ Инициализация... сбор статистики (первые 10 сек)")
        self.root.after(500, self.update_status)

    def update_incidents_table(self):
        """Периодически обновляет таблицу инцидентов из детектора."""
        # Очищаем таблицу и вставляем заново
        for item in self.tree.get_children():
            self.tree.delete(item)
        for inc in self.detector.get_incidents():
            self.tree.insert("", 0, values=(
                inc["datetime"],
                inc["score"],
                inc["threshold"],
                inc["screenshot"] if inc.get("screenshot") else ""
            ))
        self.root.after(2000, self.update_incidents_table)

    # -------------------- Закрытие приложения --------------------
    def on_closing(self):
        """Останавливает все потоки, архивирует лог и освобождает ресурсы."""
        self.detector.archive_log()
        self.detector.stop()
        if self.webcam_running:
            self.stop_webcam()
        if self.processing:
            self.analysis_stop_flag = True
            self.processing = False
        self.detector.cleanup()
        self.root.destroy()
        sys.exit(0)