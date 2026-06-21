# -*- coding: utf-8 -*-
"""
Точка входа в приложение.
Запускает GUI-детектор, загружая модель из указанного файла.
"""

import tkinter as tk
from tkinter import filedialog, messagebox

from .config import MODELS_DIR
from .detector import RealTimeDetector
from .gui import DetectorApp


def main():
    # 1. Создаём временное окно для выбора модели
    temp_root = tk.Tk()
    temp_root.title("Загрузка модели")
    temp_root.geometry("300x100")
    temp_root.resizable(False, False)
    # Можно добавить текст "Загрузка..." (опционально)
    label = tk.Label(temp_root, text="Пожалуйста, выберите модель...", font=("Arial", 12))
    label.pack(expand=True)

    # 2. Проверяем наличие модели в папке models/
    model_path = MODELS_DIR / "best_ae.pth"
    if not model_path.exists():
        model_path = filedialog.askopenfilename(
            parent=temp_root,  # явно указываем родителя
            title="Выберите файл обученной модели (best_ae.pth)",
            filetypes=[("PyTorch model", "*.pth")]
        )
        if not model_path:
            messagebox.showerror("Ошибка", "Модель не выбрана. Приложение будет закрыто.")
            temp_root.destroy()
            return

    # 3. Загружаем модель
    try:
        detector = RealTimeDetector(str(model_path))
    except Exception as e:
        messagebox.showerror("Ошибка", f"Не удалось загрузить модель:\n{str(e)}")
        temp_root.destroy()
        return

    # 4. Закрываем временное окно и создаём основное
    temp_root.destroy()

    root = tk.Tk()
    app = DetectorApp(root, detector)
    root.mainloop()


if __name__ == "__main__":
    main()