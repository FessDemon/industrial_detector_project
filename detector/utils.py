# -*- coding: utf-8 -*-
"""
Вспомогательные утилиты: звуковой сигнал, логирование, работа с файлами.
"""

import winsound
import logging
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def play_beep():
    """Воспроизводит звуковой сигнал (Windows) или выводит ASCII-звук."""
    try:
        winsound.Beep(1000, 300)
    except:
        print('\a', end='', flush=True)


def archive_log_file(log_path: Path) -> Optional[Path]:
    """
    Архивирует текущий лог-файл, добавляя временную метку к имени.

    Args:
        log_path: Путь к текущему лог-файлу.

    Returns:
        Путь к новому архивированному файлу или None в случае ошибки.
    """
    if log_path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_name = f"incidents_log_{timestamp}.csv"
        new_path = log_path.parent / new_name
        try:
            log_path.rename(new_path)
            logging.info(f"Лог архивирован: {new_path}")
            return new_path
        except Exception as e:
            logging.error(f"Ошибка архивации лога: {e}")
    return None


def setup_logging():
    """Настраивает базовое логирование."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


# Инициализируем логирование при импорте
setup_logging()