#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import logging
from pathlib import Path
from config import BASE_DIR, LOG_DIR
from utils import set_seed 

os.environ['PYTHONUNBUFFERED'] = '1'

LOG_FILE = LOG_DIR / "training.log"
if LOG_FILE.exists():
    try:
        LOG_FILE.unlink()
    except PermissionError:
        import time
        backup = LOG_FILE.with_suffix(f".bak_{int(time.time())}")
        LOG_FILE.rename(backup)
        print(f"Файл лога был заблокирован, переименован в {backup}")

class AutoFlushFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        AutoFlushFileHandler(str(LOG_FILE), mode='a', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ],
    force=True
)

# Фиксация seed сразу после инициализации логирования
set_seed(42)   

logging.info("Логирование инициализировано, seed зафиксирован")