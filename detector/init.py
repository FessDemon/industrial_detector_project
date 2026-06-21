# -*- coding: utf-8 -*-
"""
Пакет детектора промышленных инцидентов.
Содержит модули для конфигурации, моделей, извлечения признаков,
основной логики детекции и графического интерфейса.
"""

from .config import CONFIG, DEVICE, MODELS_DIR, LOGS_DIR, INCIDENTS_DIR
from .models import MultimodalFeatureAE, strip_compile_prefix
from .extractor import FeatureExtractor
from .detector import RealTimeDetector
from .gui import DetectorApp, ScrollableFrame

__all__ = [
    "CONFIG",
    "DEVICE",
    "MODELS_DIR",
    "LOGS_DIR",
    "INCIDENTS_DIR",
    "MultimodalFeatureAE",
    "strip_compile_prefix",
    "FeatureExtractor",
    "RealTimeDetector",
    "DetectorApp",
    "ScrollableFrame",
]