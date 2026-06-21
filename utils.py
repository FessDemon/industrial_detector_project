#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import random
import numpy as np
import torch

def set_seed(seed: int = 42):
    """Фиксирует все случайные seed для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Детерминированные операции CuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    """Функция для инициализации seed в воркерах DataLoader."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)