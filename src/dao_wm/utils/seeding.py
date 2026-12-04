"""Deterministic random number generator management across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(
    seed: int,
    deterministic_cuda: bool = False,
    device: torch.device | str = "cpu",
) -> torch.Generator:
    """Seed global RNG states and return an isolated PyTorch Generator.

    Args:
        seed: Non-negative integer seed value.
        deterministic_cuda: If True, enforce deterministic cuDNN/CUBLAS kernels.
        device: Device for the returned PyTorch Generator instance.

    Returns:
        Seeded torch.Generator allocated on the requested device.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic_cuda:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    gen_device = device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu"
    gen = torch.Generator(device=gen_device)
    gen.manual_seed(seed)
    return gen
