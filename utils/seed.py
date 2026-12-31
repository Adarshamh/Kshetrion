
"""
Kshetrion - Reproducibility and Random Seed Management.

Centralizes random seed configuration for:
- Python random
- NumPy
- PyTorch CPU
- PyTorch CUDA
- PyTorch DataLoader workers

Python: 3.11+
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from utils.logging_utils import get_logger


logger = get_logger(__name__)

_MAX_SEED = (2**32) - 1
_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def validate_seed(seed: int) -> None:
    """
    Validate a seed for compatibility with Python, NumPy and PyTorch.

    Time complexity: O(1).
    Space complexity: O(1).

    Raises:
        TypeError: If seed is not an integer or is a boolean.
        ValueError: If seed is outside the supported range.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(
            "Seed must be an integer, not a boolean or another type."
        )

    if not 0 <= seed <= _MAX_SEED:
        raise ValueError(
            f"Seed must be between 0 and {_MAX_SEED:,}."
        )


def set_seed(
    seed: int,
    deterministic: bool = False,
    warn_only: bool = False,
) -> None:
    """
    Configure reproducible random number generation.

    Args:
        seed: Non-negative random seed.
        deterministic: Enable deterministic PyTorch algorithms.
        warn_only: Warn instead of raising when an operation has no
                   deterministic implementation. Used only when
                   deterministic=True.

    Time complexity: O(1), excluding CUDA initialization overhead.
    Space complexity: O(1).

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If the seed is outside the supported range.
        RuntimeError: If deterministic CUDA setup is requested after
                      CUDA initialization without the required
                      cuBLAS environment configuration.
    """

    validate_seed(seed)

    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a boolean.")

    if not isinstance(warn_only, bool):
        raise TypeError("warn_only must be a boolean.")

    # Configure cuBLAS before CUDA initialization.
    if deterministic and torch.cuda.is_available():

        existing_config = os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG"
        )

        if existing_config is None:

            if torch.cuda.is_initialized():
                raise RuntimeError(
                    "Deterministic CUDA execution was requested "
                    "after CUDA initialization, but "
                    "CUBLAS_WORKSPACE_CONFIG was not configured. "
                    "Restart Python and set "
                    "CUBLAS_WORKSPACE_CONFIG=:4096:8 "
                    "before initializing CUDA."
                )

            os.environ["CUBLAS_WORKSPACE_CONFIG"] = (
                _CUBLAS_WORKSPACE_CONFIG
            )

        elif existing_config not in {":4096:8", ":16:8"}:
            raise RuntimeError(
                "Unsupported CUBLAS_WORKSPACE_CONFIG value: "
                f"{existing_config!r}. Use ':4096:8' or ':16:8' "
                "for deterministic CUDA execution."
            )

    # Python random generator.
    random.seed(seed)

    # NumPy random generator.
    np.random.seed(seed)

    # PyTorch CPU and CUDA random generators.
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Configure deterministic backend behavior.
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic

    torch.use_deterministic_algorithms(
        deterministic,
        warn_only=warn_only,
    )

    logger.info(
        "Random seed configuration completed.",
        extra={
            "seed": seed,
            "deterministic": deterministic,
            "warn_only": warn_only,
            "cuda_available": torch.cuda.is_available(),
            "cuda_initialized": torch.cuda.is_initialized(),
            "cublas_workspace_config": os.environ.get(
                "CUBLAS_WORKSPACE_CONFIG"
            ),
        },
    )


def seed_worker(worker_id: int) -> None:
    """
    Initialize Python and NumPy random generators inside a DataLoader
    worker using the seed assigned by PyTorch.

    The worker_id argument is supplied automatically by DataLoader.

    Time complexity: O(1).
    Space complexity: O(1).

    Raises:
        RuntimeError: If PyTorch cannot provide the worker seed.
    """

    if isinstance(worker_id, bool) or not isinstance(worker_id, int):
        raise TypeError("worker_id must be an integer.")

    if worker_id < 0:
        raise ValueError("worker_id cannot be negative.")

    try:
        worker_seed = torch.initial_seed() % (2**32)

        random.seed(worker_seed)
        np.random.seed(worker_seed)

        logger.debug(
            "DataLoader worker initialized.",
            extra={
                "worker_id": worker_id,
                "worker_seed": worker_seed,
            },
        )

    except Exception:
        logger.exception(
            "Failed to initialize DataLoader worker.",
            extra={
                "worker_id": worker_id,
            },
        )
        raise


def create_generator(seed: int) -> torch.Generator:
    """
    Create an independently seeded PyTorch random generator.

    Intended for DataLoader shuffling and other operations that
    support an explicit torch.Generator.

    Time complexity: O(1).
    Space complexity: O(1).

    Raises:
        TypeError: If the seed is not an integer.
        ValueError: If the seed is outside the supported range.
    """

    validate_seed(seed)

    generator = torch.Generator()
    generator.manual_seed(seed)

    logger.debug(
        "Created independent PyTorch generator.",
        extra={
            "seed": seed,
        },
    )

    return generator
