
"""
Kshetrion shared pytest fixtures.

Provides:
- Reproducible random seeds.
- CPU device selection.
- Automatic CUDA/CPU device selection.
- CUDA availability checks.
- Safe skipping of CUDA-specific tests when CUDA is unavailable.
"""

import pytest
import torch


DEFAULT_TEST_SEED = 42


@pytest.fixture
def random_seed():
    """Set reproducible CPU and CUDA random seeds."""
    torch.manual_seed(DEFAULT_TEST_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(DEFAULT_TEST_SEED)

    return DEFAULT_TEST_SEED


@pytest.fixture
def cpu_device():
    """Return the CPU device."""
    return torch.device("cpu")


@pytest.fixture
def available_device():
    """Return CUDA when available; otherwise return CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


@pytest.fixture
def cuda_device():
    """Return CUDA device or skip the test when CUDA is unavailable."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    return torch.device("cuda")


@pytest.fixture
def cuda_available():
    """Return whether CUDA is available."""
    return torch.cuda.is_available()
