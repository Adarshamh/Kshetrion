
"""
Kshetrion - Training Configuration.

Centralizes training hyperparameters and runtime settings.

Includes:
- Batch and sequence configuration
- Optimizer settings
- Learning-rate scheduling
- Mixed precision
- Gradient clipping
- Checkpoint management
- Logging intervals
- Reproducibility

Python: 3.11+
"""

from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Final, Literal

from utils.logging_utils import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """
    Immutable configuration for Kshetrion model training.

    Time complexity: O(1) for initialization and validation.
    Space complexity: O(1) for configuration storage.
    """

    # Training duration.
    max_steps: int = 3000

    # Batch configuration.
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8

    # Sequence configuration.
    sequence_length: int = 512

    # Optimizer configuration.
    optimizer_name: Literal["adamw"] = "adamw"
    learning_rate: float = 3e-4
    min_learning_rate_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    optimizer_eps: float = 1e-8

    # Gradient configuration.
    max_grad_norm: float = 1.0

    # Learning-rate scheduler.
    warmup_steps: int = 100

    # Mixed precision.
    precision: Literal["fp32", "fp16", "bf16"] = "fp16"

    # Checkpoint configuration.
    checkpoint_interval: int = 250
    keep_last_checkpoints: int = 5

    # Logging configuration.
    log_interval: int = 10

    # Reproducibility.
    seed: int = 42
    deterministic: bool = False

    # DataLoader configuration.
    num_workers: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True

    # Training behavior.
    drop_last: bool = True

    def __post_init__(self) -> None:
        """
        Validate training configuration values.

        Time complexity: O(1).
        Space complexity: O(1).

        Raises:
            TypeError: If a field has an invalid type.
            ValueError: If a field is outside its valid range.
        """

        integer_fields = {
            "max_steps": self.max_steps,
            "micro_batch_size": self.micro_batch_size,
            "gradient_accumulation_steps": (
                self.gradient_accumulation_steps
            ),
            "sequence_length": self.sequence_length,
            "warmup_steps": self.warmup_steps,
            "checkpoint_interval": self.checkpoint_interval,
            "keep_last_checkpoints": self.keep_last_checkpoints,
            "log_interval": self.log_interval,
            "seed": self.seed,
            "num_workers": self.num_workers,
        }

        for name, value in integer_fields.items():

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be an integer."
                )

            if value < 0:
                raise ValueError(
                    f"{name} cannot be negative."
                )

        positive_fields = (
            "max_steps",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "sequence_length",
            "checkpoint_interval",
            "keep_last_checkpoints",
            "log_interval",
        )

        for name in positive_fields:

            if getattr(self, name) <= 0:
                raise ValueError(
                    f"{name} must be greater than zero."
                )

        if self.warmup_steps > self.max_steps:
            raise ValueError(
                "warmup_steps cannot exceed max_steps."
            )

        if self.seed > (2**32 - 1):
            raise ValueError(
                "seed must not exceed 2**32 - 1."
            )

        if self.num_workers == 0 and self.persistent_workers:
            raise ValueError(
                "persistent_workers must be False when num_workers is zero."
            )

        if not isinstance(self.pin_memory, bool):
            raise TypeError("pin_memory must be a boolean.")

        if not isinstance(self.persistent_workers, bool):
            raise TypeError(
                "persistent_workers must be a boolean."
            )

        if not isinstance(self.drop_last, bool):
            raise TypeError("drop_last must be a boolean.")

        if not isinstance(self.deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        if self.optimizer_name != "adamw":
            raise ValueError(
                "Only the AdamW optimizer is currently supported."
            )

        if self.precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError(
                "precision must be fp32, fp16 or bf16."
            )

        float_fields = {
            "learning_rate": self.learning_rate,
            "min_learning_rate_ratio": self.min_learning_rate_ratio,
            "weight_decay": self.weight_decay,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "optimizer_eps": self.optimizer_eps,
            "max_grad_norm": self.max_grad_norm,
        }

        for name, value in float_fields.items():

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"{name} must be a numeric value."
                )

            if not math.isfinite(value):
                raise ValueError(
                    f"{name} must be finite."
                )

        if self.learning_rate <= 0:
            raise ValueError(
                "learning_rate must be greater than zero."
            )

        if not 0 < self.min_learning_rate_ratio <= 1:
            raise ValueError(
                "min_learning_rate_ratio must be in (0, 1]."
            )

        if self.weight_decay < 0:
            raise ValueError(
                "weight_decay cannot be negative."
            )

        if not 0 <= self.beta1 < 1:
            raise ValueError(
                "beta1 must be in [0, 1)."
            )

        if not 0 <= self.beta2 < 1:
            raise ValueError(
                "beta2 must be in [0, 1)."
            )

        if self.optimizer_eps <= 0:
            raise ValueError(
                "optimizer_eps must be greater than zero."
            )

        if self.max_grad_norm <= 0:
            raise ValueError(
                "max_grad_norm must be greater than zero."
            )

        logger.info(
            "Training configuration validated.",
            extra={
                "max_steps": self.max_steps,
                "micro_batch_size": self.micro_batch_size,
                "gradient_accumulation_steps": (
                    self.gradient_accumulation_steps
                ),
                "effective_batch_size": self.effective_batch_size,
                "sequence_length": self.sequence_length,
                "learning_rate": self.learning_rate,
                "precision": self.precision,
                "seed": self.seed,
                "num_workers": self.num_workers,
            },
        )

    @property
    def effective_batch_size(self) -> int:
        """
        Calculate effective batch size.

        Formula:
            micro_batch_size * gradient_accumulation_steps

        Time complexity: O(1).
        Space complexity: O(1).
        """

        return (
            self.micro_batch_size
            * self.gradient_accumulation_steps
        )

    @property
    def tokens_per_optimization_step(self) -> int:
        """
        Calculate tokens processed per optimizer update.

        Assumes every micro-batch contains full-length sequences.

        Time complexity: O(1).
        Space complexity: O(1).
        """

        return (
            self.effective_batch_size
            * self.sequence_length
        )

    @property
    def estimated_training_tokens(self) -> int:
        """
        Estimate total tokens processed over the configured steps.

        Assumes all optimizer steps complete with full batches.

        Time complexity: O(1).
        Space complexity: O(1).
        """

        return (
            self.tokens_per_optimization_step
            * self.max_steps
        )


TRAINING_CONFIG: Final[TrainingConfig] = TrainingConfig()
