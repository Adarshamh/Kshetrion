
"""
Kshetrion Learning Rate Scheduler.

Implements linear warmup followed by cosine learning-rate decay.

The scheduler operates independently from the training loop.
"""

import logging
import math
from typing import Optional

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from configs.training_config import TrainingConfig


logger = logging.getLogger(__name__)


class KshetrionScheduler:
    """
    Learning-rate scheduler for Kshetrion.

    Schedule:
        1. Linear warmup.
        2. Cosine decay.
        3. Minimum learning-rate ratio.

    Args:
        optimizer:
            PyTorch optimizer.

        config:
            Existing Kshetrion TrainingConfig.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        config: TrainingConfig,
    ) -> None:

        try:
            if not isinstance(optimizer, Optimizer):
                raise TypeError(
                    "optimizer must be a PyTorch Optimizer."
                )

            if not isinstance(config, TrainingConfig):
                raise TypeError(
                    "config must be a TrainingConfig instance."
                )

            self.optimizer = optimizer
            self.config = config

            self.max_steps = config.max_steps
            self.warmup_steps = config.warmup_steps
            self.min_lr_ratio = config.min_learning_rate_ratio

            self._validate_config()

            self.base_lrs = [
                group["lr"]
                for group in optimizer.param_groups
            ]

            self.scheduler = LambdaLR(
                optimizer,
                lr_lambda=self._lr_lambda,
            )

            logger.info(
                "KshetrionScheduler initialized: "
                "max_steps=%d, warmup_steps=%d, min_lr_ratio=%.4f",
                self.max_steps,
                self.warmup_steps,
                self.min_lr_ratio,
            )

        except Exception:
            logger.exception(
                "Failed to initialize KshetrionScheduler."
            )
            raise

    def _validate_config(self) -> None:
        """Validate scheduler configuration."""

        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps <= 0
        ):
            raise ValueError(
                "max_steps must be a positive integer."
            )

        if (
            isinstance(self.warmup_steps, bool)
            or not isinstance(self.warmup_steps, int)
            or self.warmup_steps < 0
        ):
            raise ValueError(
                "warmup_steps must be a non-negative integer."
            )

        if self.warmup_steps >= self.max_steps:
            raise ValueError(
                "warmup_steps must be smaller than max_steps."
            )

        if not isinstance(self.min_lr_ratio, (int, float)):
            raise TypeError(
                "min_lr_ratio must be numeric."
            )

        if not math.isfinite(self.min_lr_ratio):
            raise ValueError(
                "min_lr_ratio must be finite."
            )

        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError(
                "min_lr_ratio must be between zero and one."
            )

        if not self.optimizer.param_groups:
            raise ValueError(
                "Optimizer must contain at least one parameter group."
            )

        for group in self.optimizer.param_groups:
            learning_rate = group["lr"]

            if (
                not isinstance(learning_rate, (int, float))
                or not math.isfinite(learning_rate)
                or learning_rate <= 0
            ):
                raise ValueError(
                    "Optimizer learning rates must be positive "
                    "and finite."
                )

    def _lr_lambda(self, current_step: int) -> float:
        """
        Calculate learning-rate multiplier.

        Args:
            current_step: Scheduler step.

        Returns:
            Learning-rate multiplier.

        Complexity:
            O(1) time and O(1) additional space.
        """

        if (
            isinstance(current_step, bool)
            or not isinstance(current_step, int)
        ):
            raise TypeError(
                "current_step must be an integer."
            )

        if current_step < 0:
            raise ValueError(
                "current_step cannot be negative."
            )

        # Linear warmup.
        if self.warmup_steps > 0 and current_step < self.warmup_steps:
            return (current_step + 1) / self.warmup_steps

        # Cosine decay.
        decay_steps = self.max_steps - self.warmup_steps

        progress = (
            current_step - self.warmup_steps
        ) / decay_steps

        progress = min(max(progress, 0.0), 1.0)

        cosine_factor = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return (
            self.min_lr_ratio
            + (1.0 - self.min_lr_ratio) * cosine_factor
        )

    def step(self) -> None:
        """
        Advance the learning-rate schedule.

        Must be called after optimizer.step().
        """

        try:
            self.scheduler.step()

        except Exception:
            logger.exception(
                "Learning-rate scheduler step failed."
            )
            raise

    def get_last_lr(self) -> list[float]:
        """Return current learning rates."""

        try:
            return self.scheduler.get_last_lr()

        except Exception:
            logger.exception(
                "Failed to retrieve current learning rates."
            )
            raise

    def state_dict(self) -> dict:
        """Return scheduler state for checkpointing."""

        try:
            return {
                "scheduler_state_dict": self.scheduler.state_dict(),
                "max_steps": self.max_steps,
                "warmup_steps": self.warmup_steps,
                "min_lr_ratio": self.min_lr_ratio,
                "base_lrs": self.base_lrs,
            }

        except Exception:
            logger.exception(
                "Failed to retrieve scheduler state."
            )
            raise

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore scheduler state from a checkpoint."""

        try:
            if not isinstance(state_dict, dict):
                raise TypeError(
                    "Scheduler state must be a dictionary."
                )

            required_keys = {
                "scheduler_state_dict",
                "max_steps",
                "warmup_steps",
                "min_lr_ratio",
                "base_lrs",
            }

            missing_keys = required_keys.difference(
                state_dict.keys()
            )

            if missing_keys:
                raise ValueError(
                    f"Scheduler state missing keys: "
                    f"{sorted(missing_keys)}"
                )

            if state_dict["max_steps"] != self.max_steps:
                raise ValueError(
                    "Checkpoint max_steps does not match current config."
                )

            if state_dict["warmup_steps"] != self.warmup_steps:
                raise ValueError(
                    "Checkpoint warmup_steps does not match current config."
                )

            if state_dict["min_lr_ratio"] != self.min_lr_ratio:
                raise ValueError(
                    "Checkpoint minimum LR ratio does not match config."
                )

            self.scheduler.load_state_dict(
                state_dict["scheduler_state_dict"]
            )

            self.base_lrs = list(state_dict["base_lrs"])

            logger.info(
                "Kshetrion scheduler state restored successfully."
            )

        except Exception:
            logger.exception(
                "Failed to restore scheduler state."
            )
            raise
