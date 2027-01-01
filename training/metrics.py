
"""
Kshetrion Training Metrics.

Provides centralized metric tracking and calculations.

Supported metrics:
    - Training loss
    - Validation loss
    - Perplexity
    - Learning rate
    - Gradient norm
    - Global training step
"""

import logging
import math
from typing import Dict, List, Optional

import torch


logger = logging.getLogger(__name__)


class TrainingMetrics:
    """
    Tracks training and validation metrics.

    Metric history is maintained in memory.
    """

    def __init__(self) -> None:
        try:
            self.global_step = 0

            self.train_losses: List[float] = []
            self.validation_losses: List[float] = []
            self.learning_rates: List[float] = []
            self.gradient_norms: List[float] = []

            logger.info(
                "Kshetrion TrainingMetrics initialized."
            )

        except Exception:
            logger.exception(
                "TrainingMetrics initialization failed."
            )
            raise

    @staticmethod
    def _validate_metric(
        name: str,
        value: float,
    ) -> float:
        """
        Validate and normalize a numeric metric.

        Returns:
            Finite Python float.
        """

        if isinstance(value, bool):
            raise TypeError(
                f"{name} cannot be a boolean."
            )

        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(
                    f"{name} must contain exactly one element."
                )

            value = value.detach().item()

        if isinstance(value, bool):
            raise TypeError(
                f"{name} cannot be a boolean."
            )

        if not isinstance(value, (int, float)):
            raise TypeError(
                f"{name} must be numeric."
            )

        normalized_value = float(value)

        if not math.isfinite(normalized_value):
            raise ValueError(
                f"{name} must be finite."
            )

        return normalized_value

    def update_step(self, global_step: int) -> None:
        """Update the current global training step."""

        try:
            if (
                isinstance(global_step, bool)
                or not isinstance(global_step, int)
                or global_step < self.global_step
            ):
                raise ValueError(
                    "global_step must be a non-negative integer "
                    "and cannot move backwards."
                )

            self.global_step = global_step

        except Exception:
            logger.exception(
                "Failed to update global training step."
            )
            raise

    def update_train_loss(self, loss: float) -> None:
        """Record a training loss."""

        try:
            normalized_loss = self._validate_metric(
                "training_loss",
                loss,
            )

            if normalized_loss < 0:
                raise ValueError(
                    "Training loss cannot be negative."
                )

            self.train_losses.append(normalized_loss)

        except Exception:
            logger.exception(
                "Failed to record training loss."
            )
            raise

    def update_validation_loss(self, loss: float) -> None:
        """Record a validation loss."""

        try:
            normalized_loss = self._validate_metric(
                "validation_loss",
                loss,
            )

            if normalized_loss < 0:
                raise ValueError(
                    "Validation loss cannot be negative."
                )

            self.validation_losses.append(normalized_loss)

        except Exception:
            logger.exception(
                "Failed to record validation loss."
            )
            raise

    def update_learning_rate(self, learning_rate: float) -> None:
        """Record the current learning rate."""

        try:
            normalized_lr = self._validate_metric(
                "learning_rate",
                learning_rate,
            )

            if normalized_lr < 0:
                raise ValueError(
                    "Learning rate cannot be negative."
                )

            self.learning_rates.append(normalized_lr)

        except Exception:
            logger.exception(
                "Failed to record learning rate."
            )
            raise

    def update_gradient_norm(self, gradient_norm: float) -> None:
        """Record the gradient norm."""

        try:
            normalized_norm = self._validate_metric(
                "gradient_norm",
                gradient_norm,
            )

            if normalized_norm < 0:
                raise ValueError(
                    "Gradient norm cannot be negative."
                )

            self.gradient_norms.append(normalized_norm)

        except Exception:
            logger.exception(
                "Failed to record gradient norm."
            )
            raise

    @staticmethod
    def calculate_perplexity(loss: float) -> float:
        """
        Calculate perplexity from average cross-entropy loss.

        Formula:
            perplexity = exp(loss)

        Returns:
            Perplexity value.

        Note:
            Returns infinity if exponentiation would overflow.
        """

        try:
            normalized_loss = TrainingMetrics._validate_metric(
                "loss",
                loss,
            )

            if normalized_loss < 0:
                raise ValueError(
                    "Loss cannot be negative."
                )

            max_log = math.log(float.fromhex("0x1.fffffffffffffp+1023"))

            if normalized_loss > max_log:
                return math.inf

            return math.exp(normalized_loss)

        except Exception:
            logger.exception(
                "Perplexity calculation failed."
            )
            raise

    def get_latest_metrics(self) -> Dict[str, Optional[float]]:
        """Return the most recently recorded metric values."""

        try:
            return {
                "global_step": self.global_step,
                "train_loss": (
                    self.train_losses[-1]
                    if self.train_losses else None
                ),
                "validation_loss": (
                    self.validation_losses[-1]
                    if self.validation_losses else None
                ),
                "perplexity": (
                    self.calculate_perplexity(
                        self.validation_losses[-1]
                    )
                    if self.validation_losses else None
                ),
                "learning_rate": (
                    self.learning_rates[-1]
                    if self.learning_rates else None
                ),
                "gradient_norm": (
                    self.gradient_norms[-1]
                    if self.gradient_norms else None
                ),
            }

        except Exception:
            logger.exception(
                "Failed to retrieve latest metrics."
            )
            raise

    def get_history(self) -> Dict[str, list]:
        """Return copies of metric histories."""

        try:
            return {
                "train_losses": self.train_losses.copy(),
                "validation_losses": self.validation_losses.copy(),
                "learning_rates": self.learning_rates.copy(),
                "gradient_norms": self.gradient_norms.copy(),
            }

        except Exception:
            logger.exception(
                "Failed to retrieve metric history."
            )
            raise

    def reset(self) -> None:
        """Clear all recorded metric history."""

        try:
            self.global_step = 0

            self.train_losses.clear()
            self.validation_losses.clear()
            self.learning_rates.clear()
            self.gradient_norms.clear()

            logger.info(
                "Training metrics reset successfully."
            )

        except Exception:
            logger.exception(
                "Failed to reset training metrics."
            )
            raise
