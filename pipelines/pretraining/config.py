
"""
Kshetrion Pretraining Configuration.

Centralizes configuration required by the pretraining pipeline.

Responsibilities:
    - Reference the existing model configuration.
    - Reference the existing training configuration.
    - Define processed training and validation dataset paths.
    - Define the checkpoint output directory.
    - Validate configuration compatibility.

Model architecture and training hyperparameters remain
owned by their respective configuration modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from configs.model_config import ModelConfig
from configs.training_config import TrainingConfig


@dataclass(frozen=True, slots=True)
class PretrainingConfig:
    """
    Immutable configuration for Kshetrion pretraining.

    The configuration composes existing model and training
    configurations without duplicating their settings.

    Attributes:
        model_config:
            Transformer architecture configuration.

        training_config:
            Training hyperparameters and runtime settings.

        train_data_path:
            Path to the processed training token file.

        validation_data_path:
            Optional path to the processed validation token file.

        checkpoint_dir:
            Directory used to store training checkpoints.

        device:
            Optional execution device, such as "cuda" or "cpu".
            When None, the Trainer selects the available device.
    """

    model_config: ModelConfig = field(
        default_factory=ModelConfig
    )

    training_config: TrainingConfig = field(
        default_factory=TrainingConfig
    )

    train_data_path: Path = Path(
        "data_storage/processed/train.bin"
    )

    validation_data_path: Optional[Path] = Path(
        "data_storage/processed/valid.bin"
    )

    checkpoint_dir: Path = Path("checkpoints")

    device: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate and normalize pretraining configuration."""

        if not isinstance(self.model_config, ModelConfig):
            raise TypeError(
                "model_config must be a ModelConfig instance."
            )

        if not isinstance(
            self.training_config,
            TrainingConfig,
        ):
            raise TypeError(
                "training_config must be a TrainingConfig instance."
            )

        object.__setattr__(
            self,
            "train_data_path",
            self._normalize_path(
                self.train_data_path,
                "train_data_path",
            ),
        )

        if self.validation_data_path is not None:
            object.__setattr__(
                self,
                "validation_data_path",
                self._normalize_path(
                    self.validation_data_path,
                    "validation_data_path",
                ),
            )

        object.__setattr__(
            self,
            "checkpoint_dir",
            self._normalize_path(
                self.checkpoint_dir,
                "checkpoint_dir",
            ),
        )

        if self.device is not None:
            if not isinstance(self.device, str):
                raise TypeError(
                    "device must be a string or None."
                )

            if not self.device.strip():
                raise ValueError(
                    "device cannot be an empty string."
                )

        if (
            self.training_config.sequence_length
            > self.model_config.max_sequence_length
        ):
            raise ValueError(
                "Training sequence_length cannot exceed "
                "the model's max_sequence_length."
            )

    @staticmethod
    def _normalize_path(
        value: str | Path,
        field_name: str,
    ) -> Path:
        """Validate and normalize a filesystem path."""

        if not isinstance(value, (str, Path)):
            raise TypeError(
                f"{field_name} must be a string or pathlib.Path."
            )

        if isinstance(value, str) and not value.strip():
            raise ValueError(
                f"{field_name} cannot be empty."
            )

        return Path(value)


__all__ = ["PretrainingConfig"]
