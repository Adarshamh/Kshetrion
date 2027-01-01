
"""
Kshetrion Checkpoint Manager.

Handles saving and restoring training checkpoints.

Supported states:
    - Model parameters
    - Optimizer state
    - Learning-rate scheduler state
    - Gradient scaler state
    - Training progress
    - Python random state
    - NumPy random state
    - PyTorch CPU RNG state
    - PyTorch CUDA RNG states

Checkpoint files are written atomically to protect existing files.
"""

import logging
import os
import random
import tempfile

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn


logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Centralized Kshetrion checkpoint manager.

    Args:
        checkpoint_dir:
            Directory used to store checkpoint files.
    """

    REQUIRED_KEYS = {
        "checkpoint_version",
        "global_step",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
        "python_rng_state",
        "numpy_rng_state",
        "torch_rng_state",
        "cuda_rng_state",
    }

    CHECKPOINT_VERSION = 1

    def __init__(
        self,
        checkpoint_dir: Path,
    ) -> None:

        try:
            if not isinstance(checkpoint_dir, (str, Path)):
                raise TypeError(
                    "checkpoint_dir must be a string or pathlib.Path."
                )

            self.checkpoint_dir = Path(checkpoint_dir)

            self.checkpoint_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            if not self.checkpoint_dir.is_dir():
                raise NotADirectoryError(
                    f"Checkpoint path is not a directory: "
                    f"{self.checkpoint_dir}"
                )

            logger.info(
                "CheckpointManager initialized: %s",
                self.checkpoint_dir,
            )

        except Exception:
            logger.exception(
                "CheckpointManager initialization failed."
            )
            raise

    def _validate_filename(self, filename: str) -> Path:
        """
        Validate checkpoint filename and prevent directory traversal.

        Returns:
            Validated checkpoint destination.
        """

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(
                "Checkpoint filename must be a non-empty string."
            )

        candidate = Path(filename)

        if (
            candidate.is_absolute()
            or len(candidate.parts) != 1
            or candidate.name != filename
            or candidate.suffix.lower() != ".pt"
            or filename in {".", ".."}
        ):
            raise ValueError(
                "Checkpoint filename must be a simple .pt filename "
                "without directory components."
            )

        return self.checkpoint_dir / candidate

    @staticmethod
    def _capture_rng_states() -> Dict[str, Any]:
        """Capture random-number-generator states."""

        try:
            return {
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None
                ),
            }

        except Exception:
            logger.exception(
                "Failed to capture random-number-generator states."
            )
            raise

    @staticmethod
    def _restore_rng_states(
        checkpoint: Dict[str, Any],
    ) -> None:
        """Restore random-number-generator states."""

        try:
            random.setstate(
                checkpoint["python_rng_state"]
            )

            np.random.set_state(
                checkpoint["numpy_rng_state"]
            )

            torch.set_rng_state(
                checkpoint["torch_rng_state"].cpu()
            )

            cuda_rng_state = checkpoint["cuda_rng_state"]

            if cuda_rng_state is not None:
                if not torch.cuda.is_available():
                    logger.warning(
                        "Checkpoint contains CUDA RNG states, "
                        "but CUDA is unavailable. CUDA RNG restoration "
                        "was skipped."
                    )
                elif len(cuda_rng_state) != torch.cuda.device_count():
                    logger.warning(
                        "CUDA device count differs from the checkpoint. "
                        "CUDA RNG restoration was skipped."
                    )
                else:
                    torch.cuda.set_rng_state_all(
                        cuda_rng_state
                    )

        except Exception:
            logger.exception(
                "Failed to restore random-number-generator states."
            )
            raise

    def save(
        self,
        filename: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        global_step: int = 0,
        validation_loss: Optional[float] = None,
        config: Optional[Dict[str, Any]] = None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Save a complete training checkpoint atomically.

        Args:
            filename:
                Checkpoint filename ending in .pt.

            model:
                Model whose state must be saved.

            optimizer:
                Optional optimizer state.

            scheduler:
                Optional learning-rate scheduler state.

            scaler:
                Optional mixed-precision gradient scaler state.

            global_step:
                Number of completed optimizer updates.

            validation_loss:
                Optional validation loss.

            config:
                Optional training configuration snapshot.

            extra_state:
                Optional additional serializable training metadata.

        Returns:
            Path to the saved checkpoint.
        """

        temporary_path = None

        try:
            destination = self._validate_filename(filename)

            if not isinstance(model, nn.Module):
                raise TypeError(
                    "model must be a PyTorch nn.Module."
                )

            if (
                isinstance(global_step, bool)
                or not isinstance(global_step, int)
                or global_step < 0
            ):
                raise ValueError(
                    "global_step must be a non-negative integer."
                )

            if validation_loss is not None:
                if not np.isfinite(validation_loss):
                    raise ValueError(
                        "validation_loss must be finite."
                    )

            if config is not None and not isinstance(config, dict):
                raise TypeError(
                    "config must be a dictionary or None."
                )

            if extra_state is not None and not isinstance(
                extra_state,
                dict,
            ):
                raise TypeError(
                    "extra_state must be a dictionary or None."
                )

            if extra_state and self.REQUIRED_KEYS.intersection(
                extra_state
            ):
                raise ValueError(
                    "extra_state cannot override reserved checkpoint keys."
                )

            checkpoint = {
                "checkpoint_version": self.CHECKPOINT_VERSION,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                    if optimizer is not None
                    else None
                ),
                "scheduler_state_dict": (
                    scheduler.state_dict()
                    if scheduler is not None
                    else None
                ),
                "scaler_state_dict": (
                    scaler.state_dict()
                    if scaler is not None
                    else None
                ),
                "validation_loss": validation_loss,
                "config": config,
                **self._capture_rng_states(),
            }

            if extra_state:
                checkpoint["extra_state"] = extra_state

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.checkpoint_dir,
                prefix=".checkpoint_",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:

                temporary_path = Path(temporary_file.name)

                torch.save(
                    checkpoint,
                    temporary_file,
                )

                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            if not temporary_path.is_file():
                raise RuntimeError(
                    "Temporary checkpoint file was not created."
                )

            if temporary_path.stat().st_size == 0:
                raise RuntimeError(
                    "Temporary checkpoint file is empty."
                )

            # Replace the destination only after serialization succeeds.
            os.replace(
                temporary_path,
                destination,
            )

            logger.info(
                "Checkpoint saved successfully: %s | Step: %d",
                destination,
                global_step,
            )

            return destination

        except Exception:
            logger.exception(
                "Checkpoint saving failed: %s",
                filename,
            )
            raise

        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                try:
                    temporary_path.unlink()
                except OSError:
                    logger.exception(
                        "Failed to remove temporary checkpoint: %s",
                        temporary_path,
                    )

    def load(
        self,
        filename: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        map_location: Optional[torch.device] = None,
        restore_rng: bool = True,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Load a checkpoint and optionally restore training states.

        Args:
            filename:
                Existing checkpoint filename.

            model:
                Model receiving saved parameters.

            optimizer:
                Optional optimizer to restore.

            scheduler:
                Optional scheduler to restore.

            scaler:
                Optional gradient scaler to restore.

            map_location:
                Device used to load checkpoint tensors.
                Defaults to CPU.

            restore_rng:
                Whether to restore random-number-generator states.

            strict:
                Whether model parameter names must match exactly.

        Returns:
            Loaded checkpoint dictionary.

        Security:
            weights_only=False is used because complete training
            checkpoints include Python and NumPy RNG states.
            Only load trusted checkpoint files.
        """

        try:
            source = self._validate_filename(filename)

            if not source.is_file():
                raise FileNotFoundError(
                    f"Checkpoint not found: {source}"
                )

            if not isinstance(model, nn.Module):
                raise TypeError(
                    "model must be a PyTorch nn.Module."
                )

            if not isinstance(restore_rng, bool):
                raise TypeError(
                    "restore_rng must be a boolean."
                )

            if not isinstance(strict, bool):
                raise TypeError(
                    "strict must be a boolean."
                )

            checkpoint = torch.load(
                source,
                map_location=map_location or torch.device("cpu"),
                weights_only=False,
            )

            if not isinstance(checkpoint, dict):
                raise ValueError(
                    "Invalid checkpoint format."
                )

            missing_keys = self.REQUIRED_KEYS.difference(
                checkpoint.keys()
            )

            if missing_keys:
                raise ValueError(
                    f"Checkpoint is missing required keys: "
                    f"{sorted(missing_keys)}"
                )

            if (
                checkpoint["checkpoint_version"]
                != self.CHECKPOINT_VERSION
            ):
                raise ValueError(
                    "Unsupported checkpoint version: "
                    f"{checkpoint['checkpoint_version']}"
                )

            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=strict,
            )

            if optimizer is not None:
                optimizer_state = checkpoint["optimizer_state_dict"]

                if optimizer_state is None:
                    raise ValueError(
                        "Checkpoint does not contain optimizer state."
                    )

                optimizer.load_state_dict(optimizer_state)

            if scheduler is not None:
                scheduler_state = checkpoint["scheduler_state_dict"]

                if scheduler_state is None:
                    raise ValueError(
                        "Checkpoint does not contain scheduler state."
                    )

                scheduler.load_state_dict(scheduler_state)

            if scaler is not None:
                scaler_state = checkpoint["scaler_state_dict"]

                if scaler_state is None:
                    raise ValueError(
                        "Checkpoint does not contain scaler state."
                    )

                scaler.load_state_dict(scaler_state)

            if restore_rng:
                self._restore_rng_states(checkpoint)

            logger.info(
                "Checkpoint loaded successfully: %s | Step: %d",
                source,
                checkpoint["global_step"],
            )

            return checkpoint

        except Exception:
            logger.exception(
                "Checkpoint loading failed: %s",
                filename,
            )
            raise
