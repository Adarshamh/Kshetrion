
"""
Kshetrion SLM Trainer.

Implements the central autoregressive language-model training loop.

Features:
    - AdamW optimizer
    - FP16 mixed precision on CUDA
    - Gradient accumulation
    - Gradient clipping
    - Learning-rate warmup and cosine decay
    - Optional validation
    - Atomic checkpoint saving
    - Structured logging

The trainer does not modify model architecture or configuration.
"""

import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configs.training_config import TrainingConfig
from data.memmap_dataset import MemmapDataset
from model.model import KshetrionSLM


logger = logging.getLogger(__name__)


class Trainer:
    """
    Kshetrion SLM training controller.

    Args:
        model:
            Initialized KshetrionSLM model.

        train_dataset:
            Training MemmapDataset.

        config:
            Existing TrainingConfig instance.

        validation_dataset:
            Optional validation MemmapDataset.

        device:
            Optional training device. Automatically selected if omitted.
    """

    def __init__(
        self,
        model: KshetrionSLM,
        train_dataset: MemmapDataset,
        config: TrainingConfig,
        validation_dataset: Optional[MemmapDataset] = None,
        device: Optional[torch.device] = None,
    ) -> None:

        try:
            if not isinstance(model, nn.Module):
                raise TypeError("model must be a PyTorch nn.Module.")

            if not isinstance(train_dataset, MemmapDataset):
                raise TypeError(
                    "train_dataset must be a MemmapDataset."
                )

            if validation_dataset is not None and not isinstance(
                validation_dataset,
                MemmapDataset,
            ):
                raise TypeError(
                    "validation_dataset must be a MemmapDataset or None."
                )

            if not isinstance(config, TrainingConfig):
                raise TypeError(
                    "config must be a TrainingConfig instance."
                )

            self.model = model
            self.train_dataset = train_dataset
            self.validation_dataset = validation_dataset
            self.config = config

            self.device = device or torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

            self._validate_config()

            self.model.to(self.device)

            self.use_fp16 = (
                bool(getattr(config, "fp16", False))
                and self.device.type == "cuda"
            )

            self.train_loader = self._create_dataloader(
                train_dataset,
                shuffle=True,
            )

            self.validation_loader = (
                self._create_dataloader(
                    validation_dataset,
                    shuffle=False,
                )
                if validation_dataset is not None
                else None
            )

            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=config.learning_rate,
                betas=config.betas,
                eps=config.eps,
                weight_decay=config.weight_decay,
            )

            self.scheduler = self._create_scheduler()

            self.scaler = torch.amp.GradScaler(
                "cuda",
                enabled=self.use_fp16,
            )

            self.global_step = 0
            self.total_loss = 0.0

            self.checkpoint_dir = Path(config.checkpoint_dir)
            self.checkpoint_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            logger.info(
                "Trainer initialized successfully. "
                "Device=%s, FP16=%s, parameters=%d",
                self.device,
                self.use_fp16,
                sum(p.numel() for p in self.model.parameters()),
            )

        except Exception:
            logger.exception("Trainer initialization failed.")
            raise

    def _validate_config(self) -> None:
        """Validate required training configuration values."""

        positive_values = {
            "max_steps": self.config.max_steps,
            "micro_batch_size": self.config.micro_batch_size,
            "gradient_accumulation_steps":
                self.config.gradient_accumulation_steps,
            "sequence_length": self.config.sequence_length,
            "learning_rate": self.config.learning_rate,
            "eps": self.config.eps,
            "max_grad_norm": self.config.max_grad_norm,
            "save_interval": self.config.save_interval,
            "log_interval": self.config.log_interval,
        }

        for name, value in positive_values.items():
            if isinstance(value, bool) or value <= 0:
                raise ValueError(
                    f"{name} must be greater than zero."
                )

        if self.config.warmup_steps < 0:
            raise ValueError(
                "warmup_steps cannot be negative."
            )

        if not 0.0 <= self.config.weight_decay:
            raise ValueError(
                "weight_decay cannot be negative."
            )

        if not 0.0 <= self.config.min_lr_ratio <= 1.0:
            raise ValueError(
                "min_lr_ratio must be between zero and one."
            )

        if len(self.config.betas) != 2:
            raise ValueError(
                "AdamW betas must contain exactly two values."
            )

        if not all(0.0 <= beta < 1.0 for beta in self.config.betas):
            raise ValueError(
                "AdamW beta values must be in the range [0, 1)."
            )

        if len(self.train_dataset) == 0:
            raise ValueError(
                "Training dataset contains no valid samples."
            )

        if self.train_dataset.sequence_length != self.config.sequence_length:
            raise ValueError(
                "Training dataset sequence length does not match "
                "TrainingConfig."
            )

        if (
            self.validation_dataset is not None
            and self.validation_dataset.sequence_length
            != self.config.sequence_length
        ):
            raise ValueError(
                "Validation dataset sequence length does not match "
                "TrainingConfig."
            )

    def _create_dataloader(
        self,
        dataset: MemmapDataset,
        shuffle: bool,
    ) -> DataLoader:
        """Create a DataLoader for the supplied dataset."""

        try:
            return DataLoader(
                dataset,
                batch_size=self.config.micro_batch_size,
                shuffle=shuffle,
                num_workers=self.config.num_workers,
                pin_memory=(
                    self.config.pin_memory
                    and self.device.type == "cuda"
                ),
                drop_last=False,
                persistent_workers=(
                    self.config.num_workers > 0
                ),
            )

        except Exception:
            logger.exception(
                "Failed to create DataLoader."
            )
            raise

    def _create_scheduler(self):
        """
        Create a warmup and cosine-decay learning-rate scheduler.

        Warmup increases the learning rate linearly.
        Cosine decay reduces it to the configured minimum ratio.
        """

        def lr_lambda(current_step: int) -> float:

            if (
                self.config.warmup_steps > 0
                and current_step < self.config.warmup_steps
            ):
                return (
                    (current_step + 1)
                    / self.config.warmup_steps
                )

            decay_steps = max(
                1,
                self.config.max_steps - self.config.warmup_steps,
            )

            progress = (
                current_step - self.config.warmup_steps
            ) / decay_steps

            progress = min(max(progress, 0.0), 1.0)

            cosine_factor = 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )

            return (
                self.config.min_lr_ratio
                + (1.0 - self.config.min_lr_ratio)
                * cosine_factor
            )

        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lr_lambda,
        )

    def _move_batch(self, batch):
        """Move a training batch to the selected device."""

        input_ids, target_ids = batch

        input_ids = input_ids.to(
            self.device,
            non_blocking=True,
        )

        target_ids = target_ids.to(
            self.device,
            non_blocking=True,
        )

        return input_ids, target_ids

    def _forward_loss(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Execute the model forward pass and return its loss.
        """

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.use_fp16,
        ):
            _, loss = self.model(
                input_ids=input_ids,
                targets=target_ids,
            )

        if loss is None:
            raise RuntimeError(
                "Model did not return a training loss."
            )

        if loss.ndim != 0:
            raise RuntimeError(
                "Model training loss must be a scalar."
            )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss detected: {loss.item()}."
            )

        return loss

    def _get_next_batch(self, iterator, loader):
        """
        Retrieve the next batch, restarting the loader when exhausted.

        Returns:
            Batch and updated iterator.
        """

        try:
            batch = next(iterator)

        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        return batch, iterator

    def _train_step(self, iterator):
        """
        Execute one optimizer update using gradient accumulation.

        Returns:
            Average accumulated loss and updated data iterator.
        """

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        accumulated_loss = 0.0

        for _ in range(
            self.config.gradient_accumulation_steps
        ):
            batch, iterator = self._get_next_batch(
                iterator,
                self.train_loader,
            )

            input_ids, target_ids = self._move_batch(batch)

            loss = self._forward_loss(
                input_ids,
                target_ids,
            )

            scaled_loss = (
                loss / self.config.gradient_accumulation_steps
            )

            self.scaler.scale(scaled_loss).backward()

            accumulated_loss += loss.detach().item()

        # Unscale gradients before clipping.
        self.scaler.unscale_(self.optimizer)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=self.config.max_grad_norm,
            error_if_nonfinite=True,
        )

        if not torch.isfinite(grad_norm):
            raise FloatingPointError(
                "Non-finite gradient norm detected."
            )

        self.scaler.step(self.optimizer)
        self.scaler.update()

        self.scheduler.step()

        self.optimizer.zero_grad(set_to_none=True)

        average_loss = (
            accumulated_loss
            / self.config.gradient_accumulation_steps
        )

        return average_loss, iterator

    @torch.no_grad()
    def evaluate(self) -> Optional[float]:
        """
        Evaluate the model on the validation dataset.

        Returns:
            Average validation loss, or None if no validation
            dataset was provided.
        """

        if self.validation_loader is None:
            return None

        try:
            was_training = self.model.training
            self.model.eval()

            total_loss = 0.0
            total_samples = 0

            for batch in self.validation_loader:

                input_ids, target_ids = self._move_batch(batch)

                loss = self._forward_loss(
                    input_ids,
                    target_ids,
                )

                batch_size = input_ids.shape[0]

                total_loss += loss.item() * batch_size
                total_samples += batch_size

            if total_samples == 0:
                raise RuntimeError(
                    "Validation dataset produced no batches."
                )

            validation_loss = total_loss / total_samples

            if not math.isfinite(validation_loss):
                raise FloatingPointError(
                    "Validation loss is not finite."
                )

            logger.info(
                "Validation completed: step=%d, loss=%.6f",
                self.global_step,
                validation_loss,
            )

            return validation_loss

        except Exception:
            logger.exception(
                "Validation failed at step %d.",
                self.global_step,
            )
            raise

        finally:
            self.model.train(was_training)

    def save_checkpoint(
        self,
        filename: str,
        validation_loss: Optional[float] = None,
    ) -> Path:
        """
        Save a training checkpoint atomically.

        Includes model, optimizer, scheduler, scaler and RNG states.
        """

        try:
            if not filename.endswith(".pt"):
                raise ValueError(
                    "Checkpoint filename must end with .pt."
                )

            destination = self.checkpoint_dir / filename

            checkpoint = {
                "global_step": self.global_step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "validation_loss": validation_loss,
                "config": vars(self.config),
                "torch_rng_state": torch.get_rng_state(),
                "numpy_rng_state": __import__("numpy").random.get_state(),
            }

            if torch.cuda.is_available():
                checkpoint["cuda_rng_state"] = (
                    torch.cuda.get_rng_state_all()
                )

            temporary_path = None

            try:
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

                os.replace(
                    temporary_path,
                    destination,
                )

            finally:
                if (
                    temporary_path is not None
                    and temporary_path.exists()
                ):
                    temporary_path.unlink()

            logger.info(
                "Checkpoint saved: %s",
                destination,
            )

            return destination

        except Exception:
            logger.exception(
                "Checkpoint saving failed."
            )
            raise

    def train(self) -> None:
        """
        Execute the complete training process.

        max_steps represents optimizer updates, not individual
        micro-batches.
        """

        try:
            logger.info(
                "Starting Kshetrion training: max_steps=%d",
                self.config.max_steps,
            )

            iterator = iter(self.train_loader)

            while self.global_step < self.config.max_steps:

                loss, iterator = self._train_step(iterator)

                self.global_step += 1
                self.total_loss += loss

                if (
                    self.global_step
                    % self.config.log_interval
                    == 0
                ):
                    average_loss = (
                        self.total_loss
                        / self.config.log_interval
                    )

                    current_lr = self.optimizer.param_groups[0]["lr"]

                    logger.info(
                        "Step %d/%d | Loss=%.6f | LR=%.8f",
                        self.global_step,
                        self.config.max_steps,
                        average_loss,
                        current_lr,
                    )

                    self.total_loss = 0.0

                if (
                    self.global_step
                    % self.config.save_interval
                    == 0
                ):
                    validation_loss = self.evaluate()

                    self.save_checkpoint(
                        filename=f"step_{self.global_step}.pt",
                        validation_loss=validation_loss,
                    )

            # Final validation and checkpoint.
            validation_loss = self.evaluate()

            self.save_checkpoint(
                filename="last.pt",
                validation_loss=validation_loss,
            )

            logger.info(
                "Kshetrion training completed successfully. "
                "Total optimizer steps=%d",
                self.global_step,
            )

        except KeyboardInterrupt:
            logger.warning(
                "Training interrupted at step %d. "
                "Saving recovery checkpoint.",
                self.global_step,
            )

            self.save_checkpoint(
                filename="interrupted.pt",
            )

            raise

        except Exception:
            logger.exception(
                "Kshetrion training failed at step %d.",
                self.global_step,
            )
            raise
