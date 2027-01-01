
"""
Kshetrion SLM Trainer.

Implements the central autoregressive language-model training loop.

Features:
    - AdamW optimizer
    - FP32, FP16 and BF16 precision handling
    - Gradient accumulation with sample-weighted loss
    - Gradient clipping
    - Centralized warmup and cosine-decay scheduler
    - Optional validation
    - Centralized atomic checkpoint management
    - Structured logging
    - Protection against repeated FP16 optimizer skips

The trainer does not modify model architecture or configuration.
"""

import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Iterator, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configs.training_config import TrainingConfig
from data.memmap_dataset import MemmapDataset
from model.model import KshetrionModel
from training.checkpoint import CheckpointManager
from training.scheduler import KshetrionScheduler


logger = logging.getLogger(__name__)


class Trainer:
    """Central training controller for Kshetrion SLM."""

    # Prevent an endless loop caused by repeated FP16 overflows.
    MAX_CONSECUTIVE_SKIPPED_STEPS = 100

    def __init__(
        self,
        model: KshetrionModel,
        train_dataset: MemmapDataset,
        config: TrainingConfig,
        validation_dataset: Optional[MemmapDataset] = None,
        device: Optional[torch.device] = None,
        checkpoint_dir: str | Path = "checkpoints",
    ) -> None:

        try:
            if not isinstance(model, nn.Module):
                raise TypeError(
                    "model must be a PyTorch nn.Module."
                )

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

            if device is not None and not isinstance(
                device,
                (torch.device, str),
            ):
                raise TypeError(
                    "device must be a torch.device, string or None."
                )

            if not isinstance(checkpoint_dir, (str, Path)):
                raise TypeError(
                    "checkpoint_dir must be a string or pathlib.Path."
                )

            self.model = model
            self.train_dataset = train_dataset
            self.validation_dataset = validation_dataset
            self.config = config

            self.device = torch.device(
                device
                if device is not None
                else (
                    "cuda"
                    if torch.cuda.is_available()
                    else "cpu"
                )
            )

            if (
                self.device.type == "cuda"
                and not torch.cuda.is_available()
            ):
                raise RuntimeError(
                    "CUDA device requested, but CUDA is unavailable."
                )

            self._validate_config()

            self.model.to(self.device)

            self._configure_precision()

            self.train_loader = self._create_dataloader(
                train_dataset,
                shuffle=True,
                drop_last=self.config.drop_last,
            )

            if len(self.train_loader) == 0:
                raise ValueError(
                    "Training DataLoader contains no batches. "
                    "Check dataset size, micro_batch_size and drop_last."
                )

            self.validation_loader = (
                self._create_dataloader(
                    validation_dataset,
                    shuffle=False,
                    drop_last=False,
                )
                if validation_dataset is not None
                else None
            )

            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=config.learning_rate,
                betas=(config.beta1, config.beta2),
                eps=config.optimizer_eps,
                weight_decay=config.weight_decay,
            )

            self.scheduler = KshetrionScheduler(
                self.optimizer,
                config,
            )

            self.scaler = torch.amp.GradScaler(
                "cuda",
                enabled=self.use_fp16,
            )

            self.checkpoint_manager = CheckpointManager(
                Path(checkpoint_dir)
            )

            self.global_step = 0
            self.total_loss = 0.0
            self.logged_steps = 0
            self.consecutive_skipped_steps = 0

            logger.info(
                "Trainer initialized successfully. "
                "Device=%s, Precision=%s, Autocast=%s, "
                "Parameters=%d, Effective batch size=%d",
                self.device,
                self.config.precision,
                self.use_autocast,
                sum(
                    parameter.numel()
                    for parameter in self.model.parameters()
                ),
                self.config.effective_batch_size,
            )

        except Exception:
            logger.exception(
                "Trainer initialization failed."
            )
            raise

    def _validate_config(self) -> None:
        """Validate trainer-specific configuration and datasets."""

        if len(self.train_dataset) == 0:
            raise ValueError(
                "Training dataset contains no valid samples."
            )

        if (
            self.train_dataset.sequence_length
            != self.config.sequence_length
        ):
            raise ValueError(
                "Training dataset sequence length does not match "
                "TrainingConfig."
            )

        if self.validation_dataset is not None:

            if len(self.validation_dataset) == 0:
                raise ValueError(
                    "Validation dataset contains no valid samples."
                )

            if (
                self.validation_dataset.sequence_length
                != self.config.sequence_length
            ):
                raise ValueError(
                    "Validation dataset sequence length does not match "
                    "TrainingConfig."
                )

        if not any(
            parameter.requires_grad
            for parameter in self.model.parameters()
        ):
            raise ValueError(
                "Model contains no trainable parameters."
            )

        if self.config.warmup_steps >= self.config.max_steps:
            raise ValueError(
                "warmup_steps must be less than max_steps "
                "for the configured scheduler."
            )

    def _configure_precision(self) -> None:
        """Configure mixed precision according to device capabilities."""

        requested_precision = self.config.precision

        self.use_autocast = False
        self.use_fp16 = False
        self.autocast_dtype = None

        if requested_precision == "fp32":
            logger.info("FP32 precision selected.")
            return

        if self.device.type not in {"cuda", "cpu"}:
            logger.warning(
                "Mixed precision is unsupported for device %s. "
                "Falling back to FP32.",
                self.device,
            )
            return

        if requested_precision == "fp16":

            if self.device.type != "cuda":
                logger.warning(
                    "FP16 requires CUDA in this trainer. "
                    "Falling back to FP32 on %s.",
                    self.device,
                )
                return

            self.use_autocast = True
            self.use_fp16 = True
            self.autocast_dtype = torch.float16

        elif requested_precision == "bf16":

            if self.device.type == "cuda":

                if not torch.cuda.is_bf16_supported():
                    logger.warning(
                        "BF16 is unsupported by this CUDA device. "
                        "Falling back to FP32."
                    )
                    return

            elif not torch.amp.autocast_mode.is_autocast_available(
                "cpu"
            ):
                logger.warning(
                    "CPU BF16 autocast is unavailable. "
                    "Falling back to FP32."
                )
                return

            self.use_autocast = True
            self.autocast_dtype = torch.bfloat16

        logger.info(
            "Precision configured: requested=%s, autocast=%s, "
            "FP16 scaler=%s",
            requested_precision,
            self.use_autocast,
            self.use_fp16,
        )

    def _create_dataloader(
        self,
        dataset: MemmapDataset,
        shuffle: bool,
        drop_last: bool,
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
                drop_last=drop_last,
                persistent_workers=(
                    self.config.persistent_workers
                    and self.config.num_workers > 0
                ),
            )

        except Exception:
            logger.exception(
                "Failed to create DataLoader."
            )
            raise

    def _move_batch(
        self,
        batch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate and move a training batch to the selected device."""

        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError(
                "Each dataset batch must contain input_ids and target_ids."
            )

        input_ids, target_ids = batch

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError(
                "input_ids must be a PyTorch tensor."
            )

        if not isinstance(target_ids, torch.Tensor):
            raise TypeError(
                "target_ids must be a PyTorch tensor."
            )

        if input_ids.ndim != 2 or target_ids.ndim != 2:
            raise ValueError(
                "input_ids and target_ids must be two-dimensional."
            )

        if input_ids.shape != target_ids.shape:
            raise ValueError(
                "input_ids and target_ids must have identical shapes."
            )

        if input_ids.shape[0] == 0:
            raise ValueError(
                "Training batch cannot be empty."
            )

        if input_ids.shape[1] != self.config.sequence_length:
            raise ValueError(
                "Batch sequence length does not match TrainingConfig."
            )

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
        """Execute the model forward pass and return its loss."""

        with torch.autocast(
            device_type=self.device.type,
            dtype=(
                self.autocast_dtype
                if self.autocast_dtype is not None
                else torch.float32
            ),
            enabled=self.use_autocast,
        ):
            _, loss = self.model(
                input_ids=input_ids,
                targets=target_ids,
            )

        if loss is None:
            raise RuntimeError(
                "Model did not return a training loss."
            )

        if not isinstance(loss, torch.Tensor):
            raise TypeError(
                "Model training loss must be a PyTorch tensor."
            )

        if loss.ndim != 0:
            raise RuntimeError(
                "Model training loss must be a scalar."
            )

        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                f"Non-finite training loss detected: {loss.item()}."
            )

        return loss

    def _get_next_batch(
        self,
        iterator: Iterator,
        loader: DataLoader,
    ):
        """Retrieve the next batch, restarting the loader when exhausted."""

        try:
            batch = next(iterator)

        except StopIteration:
            iterator = iter(loader)

            try:
                batch = next(iterator)
            except StopIteration as exc:
                raise RuntimeError(
                    "DataLoader produced no batches."
                ) from exc

        return batch, iterator

    def _collect_accumulation_batches(
        self,
        iterator: Iterator,
    ) -> tuple[list, Iterator]:
        """Collect micro-batches before backward propagation."""

        batches = []

        for _ in range(
            self.config.gradient_accumulation_steps
        ):
            batch, iterator = self._get_next_batch(
                iterator,
                self.train_loader,
            )
            batches.append(batch)

        return batches, iterator

    def _train_step(
        self,
        iterator: Iterator,
    ) -> tuple[float, Iterator, bool]:
        """
        Execute one attempted optimizer update.

        Returns:
            Average loss, updated iterator and whether the
            optimizer update was skipped by GradScaler.
        """

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        batches, iterator = self._collect_accumulation_batches(
            iterator
        )

        prepared_batches = [
            self._move_batch(batch)
            for batch in batches
        ]

        total_samples = sum(
            input_ids.shape[0]
            for input_ids, _ in prepared_batches
        )

        if total_samples <= 0:
            raise RuntimeError(
                "Gradient accumulation contains no samples."
            )

        accumulated_loss = 0.0

        try:
            for input_ids, target_ids in prepared_batches:

                loss = self._forward_loss(
                    input_ids,
                    target_ids,
                )

                sample_count = input_ids.shape[0]

                weighted_loss = (
                    loss * sample_count / total_samples
                )

                self.scaler.scale(
                    weighted_loss
                ).backward()

                accumulated_loss += (
                    loss.detach().item() * sample_count
                )

            self.scaler.unscale_(self.optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.max_grad_norm,
                error_if_nonfinite=True,
            )

            if not torch.isfinite(grad_norm).item():
                raise FloatingPointError(
                    "Non-finite gradient norm detected."
                )

            previous_scale = self.scaler.get_scale()

            self.scaler.step(self.optimizer)
            self.scaler.update()

            current_scale = self.scaler.get_scale()

            optimizer_step_skipped = (
                self.use_fp16
                and current_scale < previous_scale
            )

            if not optimizer_step_skipped:
                self.scheduler.step()

            average_loss = accumulated_loss / total_samples

            if not math.isfinite(average_loss):
                raise FloatingPointError(
                    "Accumulated training loss is not finite."
                )

            return (
                average_loss,
                iterator,
                optimizer_step_skipped,
            )

        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise

        finally:
            self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def evaluate(self) -> Optional[float]:
        """Evaluate the model on the validation dataset."""

        if self.validation_loader is None:
            return None

        was_training = self.model.training

        try:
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
                    "Validation dataset produced no samples."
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
        """Save a training checkpoint using CheckpointManager."""

        try:
            return self.checkpoint_manager.save(
                filename=filename,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                global_step=self.global_step,
                validation_loss=validation_loss,
                config=asdict(self.config),
            )

        except Exception:
            logger.exception(
                "Checkpoint saving failed at step %d.",
                self.global_step,
            )
            raise

    def _log_training_progress(
        self,
        loss: float,
    ) -> None:
        """Accumulate and periodically log training loss."""

        self.total_loss += loss
        self.logged_steps += 1

        if self.logged_steps >= self.config.log_interval:

            average_loss = (
                self.total_loss / self.logged_steps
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
            self.logged_steps = 0

    def train(self) -> None:
        """
        Execute the complete training process.

        max_steps represents successful optimizer updates,
        not individual micro-batches or skipped updates.
        """

        try:
            logger.info(
                "Starting Kshetrion training: max_steps=%d",
                self.config.max_steps,
            )

            iterator = iter(self.train_loader)

            while self.global_step < self.config.max_steps:

                loss, iterator, skipped = self._train_step(
                    iterator
                )

                if skipped:
                    self.consecutive_skipped_steps += 1

                    logger.warning(
                        "Optimizer update skipped by GradScaler. "
                        "Consecutive skips=%d, current step=%d.",
                        self.consecutive_skipped_steps,
                        self.global_step,
                    )

                    if (
                        self.consecutive_skipped_steps
                        >= self.MAX_CONSECUTIVE_SKIPPED_STEPS
                    ):
                        raise FloatingPointError(
                            "Training stopped after "
                            f"{self.consecutive_skipped_steps} "
                            "consecutive FP16 optimizer skips."
                        )

                    continue

                self.consecutive_skipped_steps = 0

                self.global_step += 1

                self._log_training_progress(loss)

                if (
                    self.global_step
                    % self.config.checkpoint_interval
                    == 0
                ):
                    validation_loss = self.evaluate()

                    self.save_checkpoint(
                        filename=f"step_{self.global_step}.pt",
                        validation_loss=validation_loss,
                    )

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
