
"""Unit tests for the Kshetrion SLM Trainer."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.training_config import TrainingConfig
from data.memmap_dataset import MemmapDataset
from training.trainer import Trainer


# ---------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------

class DummyDataset(MemmapDataset):
    """Small in-memory dataset for trainer unit tests."""

    def __init__(self, size=8, sequence_length=4):
        self.data_path = None
        self.sequence_length = sequence_length
        self.vocab_size = 16
        self.dtype = None
        self.total_tokens = size + sequence_length
        self.samples = size
        self._data = None

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        if index < 0 or index >= self.samples:
            raise IndexError(index)

        input_ids = torch.randint(
            0, 16, (self.sequence_length,)
        )

        target_ids = torch.randint(
            0, 16, (self.sequence_length,)
        )

        return input_ids, target_ids


class TinyModel(nn.Module):
    """Small language-model-like module for trainer tests."""

    def __init__(self, vocab_size=16, hidden_size=8):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size,
        )

        self.output = nn.Linear(
            hidden_size,
            vocab_size,
        )

    def forward(self, input_ids, targets=None):
        hidden = self.embedding(input_ids)
        logits = self.output(hidden)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss


def make_config(**overrides):
    """Create a small, valid TrainingConfig for testing."""

    defaults = {
        "max_steps": 4,
        "micro_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "sequence_length": 4,
        "precision": "fp32",
        "num_workers": 0,
        "pin_memory": False,
        "persistent_workers": False,
        "drop_last": True,
        "warmup_steps": 0,
        "checkpoint_interval": 2,
        "log_interval": 1,
    }

    defaults.update(overrides)

    return replace(
        TrainingConfig(),
        **defaults,
    )


def make_trainer(
    tmp_path,
    config=None,
    train_size=8,
    validation_size=None,
    device="cpu",
):
    """Construct a trainer with lightweight test components."""

    train_dataset = DummyDataset(
        size=train_size,
        sequence_length=4,
    )

    validation_dataset = (
        DummyDataset(
            size=validation_size,
            sequence_length=4,
        )
        if validation_size is not None
        else None
    )

    return Trainer(
        model=TinyModel(),
        train_dataset=train_dataset,
        config=config or make_config(),
        validation_dataset=validation_dataset,
        device=device,
        checkpoint_dir=tmp_path / "checkpoints",
    )


# ---------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------

def test_trainer_initializes_successfully(tmp_path):
    trainer = make_trainer(tmp_path)

    assert trainer.global_step == 0
    assert trainer.total_loss == 0.0
    assert trainer.logged_steps == 0
    assert trainer.consecutive_skipped_steps == 0
    assert trainer.device.type == "cpu"


def test_trainer_uses_cpu_when_requested(tmp_path):
    trainer = make_trainer(tmp_path, device="cpu")

    assert trainer.device == torch.device("cpu")


def test_trainer_rejects_invalid_model(tmp_path):
    with pytest.raises(TypeError, match="model"):
        Trainer(
            model="invalid",
            train_dataset=DummyDataset(),
            config=make_config(),
            checkpoint_dir=tmp_path,
        )


def test_trainer_rejects_invalid_training_dataset(tmp_path):
    with pytest.raises(TypeError, match="train_dataset"):
        Trainer(
            model=TinyModel(),
            train_dataset=[],
            config=make_config(),
            checkpoint_dir=tmp_path,
        )


def test_trainer_rejects_invalid_validation_dataset(tmp_path):
    with pytest.raises(TypeError, match="validation_dataset"):
        Trainer(
            model=TinyModel(),
            train_dataset=DummyDataset(),
            validation_dataset=[],
            config=make_config(),
            checkpoint_dir=tmp_path,
        )


def test_trainer_rejects_invalid_config(tmp_path):
    with pytest.raises(TypeError, match="config"):
        Trainer(
            model=TinyModel(),
            train_dataset=DummyDataset(),
            config={},
            checkpoint_dir=tmp_path,
        )


def test_trainer_rejects_invalid_device_type(tmp_path):
    with pytest.raises(TypeError, match="device"):
        Trainer(
            model=TinyModel(),
            train_dataset=DummyDataset(),
            config=make_config(),
            device=123,
            checkpoint_dir=tmp_path,
        )


def test_trainer_rejects_invalid_checkpoint_directory(tmp_path):
    with pytest.raises(TypeError, match="checkpoint_dir"):
        Trainer(
            model=TinyModel(),
            train_dataset=DummyDataset(),
            config=make_config(),
            checkpoint_dir=123,
        )


def test_trainer_rejects_empty_training_dataset(tmp_path):
    with pytest.raises(ValueError, match="no valid samples"):
        make_trainer(tmp_path, train_size=0)


def test_trainer_rejects_empty_validation_dataset(tmp_path):
    with pytest.raises(ValueError, match="Validation dataset"):
        make_trainer(tmp_path, validation_size=0)


def test_trainer_rejects_sequence_length_mismatch(tmp_path):
    dataset = DummyDataset(size=8, sequence_length=8)

    with pytest.raises(ValueError, match="sequence length"):
        Trainer(
            model=TinyModel(),
            train_dataset=dataset,
            config=make_config(sequence_length=4),
            checkpoint_dir=tmp_path,
        )


def test_trainer_rejects_model_without_trainable_parameters(tmp_path):
    model = TinyModel()

    for parameter in model.parameters():
        parameter.requires_grad = False

    with pytest.raises(ValueError, match="no trainable parameters"):
        Trainer(
            model=model,
            train_dataset=DummyDataset(),
            config=make_config(),
            checkpoint_dir=tmp_path,
        )


def test_trainer_rejects_warmup_equal_to_max_steps(tmp_path):
    config = make_config(max_steps=4, warmup_steps=4)

    with pytest.raises(ValueError, match="warmup_steps"):
        make_trainer(tmp_path, config=config)


def test_trainer_rejects_empty_training_dataloader(tmp_path):
    config = make_config(
        micro_batch_size=16,
        drop_last=True,
    )

    with pytest.raises(ValueError, match="no batches"):
        make_trainer(
            tmp_path,
            config=config,
            train_size=8,
        )


# ---------------------------------------------------------------------
# Precision configuration
# ---------------------------------------------------------------------

def test_fp32_precision_disables_autocast(tmp_path):
    trainer = make_trainer(
        tmp_path,
        config=make_config(precision="fp32"),
    )

    assert trainer.use_autocast is False
    assert trainer.use_fp16 is False
    assert trainer.autocast_dtype is None


def test_cpu_fp16_falls_back_to_fp32(tmp_path):
    trainer = make_trainer(
        tmp_path,
        config=make_config(precision="fp16"),
        device="cpu",
    )

    assert trainer.use_autocast is False
    assert trainer.use_fp16 is False


def test_cpu_bf16_precision_configuration(tmp_path):
    trainer = make_trainer(
        tmp_path,
        config=make_config(precision="bf16"),
        device="cpu",
    )

    if torch.amp.autocast_mode.is_autocast_available("cpu"):
        assert trainer.use_autocast is True
        assert trainer.autocast_dtype == torch.bfloat16
    else:
        assert trainer.use_autocast is False


def test_grad_scaler_is_disabled_for_fp32(tmp_path):
    trainer = make_trainer(
        tmp_path,
        config=make_config(precision="fp32"),
    )

    assert trainer.scaler.is_enabled() is False


# ---------------------------------------------------------------------
# Batch validation
# ---------------------------------------------------------------------

def test_move_batch_returns_tensors_on_selected_device(tmp_path):
    trainer = make_trainer(tmp_path)

    inputs = torch.randint(0, 16, (2, 4))
    targets = torch.randint(0, 16, (2, 4))

    moved_inputs, moved_targets = trainer._move_batch(
        (inputs, targets)
    )

    assert moved_inputs.device == trainer.device
    assert moved_targets.device == trainer.device
    assert moved_inputs.shape == (2, 4)
    assert moved_targets.shape == (2, 4)


def test_move_batch_rejects_invalid_batch_structure(tmp_path):
    trainer = make_trainer(tmp_path)

    with pytest.raises(
        ValueError,
        match="input_ids and target_ids",
    ):
        trainer._move_batch((torch.ones(2, 4),))


def test_move_batch_rejects_non_tensor_inputs(tmp_path):
    trainer = make_trainer(tmp_path)

    with pytest.raises(TypeError, match="input_ids"):
        trainer._move_batch(([1, 2], torch.ones(2, 4)))


def test_move_batch_rejects_non_tensor_targets(tmp_path):
    trainer = make_trainer(tmp_path)

    with pytest.raises(TypeError, match="target_ids"):
        trainer._move_batch((torch.ones(2, 4), [1, 2]))


def test_move_batch_rejects_wrong_dimensions(tmp_path):
    trainer = make_trainer(tmp_path)

    with pytest.raises(ValueError, match="two-dimensional"):
        trainer._move_batch(
            (torch.ones(2, 4, 1), torch.ones(2, 4, 1))
        )


def test_move_batch_rejects_shape_mismatch(tmp_path):
    trainer = make_trainer(tmp_path)

    with pytest.raises(ValueError, match="identical shapes"):
        trainer._move_batch(
            (torch.ones(2, 4), torch.ones(2, 3))
        )


def test_move_batch_rejects_empty_batch(tmp_path):
    trainer = make_trainer(tmp_path)

    with pytest.raises(ValueError, match="empty"):
        trainer._move_batch(
            (torch.empty(0, 4), torch.empty(0, 4))
        )


def test_move_batch_rejects_sequence_length_mismatch(tmp_path):
    trainer = make_trainer(tmp_path)

    with pytest.raises(ValueError, match="sequence length"):
        trainer._move_batch(
            (torch.ones(2, 8), torch.ones(2, 8))
        )


# ---------------------------------------------------------------------
# Forward loss
# ---------------------------------------------------------------------

def test_forward_loss_returns_finite_scalar(tmp_path):
    trainer = make_trainer(tmp_path)

    inputs = torch.randint(0, 16, (2, 4))
    targets = torch.randint(0, 16, (2, 4))

    loss = trainer._forward_loss(inputs, targets)

    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_forward_loss_rejects_missing_loss(tmp_path):
    trainer = make_trainer(tmp_path)

    trainer.model.forward = Mock(
        return_value=(torch.zeros(2, 4, 16), None)
    )

    with pytest.raises(RuntimeError, match="did not return"):
        trainer._forward_loss(
            torch.ones(2, 4, dtype=torch.long),
            torch.ones(2, 4, dtype=torch.long),
        )


def test_forward_loss_rejects_non_tensor_loss(tmp_path):
    trainer = make_trainer(tmp_path)

    trainer.model.forward = Mock(
        return_value=(torch.zeros(2, 4, 16), 1.0)
    )

    with pytest.raises(TypeError, match="PyTorch tensor"):
        trainer._forward_loss(
            torch.ones(2, 4, dtype=torch.long),
            torch.ones(2, 4, dtype=torch.long),
        )


def test_forward_loss_rejects_non_scalar_loss(tmp_path):
    trainer = make_trainer(tmp_path)

    trainer.model.forward = Mock(
        return_value=(
            torch.zeros(2, 4, 16),
            torch.ones(2),
        )
    )

    with pytest.raises(RuntimeError, match="scalar"):
        trainer._forward_loss(
            torch.ones(2, 4, dtype=torch.long),
            torch.ones(2, 4, dtype=torch.long),
        )


def test_forward_loss_rejects_non_finite_loss(tmp_path):
    trainer = make_trainer(tmp_path)

    trainer.model.forward = Mock(
        return_value=(
            torch.zeros(2, 4, 16),
            torch.tensor(float("nan")),
        )
    )

    with pytest.raises(FloatingPointError, match="Non-finite"):
        trainer._forward_loss(
            torch.ones(2, 4, dtype=torch.long),
            torch.ones(2, 4, dtype=torch.long),
        )


# ---------------------------------------------------------------------
# DataLoader and iterator
# ---------------------------------------------------------------------

def test_validation_loader_does_not_drop_last_batch(tmp_path):
    trainer = make_trainer(
        tmp_path,
        config=make_config(micro_batch_size=2),
        validation_size=5,
    )

    assert trainer.validation_loader is not None
    assert trainer.validation_loader.drop_last is False
    assert len(trainer.validation_loader) == 3


def test_get_next_batch_restarts_exhausted_iterator(tmp_path):
    trainer = make_trainer(tmp_path)

    iterator = iter([])

    batch, updated_iterator = trainer._get_next_batch(
        iterator,
        trainer.train_loader,
    )

    assert len(batch) == 2
    assert updated_iterator is not iterator


def test_collect_accumulation_batches_returns_expected_count(tmp_path):
    trainer = make_trainer(
        tmp_path,
        config=make_config(gradient_accumulation_steps=3),
    )

    batches, iterator = trainer._collect_accumulation_batches(
        iter(trainer.train_loader)
    )

    assert len(batches) == 3
    assert iterator is not None


# ---------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------

def test_train_step_returns_finite_loss(tmp_path):
    trainer = make_trainer(tmp_path)

    loss, iterator, skipped = trainer._train_step(
        iter(trainer.train_loader)
    )

    assert isinstance(loss, float)
    assert torch.isfinite(torch.tensor(loss))
    assert iterator is not None
    assert skipped is False


def test_train_step_updates_model_parameters(tmp_path):
    trainer = make_trainer(tmp_path)

    before = [
        parameter.detach().clone()
        for parameter in trainer.model.parameters()
    ]

    trainer._train_step(iter(trainer.train_loader))

    after = list(trainer.model.parameters())

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, after)
    )


def test_train_step_advances_scheduler(tmp_path):
    trainer = make_trainer(tmp_path)

    initial_lrs = trainer.scheduler.get_last_lr()

    trainer._train_step(iter(trainer.train_loader))

    updated_lrs = trainer.scheduler.get_last_lr()

    assert len(updated_lrs) == len(initial_lrs)
    assert updated_lrs != initial_lrs


def test_train_step_clears_gradients_after_update(tmp_path):
    trainer = make_trainer(tmp_path)

    trainer._train_step(iter(trainer.train_loader))

    assert all(
        parameter.grad is None
        for parameter in trainer.model.parameters()
    )


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

def test_evaluate_returns_finite_loss(tmp_path):
    trainer = make_trainer(tmp_path, validation_size=5)

    loss = trainer.evaluate()

    assert isinstance(loss, float)
    assert torch.isfinite(torch.tensor(loss))


def test_evaluate_returns_none_without_validation_dataset(tmp_path):
    trainer = make_trainer(tmp_path)

    assert trainer.evaluate() is None


def test_evaluate_preserves_training_mode(tmp_path):
    trainer = make_trainer(tmp_path, validation_size=4)

    trainer.model.train()
    trainer.evaluate()

    assert trainer.model.training is True


def test_evaluate_preserves_evaluation_mode(tmp_path):
    trainer = make_trainer(tmp_path, validation_size=4)

    trainer.model.eval()
    trainer.evaluate()

    assert trainer.model.training is False


# ---------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------

def test_save_checkpoint_creates_checkpoint_file(tmp_path):
    trainer = make_trainer(tmp_path)

    path = trainer.save_checkpoint("test.pt")

    assert isinstance(path, Path)
    assert path.exists()


def test_save_checkpoint_preserves_global_step(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.global_step = 3

    path = trainer.save_checkpoint("step_3.pt")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["global_step"] == 3


def test_save_checkpoint_includes_validation_loss(tmp_path):
    trainer = make_trainer(tmp_path)

    path = trainer.save_checkpoint(
        "validation.pt",
        validation_loss=1.25,
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["validation_loss"] == pytest.approx(1.25)


def test_save_checkpoint_propagates_manager_error(tmp_path):
    trainer = make_trainer(tmp_path)

    trainer.checkpoint_manager.save = Mock(
        side_effect=RuntimeError("checkpoint failure")
    )

    with pytest.raises(RuntimeError, match="checkpoint failure"):
        trainer.save_checkpoint("failure.pt")


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

def test_log_training_progress_accumulates_loss(tmp_path):
    trainer = make_trainer(
        tmp_path,
        config=make_config(log_interval=3),
    )

    trainer._log_training_progress(1.0)
    trainer._log_training_progress(2.0)

    assert trainer.total_loss == pytest.approx(3.0)
    assert trainer.logged_steps == 2


def test_log_training_progress_resets_after_interval(tmp_path):
    trainer = make_trainer(
        tmp_path,
        config=make_config(log_interval=2),
    )

    trainer._log_training_progress(1.0)
    trainer._log_training_progress(2.0)

    assert trainer.total_loss == 0.0
    assert trainer.logged_steps == 0


# ---------------------------------------------------------------------
# Complete training loop
# ---------------------------------------------------------------------

def test_train_completes_configured_optimizer_steps(tmp_path):
    config = make_config(
        max_steps=2,
        checkpoint_interval=10,
        log_interval=1,
    )

    trainer = make_trainer(tmp_path, config=config)
    trainer.train()

    assert trainer.global_step == 2
    assert (tmp_path / "checkpoints" / "last.pt").exists()


def test_train_saves_periodic_checkpoints(tmp_path):
    config = make_config(
        max_steps=2,
        checkpoint_interval=1,
        log_interval=1,
    )

    trainer = make_trainer(tmp_path, config=config)
    trainer.train()

    assert (tmp_path / "checkpoints" / "step_1.pt").exists()
    assert (tmp_path / "checkpoints" / "step_2.pt").exists()
    assert (tmp_path / "checkpoints" / "last.pt").exists()


def test_train_stops_after_repeated_skipped_updates(
    tmp_path,
    monkeypatch,
):
    trainer = make_trainer(
        tmp_path,
        config=make_config(max_steps=2),
    )

    monkeypatch.setattr(
        Trainer,
        "MAX_CONSECUTIVE_SKIPPED_STEPS",
        2,
    )

    trainer._train_step = Mock(
        side_effect=[
            (1.0, iter([]), True),
            (1.0, iter([]), True),
        ]
    )

    with pytest.raises(
        FloatingPointError,
        match="consecutive FP16 optimizer skips",
    ):
        trainer.train()

    assert trainer.global_step == 0
    assert trainer.consecutive_skipped_steps == 2


def test_train_saves_interrupted_checkpoint(
    tmp_path,
    monkeypatch,
):
    trainer = make_trainer(
        tmp_path,
        config=make_config(max_steps=2),
    )

    trainer._train_step = Mock(
        side_effect=KeyboardInterrupt
    )

    with pytest.raises(KeyboardInterrupt):
        trainer.train()

    assert (
        tmp_path / "checkpoints" / "interrupted.pt"
    ).exists()
