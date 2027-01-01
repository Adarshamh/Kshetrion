
"""
Unit tests for Kshetrion learning-rate scheduler.
"""

import math
from dataclasses import replace

import pytest
import torch

from configs.training_config import TrainingConfig
from training.scheduler import KshetrionScheduler


@pytest.fixture
def model():
    return torch.nn.Linear(4, 2)


@pytest.fixture
def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-3)


@pytest.fixture
def config():
    return TrainingConfig(
        max_steps=10,
        warmup_steps=2,
    )


@pytest.fixture
def scheduler(optimizer, config):
    return KshetrionScheduler(optimizer, config)


# ---------------------------------------------------------
# Initialization
# ---------------------------------------------------------

def test_scheduler_initialization(scheduler):
    assert scheduler.max_steps == 10
    assert scheduler.warmup_steps == 2
    assert scheduler.min_lr_ratio == 0.1


def test_scheduler_initial_learning_rate(scheduler):
    expected_lr = 1e-3 * (1 / 2)

    assert scheduler.get_last_lr()[0] == pytest.approx(expected_lr)


def test_scheduler_rejects_invalid_optimizer(config):
    with pytest.raises(TypeError, match="optimizer"):
        KshetrionScheduler(object(), config)


def test_scheduler_rejects_invalid_config(optimizer):
    with pytest.raises(TypeError, match="TrainingConfig"):
        KshetrionScheduler(optimizer, object())


def test_scheduler_rejects_equal_warmup_and_max_steps(optimizer):
    invalid_config = TrainingConfig(
        max_steps=10,
        warmup_steps=10,
    )

    with pytest.raises(ValueError, match="smaller than max_steps"):
        KshetrionScheduler(optimizer, invalid_config)


# ---------------------------------------------------------
# Learning-rate calculations
# ---------------------------------------------------------

def test_linear_warmup(scheduler):
    assert scheduler._lr_lambda(0) == pytest.approx(0.5)
    assert scheduler._lr_lambda(1) == pytest.approx(1.0)


def test_cosine_decay_start(scheduler):
    assert scheduler._lr_lambda(2) == pytest.approx(1.0)


def test_cosine_decay_end(scheduler):
    assert scheduler._lr_lambda(10) == pytest.approx(0.1)


def test_cosine_decay_midpoint(scheduler):
    progress = (6 - 2) / (10 - 2)

    expected = 0.1 + 0.9 * (
        0.5 * (1 + math.cos(math.pi * progress))
    )

    assert scheduler._lr_lambda(6) == pytest.approx(expected)


def test_learning_rate_does_not_fall_below_minimum(scheduler):
    assert scheduler._lr_lambda(10) == pytest.approx(0.1)
    assert scheduler._lr_lambda(20) == pytest.approx(0.1)


def test_learning_rate_is_clamped_after_training(scheduler):
    assert scheduler._lr_lambda(100) == pytest.approx(0.1)


def test_scheduler_without_warmup(optimizer):
    config = TrainingConfig(
        max_steps=10,
        warmup_steps=0,
    )

    scheduler = KshetrionScheduler(optimizer, config)

    assert scheduler._lr_lambda(0) == pytest.approx(1.0)
    assert scheduler._lr_lambda(10) == pytest.approx(0.1)


# ---------------------------------------------------------
# Step validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "step",
    [-1, -10],
)
def test_scheduler_rejects_negative_steps(scheduler, step):
    with pytest.raises(ValueError, match="cannot be negative"):
        scheduler._lr_lambda(step)


@pytest.mark.parametrize(
    "step",
    [1.5, "2", None, True],
)
def test_scheduler_rejects_non_integer_steps(scheduler, step):
    with pytest.raises(TypeError, match="must be an integer"):
        scheduler._lr_lambda(step)


# ---------------------------------------------------------
# Scheduler integration
# ---------------------------------------------------------

def test_scheduler_step_updates_learning_rate(
    scheduler,
    optimizer,
):
    optimizer.step()
    scheduler.step()

    expected_lr = 1e-3

    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        expected_lr
    )


def test_scheduler_returns_current_learning_rates(scheduler):
    learning_rates = scheduler.get_last_lr()

    assert isinstance(learning_rates, list)
    assert len(learning_rates) == 1
    assert learning_rates[0] > 0


def test_scheduler_supports_multiple_parameter_groups():
    model = torch.nn.Linear(4, 2)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.weight,
                "lr": 1e-3,
            },
            {
                "params": model.bias,
                "lr": 2e-3,
            },
        ]
    )

    config = TrainingConfig(
        max_steps=10,
        warmup_steps=2,
    )

    scheduler = KshetrionScheduler(optimizer, config)

    assert scheduler.get_last_lr() == pytest.approx(
        [5e-4, 1e-3]
    )


# ---------------------------------------------------------
# Checkpoint state
# ---------------------------------------------------------

def test_scheduler_state_dict(scheduler):
    state = scheduler.state_dict()

    assert isinstance(state, dict)

    assert state["max_steps"] == 10
    assert state["warmup_steps"] == 2
    assert state["min_lr_ratio"] == 0.1
    assert state["base_lrs"] == [1e-3]

    assert "scheduler_state_dict" in state


def test_scheduler_state_restoration(model):
    config = TrainingConfig(
        max_steps=10,
        warmup_steps=2,
    )

    optimizer1 = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    scheduler1 = KshetrionScheduler(
        optimizer1,
        config,
    )

    optimizer1.step()
    scheduler1.step()

    saved_state = scheduler1.state_dict()

    optimizer2 = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    scheduler2 = KshetrionScheduler(
        optimizer2,
        config,
    )

    scheduler2.load_state_dict(saved_state)

    assert scheduler2.state_dict()["scheduler_state_dict"] == (
        saved_state["scheduler_state_dict"]
    )


def test_scheduler_rejects_non_dictionary_state(scheduler):
    with pytest.raises(TypeError, match="dictionary"):
        scheduler.load_state_dict(None)


def test_scheduler_rejects_missing_state_keys(scheduler):
    with pytest.raises(ValueError, match="missing keys"):
        scheduler.load_state_dict({})


def test_scheduler_rejects_mismatched_max_steps(scheduler):
    state = scheduler.state_dict()
    state["max_steps"] = 20

    with pytest.raises(ValueError, match="max_steps"):
        scheduler.load_state_dict(state)


def test_scheduler_rejects_mismatched_warmup_steps(scheduler):
    state = scheduler.state_dict()
    state["warmup_steps"] = 5

    with pytest.raises(ValueError, match="warmup_steps"):
        scheduler.load_state_dict(state)


def test_scheduler_rejects_mismatched_min_lr_ratio(scheduler):
    state = scheduler.state_dict()
    state["min_lr_ratio"] = 0.2

    with pytest.raises(ValueError, match="minimum LR ratio"):
        scheduler.load_state_dict(state)


# ---------------------------------------------------------
# Optimizer learning-rate validation
# ---------------------------------------------------------

def test_scheduler_rejects_zero_learning_rate(optimizer, config):
    optimizer.param_groups[0]["lr"] = 0.0

    with pytest.raises(ValueError, match="positive and finite"):
        KshetrionScheduler(optimizer, config)


def test_scheduler_rejects_non_finite_learning_rate(
    optimizer,
    config,
):
    optimizer.param_groups[0]["lr"] = float("inf")

    with pytest.raises(ValueError, match="positive and finite"):
        KshetrionScheduler(optimizer, config)
