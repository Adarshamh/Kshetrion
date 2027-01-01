
"""
Unit tests for Kshetrion Training Metrics.

Tests:
    - Initialization and metric history
    - Metric validation and normalization
    - Training and validation loss
    - Learning rate and gradient norm
    - Global training step
    - Perplexity calculation
    - Latest metrics and history retrieval
    - Reset behavior
"""

import math

import pytest
import torch

from training.metrics import TrainingMetrics


# ---------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------

def test_initialization():
    metrics = TrainingMetrics()

    assert metrics.global_step == 0
    assert metrics.train_losses == []
    assert metrics.validation_losses == []
    assert metrics.learning_rates == []
    assert metrics.gradient_norms == []


# ---------------------------------------------------------------------
# Training loss
# ---------------------------------------------------------------------

@pytest.mark.parametrize("loss", [0, 0.0, 1, 1.5, 10.25])
def test_update_train_loss_valid_values(loss):
    metrics = TrainingMetrics()

    metrics.update_train_loss(loss)

    assert metrics.train_losses == [float(loss)]


def test_update_train_loss_normalizes_integer():
    metrics = TrainingMetrics()

    metrics.update_train_loss(5)

    assert metrics.train_losses[-1] == 5.0
    assert isinstance(metrics.train_losses[-1], float)


def test_update_train_loss_accepts_scalar_tensor():
    metrics = TrainingMetrics()

    metrics.update_train_loss(torch.tensor(2.5))

    assert metrics.train_losses == [2.5]


def test_update_train_loss_accepts_tensor_requiring_grad():
    metrics = TrainingMetrics()
    loss = torch.tensor(2.5, requires_grad=True)

    metrics.update_train_loss(loss)

    assert metrics.train_losses == [2.5]
    assert loss.grad is None


def test_update_train_loss_rejects_negative_value():
    metrics = TrainingMetrics()

    with pytest.raises(ValueError, match="cannot be negative"):
        metrics.update_train_loss(-1.0)

    assert metrics.train_losses == []


# ---------------------------------------------------------------------
# Validation loss
# ---------------------------------------------------------------------

@pytest.mark.parametrize("loss", [0, 0.0, 1, 2.5, 10.0])
def test_update_validation_loss_valid_values(loss):
    metrics = TrainingMetrics()

    metrics.update_validation_loss(loss)

    assert metrics.validation_losses == [float(loss)]


def test_update_validation_loss_accepts_scalar_tensor():
    metrics = TrainingMetrics()

    metrics.update_validation_loss(torch.tensor(1.75))

    assert metrics.validation_losses == [1.75]


def test_update_validation_loss_rejects_negative_value():
    metrics = TrainingMetrics()

    with pytest.raises(ValueError, match="cannot be negative"):
        metrics.update_validation_loss(-0.5)

    assert metrics.validation_losses == []


# ---------------------------------------------------------------------
# Learning rate
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "learning_rate",
    [0, 0.0, 1e-5, 3e-4, 0.01],
)
def test_update_learning_rate_valid_values(learning_rate):
    metrics = TrainingMetrics()

    metrics.update_learning_rate(learning_rate)

    assert metrics.learning_rates == [float(learning_rate)]


def test_update_learning_rate_accepts_scalar_tensor():
    metrics = TrainingMetrics()

    metrics.update_learning_rate(torch.tensor(0.0003))

    assert metrics.learning_rates[0] == pytest.approx(0.0003)


def test_update_learning_rate_rejects_negative_value():
    metrics = TrainingMetrics()

    with pytest.raises(ValueError, match="cannot be negative"):
        metrics.update_learning_rate(-0.001)

    assert metrics.learning_rates == []


# ---------------------------------------------------------------------
# Gradient norm
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "gradient_norm",
    [0, 0.0, 0.5, 1.0, 10.25],
)
def test_update_gradient_norm_valid_values(gradient_norm):
    metrics = TrainingMetrics()

    metrics.update_gradient_norm(gradient_norm)

    assert metrics.gradient_norms == [float(gradient_norm)]


def test_update_gradient_norm_accepts_scalar_tensor():
    metrics = TrainingMetrics()

    metrics.update_gradient_norm(torch.tensor(1.25))

    assert metrics.gradient_norms == [1.25]


def test_update_gradient_norm_rejects_negative_value():
    metrics = TrainingMetrics()

    with pytest.raises(ValueError, match="cannot be negative"):
        metrics.update_gradient_norm(-1.0)

    assert metrics.gradient_norms == []


# ---------------------------------------------------------------------
# Shared metric validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "method_name",
    [
        "update_train_loss",
        "update_validation_loss",
        "update_learning_rate",
        "update_gradient_norm",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        True,
        False,
        "1.5",
        None,
        [],
        {},
    ],
)
def test_metric_updates_reject_invalid_types(
    method_name,
    invalid_value,
):
    metrics = TrainingMetrics()
    method = getattr(metrics, method_name)

    with pytest.raises(TypeError):
        method(invalid_value)


@pytest.mark.parametrize(
    "method_name",
    [
        "update_train_loss",
        "update_validation_loss",
        "update_learning_rate",
        "update_gradient_norm",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_metric_updates_reject_non_finite_values(
    method_name,
    invalid_value,
):
    metrics = TrainingMetrics()
    method = getattr(metrics, method_name)

    with pytest.raises(ValueError, match="must be finite"):
        method(invalid_value)


@pytest.mark.parametrize(
    "method_name",
    [
        "update_train_loss",
        "update_validation_loss",
        "update_learning_rate",
        "update_gradient_norm",
    ],
)
def test_metric_updates_reject_multi_element_tensor(method_name):
    metrics = TrainingMetrics()
    method = getattr(metrics, method_name)

    with pytest.raises(ValueError, match="exactly one element"):
        method(torch.tensor([1.0, 2.0]))


@pytest.mark.parametrize(
    "method_name",
    [
        "update_train_loss",
        "update_validation_loss",
        "update_learning_rate",
        "update_gradient_norm",
    ],
)
def test_metric_updates_reject_boolean_tensor(method_name):
    metrics = TrainingMetrics()
    method = getattr(metrics, method_name)

    with pytest.raises(TypeError):
        method(torch.tensor(True))


# ---------------------------------------------------------------------
# Global training step
# ---------------------------------------------------------------------

def test_initial_global_step_is_zero():
    metrics = TrainingMetrics()

    assert metrics.global_step == 0


@pytest.mark.parametrize("step", [0, 1, 10, 100, 1000])
def test_update_step_accepts_valid_values(step):
    metrics = TrainingMetrics()

    metrics.update_step(step)

    assert metrics.global_step == step


def test_update_step_allows_same_step():
    metrics = TrainingMetrics()

    metrics.update_step(10)
    metrics.update_step(10)

    assert metrics.global_step == 10


def test_update_step_allows_forward_progression():
    metrics = TrainingMetrics()

    metrics.update_step(10)
    metrics.update_step(20)
    metrics.update_step(100)

    assert metrics.global_step == 100


@pytest.mark.parametrize(
    "invalid_step",
    [
        -1,
        -10,
        True,
        False,
        1.5,
        "10",
        None,
    ],
)
def test_update_step_rejects_invalid_values(invalid_step):
    metrics = TrainingMetrics()

    with pytest.raises(ValueError):
        metrics.update_step(invalid_step)

    assert metrics.global_step == 0


def test_update_step_rejects_backward_movement():
    metrics = TrainingMetrics()
    metrics.update_step(10)

    with pytest.raises(ValueError, match="cannot move backwards"):
        metrics.update_step(5)

    assert metrics.global_step == 10


# ---------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("loss", "expected"),
    [
        (0.0, 1.0),
        (1.0, math.e),
        (2.0, math.exp(2.0)),
        (3.0, math.exp(3.0)),
    ],
)
def test_calculate_perplexity(loss, expected):
    result = TrainingMetrics.calculate_perplexity(loss)

    assert result == pytest.approx(expected)


def test_calculate_perplexity_accepts_scalar_tensor():
    result = TrainingMetrics.calculate_perplexity(
        torch.tensor(2.0)
    )

    assert result == pytest.approx(math.exp(2.0))


def test_calculate_perplexity_returns_infinity_on_overflow():
    max_log = math.log(
        float.fromhex("0x1.fffffffffffffp+1023")
    )

    result = TrainingMetrics.calculate_perplexity(max_log + 1.0)

    assert result == math.inf


def test_calculate_perplexity_rejects_negative_loss():
    with pytest.raises(ValueError, match="cannot be negative"):
        TrainingMetrics.calculate_perplexity(-1.0)


@pytest.mark.parametrize(
    "invalid_loss",
    [
        True,
        "2.5",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_calculate_perplexity_rejects_invalid_values(invalid_loss):
    with pytest.raises((TypeError, ValueError)):
        TrainingMetrics.calculate_perplexity(invalid_loss)


def test_calculate_perplexity_rejects_multi_element_tensor():
    with pytest.raises(ValueError, match="exactly one element"):
        TrainingMetrics.calculate_perplexity(
            torch.tensor([1.0, 2.0])
        )


# ---------------------------------------------------------------------
# Latest metrics
# ---------------------------------------------------------------------

def test_get_latest_metrics_when_empty():
    metrics = TrainingMetrics()

    latest = metrics.get_latest_metrics()

    assert latest == {
        "global_step": 0,
        "train_loss": None,
        "validation_loss": None,
        "perplexity": None,
        "learning_rate": None,
        "gradient_norm": None,
    }


def test_get_latest_metrics_returns_latest_values():
    metrics = TrainingMetrics()

    metrics.update_step(100)
    metrics.update_train_loss(2.0)
    metrics.update_train_loss(1.5)
    metrics.update_validation_loss(1.8)
    metrics.update_learning_rate(0.0003)
    metrics.update_learning_rate(0.0001)
    metrics.update_gradient_norm(2.5)
    metrics.update_gradient_norm(1.5)

    latest = metrics.get_latest_metrics()

    assert latest["global_step"] == 100
    assert latest["train_loss"] == 1.5
    assert latest["validation_loss"] == 1.8
    assert latest["perplexity"] == pytest.approx(math.exp(1.8))
    assert latest["learning_rate"] == 0.0001
    assert latest["gradient_norm"] == 1.5


def test_latest_perplexity_uses_validation_loss():
    metrics = TrainingMetrics()

    metrics.update_train_loss(1.0)
    metrics.update_validation_loss(2.0)

    latest = metrics.get_latest_metrics()

    assert latest["perplexity"] == pytest.approx(math.exp(2.0))


# ---------------------------------------------------------------------
# Metric history
# ---------------------------------------------------------------------

def test_get_history_returns_all_metric_histories():
    metrics = TrainingMetrics()

    metrics.update_train_loss(2.0)
    metrics.update_validation_loss(1.8)
    metrics.update_learning_rate(0.0003)
    metrics.update_gradient_norm(1.5)

    history = metrics.get_history()

    assert history == {
        "train_losses": [2.0],
        "validation_losses": [1.8],
        "learning_rates": [0.0003],
        "gradient_norms": [1.5],
    }


def test_get_history_returns_independent_copies():
    metrics = TrainingMetrics()

    metrics.update_train_loss(2.0)

    history = metrics.get_history()
    history["train_losses"].append(99.0)

    assert metrics.train_losses == [2.0]


def test_get_history_returns_empty_lists_initially():
    metrics = TrainingMetrics()

    history = metrics.get_history()

    assert history == {
        "train_losses": [],
        "validation_losses": [],
        "learning_rates": [],
        "gradient_norms": [],
    }


# ---------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------

def test_reset_clears_all_metrics():
    metrics = TrainingMetrics()

    metrics.update_step(100)
    metrics.update_train_loss(2.0)
    metrics.update_validation_loss(1.8)
    metrics.update_learning_rate(0.0003)
    metrics.update_gradient_norm(1.5)

    metrics.reset()

    assert metrics.global_step == 0
    assert metrics.train_losses == []
    assert metrics.validation_losses == []
    assert metrics.learning_rates == []
    assert metrics.gradient_norms == []


def test_reset_restores_empty_latest_metrics():
    metrics = TrainingMetrics()

    metrics.update_step(10)
    metrics.update_train_loss(1.5)
    metrics.update_validation_loss(1.2)

    metrics.reset()

    assert metrics.get_latest_metrics() == {
        "global_step": 0,
        "train_loss": None,
        "validation_loss": None,
        "perplexity": None,
        "learning_rate": None,
        "gradient_norm": None,
    }


def test_reset_allows_new_metric_recording():
    metrics = TrainingMetrics()

    metrics.update_step(100)
    metrics.update_train_loss(2.0)
    metrics.reset()

    metrics.update_step(1)
    metrics.update_train_loss(1.0)

    assert metrics.global_step == 1
    assert metrics.train_losses == [1.0]
