
"""Integration tests for the Kshetrion checkpoint manager."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from training.checkpoint import CheckpointManager


class TinyModel(nn.Module):
    """Small model for checkpoint integration tests."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 2),
        )

    def forward(self, inputs):
        return self.network(inputs)


class DummyScaler:
    """Lightweight scaler test double with a state-dict interface."""

    def __init__(self, scale=1024.0):
        self.scale = scale

    def state_dict(self):
        return {"scale": self.scale}

    def load_state_dict(self, state):
        self.scale = state["scale"]


@pytest.fixture
def manager(tmp_path):
    return CheckpointManager(tmp_path / "checkpoints")


@pytest.fixture
def components():
    torch.manual_seed(123)

    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=2,
        gamma=0.5,
    )
    scaler = DummyScaler()

    # Initialize optimizer state before saving.
    inputs = torch.randn(3, 4)
    targets = torch.randn(3, 2)

    loss = nn.functional.mse_loss(model(inputs), targets)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()

    return model, optimizer, scheduler, scaler


def assert_nested_equal(actual, expected):
    if torch.is_tensor(actual):
        assert torch.equal(actual, expected)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected


def assert_model_states_equal(actual, expected):
    assert_nested_equal(actual, expected)


def test_manager_creates_checkpoint_directory(tmp_path):
    checkpoint_dir = tmp_path / "nested" / "checkpoints"

    CheckpointManager(checkpoint_dir)

    assert checkpoint_dir.is_dir()


def test_manager_rejects_invalid_directory_type():
    with pytest.raises(TypeError, match="checkpoint_dir"):
        CheckpointManager(123)


@pytest.mark.parametrize(
    "filename",
    [
        "",
        "   ",
        "checkpoint",
        "checkpoint.txt",
        "../checkpoint.pt",
        "nested/checkpoint.pt",
        "nested\\checkpoint.pt",
        "/tmp/checkpoint.pt",
        ".",
        "..",
    ],
)
def test_save_rejects_invalid_filename(manager, components, filename):
    model = components[0]

    with pytest.raises(ValueError, match="filename"):
        manager.save(filename, model)


def test_save_rejects_non_module_model(manager):
    with pytest.raises(TypeError, match="nn.Module"):
        manager.save("checkpoint.pt", object())


@pytest.mark.parametrize("global_step", [-1, 1.5, True, "10"])
def test_save_rejects_invalid_global_step(
    manager,
    components,
    global_step,
):
    with pytest.raises(ValueError, match="global_step"):
        manager.save(
            "checkpoint.pt",
            components[0],
            global_step=global_step,
        )


@pytest.mark.parametrize("validation_loss", [float("nan"), float("inf"), -float("inf")])
def test_save_rejects_non_finite_validation_loss(
    manager,
    components,
    validation_loss,
):
    with pytest.raises(ValueError, match="validation_loss"):
        manager.save(
            "checkpoint.pt",
            components[0],
            validation_loss=validation_loss,
        )


def test_save_rejects_invalid_config(manager, components):
    with pytest.raises(TypeError, match="config"):
        manager.save(
            "checkpoint.pt",
            components[0],
            config=["invalid"],
        )


def test_save_rejects_invalid_extra_state(manager, components):
    with pytest.raises(TypeError, match="extra_state"):
        manager.save(
            "checkpoint.pt",
            components[0],
            extra_state=["invalid"],
        )


def test_save_prevents_reserved_key_override(manager, components):
    with pytest.raises(ValueError, match="reserved"):
        manager.save(
            "checkpoint.pt",
            components[0],
            extra_state={"global_step": 999},
        )


def test_save_and_load_restores_all_training_states(
    manager,
    components,
):
    model, optimizer, scheduler, scaler = components

    expected_model_state = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }
    expected_optimizer_state = optimizer.state_dict()
    expected_scheduler_state = scheduler.state_dict()

    saved_path = manager.save(
        "training.pt",
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        global_step=25,
        validation_loss=0.42,
        config={"learning_rate": 0.001},
        extra_state={"epoch": 3},
    )

    assert saved_path.is_file()

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10.0)

    optimizer.param_groups[0]["lr"] = 0.5
    scheduler.step()
    scaler.scale = 1.0

    checkpoint = manager.load(
        "training.pt",
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )

    assert_model_states_equal(
        model.state_dict(),
        expected_model_state,
    )
    assert_nested_equal(optimizer.state_dict(), expected_optimizer_state)
    assert_nested_equal(scheduler.state_dict(), expected_scheduler_state)
    assert scaler.scale == 1024.0

    assert checkpoint["global_step"] == 25
    assert checkpoint["validation_loss"] == pytest.approx(0.42)
    assert checkpoint["config"] == {"learning_rate": 0.001}
    assert checkpoint["extra_state"] == {"epoch": 3}


def test_save_without_optional_training_states(manager, components):
    model = components[0]

    manager.save(
        "model_only.pt",
        model,
        global_step=5,
    )

    checkpoint = manager.load(
        "model_only.pt",
        TinyModel(),
        restore_rng=False,
    )

    assert checkpoint["global_step"] == 5
    assert checkpoint["optimizer_state_dict"] is None
    assert checkpoint["scheduler_state_dict"] is None
    assert checkpoint["scaler_state_dict"] is None


def test_load_rejects_missing_checkpoint(manager, components):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        manager.load("missing.pt", components[0])


def test_load_rejects_invalid_model(manager):
    manager.save("valid.pt", TinyModel())

    with pytest.raises(TypeError, match="nn.Module"):
        manager.load("valid.pt", object())


@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("restore_rng", "yes", "restore_rng"),
        ("strict", "yes", "strict"),
    ],
)
def test_load_rejects_invalid_boolean_arguments(
    manager,
    components,
    argument,
    value,
    message,
):
    manager.save("valid.pt", components[0])

    kwargs = {argument: value}

    with pytest.raises(TypeError, match=message):
        manager.load("valid.pt", components[0], **kwargs)


def test_load_rejects_missing_required_keys(manager, components):
    model = components[0]
    manager.save("valid.pt", model)

    checkpoint_path = manager.checkpoint_dir / "valid.pt"
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    del checkpoint["global_step"]

    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="missing required keys"):
        manager.load("valid.pt", TinyModel(), restore_rng=False)


def test_load_rejects_unsupported_checkpoint_version(
    manager,
    components,
):
    manager.save("version.pt", components[0])

    checkpoint_path = manager.checkpoint_dir / "version.pt"
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    checkpoint["checkpoint_version"] = 999

    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="Unsupported checkpoint version"):
        manager.load("version.pt", TinyModel(), restore_rng=False)


def test_load_rejects_invalid_checkpoint_format(manager):
    checkpoint_path = manager.checkpoint_dir / "invalid.pt"
    torch.save(["not", "a", "dictionary"], checkpoint_path)

    with pytest.raises(ValueError, match="Invalid checkpoint format"):
        manager.load("invalid.pt", TinyModel(), restore_rng=False)


def test_load_requires_optimizer_state_when_optimizer_is_supplied(
    manager,
    components,
):
    model = components[0]
    manager.save("model_only.pt", model)

    optimizer = torch.optim.Adam(model.parameters())

    with pytest.raises(ValueError, match="optimizer state"):
        manager.load(
            "model_only.pt",
            model,
            optimizer=optimizer,
            restore_rng=False,
        )


def test_load_requires_scheduler_state_when_scheduler_is_supplied(
    manager,
    components,
):
    model = components[0]
    manager.save("model_only.pt", model)

    scheduler = torch.optim.lr_scheduler.StepLR(
        torch.optim.SGD(model.parameters(), lr=0.1),
        step_size=1,
    )

    with pytest.raises(ValueError, match="scheduler state"):
        manager.load(
            "model_only.pt",
            model,
            scheduler=scheduler,
            restore_rng=False,
        )


def test_load_requires_scaler_state_when_scaler_is_supplied(
    manager,
    components,
):
    model = components[0]
    manager.save("model_only.pt", model)

    with pytest.raises(ValueError, match="scaler state"):
        manager.load(
            "model_only.pt",
            model,
            scaler=DummyScaler(),
            restore_rng=False,
        )


def test_rng_states_are_restored(manager, components):
    model = components[0]

    random.seed(101)
    np.random.seed(202)
    torch.manual_seed(303)

    manager.save("rng.pt", model)

    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(1)

    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    manager.load(
        "rng.pt",
        TinyModel(),
        restore_rng=True,
    )

    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    assert torch.equal(torch.rand(1), expected_torch)


def test_rng_states_are_not_restored_when_disabled(
    manager,
    components,
):
    manager.save("rng.pt", components[0])

    random.seed(777)
    expected_python = random.random()

    random.seed(777)

    manager.load(
        "rng.pt",
        TinyModel(),
        restore_rng=False,
    )

    assert random.random() == expected_python


def test_atomic_save_preserves_existing_checkpoint_on_failure(
    manager,
    components,
    monkeypatch,
):
    destination = manager.checkpoint_dir / "existing.pt"
    original_content = b"existing-checkpoint-content"
    destination.write_bytes(original_content)

    def failing_save(*args, **kwargs):
        raise RuntimeError("Simulated serialization failure")

    monkeypatch.setattr(torch, "save", failing_save)

    with pytest.raises(RuntimeError, match="serialization failure"):
        manager.save(
            "existing.pt",
            components[0],
        )

    assert destination.read_bytes() == original_content

    temporary_files = list(
        manager.checkpoint_dir.glob(".checkpoint_*.tmp")
    )
    assert temporary_files == []


def test_save_creates_non_empty_checkpoint(manager, components):
    path = manager.save("non_empty.pt", components[0])

    assert path.exists()
    assert path.stat().st_size > 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable.",
)
def test_cuda_rng_state_is_saved_and_restored(manager, components):
    manager.save("cuda_rng.pt", components[0])

    expected = torch.cuda.get_rng_state_all()

    torch.cuda.manual_seed_all(999)

    manager.load(
        "cuda_rng.pt",
        TinyModel(),
        restore_rng=True,
    )

    actual = torch.cuda.get_rng_state_all()

    assert len(actual) == len(expected)
    assert all(
        torch.equal(actual_state, expected_state)
        for actual_state, expected_state in zip(actual, expected)
    )
