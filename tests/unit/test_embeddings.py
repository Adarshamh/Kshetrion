
"""Unit tests for Kshetrion TokenEmbedding."""

import pytest
import torch

from model.embeddings import TokenEmbedding


VOCAB_SIZE = 8192
HIDDEN_SIZE = 384


@pytest.fixture
def embedding_layer() -> TokenEmbedding:
    """Create a standard token embedding layer."""
    return TokenEmbedding(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
    )


class TestTokenEmbeddingInitialization:

    def test_initialization_dimensions(self, embedding_layer):
        assert embedding_layer.vocab_size == VOCAB_SIZE
        assert embedding_layer.hidden_size == HIDDEN_SIZE
        assert embedding_layer.embedding.weight.shape == (
            VOCAB_SIZE,
            HIDDEN_SIZE,
        )

    def test_initialization_distribution(self, embedding_layer):
        weights = embedding_layer.embedding.weight.detach()

        assert torch.isfinite(weights).all()
        assert abs(weights.mean().item()) < 0.001
        assert abs(weights.std().item() - 0.02) < 0.0015

    @pytest.mark.parametrize(
        "vocab_size",
        [0, -1],
    )
    def test_invalid_vocab_size(self, vocab_size):
        with pytest.raises(ValueError):
            TokenEmbedding(vocab_size, HIDDEN_SIZE)

    @pytest.mark.parametrize(
        "hidden_size",
        [0, -1],
    )
    def test_invalid_hidden_size(self, hidden_size):
        with pytest.raises(ValueError):
            TokenEmbedding(VOCAB_SIZE, hidden_size)

    @pytest.mark.parametrize(
        "vocab_size",
        [True, False, 8192.0, "8192"],
    )
    def test_invalid_vocab_size_type(self, vocab_size):
        with pytest.raises(TypeError):
            TokenEmbedding(vocab_size, HIDDEN_SIZE)

    @pytest.mark.parametrize(
        "hidden_size",
        [True, False, 384.0, "384"],
    )
    def test_invalid_hidden_size_type(self, hidden_size):
        with pytest.raises(TypeError):
            TokenEmbedding(VOCAB_SIZE, hidden_size)


class TestTokenEmbeddingForward:

    def test_output_shape(self, embedding_layer):
        input_ids = torch.randint(
            low=0,
            high=VOCAB_SIZE,
            size=(2, 16),
            dtype=torch.long,
        )

        output = embedding_layer(input_ids)

        assert output.shape == (2, 16, HIDDEN_SIZE)

    def test_output_dtype(self, embedding_layer):
        input_ids = torch.randint(
            0,
            VOCAB_SIZE,
            (2, 8),
            dtype=torch.long,
        )

        output = embedding_layer(input_ids)

        assert output.dtype == embedding_layer.embedding.weight.dtype

    def test_output_matches_embedding_lookup(self, embedding_layer):
        input_ids = torch.tensor(
            [[1, 5, 10], [20, 30, 40]],
            dtype=torch.long,
        )

        output = embedding_layer(input_ids)
        expected = embedding_layer.embedding(input_ids)

        torch.testing.assert_close(output, expected)

    def test_repeated_token_returns_same_embedding(self, embedding_layer):
        input_ids = torch.tensor(
            [[15, 15, 15]],
            dtype=torch.long,
        )

        output = embedding_layer(input_ids)

        torch.testing.assert_close(
            output[:, 0, :],
            output[:, 1, :],
        )
        torch.testing.assert_close(
            output[:, 1, :],
            output[:, 2, :],
        )

    def test_gradient_flow(self, embedding_layer):
        input_ids = torch.randint(
            0,
            VOCAB_SIZE,
            (2, 8),
            dtype=torch.long,
        )

        output = embedding_layer(input_ids)
        loss = output.square().mean()

        loss.backward()

        gradient = embedding_layer.embedding.weight.grad

        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient).item() > 0

    def test_invalid_input_type(self, embedding_layer):
        with pytest.raises(TypeError):
            embedding_layer([[1, 2, 3]])

    @pytest.mark.parametrize(
        "input_ids",
        [
            torch.tensor([1, 2, 3]),
            torch.tensor([[[1, 2], [3, 4]]]),
        ],
    )
    def test_invalid_input_dimensions(self, embedding_layer, input_ids):
        with pytest.raises(ValueError):
            embedding_layer(input_ids)

    @pytest.mark.parametrize(
        "input_ids",
        [
            torch.tensor([[1, 2]], dtype=torch.int32),
            torch.tensor([[1, 2]], dtype=torch.float32),
            torch.tensor([[1, 2]], dtype=torch.int16),
        ],
    )
    def test_invalid_input_dtype(self, embedding_layer, input_ids):
        with pytest.raises(TypeError):
            embedding_layer(input_ids)

    @pytest.mark.parametrize(
        "input_ids",
        [
            torch.empty((0, 4), dtype=torch.long),
            torch.empty((2, 0), dtype=torch.long),
        ],
    )
    def test_empty_input_dimensions(self, embedding_layer, input_ids):
        with pytest.raises(ValueError):
            embedding_layer(input_ids)

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_device_compatibility(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is not available.")

        layer = TokenEmbedding(
            VOCAB_SIZE,
            HIDDEN_SIZE,
        ).to(device)

        input_ids = torch.randint(
            0,
            VOCAB_SIZE,
            (2, 8),
            dtype=torch.long,
            device=device,
        )

        output = layer(input_ids)

        assert output.device.type == device
        assert output.shape == (2, 8, HIDDEN_SIZE)
        assert torch.isfinite(output).all()
