
"""
Unit tests for the Kshetrion decoder-only Transformer.

Tests:
- Model initialization and configuration.
- Forward-pass output shape and numerical stability.
- Tied input/output embeddings.
- Unique trainable parameter counting.
- Input validation.
- Attention-mask validation.
- Position-offset validation.
- Gradient propagation.
"""

import pytest
import torch

from model.model import KshetrionModel


# ---------------------------------------------------------------------
# Test configuration
# ---------------------------------------------------------------------

@pytest.fixture
def model_config():
    """Return a small model configuration for efficient testing."""
    return {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 8,
        "intermediate_size": 64,
        "max_seq_len": 16,
        "rope_base": 10000.0,
        "norm_eps": 1e-6,
        "attention_dropout": 0.0,
        "bias": False,
    }


@pytest.fixture
def model(model_config):
    """Create a small Kshetrion model."""
    return KshetrionModel(**model_config)


@pytest.fixture
def input_ids():
    """Create valid token IDs."""
    return torch.randint(0, 64, (2, 8), dtype=torch.long)


# ---------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------

class TestModelInitialization:

    def test_model_initializes_successfully(self, model):
        assert isinstance(model, KshetrionModel)

    def test_model_configuration(self, model, model_config):
        assert model.vocab_size == model_config["vocab_size"]
        assert model.hidden_size == model_config["hidden_size"]
        assert model.num_layers == model_config["num_layers"]
        assert model.max_seq_len == model_config["max_seq_len"]

    def test_transformer_layer_count(self, model, model_config):
        assert len(model.layers) == model_config["num_layers"]

    def test_final_norm_exists(self, model):
        assert model.final_norm is not None

    def test_language_model_head_exists(self, model):
        assert isinstance(model.lm_head, torch.nn.Linear)

    def test_invalid_integer_parameter_type(self, model_config):
        model_config["hidden_size"] = 32.0

        with pytest.raises(TypeError, match="hidden_size"):
            KshetrionModel(**model_config)

    @pytest.mark.parametrize(
        "parameter",
        [
            "vocab_size",
            "hidden_size",
            "num_layers",
            "num_heads",
            "num_kv_heads",
            "head_dim",
            "intermediate_size",
            "max_seq_len",
        ],
    )
    def test_non_positive_integer_parameters(self, model_config, parameter):
        model_config[parameter] = 0

        with pytest.raises(ValueError, match=parameter):
            KshetrionModel(**model_config)

    def test_hidden_size_mismatch(self, model_config):
        model_config["hidden_size"] = 48

        with pytest.raises(ValueError, match="hidden_size"):
            KshetrionModel(**model_config)

    def test_invalid_gqa_configuration(self, model_config):
        model_config["num_heads"] = 4
        model_config["num_kv_heads"] = 3
        model_config["hidden_size"] = 32
        model_config["head_dim"] = 8

        with pytest.raises(ValueError, match="divisible"):
            KshetrionModel(**model_config)

    def test_odd_head_dimension(self, model_config):
        model_config["hidden_size"] = 36
        model_config["num_heads"] = 4
        model_config["head_dim"] = 9

        with pytest.raises(ValueError, match="even"):
            KshetrionModel(**model_config)


# ---------------------------------------------------------------------
# Embedding and parameter tests
# ---------------------------------------------------------------------

class TestModelParameters:

    def test_input_output_embeddings_are_tied(self, model):
        assert (
            model.token_embedding.embedding.weight
            is model.lm_head.weight
        )

    def test_parameter_count_is_positive(self, model):
        assert model.count_parameters() > 0

    def test_parameter_count_matches_unique_trainable_parameters(self, model):
        expected = sum(
            parameter.numel()
            for parameter in {
                id(parameter): parameter
                for parameter in model.parameters()
                if parameter.requires_grad
            }.values()
        )

        assert model.count_parameters() == expected

    def test_frozen_parameters_are_excluded(self, model):
        parameter = model.final_norm.weight
        original_count = model.count_parameters()

        parameter.requires_grad_(False)

        assert model.count_parameters() == (
            original_count - parameter.numel()
        )


# ---------------------------------------------------------------------
# Forward-pass tests
# ---------------------------------------------------------------------

class TestModelForward:

    def test_forward_output_shape(self, model, input_ids):
        logits = model(input_ids)

        assert logits.shape == (2, 8, 64)

    def test_forward_output_is_tensor(self, model, input_ids):
        logits = model(input_ids)

        assert isinstance(logits, torch.Tensor)

    def test_forward_output_is_finite(self, model, input_ids):
        logits = model(input_ids)

        assert torch.isfinite(logits).all()

    def test_forward_preserves_batch_size(self, model):
        input_ids = torch.randint(0, 64, (3, 5))
        logits = model(input_ids)

        assert logits.shape[0] == 3

    def test_forward_preserves_sequence_length(self, model):
        input_ids = torch.randint(0, 64, (2, 7))
        logits = model(input_ids)

        assert logits.shape[1] == 7

    def test_forward_with_attention_mask(self, model, input_ids):
        attention_mask = torch.ones_like(
            input_ids,
            dtype=torch.bool,
        )

        logits = model(
            input_ids,
            attention_mask=attention_mask,
        )

        assert logits.shape == (2, 8, 64)
        assert torch.isfinite(logits).all()

    def test_forward_with_position_offset(self, model):
        input_ids = torch.randint(0, 64, (2, 4))

        logits = model(
            input_ids,
            position_offset=4,
        )

        assert logits.shape == (2, 4, 64)

    def test_forward_with_valid_maximum_context(self, model):
        input_ids = torch.randint(0, 64, (1, 16))

        logits = model(input_ids)

        assert logits.shape == (1, 16, 64)

    def test_forward_in_evaluation_mode(self, model, input_ids):
        model.eval()

        with torch.no_grad():
            logits = model(input_ids)

        assert logits.shape == (2, 8, 64)


# ---------------------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------------------

class TestModelInputValidation:

    def test_rejects_non_tensor_input(self, model):
        with pytest.raises(TypeError, match="torch.Tensor"):
            model([[1, 2, 3]])

    def test_rejects_wrong_input_dimensions(self, model):
        input_ids = torch.randint(0, 64, (2, 3, 4))

        with pytest.raises(ValueError, match="shape"):
            model(input_ids)

    def test_rejects_wrong_input_dtype(self, model):
        input_ids = torch.randint(
            0,
            64,
            (2, 4),
            dtype=torch.int32,
        )

        with pytest.raises(TypeError, match="torch.long"):
            model(input_ids)

    @pytest.mark.parametrize(
        "shape",
        [
            (0, 4),
            (2, 0),
        ],
    )
    def test_rejects_empty_input_dimensions(self, model, shape):
        input_ids = torch.empty(shape, dtype=torch.long)

        with pytest.raises(ValueError, match="greater than zero"):
            model(input_ids)

    def test_rejects_negative_position_offset(self, model, input_ids):
        with pytest.raises(ValueError, match="negative"):
            model(input_ids, position_offset=-1)

    @pytest.mark.parametrize("offset", [1.5, True, "2"])
    def test_rejects_invalid_position_offset_type(
        self,
        model,
        input_ids,
        offset,
    ):
        with pytest.raises(TypeError, match="integer"):
            model(input_ids, position_offset=offset)

    def test_rejects_excessive_context_length(self, model):
        input_ids = torch.randint(0, 64, (1, 16))

        with pytest.raises(ValueError, match="context length"):
            model(input_ids, position_offset=1)

    def test_rejects_non_tensor_attention_mask(self, model, input_ids):
        with pytest.raises(TypeError, match="torch.Tensor"):
            model(input_ids, attention_mask=[[True] * 8] * 2)

    def test_rejects_non_boolean_attention_mask(self, model, input_ids):
        attention_mask = torch.ones_like(input_ids)

        with pytest.raises(TypeError, match="torch.bool"):
            model(input_ids, attention_mask=attention_mask)

    def test_rejects_wrong_attention_mask_shape(self, model, input_ids):
        attention_mask = torch.ones(
            (2, 7),
            dtype=torch.bool,
        )

        with pytest.raises(ValueError, match="attention_mask shape"):
            model(input_ids, attention_mask=attention_mask)

    def test_rejects_attention_mask_device_mismatch(
        self,
        model,
        input_ids,
        cuda_device,
    ):
        model = model.to("cpu")
        input_ids = input_ids.to("cpu")
        attention_mask = torch.ones(
            input_ids.shape,
            dtype=torch.bool,
            device=cuda_device,
        )

        with pytest.raises(ValueError, match="same device"):
            model(input_ids, attention_mask=attention_mask)

    def test_rejects_token_ids_outside_vocabulary(self, model):
        input_ids = torch.tensor([[0, 64]], dtype=torch.long)

        with pytest.raises((IndexError, RuntimeError)):
            model(input_ids)


# ---------------------------------------------------------------------
# Gradient tests
# ---------------------------------------------------------------------

class TestModelGradients:

    def test_backward_pass(self, model, input_ids):
        logits = model(input_ids)
        loss = logits.mean()

        loss.backward()

        assert model.token_embedding.embedding.weight.grad is not None

    def test_embedding_gradient_is_finite(self, model, input_ids):
        logits = model(input_ids)
        logits.mean().backward()

        gradient = model.token_embedding.embedding.weight.grad

        assert torch.isfinite(gradient).all()

    def test_transformer_parameters_receive_gradients(
        self,
        model,
        input_ids,
    ):
        logits = model(input_ids)
        logits.mean().backward()

        for parameter in model.layers.parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None

    def test_tied_weights_share_gradient(self, model, input_ids):
        logits = model(input_ids)
        logits.mean().backward()

        embedding_gradient = (
            model.token_embedding.embedding.weight.grad
        )

        output_gradient = model.lm_head.weight.grad

        assert embedding_gradient is output_gradient


# ---------------------------------------------------------------------
# Device tests
# ---------------------------------------------------------------------

class TestModelDevice:

    def test_model_runs_on_cpu(self, model, input_ids, cpu_device):
        model = model.to(cpu_device)
        input_ids = input_ids.to(cpu_device)

        logits = model(input_ids)

        assert logits.device == cpu_device

    def test_model_runs_on_available_device(
        self,
        model,
        input_ids,
        available_device,
    ):
        model = model.to(available_device)
        input_ids = input_ids.to(available_device)

        logits = model(input_ids)

        assert logits.device.type == available_device.type
        assert logits.device.index == (
            available_device.index
            
            if available_device.index is not None
            else torch.cuda.current_device()
            if available_device.type == "cuda"
            else None
        )

    def test_model_runs_on_cuda(self, model, input_ids, cuda_device):
        model = model.to(cuda_device)
        input_ids = input_ids.to(cuda_device)

        logits = model(input_ids)

        assert logits.device.type == "cuda"
        assert torch.isfinite(logits).all()
