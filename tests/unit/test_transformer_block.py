import pytest
import torch

from model.transformer_block import TransformerBlock


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture(
    params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def device(request):
    return torch.device(request.param)


@pytest.fixture
def default_config():
    return {
        "hidden_size": 32,
        "num_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 8,
        "intermediate_size": 64,
        "max_seq_len": 32,
        "rope_base": 10000.0,
        "norm_eps": 1e-6,
        "attention_dropout": 0.0,
        "bias": False,
    }


@pytest.fixture
def model(default_config):
    return TransformerBlock(**default_config)


# ---------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------

def test_constructor_default_architecture():
    block = TransformerBlock()

    assert block.hidden_size == 384
    assert block.attention.num_heads == 6
    assert block.attention.num_kv_heads == 2


def test_constructor_valid_configuration(default_config):
    block = TransformerBlock(**default_config)

    assert block.hidden_size == 32
    assert block.attention.num_heads == 4
    assert block.attention.num_kv_heads == 2


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("hidden_size", 0),
        ("num_heads", 0),
        ("num_kv_heads", 0),
        ("head_dim", 0),
        ("intermediate_size", 0),
        ("max_seq_len", 0),
        ("hidden_size", -1),
        ("num_heads", -1),
        ("num_kv_heads", -1),
        ("head_dim", -1),
        ("intermediate_size", -1),
        ("max_seq_len", -1),
    ],
)
def test_constructor_rejects_non_positive_dimensions(
    default_config,
    parameter,
    value,
):
    config = default_config.copy()
    config[parameter] = value

    with pytest.raises(ValueError):
        TransformerBlock(**config)


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("hidden_size", 32.0),
        ("num_heads", 4.0),
        ("num_kv_heads", 2.0),
        ("head_dim", 8.0),
        ("intermediate_size", 64.0),
        ("max_seq_len", 32.0),
        ("hidden_size", True),
        ("num_heads", False),
    ],
)
def test_constructor_rejects_non_integer_dimensions(
    default_config,
    parameter,
    value,
):
    config = default_config.copy()
    config[parameter] = value

    with pytest.raises(TypeError):
        TransformerBlock(**config)


def test_constructor_rejects_inconsistent_hidden_dimensions(
    default_config,
):
    config = default_config.copy()
    config["hidden_size"] = 64

    with pytest.raises(ValueError, match="hidden_size"):
        TransformerBlock(**config)


def test_constructor_rejects_invalid_gqa_head_ratio(
    default_config,
):
    config = default_config.copy()
    config["num_heads"] = 4
    config["num_kv_heads"] = 3
    config["head_dim"] = 8
    config["hidden_size"] = 32

    with pytest.raises(ValueError, match="divisible"):
        TransformerBlock(**config)


@pytest.mark.parametrize("norm_eps", [0.0, -1e-6])
def test_constructor_rejects_invalid_norm_epsilon(
    default_config,
    norm_eps,
):
    config = default_config.copy()
    config["norm_eps"] = norm_eps

    with pytest.raises(ValueError):
        TransformerBlock(**config)


@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 1.5],
)
def test_constructor_rejects_invalid_attention_dropout(
    default_config,
    dropout,
):
    config = default_config.copy()
    config["attention_dropout"] = dropout

    with pytest.raises(ValueError):
        TransformerBlock(**config)


@pytest.mark.parametrize("bias", [True, False])
def test_constructor_accepts_bias_configuration(
    default_config,
    bias,
):
    config = default_config.copy()
    config["bias"] = bias

    block = TransformerBlock(**config)

    assert block.attention.q_proj.bias is not None if bias else (
        block.attention.q_proj.bias is None
    )


# ---------------------------------------------------------------------
# Architecture components
# ---------------------------------------------------------------------

def test_block_contains_required_components(model):
    assert isinstance(model.attention_norm, torch.nn.Module)
    assert isinstance(model.attention, torch.nn.Module)
    assert isinstance(model.feed_forward_norm, torch.nn.Module)
    assert isinstance(model.feed_forward, torch.nn.Module)


def test_block_has_separate_normalization_layers(model):
    assert model.attention_norm is not model.feed_forward_norm


def test_block_has_separate_attention_and_feed_forward(model):
    assert model.attention is not model.feed_forward


def test_normalization_layers_have_correct_hidden_size(model):
    assert model.attention_norm.weight.shape == (32,)
    assert model.feed_forward_norm.weight.shape == (32,)


# ---------------------------------------------------------------------
# Forward output validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "input_shape",
    [
        (1, 1, 32),
        (1, 8, 32),
        (2, 8, 32),
        (4, 16, 32),
    ],
)
def test_forward_preserves_input_shape(model, input_shape):
    x = torch.randn(input_shape)

    output = model(x)

    assert output.shape == x.shape


def test_forward_returns_tensor_when_cache_disabled(model):
    x = torch.randn(2, 8, 32)

    output = model(x, use_cache=False)

    assert isinstance(output, torch.Tensor)


def test_forward_returns_finite_output(model):
    x = torch.randn(2, 8, 32)

    output = model(x)

    assert torch.isfinite(output).all()


def test_forward_supports_single_token(model):
    x = torch.randn(1, 1, 32)

    output = model(x)

    assert output.shape == x.shape


# ---------------------------------------------------------------------
# Residual connection validation
# ---------------------------------------------------------------------

def test_forward_uses_attention_and_feed_forward_residuals(model):
    x = torch.randn(2, 8, 32)

    normalized = model.attention_norm(x)

    attention_output = model.attention(
        normalized,
        use_cache=False,
    )

    expected_after_attention = x + attention_output

    normalized_after_attention = model.feed_forward_norm(
        expected_after_attention
    )

    feed_forward_output = model.feed_forward(
        normalized_after_attention
    )

    expected = expected_after_attention + feed_forward_output

    actual = model(x)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


# ---------------------------------------------------------------------
# Position offset
# ---------------------------------------------------------------------

@pytest.mark.parametrize("position_offset", [0, 1, 4, 16])
def test_forward_accepts_valid_position_offset(
    model,
    position_offset,
):
    x = torch.randn(1, 4, 32)

    output = model(
        x,
        position_offset=position_offset,
    )

    assert output.shape == x.shape


@pytest.mark.parametrize(
    "position_offset",
    [-1, 1.5, "1", None, True],
)
def test_forward_rejects_invalid_position_offset(
    model,
    position_offset,
):
    x = torch.randn(1, 4, 32)

    with pytest.raises(ValueError):
        model(
            x,
            position_offset=position_offset,
        )


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        "invalid",
        123,
        [1.0, 2.0],
    ],
)
def test_forward_rejects_non_tensor_input(model, invalid_input):
    with pytest.raises(TypeError):
        model(invalid_input)


@pytest.mark.parametrize(
    "input_shape",
    [
        (32,),
        (2, 32),
        (1, 2, 3, 32),
    ],
)
def test_forward_rejects_invalid_input_dimensions(
    model,
    input_shape,
):
    x = torch.randn(input_shape)

    with pytest.raises(ValueError):
        model(x)


def test_forward_rejects_wrong_hidden_dimension(model):
    x = torch.randn(2, 8, 64)

    with pytest.raises(ValueError):
        model(x)


def test_forward_rejects_empty_sequence(model):
    x = torch.randn(2, 0, 32)

    with pytest.raises(ValueError, match="Sequence"):
        model(x)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.bool,
    ],
)
def test_forward_rejects_non_floating_point_input(model, dtype):
    x = torch.ones(2, 4, 32, dtype=dtype)

    with pytest.raises(TypeError):
        model(x)


@pytest.mark.parametrize(
    "use_cache",
    [0, 1, "true", None],
)
def test_forward_rejects_invalid_use_cache(model, use_cache):
    x = torch.randn(1, 4, 32)

    with pytest.raises(TypeError):
        model(x, use_cache=use_cache)


# ---------------------------------------------------------------------
# Attention mask integration
# ---------------------------------------------------------------------

def test_forward_accepts_valid_attention_mask(model):
    x = torch.randn(2, 8, 32)

    attention_mask = torch.ones(
        2,
        8,
        dtype=torch.bool,
    )

    output = model(
        x,
        attention_mask=attention_mask,
    )

    assert output.shape == x.shape


def test_forward_accepts_padding_mask(model):
    x = torch.randn(2, 8, 32)

    attention_mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False],
            [True, True, True, True, True, True, False, False],
        ],
        dtype=torch.bool,
    )

    output = model(
        x,
        attention_mask=attention_mask,
    )

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


# ---------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------

def test_forward_returns_cache_when_enabled(model):
    x = torch.randn(2, 4, 32)

    output, cache = model(
        x,
        use_cache=True,
    )

    assert output.shape == x.shape
    assert isinstance(cache, tuple)
    assert len(cache) == 2


def test_forward_returns_correct_cache_shapes(model):
    batch_size = 2
    sequence_length = 4

    x = torch.randn(
        batch_size,
        sequence_length,
        32,
    )

    _, cache = model(
        x,
        use_cache=True,
    )

    key_cache, value_cache = cache

    assert key_cache.shape == (batch_size, 2, sequence_length, 8)
    assert value_cache.shape == (batch_size, 2, sequence_length, 8)


def test_forward_cache_contains_finite_values(model):
    x = torch.randn(2, 4, 32)

    _, cache = model(
        x,
        use_cache=True,
    )

    key_cache, value_cache = cache

    assert torch.isfinite(key_cache).all()
    assert torch.isfinite(value_cache).all()


def test_forward_supports_incremental_cache(model):
    model.eval()

    first_tokens = torch.randn(1, 3, 32)
    next_token = torch.randn(1, 1, 32)

    with torch.no_grad():
        _, past_cache = model(
            first_tokens,
            use_cache=True,
        )

        output, updated_cache = model(
            next_token,
            position_offset=3,
            past_key_value=past_cache,
            use_cache=True,
        )

    assert output.shape == (1, 1, 32)

    key_cache, value_cache = updated_cache

    assert key_cache.shape == (1, 2, 4, 8)
    assert value_cache.shape == (1, 2, 4, 8)


# ---------------------------------------------------------------------
# Gradient propagation
# ---------------------------------------------------------------------

def test_forward_supports_input_gradients(model):
    x = torch.randn(
        2,
        8,
        32,
        requires_grad=True,
    )

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_all_major_components_receive_gradients(model):
    x = torch.randn(2, 8, 32)

    output = model(x)
    output.square().mean().backward()

    components = [
        model.attention_norm,
        model.attention,
        model.feed_forward_norm,
        model.feed_forward,
    ]

    for component in components:
        gradients = [
            parameter.grad
            for parameter in component.parameters()
            if parameter.requires_grad
        ]

        assert gradients
        assert all(gradient is not None for gradient in gradients)

        for gradient in gradients:
            assert torch.isfinite(gradient).all()


# ---------------------------------------------------------------------
# Device and precision
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float64,
    ],
)
def test_forward_preserves_dtype_and_device(device, dtype):
    block = TransformerBlock(
        hidden_size=32,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=64,
    ).to(device=device, dtype=dtype)

    x = torch.randn(
        2,
        8,
        32,
        device=device,
        dtype=dtype,
    )

    output = block(x)

    assert output.dtype == dtype
    assert output.device.type == device.type
    assert output.shape == x.shape


def test_forward_on_supported_device(device):
    block = TransformerBlock(
        hidden_size=32,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=64,
    ).to(device)

    x = torch.randn(
        2,
        8,
        32,
        device=device,
    )

    output = block(x)

    assert output.device.type == device.type
    assert torch.isfinite(output).all()


def test_backward_on_supported_device(device):
    block = TransformerBlock(
        hidden_size=32,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=64,
    ).to(device)

    x = torch.randn(
        2,
        8,
        32,
        device=device,
        requires_grad=True,
    )

    output = block(x)
    output.mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


# ---------------------------------------------------------------------
# Evaluation behavior
# ---------------------------------------------------------------------

def test_eval_mode_produces_deterministic_output(model):
    model.eval()

    x = torch.randn(2, 8, 32)

    with torch.no_grad():
        output1 = model(x)
        output2 = model(x)

    torch.testing.assert_close(
        output1,
        output2,
        rtol=1e-6,
        atol=1e-6,
    )