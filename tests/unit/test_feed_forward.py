import pytest
import torch
import torch.nn.functional as F

from model.feed_forward import SwiGLU


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture(
    params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def device(request):
    return torch.device(request.param)


@pytest.fixture
def default_model():
    return SwiGLU(
        hidden_size=384,
        intermediate_size=960,
    )


# ---------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "hidden_size, intermediate_size",
    [
        (384, 960),
        (128, 256),
        (1, 1),
        (64, 1),
    ],
)
def test_constructor_valid_dimensions(hidden_size, intermediate_size):
    model = SwiGLU(hidden_size, intermediate_size)

    assert model.hidden_size == hidden_size
    assert model.intermediate_size == intermediate_size


@pytest.mark.parametrize(
    "hidden_size, intermediate_size",
    [
        (0, 960),
        (-1, 960),
        (384, 0),
        (384, -1),
    ],
)
def test_constructor_rejects_non_positive_dimensions(
    hidden_size,
    intermediate_size,
):
    with pytest.raises(ValueError):
        SwiGLU(hidden_size, intermediate_size)


@pytest.mark.parametrize(
    "hidden_size, intermediate_size",
    [
        (384.0, 960),
        (384, 960.0),
        ("384", 960),
        (384, "960"),
        (True, 960),
        (384, False),
        (None, 960),
        (384, None),
    ],
)
def test_constructor_rejects_non_integer_dimensions(
    hidden_size,
    intermediate_size,
):
    with pytest.raises(TypeError):
        SwiGLU(hidden_size, intermediate_size)


@pytest.mark.parametrize(
    "bias",
    [0, 1, "True", None, []],
)
def test_constructor_rejects_invalid_bias(bias):
    with pytest.raises(TypeError):
        SwiGLU(
            hidden_size=384,
            intermediate_size=960,
            bias=bias,
        )


@pytest.mark.parametrize("bias", [True, False])
def test_constructor_accepts_boolean_bias(bias):
    model = SwiGLU(
        hidden_size=384,
        intermediate_size=960,
        bias=bias,
    )

    assert model.gate_proj.bias is not None if bias else (
        model.gate_proj.bias is None
    )

    assert model.up_proj.bias is not None if bias else (
        model.up_proj.bias is None
    )

    assert model.down_proj.bias is not None if bias else (
        model.down_proj.bias is None
    )


# ---------------------------------------------------------------------
# Projection dimensions
# ---------------------------------------------------------------------

def test_projection_dimensions(default_model):
    model = default_model

    assert model.gate_proj.in_features == 384
    assert model.gate_proj.out_features == 960

    assert model.up_proj.in_features == 384
    assert model.up_proj.out_features == 960

    assert model.down_proj.in_features == 960
    assert model.down_proj.out_features == 384


def test_projection_weights_have_correct_shapes(default_model):
    model = default_model

    assert model.gate_proj.weight.shape == (960, 384)
    assert model.up_proj.weight.shape == (960, 384)
    assert model.down_proj.weight.shape == (384, 960)


# ---------------------------------------------------------------------
# Parameter count
# ---------------------------------------------------------------------

@pytest.mark.parametrize("bias", [True, False])
def test_parameter_count(bias):
    hidden_size = 384
    intermediate_size = 960

    model = SwiGLU(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        bias=bias,
    )

    expected_parameters = 3 * hidden_size * intermediate_size

    if bias:
        expected_parameters += 2 * intermediate_size + hidden_size

    actual_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert actual_parameters == expected_parameters


def test_projection_bias_configuration():
    model = SwiGLU(
        hidden_size=64,
        intermediate_size=128,
        bias=False,
    )

    assert model.gate_proj.bias is None
    assert model.up_proj.bias is None
    assert model.down_proj.bias is None


# ---------------------------------------------------------------------
# Forward output shapes
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "input_shape",
    [
        (384,),
        (1, 384),
        (2, 384),
        (1, 8, 384),
        (2, 16, 384),
        (4, 8, 16, 384),
    ],
)
def test_forward_preserves_input_shape(input_shape):
    model = SwiGLU(
        hidden_size=384,
        intermediate_size=960,
    )

    x = torch.randn(input_shape)
    output = model(x)

    assert output.shape == x.shape


@pytest.mark.parametrize(
    "input_shape",
    [
        (0, 384),
        (2, 0, 384),
    ],
)
def test_forward_supports_empty_leading_dimensions(input_shape):
    model = SwiGLU(
        hidden_size=384,
        intermediate_size=960,
    )

    x = torch.randn(input_shape)
    output = model(x)

    assert output.shape == input_shape


# ---------------------------------------------------------------------
# Mathematical correctness
# ---------------------------------------------------------------------

def test_forward_matches_manual_swiglu_calculation():
    torch.manual_seed(42)

    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
        bias=True,
    )

    x = torch.randn(2, 5, 32)

    actual = model(x)

    gate = model.gate_proj(x)
    up = model.up_proj(x)

    expected = model.down_proj(
        F.silu(gate) * up
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-6,
        atol=1e-6,
    )


def test_forward_uses_separate_gate_and_up_projections():
    model = SwiGLU(
        hidden_size=16,
        intermediate_size=32,
    )

    assert model.gate_proj is not model.up_proj
    assert model.gate_proj.weight.data_ptr() != (
        model.up_proj.weight.data_ptr()
    )


def test_forward_returns_tensor():
    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
    )

    x = torch.randn(2, 4, 32)

    output = model(x)

    assert isinstance(output, torch.Tensor)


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
def test_forward_rejects_non_tensor_input(default_model, invalid_input):
    with pytest.raises(TypeError):
        default_model(invalid_input)


def test_forward_rejects_scalar_input(default_model):
    x = torch.tensor(1.0)

    with pytest.raises(ValueError):
        default_model(x)


@pytest.mark.parametrize(
    "input_shape",
    [
        (32,),
        (2, 128),
        (2, 4, 128),
    ],
)
def test_forward_rejects_wrong_final_dimension(input_shape):
    model = SwiGLU(
        hidden_size=384,
        intermediate_size=960,
    )

    x = torch.randn(input_shape)

    with pytest.raises(ValueError):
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
def test_forward_rejects_non_floating_point_input(dtype):
    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
    )

    x = torch.ones(2, 4, 32, dtype=dtype)

    with pytest.raises(TypeError):
        model(x)


# ---------------------------------------------------------------------
# Device compatibility
# ---------------------------------------------------------------------

def test_forward_rejects_input_on_different_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
    )

    x = torch.randn(
        2,
        4,
        32,
        device="cuda",
    )

    with pytest.raises(ValueError, match="same device"):
        model(x)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float64,
    ],
)
def test_forward_preserves_dtype_and_device(device, dtype):
    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
    ).to(device=device, dtype=dtype)

    x = torch.randn(
        2,
        4,
        32,
        device=device,
        dtype=dtype,
    )

    output = model(x)

    assert output.device.type == device.type
    assert output.dtype == dtype


# ---------------------------------------------------------------------
# Gradient validation
# ---------------------------------------------------------------------

def test_forward_supports_input_gradients():
    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
    )

    x = torch.randn(
        2,
        4,
        32,
        requires_grad=True,
    )

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_all_projection_weights_receive_gradients():
    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
    )

    x = torch.randn(2, 4, 32)

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    projections = [
        model.gate_proj,
        model.up_proj,
        model.down_proj,
    ]

    for projection in projections:
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()


@pytest.mark.parametrize("bias", [True, False])
def test_gradient_flow_with_bias_configuration(bias):
    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
        bias=bias,
    )

    x = torch.randn(2, 4, 32, requires_grad=True)

    output = model(x)
    output.sum().backward()

    for projection in [
        model.gate_proj,
        model.up_proj,
        model.down_proj,
    ]:
        assert projection.weight.grad is not None

        if bias:
            assert projection.bias.grad is not None
        else:
            assert projection.bias is None


# ---------------------------------------------------------------------
# Numerical stability
# ---------------------------------------------------------------------

def test_forward_produces_finite_outputs():
    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
    )

    x = torch.randn(4, 8, 32)

    output = model(x)

    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    "scale",
    [
        0.0,
        1e-6,
        1.0,
        10.0,
    ],
)
def test_forward_with_different_input_scales(scale):
    model = SwiGLU(
        hidden_size=32,
        intermediate_size=64,
    )

    x = torch.randn(2, 4, 32) * scale

    output = model(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


# ---------------------------------------------------------------------
# Device execution
# ---------------------------------------------------------------------

def test_forward_on_supported_device(device):
    model = SwiGLU(
        hidden_size=64,
        intermediate_size=128,
    ).to(device)

    x = torch.randn(
        2,
        8,
        64,
        device=device,
    )

    output = model(x)

    assert output.shape == x.shape
    assert output.device.type == device.type
    assert torch.isfinite(output).all()


def test_backward_on_supported_device(device):
    model = SwiGLU(
        hidden_size=64,
        intermediate_size=128,
    ).to(device)

    x = torch.randn(
        2,
        8,
        64,
        device=device,
        requires_grad=True,
    )

    output = model(x)
    output.mean().backward()

    assert x.grad is not None
    assert x.grad.device.type == device.type
    assert torch.isfinite(x.grad).all()