
"""Unit tests for Kshetrion RMSNorm."""

import pytest
import torch

from model.rms_norm import RMSNorm


HIDDEN_SIZE = 384
EPS = 1e-6


@pytest.fixture
def rms_norm():
    """Create a standard RMSNorm layer."""
    return RMSNorm(
        hidden_size=HIDDEN_SIZE,
        eps=EPS,
    )


class TestRMSNormInitialization:

    def test_initialization_dimensions(self, rms_norm):
        assert rms_norm.hidden_size == HIDDEN_SIZE
        assert rms_norm.eps == EPS
        assert rms_norm.weight.shape == (HIDDEN_SIZE,)

    def test_weight_initialized_to_ones(self, rms_norm):
        torch.testing.assert_close(
            rms_norm.weight,
            torch.ones(HIDDEN_SIZE),
        )

    @pytest.mark.parametrize("hidden_size", [0, -1])
    def test_invalid_hidden_size(self, hidden_size):
        with pytest.raises(ValueError):
            RMSNorm(hidden_size)

    @pytest.mark.parametrize(
        "hidden_size",
        [True, False, 384.0, "384"],
    )
    def test_invalid_hidden_size_type(self, hidden_size):
        with pytest.raises(TypeError):
            RMSNorm(hidden_size)

    @pytest.mark.parametrize(
        "eps",
        [0, -1, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_epsilon_value(self, eps):
        with pytest.raises(ValueError):
            RMSNorm(HIDDEN_SIZE, eps)

    @pytest.mark.parametrize(
        "eps",
        [True, False, "1e-6", None],
    )
    def test_invalid_epsilon_type(self, eps):
        with pytest.raises(TypeError):
            RMSNorm(HIDDEN_SIZE, eps)


class TestRMSNormForward:

    def test_output_shape(self, rms_norm):
        x = torch.randn(2, 16, HIDDEN_SIZE)

        output = rms_norm(x)

        assert output.shape == x.shape

    def test_output_dtype(self, rms_norm):
        x = torch.randn(2, 8, HIDDEN_SIZE)

        output = rms_norm(x)

        assert output.dtype == x.dtype

    def test_output_is_finite(self, rms_norm):
        x = torch.randn(2, 16, HIDDEN_SIZE)

        output = rms_norm(x)

        assert torch.isfinite(output).all()

    def test_output_matches_reference(self, rms_norm):
        x = torch.randn(2, 8, HIDDEN_SIZE)

        output = rms_norm(x)

        variance = x.pow(2).mean(dim=-1, keepdim=True)
        expected = x * torch.rsqrt(variance + EPS)

        torch.testing.assert_close(
            output,
            expected,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_learnable_weight_is_applied(self, rms_norm):
        x = torch.randn(2, 4, HIDDEN_SIZE)

        with torch.no_grad():
            rms_norm.weight.fill_(2.0)

        output = rms_norm(x)

        variance = x.pow(2).mean(dim=-1, keepdim=True)
        expected = (
            x * torch.rsqrt(variance + EPS) * 2.0
        )

        torch.testing.assert_close(output, expected)

    def test_normalized_rms_with_unit_weights(self):
        layer = RMSNorm(HIDDEN_SIZE, eps=EPS)

        x = torch.randn(4, HIDDEN_SIZE)
        output = layer(x)

        rms = torch.sqrt(
            output.pow(2).mean(dim=-1)
        )

        expected = torch.sqrt(
            x.pow(2).mean(dim=-1)
            / (x.pow(2).mean(dim=-1) + EPS)
        )

        torch.testing.assert_close(
            rms,
            expected,
            rtol=1e-5,
            atol=1e-6,
        )

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ],
    )
    def test_supported_floating_point_dtypes(self, dtype):
        layer = RMSNorm(HIDDEN_SIZE).to(dtype=dtype)

        x = torch.randn(
            2,
            8,
            HIDDEN_SIZE,
            dtype=dtype,
        )

        output = layer(x)

        assert output.dtype == dtype
        assert output.shape == x.shape
        assert torch.isfinite(output).all()

    def test_fp64_matches_fp64_reference(self):
        layer = RMSNorm(HIDDEN_SIZE).double()

        x = torch.randn(
            2,
            8,
            HIDDEN_SIZE,
            dtype=torch.float64,
        )

        output = layer(x)

        variance = x.square().mean(dim=-1, keepdim=True)
        expected = x * torch.rsqrt(variance + EPS)

        torch.testing.assert_close(
            output,
            expected,
            rtol=1e-10,
            atol=1e-12,
        )

    def test_gradient_flow(self, rms_norm):
        x = torch.randn(
            2,
            8,
            HIDDEN_SIZE,
            requires_grad=True,
        )

        output = rms_norm(x)
        loss = output.square().mean()

        loss.backward()

        assert x.grad is not None
        assert rms_norm.weight.grad is not None
        assert torch.isfinite(x.grad).all()
        assert torch.isfinite(rms_norm.weight.grad).all()

    def test_zero_input_produces_zero_output(self, rms_norm):
        x = torch.zeros(2, 4, HIDDEN_SIZE)

        output = rms_norm(x)

        assert torch.count_nonzero(output).item() == 0

    def test_single_dimension_input(self, rms_norm):
        x = torch.randn(HIDDEN_SIZE)

        output = rms_norm(x)

        assert output.shape == (HIDDEN_SIZE,)
        assert torch.isfinite(output).all()

    def test_invalid_input_type(self, rms_norm):
        with pytest.raises(TypeError):
            rms_norm([1.0, 2.0, 3.0])

    def test_scalar_input(self, rms_norm):
        with pytest.raises(ValueError):
            rms_norm(torch.tensor(1.0))

    def test_invalid_final_dimension(self, rms_norm):
        x = torch.randn(2, 16, HIDDEN_SIZE + 1)

        with pytest.raises(ValueError):
            rms_norm(x)

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.int32,
            torch.int64,
            torch.bool,
        ],
    )
    def test_non_floating_point_input(self, rms_norm, dtype):
        x = torch.ones(
            2,
            8,
            HIDDEN_SIZE,
            dtype=dtype,
        )

        with pytest.raises(TypeError):
            rms_norm(x)

    def test_device_mismatch(self):
        layer = RMSNorm(HIDDEN_SIZE)

        if torch.cuda.is_available():
            x = torch.randn(
                2,
                8,
                HIDDEN_SIZE,
                device="cuda",
            )

            with pytest.raises(ValueError):
                layer(x)
        else:
            pytest.skip("CUDA is not available.")

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_device_compatibility(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is not available.")

        layer = RMSNorm(HIDDEN_SIZE).to(device)

        x = torch.randn(
            2,
            8,
            HIDDEN_SIZE,
            device=device,
        )

        output = layer(x)

        assert output.device.type == device
        assert output.shape == x.shape
        assert torch.isfinite(output).all()
