
"""Unit tests for Kshetrion Rotary Position Embeddings (RoPE)."""

import pytest
import torch

from model.rope import (
    RotaryEmbedding,
    rotate_half,
    apply_rotary_embedding,
)


HEAD_DIM = 64
MAX_SEQ_LEN = 512
ROPE_BASE = 10000.0


@pytest.fixture
def rope():
    """Create a standard RoPE layer."""
    return RotaryEmbedding(
        head_dim=HEAD_DIM,
        max_seq_len=MAX_SEQ_LEN,
        base=ROPE_BASE,
    )


class TestRotaryEmbeddingInitialization:

    def test_initialization_configuration(self, rope):
        assert rope.head_dim == HEAD_DIM
        assert rope.max_seq_len_cached == MAX_SEQ_LEN
        assert rope.base == ROPE_BASE

    def test_initial_cache_shapes(self, rope):
        assert rope.cos_cache.shape == (MAX_SEQ_LEN, HEAD_DIM)
        assert rope.sin_cache.shape == (MAX_SEQ_LEN, HEAD_DIM)

    def test_initial_cache_dtype(self, rope):
        assert rope.cos_cache.dtype == torch.float32
        assert rope.sin_cache.dtype == torch.float32
        assert rope.inv_freq.dtype == torch.float32

    def test_initial_cache_values(self, rope):
        torch.testing.assert_close(
            rope.cos_cache[0],
            torch.ones(HEAD_DIM),
        )

        torch.testing.assert_close(
            rope.sin_cache[0],
            torch.zeros(HEAD_DIM),
        )

    def test_buffers_are_non_persistent(self, rope):
        state = rope.state_dict()

        assert "inv_freq" not in state
        assert "cos_cache" not in state
        assert "sin_cache" not in state

    @pytest.mark.parametrize(
        "head_dim",
        [0, -2, 3, -1],
    )
    def test_invalid_head_dimension(self, head_dim):
        with pytest.raises(ValueError):
            RotaryEmbedding(head_dim)

    @pytest.mark.parametrize(
        "head_dim",
        [True, False, 64.0, "64"],
    )
    def test_invalid_head_dimension_type(self, head_dim):
        with pytest.raises(TypeError):
            RotaryEmbedding(head_dim)

    @pytest.mark.parametrize(
        "max_seq_len",
        [0, -1],
    )
    def test_invalid_max_sequence_length(self, max_seq_len):
        with pytest.raises(ValueError):
            RotaryEmbedding(HEAD_DIM, max_seq_len)

    @pytest.mark.parametrize(
        "max_seq_len",
        [True, False, 512.0, "512"],
    )
    def test_invalid_max_sequence_length_type(self, max_seq_len):
        with pytest.raises(TypeError):
            RotaryEmbedding(HEAD_DIM, max_seq_len)

    @pytest.mark.parametrize(
        "base",
        [0, -1, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_base_value(self, base):
        with pytest.raises(ValueError):
            RotaryEmbedding(HEAD_DIM, base=base)

    @pytest.mark.parametrize(
        "base",
        [True, False, "10000", None],
    )
    def test_invalid_base_type(self, base):
        with pytest.raises(TypeError):
            RotaryEmbedding(HEAD_DIM, base=base)


class TestRotaryEmbeddingForward:

    def test_output_shapes(self, rope):
        x = torch.randn(2, 6, 16, HEAD_DIM)

        cos, sin = rope(x)

        assert cos.shape == (1, 1, 16, HEAD_DIM)
        assert sin.shape == (1, 1, 16, HEAD_DIM)

    def test_output_dtype(self, rope):
        x = torch.randn(
            2,
            6,
            16,
            HEAD_DIM,
            dtype=torch.float16,
        )

        cos, sin = rope(x)

        assert cos.dtype == torch.float32
        assert sin.dtype == torch.float32

    def test_output_device(self, rope):
        x = torch.randn(2, 6, 16, HEAD_DIM)

        cos, sin = rope(x)

        assert cos.device == x.device
        assert sin.device == x.device

    def test_initial_positions_match_cache(self, rope):
        x = torch.randn(2, 6, 16, HEAD_DIM)

        cos, sin = rope(x)

        torch.testing.assert_close(
            cos,
            rope.cos_cache[:16].unsqueeze(0).unsqueeze(0),
        )

        torch.testing.assert_close(
            sin,
            rope.sin_cache[:16].unsqueeze(0).unsqueeze(0),
        )

    def test_position_offset(self, rope):
        x = torch.randn(2, 6, 8, HEAD_DIM)
        offset = 12

        cos, sin = rope(x, position_offset=offset)

        expected_cos = rope.cos_cache[
            offset:offset + 8
        ].unsqueeze(0).unsqueeze(0)

        expected_sin = rope.sin_cache[
            offset:offset + 8
        ].unsqueeze(0).unsqueeze(0)

        torch.testing.assert_close(cos, expected_cos)
        torch.testing.assert_close(sin, expected_sin)

    def test_zero_position_offset(self, rope):
        x = torch.randn(2, 6, 8, HEAD_DIM)

        cos, sin = rope(x, position_offset=0)

        torch.testing.assert_close(
            cos,
            rope.cos_cache[:8].unsqueeze(0).unsqueeze(0),
        )

        torch.testing.assert_close(
            sin,
            rope.sin_cache[:8].unsqueeze(0).unsqueeze(0),
        )

    def test_cache_extends_when_sequence_exceeds_limit(self):
        layer = RotaryEmbedding(
            head_dim=HEAD_DIM,
            max_seq_len=16,
        )

        x = torch.randn(2, 6, 20, HEAD_DIM)

        cos, sin = layer(x)

        assert layer.max_seq_len_cached >= 20
        assert cos.shape == (1, 1, 20, HEAD_DIM)
        assert sin.shape == (1, 1, 20, HEAD_DIM)

    def test_cache_extends_geometrically(self):
        layer = RotaryEmbedding(
            head_dim=HEAD_DIM,
            max_seq_len=16,
        )

        x = torch.randn(2, 6, 17, HEAD_DIM)

        layer(x)

        assert layer.max_seq_len_cached == 32

    def test_cache_does_not_shrink(self):
        layer = RotaryEmbedding(
            head_dim=HEAD_DIM,
            max_seq_len=16,
        )

        layer(torch.randn(2, 6, 40, HEAD_DIM))

        previous_length = layer.max_seq_len_cached

        layer(torch.randn(2, 6, 8, HEAD_DIM))

        assert layer.max_seq_len_cached == previous_length

    def test_extended_cache_preserves_existing_values(self):
        layer = RotaryEmbedding(
            head_dim=HEAD_DIM,
            max_seq_len=16,
        )

        original_cos = layer.cos_cache.clone()
        original_sin = layer.sin_cache.clone()

        layer(torch.randn(2, 6, 40, HEAD_DIM))

        torch.testing.assert_close(
            layer.cos_cache[:16],
            original_cos,
        )

        torch.testing.assert_close(
            layer.sin_cache[:16],
            original_sin,
        )

    @pytest.mark.parametrize(
        "position_offset",
        [-1, -10],
    )
    def test_negative_position_offset(self, rope, position_offset):
        x = torch.randn(2, 6, 8, HEAD_DIM)

        with pytest.raises(ValueError):
            rope(x, position_offset=position_offset)

    @pytest.mark.parametrize(
        "position_offset",
        [True, False, 1.5, "10"],
    )
    def test_invalid_position_offset_type(self, rope, position_offset):
        x = torch.randn(2, 6, 8, HEAD_DIM)

        with pytest.raises(TypeError):
            rope(x, position_offset=position_offset)

    def test_invalid_input_dimensions(self, rope):
        x = torch.randn(2, 8, HEAD_DIM)

        with pytest.raises(ValueError):
            rope(x)

    def test_invalid_head_dimension(self, rope):
        x = torch.randn(2, 6, 16, HEAD_DIM + 2)

        with pytest.raises(ValueError):
            rope(x)

    def test_cache_values_are_finite(self, rope):
        x = torch.randn(2, 6, 16, HEAD_DIM)

        cos, sin = rope(x)

        assert torch.isfinite(cos).all()
        assert torch.isfinite(sin).all()

    def test_cache_values_within_expected_range(self, rope):
        x = torch.randn(2, 6, 16, HEAD_DIM)

        cos, sin = rope(x)

        assert torch.all(cos >= -1.0)
        assert torch.all(cos <= 1.0)
        assert torch.all(sin >= -1.0)
        assert torch.all(sin <= 1.0)

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_device_compatibility(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is not available.")

        layer = RotaryEmbedding(HEAD_DIM).to(device)

        x = torch.randn(
            2,
            6,
            16,
            HEAD_DIM,
            device=device,
        )

        cos, sin = layer(x)

        assert cos.device.type == device
        assert sin.device.type == device
        assert torch.isfinite(cos).all()
        assert torch.isfinite(sin).all()


class TestRotateHalf:

    def test_rotation_values(self):
        x = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0]]
        )

        expected = torch.tensor(
            [[-3.0, -4.0, 1.0, 2.0]]
        )

        output = rotate_half(x)

        torch.testing.assert_close(output, expected)

    def test_rotation_preserves_shape(self):
        x = torch.randn(2, 6, 16, HEAD_DIM)

        output = rotate_half(x)

        assert output.shape == x.shape

    def test_double_rotation_is_negative_identity(self):
        x = torch.randn(2, 6, 16, HEAD_DIM)

        output = rotate_half(rotate_half(x))

        torch.testing.assert_close(output, -x)

    def test_rotation_preserves_norm(self):
        x = torch.randn(2, 6, 16, HEAD_DIM)

        output = rotate_half(x)

        torch.testing.assert_close(
            torch.linalg.vector_norm(output, dim=-1),
            torch.linalg.vector_norm(x, dim=-1),
        )

    def test_odd_dimension_raises_error(self):
        x = torch.randn(2, 5)

        with pytest.raises(ValueError):
            rotate_half(x)


class TestApplyRotaryEmbedding:

    def test_output_shapes(self):
        batch_size = 2
        query_heads = 6
        kv_heads = 2
        seq_len = 16

        q = torch.randn(batch_size, query_heads, seq_len, HEAD_DIM)
        k = torch.randn(batch_size, kv_heads, seq_len, HEAD_DIM)

        layer = RotaryEmbedding(HEAD_DIM)
        cos, sin = layer(q)

        q_rotated, k_rotated = apply_rotary_embedding(
            q,
            k,
            cos,
            sin,
        )

        assert q_rotated.shape == q.shape
        assert k_rotated.shape == k.shape

    def test_rotation_matches_reference(self):
        q = torch.randn(2, 6, 8, HEAD_DIM)
        k = torch.randn(2, 2, 8, HEAD_DIM)

        layer = RotaryEmbedding(HEAD_DIM)
        cos, sin = layer(q)

        q_rotated, k_rotated = apply_rotary_embedding(
            q,
            k,
            cos,
            sin,
        )

        expected_q = q * cos + rotate_half(q) * sin
        expected_k = k * cos + rotate_half(k) * sin

        torch.testing.assert_close(q_rotated, expected_q)
        torch.testing.assert_close(k_rotated, expected_k)

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ],
    )
    def test_supported_dtypes(self, dtype):
        q = torch.randn(
            2, 6, 8, HEAD_DIM,
            dtype=dtype,
        )

        k = torch.randn(
            2, 2, 8, HEAD_DIM,
            dtype=dtype,
        )

        layer = RotaryEmbedding(HEAD_DIM)
        cos, sin = layer(q)

        q_rotated, k_rotated = apply_rotary_embedding(
            q,
            k,
            cos,
            sin,
        )

        assert q_rotated.dtype == dtype
        assert k_rotated.dtype == dtype
        assert torch.isfinite(q_rotated).all()
        assert torch.isfinite(k_rotated).all()

    def test_gradient_flow(self):
        q = torch.randn(
            2, 6, 8, HEAD_DIM,
            requires_grad=True,
        )

        k = torch.randn(
            2, 2, 8, HEAD_DIM,
            requires_grad=True,
        )

        layer = RotaryEmbedding(HEAD_DIM)
        cos, sin = layer(q)

        q_rotated, k_rotated = apply_rotary_embedding(
            q,
            k,
            cos,
            sin,
        )

        loss = q_rotated.square().mean() + k_rotated.square().mean()
        loss.backward()

        assert q.grad is not None
        assert k.grad is not None
        assert torch.isfinite(q.grad).all()
        assert torch.isfinite(k.grad).all()

    def test_invalid_query_dimensions(self):
        q = torch.randn(2, 8, HEAD_DIM)
        k = torch.randn(2, 2, 8, HEAD_DIM)

        cos = torch.ones(1, 1, 8, HEAD_DIM)
        sin = torch.zeros_like(cos)

        with pytest.raises(ValueError):
            apply_rotary_embedding(q, k, cos, sin)

    def test_invalid_key_dimensions(self):
        q = torch.randn(2, 6, 8, HEAD_DIM)
        k = torch.randn(2, 2, 8, HEAD_DIM + 2)

        cos = torch.ones(1, 1, 8, HEAD_DIM)
        sin = torch.zeros_like(cos)

        with pytest.raises(ValueError):
            apply_rotary_embedding(q, k, cos, sin)

    def test_query_key_sequence_mismatch(self):
        q = torch.randn(2, 6, 8, HEAD_DIM)
        k = torch.randn(2, 2, 10, HEAD_DIM)

        cos = torch.ones(1, 1, 8, HEAD_DIM)
        sin = torch.zeros_like(cos)

        with pytest.raises(ValueError):
            apply_rotary_embedding(q, k, cos, sin)

    def test_query_key_dtype_mismatch(self):
        q = torch.randn(
            2, 6, 8, HEAD_DIM,
            dtype=torch.float32,
        )

        k = torch.randn(
            2, 2, 8, HEAD_DIM,
            dtype=torch.float16,
        )

        cos = torch.ones(1, 1, 8, HEAD_DIM)
        sin = torch.zeros_like(cos)

        with pytest.raises(ValueError):
            apply_rotary_embedding(q, k, cos, sin)

    def test_cache_dimension_mismatch(self):
        q = torch.randn(2, 6, 8, HEAD_DIM)
        k = torch.randn(2, 2, 8, HEAD_DIM)

        cos = torch.ones(1, 1, 8, HEAD_DIM + 2)
        sin = torch.zeros_like(cos)

        with pytest.raises(ValueError):
            apply_rotary_embedding(q, k, cos, sin)

    def test_cos_sin_shape_mismatch(self):
        q = torch.randn(2, 6, 8, HEAD_DIM)
        k = torch.randn(2, 2, 8, HEAD_DIM)

        cos = torch.ones(1, 1, 8, HEAD_DIM)
        sin = torch.zeros(1, 1, 8, HEAD_DIM - 2)

        with pytest.raises(ValueError):
            apply_rotary_embedding(q, k, cos, sin)

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_device_compatibility(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is not available.")

        q = torch.randn(
            2, 6, 8, HEAD_DIM,
            device=device,
        )

        k = torch.randn(
            2, 2, 8, HEAD_DIM,
            device=device,
        )

        layer = RotaryEmbedding(HEAD_DIM).to(device)
        cos, sin = layer(q)

        q_rotated, k_rotated = apply_rotary_embedding(
            q,
            k,
            cos,
            sin,
        )

        assert q_rotated.device.type == device
        assert k_rotated.device.type == device
        assert torch.isfinite(q_rotated).all()
        assert torch.isfinite(k_rotated).all()
