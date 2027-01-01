
"""
Unit tests for Kshetrion Grouped Query Attention.

Covers:
- Initialization and configuration validation.
- Output shapes and KV cache structure.
- Causal and padding masks.
- Native GQA and explicit KV expansion.
- Incremental decoding equivalence.
- Gradient propagation.
- Invalid inputs and cache validation.
- CPU and CUDA execution.
"""

import pytest
import torch
import torch.nn.functional as F

from model.attention import GroupedQueryAttention


HIDDEN_SIZE = 384
NUM_HEADS = 6
NUM_KV_HEADS = 2
HEAD_DIM = 64
MAX_SEQ_LEN = 32


def make_attention(
    *,
    hidden_size=HIDDEN_SIZE,
    num_heads=NUM_HEADS,
    num_kv_heads=NUM_KV_HEADS,
    head_dim=HEAD_DIM,
    max_seq_len=MAX_SEQ_LEN,
    dropout=0.0,
    bias=False,
    use_native_gqa=False,
):
    """Create a small deterministic attention module for testing."""
    return GroupedQueryAttention(
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_seq_len=max_seq_len,
        dropout=dropout,
        bias=bias,
        use_native_gqa=use_native_gqa,
    )


@pytest.fixture
def attention():
    return make_attention()


@pytest.fixture
def sample_input():
    torch.manual_seed(42)
    return torch.randn(2, 8, HIDDEN_SIZE)


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestInitialization:
    def test_configuration(self, attention):
        assert attention.hidden_size == HIDDEN_SIZE
        assert attention.num_heads == NUM_HEADS
        assert attention.num_kv_heads == NUM_KV_HEADS
        assert attention.head_dim == HEAD_DIM
        assert attention.num_queries_per_kv == 3

    def test_projection_shapes(self, attention):
        assert attention.q_proj.weight.shape == (
            NUM_HEADS * HEAD_DIM,
            HIDDEN_SIZE,
        )
        assert attention.k_proj.weight.shape == (
            NUM_KV_HEADS * HEAD_DIM,
            HIDDEN_SIZE,
        )
        assert attention.v_proj.weight.shape == (
            NUM_KV_HEADS * HEAD_DIM,
            HIDDEN_SIZE,
        )
        assert attention.o_proj.weight.shape == (
            HIDDEN_SIZE,
            NUM_HEADS * HEAD_DIM,
        )

    def test_bias_disabled_by_default(self, attention):
        assert attention.q_proj.bias is None
        assert attention.k_proj.bias is None
        assert attention.v_proj.bias is None
        assert attention.o_proj.bias is None

    def test_bias_can_be_enabled(self):
        module = make_attention(bias=True)

        assert module.q_proj.bias is not None
        assert module.k_proj.bias is not None
        assert module.v_proj.bias is not None
        assert module.o_proj.bias is not None

    def test_standard_multi_head_attention_configuration(self):
        module = make_attention(
            num_heads=6,
            num_kv_heads=6,
        )

        assert module.num_queries_per_kv == 1

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"hidden_size": 0},
            {"num_heads": 0},
            {"num_kv_heads": 0},
            {"head_dim": 0},
            {"max_seq_len": 0},
            {"hidden_size": -1},
            {"num_heads": -1},
            {"num_kv_heads": -1},
            {"head_dim": -1},
            {"max_seq_len": -1},
        ],
    )
    def test_rejects_non_positive_dimensions(self, kwargs):
        with pytest.raises(ValueError):
            make_attention(**kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"hidden_size": True},
            {"num_heads": 6.0},
            {"num_kv_heads": "2"},
            {"head_dim": False},
            {"max_seq_len": 32.0},
        ],
    )
    def test_rejects_invalid_dimension_types(self, kwargs):
        with pytest.raises(TypeError):
            make_attention(**kwargs)

    def test_rejects_inconsistent_hidden_size(self):
        with pytest.raises(ValueError, match="hidden_size"):
            make_attention(hidden_size=256)

    def test_rejects_non_divisible_query_heads(self):
        with pytest.raises(ValueError, match="divisible"):
            make_attention(
                num_heads=6,
                num_kv_heads=4,
            )

    @pytest.mark.parametrize("dropout", [-0.1, 1.0, 1.5])
    def test_rejects_invalid_dropout_range(self, dropout):
        with pytest.raises(ValueError):
            make_attention(dropout=dropout)

    @pytest.mark.parametrize("dropout", [True, "0.1", None])
    def test_rejects_invalid_dropout_type(self, dropout):
        with pytest.raises(TypeError):
            make_attention(dropout=dropout)

    @pytest.mark.parametrize("value", [1, 0, "true", None])
    def test_rejects_non_boolean_native_gqa(self, value):
        with pytest.raises(TypeError):
            make_attention(use_native_gqa=value)


class TestForward:
    def test_output_shape(self, attention, sample_input):
        output = attention(sample_input)

        assert output.shape == sample_input.shape

    def test_output_dtype(self, attention, sample_input):
        output = attention(sample_input)

        assert output.dtype == sample_input.dtype

    def test_output_device(self, attention, sample_input):
        output = attention(sample_input)

        assert output.device == sample_input.device

    def test_output_contains_finite_values(self, attention, sample_input):
        output = attention(sample_input)

        assert torch.isfinite(output).all()

    def test_batch_size_one(self, attention):
        x = torch.randn(1, 5, HIDDEN_SIZE)

        output = attention(x)

        assert output.shape == (1, 5, HIDDEN_SIZE)

    def test_single_token_input(self, attention):
        x = torch.randn(2, 1, HIDDEN_SIZE)

        output = attention(x)

        assert output.shape == (2, 1, HIDDEN_SIZE)

    def test_does_not_modify_input(self, attention, sample_input):
        original = sample_input.clone()

        attention(sample_input)

        torch.testing.assert_close(sample_input, original)

    def test_training_and_evaluation_modes(self, attention, sample_input):
        attention.train()
        train_output = attention(sample_input)

        attention.eval()
        eval_output = attention(sample_input)

        assert train_output.shape == eval_output.shape
        assert torch.isfinite(train_output).all()
        assert torch.isfinite(eval_output).all()

    @pytest.mark.parametrize(
        "bad_input",
        [
            torch.randn(2, 8),
            torch.randn(2, 8, 384, 1),
            torch.randn(2, 8, 256),
            torch.empty(0, 8, HIDDEN_SIZE),
            torch.empty(2, 0, HIDDEN_SIZE),
            torch.ones(2, 8, HIDDEN_SIZE, dtype=torch.long),
        ],
    )
    def test_rejects_invalid_inputs(self, attention, bad_input):
        with pytest.raises((TypeError, ValueError)):
            attention(bad_input)

    def test_rejects_non_tensor_input(self, attention):
        with pytest.raises(TypeError):
            attention([[1.0, 2.0]])

    def test_rejects_non_boolean_use_cache(self, attention, sample_input):
        with pytest.raises(TypeError):
            attention(sample_input, use_cache=1)


class TestGroupedQueryAttention:
    def test_gqa_grouping_ratio(self, attention):
        assert attention.num_heads // attention.num_kv_heads == 3

    def test_gqa_output_shape(self, attention, sample_input):
        output = attention(sample_input)

        assert output.shape == (
            sample_input.shape[0],
            sample_input.shape[1],
            HIDDEN_SIZE,
        )

    def test_standard_mha_output_shape(self):
        module = make_attention(
            num_heads=6,
            num_kv_heads=6,
        )

        output = module(torch.randn(2, 5, HIDDEN_SIZE))

        assert output.shape == (2, 5, HIDDEN_SIZE)

    def test_explicit_gqa_matches_manual_expansion(self, attention):
        torch.manual_seed(10)

        q = torch.randn(2, 6, 5, HEAD_DIM)
        k = torch.randn(2, 2, 5, HEAD_DIM)
        v = torch.randn(2, 2, 5, HEAD_DIM)

        actual = attention._scaled_attention(
            q=q,
            k=k,
            v=v,
            attention_mask=None,
            dropout_p=0.0,
            is_causal=True,
        )

        expanded_k = k.repeat_interleave(3, dim=1)
        expanded_v = v.repeat_interleave(3, dim=1)

        expected = F.scaled_dot_product_attention(
            q,
            expanded_k,
            expanded_v,
            dropout_p=0.0,
            is_causal=True,
        )

        torch.testing.assert_close(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_native_gqa_fallback_on_unsupported_api(self, monkeypatch):
        module = make_attention(use_native_gqa=True)

        original_sdpa = F.scaled_dot_product_attention
        calls = {"count": 0}

        def simulated_unsupported_sdpa(*args, **kwargs):
            calls["count"] += 1

            if "enable_gqa" in kwargs:
                raise TypeError("enable_gqa is unsupported")

            return original_sdpa(*args, **kwargs)

        monkeypatch.setattr(
            F,
            "scaled_dot_product_attention",
            simulated_unsupported_sdpa,
        )

        q = torch.randn(1, 6, 4, HEAD_DIM)
        k = torch.randn(1, 2, 4, HEAD_DIM)
        v = torch.randn(1, 2, 4, HEAD_DIM)

        output = module._scaled_attention(
            q=q,
            k=k,
            v=v,
            attention_mask=None,
            dropout_p=0.0,
            is_causal=True,
        )

        assert output.shape == q.shape
        assert calls["count"] == 2

    def test_native_gqa_disabled_uses_expansion(self, attention):
        assert attention.use_native_gqa is False

        q = torch.randn(1, 6, 4, HEAD_DIM)
        k = torch.randn(1, 2, 4, HEAD_DIM)
        v = torch.randn(1, 2, 4, HEAD_DIM)

        output = attention._scaled_attention(
            q=q,
            k=k,
            v=v,
            attention_mask=None,
            dropout_p=0.0,
            is_causal=True,
        )

        assert output.shape == q.shape


class TestAttentionMasks:
    def test_uncached_causal_mask_is_implicit(self, attention):
        mask = attention._build_attention_mask(
            attention_mask=None,
            batch_size=2,
            query_length=4,
            key_length=4,
            past_length=0,
            device=torch.device("cpu"),
        )

        assert mask is None

    def test_cached_causal_mask(self, attention):
        mask = attention._build_attention_mask(
            attention_mask=None,
            batch_size=1,
            query_length=2,
            key_length=5,
            past_length=3,
            device=torch.device("cpu"),
        )

        expected = torch.tensor(
            [
                [
                    [
                        [True, True, True, True, False],
                        [True, True, True, True, True],
                    ]
                ]
            ]
        )

        assert mask.shape == (1, 1, 2, 5)
        assert mask.dtype == torch.bool
        assert torch.equal(mask, expected)

    def test_padding_mask_combined_with_causal_mask(self, attention):
        padding = torch.tensor(
            [
                [True, True, False, True],
                [True, False, True, True],
            ]
        )

        mask = attention._build_attention_mask(
            attention_mask=padding,
            batch_size=2,
            query_length=4,
            key_length=4,
            past_length=0,
            device=torch.device("cpu"),
        )

        assert mask.shape == (2, 1, 4, 4)
        assert mask.dtype == torch.bool

        # First query cannot attend to future keys.
        assert mask[0, 0, 0].tolist() == [
            True, False, False, False
        ]

        # Padding positions are never valid keys.
        assert not mask[0, 0, :, 2].any()

    def test_rejects_non_tensor_attention_mask(self, attention, sample_input):
        with pytest.raises(TypeError):
            attention(sample_input, attention_mask=[[True] * 8])

    def test_rejects_non_boolean_attention_mask(self, attention, sample_input):
        mask = torch.ones(2, 8, dtype=torch.long)

        with pytest.raises(TypeError):
            attention(sample_input, attention_mask=mask)

    def test_rejects_wrong_mask_shape(self, attention, sample_input):
        mask = torch.ones(2, 7, dtype=torch.bool)

        with pytest.raises(ValueError):
            attention(sample_input, attention_mask=mask)

    def test_rejects_fully_padded_sequence(self, attention, sample_input):
        mask = torch.ones(2, 8, dtype=torch.bool)
        mask[1] = False

        with pytest.raises(ValueError, match="valid key"):
            attention(sample_input, attention_mask=mask)

    def test_padding_mask_excludes_masked_keys(self, attention):
        torch.manual_seed(12)

        x1 = torch.randn(1, 4, HIDDEN_SIZE)
        x2 = x1.clone()

        # Change the token that will be masked as a key.
        x2[:, 2, :] = torch.randn(1, HIDDEN_SIZE) * 100

        mask = torch.tensor(
            [[True, True, False, True]],
            dtype=torch.bool,
        )

        attention.eval()

        out1 = attention(x1, attention_mask=mask)
        out2 = attention(x2, attention_mask=mask)

        # The first two queries cannot attend to the changed future token.
        torch.testing.assert_close(
            out1[:, :2],
            out2[:, :2],
            rtol=1e-5,
            atol=1e-6,
        )


class TestKVCache:
    def test_returns_cache_when_enabled(self, attention, sample_input):
        output, cache = attention(
            sample_input,
            use_cache=True,
        )

        key_cache, value_cache = cache

        assert output.shape == sample_input.shape
        assert key_cache.shape == (
            2,
            NUM_KV_HEADS,
            8,
            HEAD_DIM,
        )
        assert value_cache.shape == key_cache.shape

    def test_cache_dtype_and_device(self, attention, sample_input):
        _, (key_cache, value_cache) = attention(
            sample_input,
            use_cache=True,
        )

        assert key_cache.dtype == sample_input.dtype
        assert value_cache.dtype == sample_input.dtype
        assert key_cache.device == sample_input.device
        assert value_cache.device == sample_input.device

    def test_without_cache_returns_tensor(self, attention, sample_input):
        output = attention(sample_input, use_cache=False)

        assert isinstance(output, torch.Tensor)

    def test_cache_grows_incrementally(self, attention):
        attention.eval()

        first = torch.randn(2, 3, HIDDEN_SIZE)
        second = torch.randn(2, 2, HIDDEN_SIZE)

        _, first_cache = attention(first, use_cache=True)

        _, second_cache = attention(
            second,
            past_key_value=first_cache,
            use_cache=True,
        )

        assert second_cache[0].shape == (
            2,
            NUM_KV_HEADS,
            5,
            HEAD_DIM,
        )
        assert second_cache[1].shape == second_cache[0].shape

    def test_cached_decoding_matches_full_sequence(self, attention):
        torch.manual_seed(123)
        attention.eval()

        x = torch.randn(2, 8, HIDDEN_SIZE)

        with torch.no_grad():
            full_output = attention(x)

            first_output, cache = attention(
                x[:, :3],
                use_cache=True,
            )

            second_output, cache = attention(
                x[:, 3:6],
                past_key_value=cache,
                use_cache=True,
            )

            third_output, cache = attention(
                x[:, 6:],
                past_key_value=cache,
                use_cache=True,
            )

        cached_output = torch.cat(
            [
                first_output,
                second_output,
                third_output,
            ],
            dim=1,
        )

        torch.testing.assert_close(
            cached_output,
            full_output,
            rtol=1e-4,
            atol=1e-5,
        )

        assert cache[0].shape[-2] == 8
        assert cache[1].shape[-2] == 8

    def test_cached_decoding_with_explicit_position_offset(self, attention):
        attention.eval()

        first = torch.randn(1, 3, HIDDEN_SIZE)
        second = torch.randn(1, 2, HIDDEN_SIZE)

        with torch.no_grad():
            _, cache = attention(first, use_cache=True)

            output, updated_cache = attention(
                second,
                position_offset=3,
                past_key_value=cache,
                use_cache=True,
            )

        assert output.shape == (1, 2, HIDDEN_SIZE)
        assert updated_cache[0].shape[-2] == 5

    def test_cache_rejects_invalid_structure(self, attention, sample_input):
        invalid_caches = [
            [],
            (torch.randn(2, 2, 8, 64),),
            (torch.randn(2, 2, 8, 64), torch.randn(2, 2, 8, 64), None),
        ]

        for cache in invalid_caches:
            with pytest.raises(TypeError):
                attention(
                    sample_input,
                    past_key_value=cache,
                )

    def test_cache_rejects_wrong_dimensions(self, attention, sample_input):
        bad_cache = (
            torch.randn(2, 2, 8),
            torch.randn(2, 2, 8),
        )

        with pytest.raises(ValueError):
            attention(
                sample_input,
                past_key_value=bad_cache,
            )

    def test_cache_rejects_mismatched_key_value_shapes(
        self,
        attention,
        sample_input,
    ):
        cache = (
            torch.randn(2, 2, 4, 64),
            torch.randn(2, 2, 5, 64),
        )

        with pytest.raises(ValueError):
            attention(sample_input, past_key_value=cache)

    def test_cache_rejects_wrong_batch_size(self, attention, sample_input):
        cache = (
            torch.randn(1, 2, 4, 64),
            torch.randn(1, 2, 4, 64),
        )

        with pytest.raises(ValueError):
            attention(sample_input, past_key_value=cache)

    def test_cache_rejects_wrong_head_count(self, attention, sample_input):
        cache = (
            torch.randn(2, 3, 4, 64),
            torch.randn(2, 3, 4, 64),
        )

        with pytest.raises(ValueError):
            attention(sample_input, past_key_value=cache)

    def test_cache_rejects_wrong_head_dimension(
        self,
        attention,
        sample_input,
    ):
        cache = (
            torch.randn(2, 2, 4, 32),
            torch.randn(2, 2, 4, 32),
        )

        with pytest.raises(ValueError):
            attention(sample_input, past_key_value=cache)

    def test_cache_rejects_empty_cache(self, attention, sample_input):
        cache = (
            torch.randn(2, 2, 0, 64),
            torch.randn(2, 2, 0, 64),
        )

        with pytest.raises(ValueError):
            attention(sample_input, past_key_value=cache)

    def test_cache_rejects_wrong_dtype(self, attention, sample_input):
        cache = (
            torch.randn(2, 2, 4, 64, dtype=torch.float64),
            torch.randn(2, 2, 4, 64, dtype=torch.float64),
        )

        with pytest.raises(ValueError):
            attention(sample_input, past_key_value=cache)

    def test_cache_rejects_wrong_device(self, attention, sample_input):
        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available.")

        cache = (
            torch.randn(2, 2, 4, 64, device="cuda"),
            torch.randn(2, 2, 4, 64, device="cuda"),
        )

        with pytest.raises(ValueError):
            attention(sample_input, past_key_value=cache)

    def test_rejects_position_offset_mismatch(self, attention):
        first = torch.randn(1, 3, HIDDEN_SIZE)
        second = torch.randn(1, 2, HIDDEN_SIZE)
        
        _, cache = attention(
            first,
            use_cache=True,
        )
        
        with pytest.raises(ValueError, match="match"):
            attention(
                second,
                position_offset=2,
                past_key_value=cache,
            )

    def test_rejects_negative_position_offset(self, attention, sample_input):
        with pytest.raises(ValueError):
            attention(
                sample_input,
                position_offset=-1,
            )

    def test_rejects_non_integer_position_offset(
        self,
        attention,
        sample_input,
    ):
        with pytest.raises(TypeError):
            attention(
                sample_input,
                position_offset=1.5,
            )

    def test_rejects_context_length_overflow(self):
        module = make_attention(max_seq_len=4)
        x = torch.randn(1, 5, HIDDEN_SIZE)

        with pytest.raises(ValueError, match="exceeds"):
            module(x)

    def test_rejects_cache_context_length_overflow(self):
        module = make_attention(max_seq_len=4)

        first = torch.randn(1, 3, HIDDEN_SIZE)
        second = torch.randn(1, 2, HIDDEN_SIZE)

        _, cache = module(first, use_cache=True)

        with pytest.raises(ValueError, match="exceeds"):
            module(second, past_key_value=cache)


class TestGradients:
    def test_input_gradient(self, attention, sample_input):
        x = sample_input.clone().requires_grad_(True)

        output = attention(x)
        loss = output.square().mean()
        loss.backward()

        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert torch.count_nonzero(x.grad) > 0

    def test_projection_gradients(self, attention, sample_input):
        output = attention(sample_input)
        output.square().mean().backward()

        for layer in (
            attention.q_proj,
            attention.k_proj,
            attention.v_proj,
            attention.o_proj,
        ):
            assert layer.weight.grad is not None
            assert torch.isfinite(layer.weight.grad).all()

    def test_all_projection_gradients_are_nonzero(
        self,
        attention,
        sample_input,
    ):
        output = attention(sample_input)
        output.square().mean().backward()

        for layer in (
            attention.q_proj,
            attention.k_proj,
            attention.v_proj,
            attention.o_proj,
        ):
            assert torch.count_nonzero(layer.weight.grad) > 0

    def test_cache_preserves_gradient_flow(self, attention):
        x = torch.randn(
            1,
            5,
            HIDDEN_SIZE,
            requires_grad=True,
        )

        output, cache = attention(x, use_cache=True)

        loss = output.square().mean()
        loss.backward()

        assert x.grad is not None
        assert cache[0].grad_fn is not None
        assert cache[1].grad_fn is not None


class TestDeviceExecution:
    @pytest.mark.parametrize(
        "device_name",
        ["cpu", "cuda"],
    )
    def test_forward_on_supported_device(self, device_name):
        if device_name == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is not available.")

        device = torch.device(device_name)
        module = make_attention().to(device)
        x = torch.randn(2, 5, HIDDEN_SIZE, device=device)

        output = module(x)

        assert output.device == device or (
    device.type == "cuda" and output.device.type == "cuda"
    )
        assert output.shape == x.shape
        assert torch.isfinite(output).all()

    @pytest.mark.parametrize(
        "device_name",
        ["cpu", "cuda"],
    )
    def test_gqa_cache_on_supported_device(self, device_name):
        if device_name == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is not available.")

        device = torch.device(device_name)
        module = make_attention().to(device)

        x = torch.randn(2, 4, HIDDEN_SIZE, device=device)

        output, cache = module(x, use_cache=True)

        assert output.device.type == device.type
        assert cache[0].device.type == device.type
        assert cache[1].device.type == device.type
        assert cache[0].shape == (2, 2, 4, 64)
        assert cache[1].shape == (2, 2, 4, 64)

    def test_input_and_model_device_must_match(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available.")

        module = make_attention().cuda()
        x = torch.randn(1, 4, HIDDEN_SIZE, device="cpu")

        with pytest.raises(ValueError, match="same device"):
            module(x)
