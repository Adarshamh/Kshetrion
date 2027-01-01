
"""
Kshetrion Grouped Query Attention (GQA).

Features:
- Native PyTorch GQA support with compatible fallback.
- Rotary Position Embeddings.
- Position-aware causal attention masks.
- Optional padding masks.
- Incremental KV caching.
- Cache-aware autoregressive decoding.
- Structured error logging.

KV cache format:
    (
        key_cache,    # (B, Hkv, past_T, D)
        value_cache,  # (B, Hkv, past_T, D)
    )

Mask convention:
    Boolean True = valid token.
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.rope import RotaryEmbedding, apply_rotary_embedding


logger = logging.getLogger(__name__)


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention with RoPE and optional KV caching.

    Args:
        hidden_size: Model hidden dimension.
        num_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        head_dim: Dimension per attention head.
        max_seq_len: Maximum configured context length.
        rope_base: RoPE frequency base.
        dropout: Attention dropout probability.
        bias: Whether linear projections use bias.
        use_native_gqa: Prefer native SDPA GQA when supported.

    Complexity:
        Projections:
            O(B * T * H * (Hq + 2*Hkv) * D)

        Attention:
            O(B * Hq * Tq * Tk * D)

        KV cache storage:
            O(B * Hkv * Tk * D)

        Cache concatenation:
            O(B * Hkv * Tk * D) per decoding step.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        dropout: float = 0.0,
        bias: bool = False,
        use_native_gqa: bool = True,
    ) -> None:
        super().__init__()

        dimensions = {
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "max_seq_len": max_seq_len,
        }

        for name, value in dimensions.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")

            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if hidden_size != num_heads * head_dim:
            raise ValueError(
                "hidden_size must equal num_heads * head_dim."
            )

        if num_heads % num_kv_heads != 0:
            raise ValueError(
                "num_heads must be divisible by num_kv_heads."
            )

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise TypeError("dropout must be numeric.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        if not isinstance(use_native_gqa, bool):
            raise TypeError("use_native_gqa must be boolean.")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dropout = float(dropout)
        self.use_native_gqa = use_native_gqa

        self.num_queries_per_kv = num_heads // num_kv_heads

        self.q_proj = nn.Linear(
            hidden_size,
            num_heads * head_dim,
            bias=bias,
        )

        self.k_proj = nn.Linear(
            hidden_size,
            num_kv_heads * head_dim,
            bias=bias,
        )

        self.v_proj = nn.Linear(
            hidden_size,
            num_kv_heads * head_dim,
            bias=bias,
        )

        self.o_proj = nn.Linear(
            num_heads * head_dim,
            hidden_size,
            bias=bias,
        )

        self.rope = RotaryEmbedding(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            base=rope_base,
        )

        logger.debug(
            "Initialized GQA: hidden_size=%d, query_heads=%d, "
            "kv_heads=%d, head_dim=%d, group_size=%d, "
            "native_gqa=%s",
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            self.num_queries_per_kv,
            use_native_gqa,
        )

    def _split_heads(
        self,
        x: torch.Tensor,
        num_heads: int,
    ) -> torch.Tensor:
        """
        Convert (B, T, H*D) into (B, H, T, D).

        Complexity:
            Time: O(1) view/transpose metadata operations.
            Additional memory: O(1) until materialized.
        """

        batch_size, seq_len, _ = x.shape

        return (
            x.reshape(
                batch_size,
                seq_len,
                num_heads,
                self.head_dim,
            )
            .transpose(1, 2)
        )

    def _validate_cache(
        self,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> int:
        """
        Validate the incoming KV cache.

        Returns:
            Number of previously cached tokens.
        """

        if past_key_value is None:
            return 0

        if (
            not isinstance(past_key_value, tuple)
            or len(past_key_value) != 2
        ):
            raise TypeError(
                "past_key_value must be a tuple containing key and value."
            )

        past_key, past_value = past_key_value

        expected_prefix = (
            batch_size,
            self.num_kv_heads,
        )

        if past_key.ndim != 4 or past_value.ndim != 4:
            raise ValueError("KV cache tensors must be four-dimensional.")

        if past_key.shape != past_value.shape:
            raise ValueError("Cached key and value shapes must match.")

        if past_key.shape[:2] != expected_prefix:
            raise ValueError("KV cache batch or head dimensions are invalid.")

        if past_key.shape[-1] != self.head_dim:
            raise ValueError("KV cache head dimension is invalid.")

        if past_key.device != device or past_value.device != device:
            raise ValueError("KV cache device does not match input device.")

        if past_key.dtype != dtype or past_value.dtype != dtype:
            raise ValueError("KV cache dtype does not match projected tensors.")

        if past_key.shape[-2] == 0:
            raise ValueError("KV cache cannot contain zero cached tokens.")

        return past_key.shape[-2]

    def _build_attention_mask(
        self,
        attention_mask: torch.Tensor | None,
        batch_size: int,
        query_length: int,
        key_length: int,
        past_length: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """
        Build a position-aware causal and padding mask.

        Boolean True means the query may attend to that key.

        Query positions:
            past_length ... past_length + query_length - 1

        Key positions:
            0 ... key_length - 1

        Complexity:
            Time: O(query_length * key_length)
            Space: O(batch_size * query_length * key_length)
                   when a padding mask is supplied.
        """

        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor):
                raise TypeError("attention_mask must be a tensor.")

            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must have boolean dtype.")

            if attention_mask.device != device:
                raise ValueError(
                    "attention_mask and input must use the same device."
                )

            if attention_mask.shape != (batch_size, key_length):
                raise ValueError(
                    "attention_mask must have shape (B, past_length + query_length)."
                )

            # A fully padded sequence is not a valid attention input.
            if not torch.all(attention_mask.any(dim=-1)):
                raise ValueError(
                    "Each sequence must contain at least one valid key."
                )

        query_positions = torch.arange(
            past_length,
            past_length + query_length,
            device=device,
        )

        key_positions = torch.arange(
            key_length,
            device=device,
        )

        causal_mask = (
            key_positions.unsqueeze(0)
            <= query_positions.unsqueeze(1)
        )

        if attention_mask is None:
            # Native causal path is possible for an uncached sequence.
            if past_length == 0:
                return None

            return causal_mask.unsqueeze(0).unsqueeze(0)

        padding_mask = attention_mask[:, None, None, :]

        return (
            padding_mask
            & causal_mask[None, None, :, :]
        )

    def _scaled_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout_p: float,
        is_causal: bool,
    ) -> torch.Tensor:
        """
        Execute SDPA using native GQA when supported.

        Explicit KV expansion is retained as a compatibility fallback.

        Complexity:
            Native GQA avoids explicitly materializing expanded KV heads.
            Actual attention complexity is backend-dependent.
        """

        if self.num_heads == self.num_kv_heads:
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attention_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
            )

        if self.use_native_gqa:
            try:
                return F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attention_mask,
                    dropout_p=dropout_p,
                    is_causal=is_causal,
                    enable_gqa=True,
                )

            except (TypeError, RuntimeError) as exc:
                # Do not hide unrelated failures such as OOM or invalid shapes.
                error_message = str(exc).lower()

                unsupported = (
                    isinstance(exc, TypeError)
                    or "gqa" in error_message
                    or "enable_gqa" in error_message
                    or "not supported" in error_message
                )

                if not unsupported:
                    raise

                logger.warning(
                    "Native GQA unavailable; falling back to explicit "
                    "KV expansion. Reason: %s",
                    exc,
                )

        expanded_k = k.repeat_interleave(
            self.num_queries_per_kv,
            dim=1,
        )

        expanded_v = v.repeat_interleave(
            self.num_queries_per_kv,
            dim=1,
        )

        return F.scaled_dot_product_attention(
            q,
            expanded_k,
            expanded_v,
            attn_mask=attention_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_offset: int | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> (
        torch.Tensor
        | tuple[
            torch.Tensor,
            tuple[torch.Tensor, torch.Tensor],
        ]
    ):
        """
        Execute grouped-query self-attention.

        Args:
            x:
                Input tensor (B, T, hidden_size).

            attention_mask:
                Optional boolean mask (B, past_T + T).
                True means valid token.

            position_offset:
                Starting position for current tokens.
                Defaults to cached sequence length when a cache exists.

            past_key_value:
                Optional previously computed key/value tensors.

            use_cache:
                Whether to return updated KV cache.

        Returns:
            Without use_cache:
                Output tensor (B, T, hidden_size).

            With use_cache:
                (output, (key_cache, value_cache))

        Important:
            The cache is returned to the caller. This module does not
            maintain shared conversation state internally.
        """

        try:
            if not isinstance(x, torch.Tensor):
                raise TypeError("Attention input must be a tensor.")

            if x.ndim != 3:
                raise ValueError(
                    "Attention input must have shape (B, T, H)."
                )

            if not x.is_floating_point():
                raise TypeError("Attention input must be floating point.")

            if not isinstance(use_cache, bool):
                raise TypeError("use_cache must be boolean.")

            batch_size, seq_len, hidden_size = x.shape

            if batch_size == 0 or seq_len == 0:
                raise ValueError("Batch and sequence dimensions must be non-zero.")

            if hidden_size != self.hidden_size:
                raise ValueError(
                    f"Expected hidden_size={self.hidden_size}, "
                    f"received {hidden_size}."
                )

            if x.device != self.q_proj.weight.device:
                raise ValueError(
                    "Input and attention parameters must use the same device."
                )

            past_length = self._validate_cache(
                past_key_value=past_key_value,
                batch_size=batch_size,
                device=x.device,
                dtype=self.k_proj.weight.dtype,
            )

            if past_key_value is not None:
                past_key, past_value = past_key_value
            else:
                past_key = None
                past_value = None

            if position_offset is None or (
                past_length > 0 and position_offset == 0
            ):
                position_offset = past_length

            if (
                not isinstance(position_offset, int)
                or isinstance(position_offset, bool)
            ):
                raise TypeError("position_offset must be an integer.")

            if position_offset < 0:
                raise ValueError("position_offset cannot be negative.")

            if past_key_value is not None and position_offset != past_length:
                raise ValueError(
                    "position_offset must match the cached sequence length."
                )

            total_length = past_length + seq_len
            position_end = position_offset + seq_len

            if position_end > self.max_seq_len:
                raise ValueError(
                    f"Context position {position_end} exceeds "
                    f"maximum {self.max_seq_len}."
                )

            q = self._split_heads(
                self.q_proj(x),
                self.num_heads,
            )

            k = self._split_heads(
                self.k_proj(x),
                self.num_kv_heads,
            )

            v = self._split_heads(
                self.v_proj(x),
                self.num_kv_heads,
            )

            # Apply RoPE only to newly generated tokens.
            cos, sin = self.rope(
                q,
                position_offset=position_offset,
            )

            q, k = apply_rotary_embedding(
                q,
                k,
                cos,
                sin,
            )

            # Append new keys and values to the existing cache.
            if past_key is not None:
                k = torch.cat((past_key, k), dim=-2)
                v = torch.cat((past_value, v), dim=-2)

            key_cache = k
            value_cache = v

            combined_mask = self._build_attention_mask(
                attention_mask=attention_mask,
                batch_size=batch_size,
                query_length=seq_len,
                key_length=total_length,
                past_length=past_length,
                device=x.device,
            )

            # Native causal SDPA is valid only when no explicit mask is needed.
            is_causal = (
                combined_mask is None
                and past_length == 0
            )

            dropout_p = self.dropout if self.training else 0.0

            output = self._scaled_attention(
                q=q,
                k=k,
                v=v,
                attention_mask=combined_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
            )

            output = (
                output.transpose(1, 2)
                .contiguous()
                .reshape(batch_size, seq_len, self.hidden_size)
            )

            output = self.o_proj(output)

            if use_cache:
                return output, (key_cache, value_cache)

            return output

        except Exception:
            logger.exception(
                "GQA forward failed: input_shape=%s, "
                "position_offset=%s, use_cache=%s",
                getattr(x, "shape", None),
                position_offset,
                use_cache,
            )
            raise
