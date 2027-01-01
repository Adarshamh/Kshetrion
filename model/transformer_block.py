
"""
Kshetrion Transformer Block.

Implements a pre-normalized Transformer block using:
- RMSNorm
- Grouped Query Attention (GQA)
- SwiGLU feed-forward network
- Residual connections
- Optional attention KV caching

The block preserves the input tensor's shape.
"""

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn

from model.rms_norm import RMSNorm
from model.attention import GroupedQueryAttention
from model.feed_forward import SwiGLU


logger = logging.getLogger(__name__)

KeyValueCache = Tuple[torch.Tensor, torch.Tensor]


class TransformerBlock(nn.Module):
    """
    Pre-normalized Transformer block.

    Architecture:
        x = x + Attention(RMSNorm(x))
        x = x + SwiGLU(RMSNorm(x))

    Args:
        hidden_size: Model hidden dimension.
        num_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads.
        head_dim: Dimension of each attention head.
        intermediate_size: SwiGLU intermediate dimension.
        max_seq_len: Maximum configured sequence length.
        rope_base: RoPE frequency base.
        norm_eps: RMSNorm numerical stability epsilon.
        attention_dropout: Attention dropout probability.
        bias: Whether linear layers use bias.
    """

    def __init__(
        self,
        hidden_size: int = 384,
        num_heads: int = 6,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        intermediate_size: int = 960,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
        attention_dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()

        try:
            self._validate_config(
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                intermediate_size=intermediate_size,
                max_seq_len=max_seq_len,
                norm_eps=norm_eps,
                attention_dropout=attention_dropout,
            )

            self.hidden_size = hidden_size

            # First normalization and attention sublayer.
            self.attention_norm = RMSNorm(
                hidden_size=hidden_size,
                eps=norm_eps,
            )

            self.attention = GroupedQueryAttention(
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                max_seq_len=max_seq_len,
                rope_base=rope_base,
                dropout=attention_dropout,
                bias=bias,
            )

            # Second normalization and feed-forward sublayer.
            self.feed_forward_norm = RMSNorm(
                hidden_size=hidden_size,
                eps=norm_eps,
            )

            self.feed_forward = SwiGLU(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                bias=bias,
            )

            logger.info(
                "TransformerBlock initialized: hidden_size=%d, "
                "query_heads=%d, kv_heads=%d, intermediate_size=%d",
                hidden_size,
                num_heads,
                num_kv_heads,
                intermediate_size,
            )

        except Exception:
            logger.exception("Failed to initialize TransformerBlock.")
            raise

    @staticmethod
    def _validate_config(
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        intermediate_size: int,
        max_seq_len: int,
        norm_eps: float,
        attention_dropout: float,
    ) -> None:
        """Validate Transformer block configuration."""

        integer_values = {
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "intermediate_size": intermediate_size,
            "max_seq_len": max_seq_len,
        }

        for name, value in integer_values.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")

        if hidden_size != num_heads * head_dim:
            raise ValueError(
                "hidden_size must equal num_heads * head_dim."
            )

        if num_heads % num_kv_heads != 0:
            raise ValueError(
                "num_heads must be divisible by num_kv_heads."
            )

        if norm_eps <= 0:
            raise ValueError("norm_eps must be greater than zero.")

        if not 0.0 <= attention_dropout < 1.0:
            raise ValueError(
                "attention_dropout must be in the range [0, 1)."
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_offset: int = 0,
        past_key_value: Optional[KeyValueCache] = None,
        use_cache: bool = False,
    ):
        """
        Execute one Transformer block.

        Args:
            hidden_states:
                Input tensor with shape (batch, sequence, hidden_size).

            attention_mask:
                Optional attention validity mask.

            position_offset:
                Position offset used by RoPE.

            past_key_value:
                Optional previous key/value cache.

            use_cache:
                Whether to return the updated key/value cache.

        Returns:
            Tensor when use_cache=False.

            Tuple[tensor, cache] when use_cache=True.
        """

        try:
            if not isinstance(hidden_states, torch.Tensor):
                raise TypeError("hidden_states must be a torch.Tensor.")

            if hidden_states.ndim != 3:
                raise ValueError(
                    "hidden_states must have shape "
                    "(batch, sequence, hidden_size)."
                )

            if hidden_states.shape[-1] != self.hidden_size:
                raise ValueError(
                    f"Expected hidden dimension {self.hidden_size}, "
                    f"received {hidden_states.shape[-1]}."
                )

            if hidden_states.shape[1] == 0:
                raise ValueError("Sequence length cannot be zero.")

            if not hidden_states.is_floating_point():
                raise TypeError("hidden_states must use a floating-point dtype.")

            if (
                isinstance(position_offset, bool)
                or not isinstance(position_offset, int)
                or position_offset < 0
            ):
                raise ValueError(
                    "position_offset must be a non-negative integer."
                )

            if not isinstance(use_cache, bool):
                raise TypeError("use_cache must be a boolean.")

            # Attention sublayer with pre-normalization.
            normalized_states = self.attention_norm(hidden_states)

            attention_result = self.attention(
                normalized_states,
                attention_mask=attention_mask,
                position_offset=position_offset,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )

            if use_cache:
                attention_output, present_key_value = attention_result

                if not isinstance(present_key_value, tuple):
                    raise TypeError(
                        "Attention must return a key/value tuple "
                        "when use_cache=True."
                    )

                if len(present_key_value) != 2:
                    raise ValueError(
                        "Attention cache must contain key and value tensors."
                    )
            else:
                attention_output = attention_result
                present_key_value = None

            if attention_output.shape != hidden_states.shape:
                raise RuntimeError(
                    "Attention output shape does not match input shape."
                )

            hidden_states = hidden_states + attention_output

            # Feed-forward sublayer with pre-normalization.
            normalized_states = self.feed_forward_norm(hidden_states)

            feed_forward_output = self.feed_forward(normalized_states)

            if feed_forward_output.shape != hidden_states.shape:
                raise RuntimeError(
                    "Feed-forward output shape does not match input shape."
                )

            hidden_states = hidden_states + feed_forward_output

            if use_cache:
                return hidden_states, present_key_value

            return hidden_states

        except Exception:
            logger.exception("TransformerBlock forward pass failed.")
            raise
