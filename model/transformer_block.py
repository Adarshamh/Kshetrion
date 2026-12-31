
"""
Kshetrion Transformer Block.

Implements a pre-normalized Transformer block containing:
    - RMSNorm before attention
    - Grouped Query Attention with RoPE
    - Attention residual connection
    - RMSNorm before feed-forward
    - SwiGLU feed-forward network
    - Feed-forward residual connection

Architecture:
    Hidden size: 384
    Query heads: 6
    KV heads: 2
    Head dimension: 64
    SwiGLU intermediate size: 960

Forward structure:
    x = x + Attention(RMSNorm(x))
    x = x + SwiGLU(RMSNorm(x))
"""

import logging

import torch
import torch.nn as nn

from model.rms_norm import RMSNorm
from model.attention import GroupedQueryAttention
from model.feed_forward import SwiGLU


logger = logging.getLogger(__name__)


class TransformerBlock(nn.Module):
    """
    Pre-normalized Transformer block.

    Args:
        hidden_size: Transformer hidden dimension.
        num_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        head_dim: Attention head dimension.
        intermediate_size: SwiGLU intermediate dimension.
        max_seq_len: Initial RoPE cache length.
        rope_base: RoPE frequency base.
        norm_eps: RMSNorm epsilon.
        attention_dropout: Attention dropout probability.
        bias: Whether linear projections use bias.

    Complexity:
        Initialization:
            Depends on the attention and feed-forward components.

        Forward:
            O(B * T * hidden_size^2
              + B * num_heads * T^2 * head_dim
              + B * T * hidden_size * intermediate_size)

        Space:
            O(B * T * hidden_size
              + B * num_heads * T^2)

        B = batch size
        T = sequence length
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

        self.hidden_size = hidden_size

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
            attention_dropout=attention_dropout,
            bias=bias,
        )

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
            "Transformer block initialized",
            extra={
                "hidden_size": hidden_size,
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "intermediate_size": intermediate_size,
            },
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_offset: int = 0,
    ) -> torch.Tensor:
        """
        Execute one pre-normalized Transformer block.

        Args:
            hidden_states:
                Tensor with shape (B, T, hidden_size).

            attention_mask:
                Optional boolean padding mask with shape (B, T).
                True indicates a valid token.

            position_offset:
                Starting position for RoPE.

        Returns:
            Tensor with shape (B, T, hidden_size).

        Complexity:
            Time:
                O(B * T * hidden_size^2
                  + B * num_heads * T^2 * head_dim
                  + B * T * hidden_size * intermediate_size)

            Space:
                O(B * T * hidden_size
                  + B * num_heads * T^2)
        """

        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError(
                "hidden_states must be a torch.Tensor."
            )

        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape (B, T, hidden_size)."
            )

        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected hidden dimension {self.hidden_size}, "
                f"received {hidden_states.shape[-1]}."
            )

        try:
            # Attention sub-layer with residual connection.
            attention_output = self.attention(
                self.attention_norm(hidden_states),
                attention_mask=attention_mask,
                position_offset=position_offset,
            )

            hidden_states = hidden_states + attention_output

            # Feed-forward sub-layer with residual connection.
            feed_forward_output = self.feed_forward(
                self.feed_forward_norm(hidden_states)
            )

            hidden_states = hidden_states + feed_forward_output

            return hidden_states

        except Exception:
            logger.exception(
                "Transformer block forward pass failed",
                extra={
                    "input_shape": tuple(hidden_states.shape),
                    "device": str(hidden_states.device),
                    "position_offset": position_offset,
                },
            )
            raise
