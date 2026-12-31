
"""
Kshetrion Grouped Query Attention (GQA).

Implements multi-head query attention with fewer key/value heads.

Architecture:
    - Query heads: 6
    - Key/value heads: 2
    - Head dimension: 64
    - Hidden dimension: 384
    - Attention mechanism: Scaled Dot-Product Attention
    - Positional encoding: Rotary Position Embeddings
    - Masking: Causal attention with optional padding mask

Numerical policy:
    - Uses PyTorch scaled_dot_product_attention.
    - Preserves the input floating-point dtype.
    - Applies RoPE before attention computation.
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.rope import RotaryEmbedding, apply_rotary_embedding


logger = logging.getLogger(__name__)


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention with Rotary Position Embeddings.

    Args:
        hidden_size: Transformer hidden dimension.
        num_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads.
        head_dim: Dimension of each attention head.
        max_seq_len: Initial RoPE cache length.
        rope_base: RoPE frequency base.
        attention_dropout: Attention dropout probability.
        bias: Whether linear projections use bias.

    Complexity:
        Initialization:
            Time: O(hidden_size * hidden_size)
            Space: O(hidden_size * hidden_size)

        Forward:
            Projection:
                O(B * T * hidden_size * hidden_size)

            Attention:
                O(B * num_heads * T * T * head_dim)

            Output projection:
                O(B * T * hidden_size * hidden_size)

            Space:
                O(B * num_heads * T * T) for attention
                intermediates and masks.

        B = batch size
        T = sequence length
    """

    def __init__(
        self,
        hidden_size: int = 384,
        num_heads: int = 6,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        attention_dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()

        integer_parameters = {
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "max_seq_len": max_seq_len,
        }

        for name, value in integer_parameters.items():
            if not isinstance(value, int) or isinstance(value, bool):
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

        if isinstance(rope_base, bool) or not isinstance(
            rope_base, (int, float)
        ):
            raise TypeError("rope_base must be numeric.")

        if not math.isfinite(rope_base) or rope_base <= 0:
            raise ValueError(
                "rope_base must be finite and greater than zero."
            )

        if isinstance(attention_dropout, bool) or not isinstance(
            attention_dropout, (int, float)
        ):
            raise TypeError("attention_dropout must be numeric.")

        if (
            not math.isfinite(attention_dropout)
            or not 0.0 <= attention_dropout < 1.0
        ):
            raise ValueError(
                "attention_dropout must be in the range [0.0, 1.0)."
            )

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.num_query_groups = num_heads // num_kv_heads
        self.max_seq_len = max_seq_len
        self.attention_dropout = float(attention_dropout)

        # Query projection.
        self.q_proj = nn.Linear(
            hidden_size,
            num_heads * head_dim,
            bias=bias,
        )

        # Key and value projections use fewer heads.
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

        # Output projection.
        self.o_proj = nn.Linear(
            num_heads * head_dim,
            hidden_size,
            bias=bias,
        )

        # Rotary positional embedding.
        self.rope = RotaryEmbedding(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            base=rope_base,
        )

        logger.info(
            "Grouped Query Attention initialized",
            extra={
                "hidden_size": hidden_size,
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "head_dim": head_dim,
                "query_groups": self.num_query_groups,
                "attention_dropout": self.attention_dropout,
            },
        )

    def _expand_kv_heads(
        self,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        """
        Expand key/value heads to match the query head count.

        Args:
            tensor: Tensor with shape (B, num_kv_heads, T, D).

        Returns:
            Tensor with shape (B, num_heads, T, D).

        Complexity:
            Time: O(B * num_heads * T * D)
            Space: O(B * num_heads * T * D)

        Note:
            This operation materializes repeated key/value heads.
        """

        if tensor.ndim != 4:
            raise ValueError(
                "Key/value tensor must have four dimensions."
            )

        if tensor.shape[1] != self.num_kv_heads:
            raise ValueError(
                "Unexpected number of key/value heads."
            )

        return tensor.repeat_interleave(
            self.num_query_groups,
            dim=1,
        )

    def _create_attention_mask(
        self,
        attention_mask: torch.Tensor,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Combine causal and padding masks.

        Args:
            attention_mask:
                Boolean tensor with shape (B, T).
                True indicates a valid token.

        Returns:
            Boolean mask with shape (B, 1, T, T).
            True indicates an allowed attention position.

        Complexity:
            Time: O(B * T * T)
            Space: O(B * T * T)
        """

        if not isinstance(attention_mask, torch.Tensor):
            raise TypeError(
                "attention_mask must be a torch.Tensor."
            )

        if attention_mask.dtype != torch.bool:
            raise TypeError(
                "attention_mask must use torch.bool dtype."
            )

        if tuple(attention_mask.shape) != (batch_size, seq_len):
            raise ValueError(
                f"Expected attention_mask shape "
                f"{(batch_size, seq_len)}, "
                f"received {tuple(attention_mask.shape)}."
            )

        if attention_mask.device != device:
            raise ValueError(
                "attention_mask must be on the same device as input."
            )

        causal_mask = torch.ones(
            (seq_len, seq_len),
            dtype=torch.bool,
            device=device,
        ).tril()

        padding_mask = attention_mask[:, None, None, :]

        return causal_mask[None, None, :, :] & padding_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_offset: int = 0,
    ) -> torch.Tensor:
        """
        Perform grouped query attention.

        Args:
            hidden_states:
                Input tensor with shape (B, T, hidden_size).

            attention_mask:
                Optional boolean tensor with shape (B, T).
                True represents a valid token.

            position_offset:
                Starting position for RoPE.

        Returns:
            Attention output with shape (B, T, hidden_size).

        Complexity:
            Time:
                O(B * T * hidden_size^2
                  + B * num_heads * T^2 * head_dim)

            Space:
                O(B * num_heads * T^2)
                for attention intermediates in the general case.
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

        if hidden_states.shape[0] <= 0 or hidden_states.shape[1] <= 0:
            raise ValueError(
                "Batch size and sequence length must be greater than zero."
            )

        if not hidden_states.is_floating_point():
            raise TypeError(
                "hidden_states must use a floating-point dtype."
            )

        if (
            not isinstance(position_offset, int)
            or isinstance(position_offset, bool)
        ):
            raise TypeError("position_offset must be an integer.")

        if position_offset < 0:
            raise ValueError(
                "position_offset cannot be negative."
            )

        batch_size, seq_len, _ = hidden_states.shape

        if position_offset + seq_len > torch.iinfo(torch.int32).max:
            raise ValueError("Requested RoPE position is too large.")

        try:
            # Project hidden states into query, key and value spaces.
            query = self.q_proj(hidden_states)
            key = self.k_proj(hidden_states)
            value = self.v_proj(hidden_states)

            # Reshape into attention heads.
            query = query.view(
                batch_size,
                seq_len,
                self.num_heads,
                self.head_dim,
            ).transpose(1, 2)

            key = key.view(
                batch_size,
                seq_len,
                self.num_kv_heads,
                self.head_dim,
            ).transpose(1, 2)

            value = value.view(
                batch_size,
                seq_len,
                self.num_kv_heads,
                self.head_dim,
            ).transpose(1, 2)

            # Retrieve positional encoding values.
            cos, sin = self.rope(
                seq_len=seq_len,
                offset=position_offset,
                dtype=query.dtype,
            )

            # Apply RoPE to query and key tensors.
            query = apply_rotary_embedding(
                query,
                cos,
                sin,
            )

            key = apply_rotary_embedding(
                key,
                cos,
                sin,
            )

            # Expand KV heads to match query heads.
            key = self._expand_kv_heads(key)
            value = self._expand_kv_heads(value)

            # Construct combined causal and padding mask when needed.
            if attention_mask is not None:
                mask = self._create_attention_mask(
                    attention_mask=attention_mask,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    device=hidden_states.device,
                )
                is_causal = False
            else:
                mask = None
                is_causal = True

            # Dropout is active only during training.
            dropout_p = (
                self.attention_dropout
                if self.training
                else 0.0
            )

            # Optimized scaled dot-product attention.
            attention_output = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
            )

            # Merge attention heads.
            attention_output = attention_output.transpose(
                1,
                2,
            ).contiguous().view(
                batch_size,
                seq_len,
                self.hidden_size,
            )

            # Final output projection.
            return self.o_proj(attention_output)

        except Exception:
            logger.exception(
                "Grouped Query Attention forward pass failed",
                extra={
                    "input_shape": tuple(hidden_states.shape),
                    "input_dtype": str(hidden_states.dtype),
                    "device": str(hidden_states.device),
                    "position_offset": position_offset,
                },
            )
            raise
