
"""
Kshetrion Decoder-Only Transformer.

Assembles the complete Kshetrion language model.

Architecture:
    Vocabulary size:       8,192
    Hidden size:            384
    Transformer layers:    8
    Query heads:            6
    KV heads:               2
    Head dimension:         64
    Intermediate size:     960
    Context length:        512

Components:
    - Token embeddings
    - Pre-normalized Transformer blocks
    - Grouped Query Attention
    - Rotary Position Embeddings
    - SwiGLU feed-forward networks
    - Final RMSNorm
    - Tied input/output embeddings

Output:
    Logits with shape (batch_size, sequence_length, vocab_size).
"""

import logging

import torch
import torch.nn as nn

from model.embeddings import TokenEmbedding
from model.rms_norm import RMSNorm
from model.transformer_block import TransformerBlock


logger = logging.getLogger(__name__)


class KshetrionModel(nn.Module):
    """
    Complete Kshetrion decoder-only language model.

    Args:
        vocab_size: Number of tokenizer vocabulary entries.
        hidden_size: Transformer hidden dimension.
        num_layers: Number of Transformer blocks.
        num_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads.
        head_dim: Attention head dimension.
        intermediate_size: SwiGLU intermediate dimension.
        max_seq_len: Maximum supported context length.
        rope_base: Rotary embedding frequency base.
        norm_eps: RMSNorm numerical stability constant.
        attention_dropout: Attention dropout probability.
        bias: Whether linear projections use bias.

    Complexity:
        Initialization:
            Time: O(P)
            Space: O(P)

        Forward:
            Time:
                O(B * T * V * D
                  + L * (B * T * D^2
                  + B * H * T^2 * D
                  + B * T * D * I))

            Space:
                Depends on activations and attention intermediates.

        B = batch size
        T = sequence length
        V = vocabulary size
        D = hidden size
        L = number of layers
        H = number of query heads
        I = intermediate size
        P = total model parameters
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        hidden_size: int = 384,
        num_layers: int = 8,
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

        integer_parameters = {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "intermediate_size": intermediate_size,
            "max_seq_len": max_seq_len,
        }

        for name, value in integer_parameters.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")

            if value <= 0:
                raise ValueError(
                    f"{name} must be greater than zero."
                )

        if hidden_size != num_heads * head_dim:
            raise ValueError(
                "hidden_size must equal num_heads * head_dim."
            )

        if num_heads % num_kv_heads != 0:
            raise ValueError(
                "num_heads must be divisible by num_kv_heads."
            )

        if head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be an even integer for RoPE."
            )

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        # Token embedding layer.
        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
        )

        # Transformer blocks.
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    intermediate_size=intermediate_size,
                    max_seq_len=max_seq_len,
                    rope_base=rope_base,
                    norm_eps=norm_eps,
                    attention_dropout=attention_dropout,
                    bias=bias,
                )
                for _ in range(num_layers)
            ]
        )

        # Final normalization.
        self.final_norm = RMSNorm(
            hidden_size=hidden_size,
            eps=norm_eps,
        )

        # Language-model output projection.
        self.lm_head = nn.Linear(
            hidden_size,
            vocab_size,
            bias=False,
        )

        # Tie input embeddings and output projection weights.
        self.lm_head.weight = self.token_embedding.embedding.weight

        logger.info(
            "Kshetrion model initialized",
            extra={
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "head_dim": head_dim,
                "intermediate_size": intermediate_size,
                "max_seq_len": max_seq_len,
                "tied_embeddings": True,
                "parameter_count": self.count_parameters(),
            },
        )

    def count_parameters(self) -> int:
        """
        Count unique trainable model parameters.

        Uses parameter object identity to avoid counting tied
        embedding/output weights twice.

        Complexity:
            Time: O(P)
            Space: O(P) for the identity set.

            P = number of registered parameter elements.
        """

        unique_parameters = {
            id(parameter): parameter
            for parameter in self.parameters()
            if parameter.requires_grad
        }

        return sum(
            parameter.numel()
            for parameter in unique_parameters.values()
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_offset: int = 0,
    ) -> torch.Tensor:
        """
        Generate next-token prediction logits.

        Args:
            input_ids:
                Long tensor with shape (B, T).

            attention_mask:
                Optional boolean padding mask with shape (B, T).
                True indicates a valid token.

            position_offset:
                Starting position for rotary embeddings.

        Returns:
            Logits with shape (B, T, vocab_size).

        Complexity:
            Time:
                Transformer computation plus
                O(B * T * hidden_size * vocab_size)
                for the language-model output projection.

            Space:
                Depends on model activations and attention intermediates.
        """

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError(
                "input_ids must be a torch.Tensor."
            )

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape (B, T)."
            )

        if input_ids.dtype != torch.long:
            raise TypeError(
                "input_ids must use torch.long dtype."
            )

        batch_size, seq_len = input_ids.shape

        if batch_size <= 0 or seq_len <= 0:
            raise ValueError(
                "Batch size and sequence length must be greater than zero."
            )

        if (
            not isinstance(position_offset, int)
            or isinstance(position_offset, bool)
        ):
            raise TypeError(
                "position_offset must be an integer."
            )

        if position_offset < 0:
            raise ValueError(
                "position_offset cannot be negative."
            )

        if position_offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"Requested sequence positions exceed the configured "
                f"context length of {self.max_seq_len}."
            )

        if attention_mask is not None:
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

            if attention_mask.device != input_ids.device:
                raise ValueError(
                    "attention_mask and input_ids must be on the same device."
                )

        try:
            # Convert token IDs into dense representations.
            hidden_states = self.token_embedding(input_ids)

            # Execute Transformer layers sequentially.
            for layer in self.layers:
                hidden_states = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_offset=position_offset,
                )

            # Final normalization.
            hidden_states = self.final_norm(hidden_states)

            # Generate vocabulary logits.
            logits = self.lm_head(hidden_states)

            return logits

        except Exception:
            logger.exception(
                "Kshetrion model forward pass failed",
                extra={
                    "input_shape": tuple(input_ids.shape),
                    "input_device": str(input_ids.device),
                    "position_offset": position_offset,
                },
            )
            raise
