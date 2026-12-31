
"""
Kshetrion - Model Architecture Configuration.

Defines and validates the architecture configuration for the
Kshetrion 15M-parameter decoder-only Transformer.

Architecture:
    - Decoder-only Transformer
    - Grouped Query Attention (GQA)
    - Rotary Position Embeddings (RoPE)
    - RMSNorm
    - SwiGLU Feed-Forward Network
    - Tied input/output token embeddings

Python: 3.11+
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field
from typing import Final

from utils.logging_utils import get_logger


logger = get_logger(__name__)

EXPECTED_PARAMETER_COUNT: Final[int] = 15_145_344


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """
    Immutable configuration for the Kshetrion Transformer.

    Time complexity: O(1) for initialization and validation.
    Space complexity: O(1) for configuration storage.
    """

    # Vocabulary and embedding configuration.
    vocab_size: int = 8192
    hidden_size: int = 384

    # Transformer architecture.
    num_layers: int = 8
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    intermediate_size: int = 960

    # Sequence configuration.
    max_sequence_length: int = 512

    # Normalization and positional encoding.
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    # Regularization.
    attention_dropout: float = 0.0
    use_bias: bool = False

    # Weight sharing.
    tie_word_embeddings: bool = True

    # Architecture identification.
    model_name: str = "Kshetrion-15M"
    architecture: str = "decoder_only_transformer"

    # Derived configuration.
    head_dim: int = field(init=False)
    query_groups: int = field(init=False)

    def __post_init__(self) -> None:
        """
        Validate architecture dimensions and calculate derived values.

        Time complexity: O(1).
        Space complexity: O(1).

        Raises:
            TypeError: If configuration fields have invalid types.
            ValueError: If architecture dimensions are incompatible.
        """

        integer_fields = {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "intermediate_size": self.intermediate_size,
            "max_sequence_length": self.max_sequence_length,
        }

        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be an integer."
                )

            if value <= 0:
                raise ValueError(
                    f"{name} must be greater than zero."
                )

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by "
                "num_attention_heads."
            )

        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by "
                "num_key_value_heads for GQA."
            )

        calculated_head_dim = (
            self.hidden_size // self.num_attention_heads
        )

        if calculated_head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be even for RoPE."
            )

        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError(
                "norm_eps must be finite and greater than zero."
            )

        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError(
                "rope_theta must be finite and greater than zero."
            )

        if (
            not math.isfinite(self.attention_dropout)
            or not 0.0 <= self.attention_dropout < 1.0
        ):
            raise ValueError(
                "attention_dropout must be in the range [0, 1)."
            )

        if not isinstance(self.use_bias, bool):
            raise TypeError("use_bias must be a boolean.")

        if not isinstance(self.tie_word_embeddings, bool):
            raise TypeError(
                "tie_word_embeddings must be a boolean."
            )

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if self.architecture != "decoder_only_transformer":
            raise ValueError(
                "Unsupported architecture. "
                "Expected 'decoder_only_transformer'."
            )

        object.__setattr__(
            self,
            "head_dim",
            calculated_head_dim,
        )

        object.__setattr__(
            self,
            "query_groups",
            self.num_attention_heads // self.num_key_value_heads,
        )

        logger.info(
            "Model configuration validated.",
            extra={
                "model_name": self.model_name,
                "vocab_size": self.vocab_size,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "attention_heads": self.num_attention_heads,
                "kv_heads": self.num_key_value_heads,
                "head_dim": self.head_dim,
                "query_groups": self.query_groups,
                "context_length": self.max_sequence_length,
            },
        )

    def calculate_parameter_count(self) -> dict[str, int]:
        """
        Calculate theoretical trainable parameter counts.

        Assumptions:
            - GQA attention uses bias-free or configured biased projections.
            - SwiGLU has three linear projections.
            - Each Transformer block has two RMSNorm vectors.
            - The model has one final RMSNorm vector.
            - Embeddings are tied when tie_word_embeddings is True.

        Time complexity: O(1).
        Space complexity: O(1).

        Returns:
            Dictionary containing component-wise parameter counts.
        """

        hidden = self.hidden_size
        intermediate = self.intermediate_size
        vocab = self.vocab_size

        query_size = self.num_attention_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim

        embedding_parameters = vocab * hidden

        # Q, K, V and output attention projections.
        attention_parameters = (
            hidden * query_size
            + hidden * kv_size
            + hidden * kv_size
            + query_size * hidden
        )

        # SwiGLU: gate, up and down projections.
        feed_forward_parameters = (
            hidden * intermediate * 2
            + intermediate * hidden
        )

        if self.use_bias:
            attention_parameters += (
                query_size + kv_size + kv_size + hidden
            )

            feed_forward_parameters += (
                intermediate * 2 + hidden
            )

        # Two RMSNorm vectors per Transformer block.
        normalization_parameters_per_layer = hidden * 2

        transformer_layer_parameters = (
            attention_parameters
            + feed_forward_parameters
            + normalization_parameters_per_layer
        )

        transformer_parameters = (
            self.num_layers * transformer_layer_parameters
        )

        final_norm_parameters = hidden

        output_embedding_parameters = (
            0
            if self.tie_word_embeddings
            else embedding_parameters
        )

        total_parameters = (
            embedding_parameters
            + transformer_parameters
            + final_norm_parameters
            + output_embedding_parameters
        )

        return {
            "token_embedding": embedding_parameters,
            "attention_per_layer": attention_parameters,
            "feed_forward_per_layer": feed_forward_parameters,
            "normalization_per_layer": normalization_parameters_per_layer,
            "transformer_blocks": transformer_parameters,
            "final_norm": final_norm_parameters,
            "output_embedding": output_embedding_parameters,
            "total_parameters": total_parameters,
        }


MODEL_CONFIG: Final[ModelConfig] = ModelConfig()
