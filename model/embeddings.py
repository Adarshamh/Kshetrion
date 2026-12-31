
"""
Kshetrion Token Embeddings.

Converts token IDs into dense vector representations.

The embedding weights are initialized using a normal distribution
with a standard deviation of 0.02.
"""

import logging

import torch
import torch.nn as nn


logger = logging.getLogger(__name__)


class TokenEmbedding(nn.Module):
    """
    Token embedding layer for the Kshetrion Transformer.

    Args:
        vocab_size: Number of tokens in the vocabulary.
        hidden_size: Dimension of each token embedding.

    Complexity:
        Initialization:
            Time: O(vocab_size * hidden_size)
            Space: O(vocab_size * hidden_size)

        Forward:
            Time: O(batch_size * sequence_length * hidden_size)
            Space: O(batch_size * sequence_length * hidden_size)
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
    ) -> None:
        super().__init__()

        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool):
            raise TypeError("vocab_size must be an integer.")

        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool):
            raise TypeError("hidden_size must be an integer.")

        if vocab_size <= 0:
            raise ValueError("vocab_size must be greater than zero.")

        if hidden_size <= 0:
            raise ValueError("hidden_size must be greater than zero.")

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        try:
            self.embedding = nn.Embedding(
                num_embeddings=self.vocab_size,
                embedding_dim=self.hidden_size,
            )

            nn.init.normal_(
                self.embedding.weight,
                mean=0.0,
                std=0.02,
            )

            logger.info(
                "Token embedding initialized",
                extra={
                    "vocab_size": self.vocab_size,
                    "hidden_size": self.hidden_size,
                },
            )

        except Exception:
            logger.exception(
                "Failed to initialize token embedding",
                extra={
                    "vocab_size": self.vocab_size,
                    "hidden_size": self.hidden_size,
                },
            )
            raise

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Convert token IDs into embedding vectors.

        Args:
            input_ids: Long tensor with shape
                       (batch_size, sequence_length).

        Returns:
            Tensor with shape
            (batch_size, sequence_length, hidden_size).

        Complexity:
            Time: O(B * T * D)
            Space: O(B * T * D)

            B = batch size
            T = sequence length
            D = hidden size
        """

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor.")

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have exactly 2 dimensions: "
                "(batch_size, sequence_length)."
            )

        if input_ids.dtype != torch.long:
            raise TypeError(
                f"input_ids must have dtype torch.long, "
                f"received {input_ids.dtype}."
            )

        if input_ids.shape[0] <= 0 or input_ids.shape[1] <= 0:
            raise ValueError(
                "Batch size and sequence length must be greater than zero."
            )

        try:
            return self.embedding(input_ids)

        except Exception:
            logger.exception(
                "Token embedding forward pass failed",
                extra={
                    "input_shape": tuple(input_ids.shape),
                    "input_dtype": str(input_ids.dtype),
                    "device": str(input_ids.device),
                },
            )
            raise
