
"""
Kshetrion Rotary Position Embeddings (RoPE).

Provides reusable cosine and sine caches for rotary position encoding.

Design:
    - Supports even-dimensional attention heads.
    - Computes frequency values in FP32.
    - Stores cosine and sine caches in FP32.
    - Supports different sequence lengths within the configured context.
    - Uses non-persistent buffers so caches are not stored in checkpoints.
"""

import logging
import math

import torch
import torch.nn as nn


logger = logging.getLogger(__name__)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding implementation.

    Args:
        head_dim: Dimension of each attention head.
        max_seq_len: Maximum cached sequence length.
        base: RoPE frequency base.

    Complexity:
        Initialization:
            Time: O(max_seq_len * head_dim)
            Space: O(max_seq_len * head_dim)

        Cache extension:
            Time: O(L * head_dim)
            Space: O(L * head_dim)

        Forward:
            Time: O(B * H * T * D)
            Space: O(T * D)

            B = batch size
            H = number of attention heads
            T = sequence length
            D = head dimension
            L = requested cache length
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 512,
        base: float = 10000.0,
    ) -> None:
        super().__init__()

        if not isinstance(head_dim, int) or isinstance(head_dim, bool):
            raise TypeError("head_dim must be an integer.")

        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be a positive even integer."
            )

        if (
            not isinstance(max_seq_len, int)
            or isinstance(max_seq_len, bool)
        ):
            raise TypeError("max_seq_len must be an integer.")

        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be greater than zero.")

        if isinstance(base, bool) or not isinstance(base, (int, float)):
            raise TypeError("base must be numeric.")

        if not math.isfinite(base) or base <= 0:
            raise ValueError("base must be finite and greater than zero.")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = float(base)

        # Calculate inverse frequencies in FP32.
        frequency_indices = torch.arange(
            0,
            head_dim,
            2,
            dtype=torch.float32,
        )

        inverse_frequencies = 1.0 / (
            self.base ** (frequency_indices / head_dim)
        )

        self.register_buffer(
            "inverse_frequencies",
            inverse_frequencies,
            persistent=False,
        )

        # Initialize reusable cosine and sine caches.
        self.register_buffer(
            "cos_cache",
            torch.empty(0, head_dim // 2, dtype=torch.float32),
            persistent=False,
        )

        self.register_buffer(
            "sin_cache",
            torch.empty(0, head_dim // 2, dtype=torch.float32),
            persistent=False,
        )

        self._build_cache(max_seq_len)

        logger.info(
            "Rotary embedding initialized",
            extra={
                "head_dim": head_dim,
                "max_seq_len": max_seq_len,
                "base": self.base,
            },
        )

    def _build_cache(self, seq_len: int) -> None:
        """
        Build cosine and sine caches.

        Complexity:
            Time: O(seq_len * head_dim)
            Space: O(seq_len * head_dim)
        """

        positions = torch.arange(
            seq_len,
            dtype=torch.float32,
            device=self.inverse_frequencies.device,
        )

        frequencies = torch.outer(
            positions,
            self.inverse_frequencies,
        )

        self.cos_cache = frequencies.cos()
        self.sin_cache = frequencies.sin()

    def _ensure_cache(self, seq_len: int) -> None:
        """
        Extend caches when the requested sequence exceeds cache capacity.

        Cache growth is geometric to avoid frequent reallocations.

        Complexity:
            Time: O(L * head_dim) when rebuilding.
            Space: O(L * head_dim) for the resulting caches.

            L = new cache capacity.
        """

        current_length = self.cos_cache.shape[0]

        if seq_len <= current_length:
            return

        new_length = max(
            seq_len,
            current_length * 2,
            self.max_seq_len,
        )

        self._build_cache(new_length)

        logger.info(
            "RoPE cache extended",
            extra={
                "previous_length": current_length,
                "new_length": new_length,
            },
        )

    def forward(
        self,
        seq_len: int,
        offset: int = 0,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve cosine and sine values for a sequence.

        Args:
            seq_len: Number of positions required.
            offset: Starting position in the cache.
            dtype: Optional output dtype.

        Returns:
            Tuple containing cosine and sine tensors,
            each with shape (1, 1, seq_len, head_dim // 2).

        Complexity:
            Time: O(1) for slicing cached values.
            Space: O(seq_len * head_dim).
        """

        if not isinstance(seq_len, int) or isinstance(seq_len, bool):
            raise TypeError("seq_len must be an integer.")

        if not isinstance(offset, int) or isinstance(offset, bool):
            raise TypeError("offset must be an integer.")

        if seq_len <= 0:
            raise ValueError("seq_len must be greater than zero.")

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        end_position = offset + seq_len

        try:
            self._ensure_cache(end_position)

            cos = self.cos_cache[offset:end_position]
            sin = self.sin_cache[offset:end_position]

            cos = cos.unsqueeze(0).unsqueeze(0)
            sin = sin.unsqueeze(0).unsqueeze(0)

            if dtype is not None:
                cos = cos.to(dtype=dtype)
                sin = sin.to(dtype=dtype)

            return cos, sin

        except Exception:
            logger.exception(
                "Failed to retrieve RoPE values",
                extra={
                    "seq_len": seq_len,
                    "offset": offset,
                    "device": str(self.cos_cache.device),
                },
            )
            raise


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate the two halves of the final dimension.

    Input:
        (..., head_dim)

    Output:
        (..., head_dim)

    Complexity:
        Time: O(N * D)
        Space: O(N * D)

        N = product of preceding dimensions.
        D = final dimension.
    """

    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor.")

    if x.ndim < 1:
        raise ValueError("x must have at least one dimension.")

    if x.shape[-1] % 2 != 0:
        raise ValueError("Final dimension must be even.")

    half_dim = x.shape[-1] // 2

    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]

    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_embedding(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Apply rotary positional encoding to query or key tensors.

    Args:
        x: Tensor with shape (B, H, T, D).
        cos: Cosine cache with shape (1, 1, T, D // 2).
        sin: Sine cache with shape (1, 1, T, D // 2).

    Returns:
        Rotated tensor with shape (B, H, T, D).

    Complexity:
        Time: O(B * H * T * D)
        Space: O(B * H * T * D)
    """

    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor.")

    if not isinstance(cos, torch.Tensor):
        raise TypeError("cos must be a torch.Tensor.")

    if not isinstance(sin, torch.Tensor):
        raise TypeError("sin must be a torch.Tensor.")

    if x.ndim != 4:
        raise ValueError("x must have shape (B, H, T, D).")

    if not x.is_floating_point():
        raise TypeError("x must use a floating-point dtype.")

    if x.shape[-1] % 2 != 0:
        raise ValueError("Head dimension must be even.")

    expected_shape = (
        1,
        1,
        x.shape[-2],
        x.shape[-1] // 2,
    )

    if tuple(cos.shape) != expected_shape:
        raise ValueError(
            f"Expected cos shape {expected_shape}, "
            f"received {tuple(cos.shape)}."
        )

    if tuple(sin.shape) != expected_shape:
        raise ValueError(
            f"Expected sin shape {expected_shape}, "
            f"received {tuple(sin.shape)}."
        )

    if cos.device != x.device or sin.device != x.device:
        raise ValueError(
            "x, cos and sin must be on the same device."
        )

    try:
        original_dtype = x.dtype

        # RoPE uses the split-half rotation convention.
        x_float = x.float()

        cos_float = torch.cat((cos, cos), dim=-1).float()
        sin_float = torch.cat((sin, sin), dim=-1).float()

        rotated = (
            x_float * cos_float
            + rotate_half(x_float) * sin_float
        )

        return rotated.to(dtype=original_dtype)

    except Exception:
        logger.exception(
            "Failed to apply rotary positional embedding",
            extra={
                "input_shape": tuple(x.shape),
                "input_dtype": str(x.dtype),
                "device": str(x.device),
            },
        )
        raise
