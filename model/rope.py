
"""
Kshetrion Rotary Position Embeddings (RoPE).

Implements split-half rotary position embeddings with:
- FP32 frequency and cache calculations.
- Dynamic cache extension.
- Position-offset support.
- Non-persistent cache buffers.
"""

import logging

import torch
import torch.nn as nn


logger = logging.getLogger(__name__)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embeddings.

    Args:
        head_dim: Dimension of each attention head. Must be even.
        max_seq_len: Initial cache length.
        base: RoPE frequency base.

    Complexity:
        Cache construction:
            Time: O(S * D)
            Space: O(S * D)

        Forward cache lookup:
            Time: O(B * S * D)
            Space: O(S * D) for cached tensors.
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
            raise ValueError("head_dim must be a positive even integer.")

        if not isinstance(max_seq_len, int) or isinstance(max_seq_len, bool):
            raise TypeError("max_seq_len must be an integer.")

        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        if not isinstance(base, (int, float)) or isinstance(base, bool):
            raise TypeError("base must be numeric.")

        if not torch.isfinite(torch.tensor(float(base))) or base <= 0:
            raise ValueError("base must be finite and positive.")

        self.head_dim = head_dim
        self.base = float(base)
        self.max_seq_len_cached = max_seq_len

        inverse_frequencies = 1.0 / (
            self.base
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32)
                / head_dim
            )
        )

        self.register_buffer(
            "inv_freq",
            inverse_frequencies,
            persistent=False,
        )

        cos_cache, sin_cache = self._build_cache(
            seq_len=max_seq_len,
            device=inverse_frequencies.device,
        )

        self.register_buffer("cos_cache", cos_cache, persistent=False)
        self.register_buffer("sin_cache", sin_cache, persistent=False)

        logger.debug(
            "Initialized RoPE: head_dim=%d, max_seq_len=%d, base=%g",
            self.head_dim,
            self.max_seq_len_cached,
            self.base,
        )

    def _build_cache(
        self,
        seq_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build cosine and sine caches.

        Complexity:
            Time: O(seq_len * head_dim)
            Space: O(seq_len * head_dim)
        """

        positions = torch.arange(
            seq_len,
            device=device,
            dtype=torch.float32,
        )

        frequencies = torch.outer(
            positions,
            self.inv_freq.to(device=device, dtype=torch.float32),
        )

        cos_cache = torch.cat((frequencies.cos(), frequencies.cos()), dim=-1)
        sin_cache = torch.cat((frequencies.sin(), frequencies.sin()), dim=-1)

        return cos_cache, sin_cache

    def _ensure_cache(
        self,
        required_seq_len: int,
        device: torch.device,
    ) -> None:
        """Extend the cache geometrically when required."""

        if (
            required_seq_len <= self.max_seq_len_cached
            and self.cos_cache.device == device
        ):
            return

        new_seq_len = max(
            required_seq_len,
            self.max_seq_len_cached * 2,
        )

        try:
            cos_cache, sin_cache = self._build_cache(
                seq_len=new_seq_len,
                device=device,
            )

            self.cos_cache = cos_cache
            self.sin_cache = sin_cache
            self.max_seq_len_cached = new_seq_len

            logger.debug(
                "Extended RoPE cache: seq_len=%d, device=%s",
                new_seq_len,
                device,
            )

        except Exception:
            logger.exception(
                "Failed to extend RoPE cache: required_seq_len=%d, device=%s",
                required_seq_len,
                device,
            )
            raise

    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return cosine and sine embeddings for the requested positions.

        Args:
            x: Tensor shaped (batch, heads, sequence, head_dim).
            position_offset: Starting position.

        Returns:
            Cosine and sine tensors shaped (1, 1, sequence, head_dim).

        Complexity:
            Time: O(sequence * head_dim) for cache construction,
                  O(sequence * head_dim) for slicing.
            Space: O(sequence * head_dim) for returned cache slices.
        """

        try:
            if x.ndim != 4:
                raise ValueError(
                    "RoPE input must have shape (batch, heads, sequence, head_dim)."
                )

            if x.shape[-1] != self.head_dim:
                raise ValueError(
                    f"Expected head_dim={self.head_dim}, "
                    f"received {x.shape[-1]}."
                )

            if not isinstance(position_offset, int) or isinstance(
                position_offset, bool
            ):
                raise TypeError("position_offset must be an integer.")

            if position_offset < 0:
                raise ValueError("position_offset cannot be negative.")

            seq_len = x.shape[-2]
            required_seq_len = position_offset + seq_len

            self._ensure_cache(required_seq_len, x.device)

            cos = self.cos_cache[
                position_offset:required_seq_len
            ].unsqueeze(0).unsqueeze(0)

            sin = self.sin_cache[
                position_offset:required_seq_len
            ].unsqueeze(0).unsqueeze(0)

            return cos, sin

        except Exception:
            logger.exception(
                "RoPE forward failed: input_shape=%s, position_offset=%s",
                getattr(x, "shape", None),
                position_offset,
            )
            raise


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate tensor halves for split-half RoPE.

    Input shape: (..., head_dim)

    Complexity:
        Time: O(N)
        Space: O(N)
    """

    if x.shape[-1] % 2 != 0:
        raise ValueError("The final dimension must be even.")

    first_half, second_half = x.chunk(2, dim=-1)

    return torch.cat(
        (-second_half, first_half),
        dim=-1,
    )


def apply_rotary_embedding(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE to query and key tensors.

    Args:
        q: Query tensor (B, Hq, T, D).
        k: Key tensor (B, Hkv, T, D).
        cos: Cosine embeddings.
        sin: Sine embeddings.

    Returns:
        Rotated query and key tensors.

    Complexity:
        Time: O(B * (Hq + Hkv) * T * D)
        Space: O(B * (Hq + Hkv) * T * D)
    """

    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("Query and key tensors must be four-dimensional.")

    if q.shape[-2:] != k.shape[-2:]:
        raise ValueError(
            "Query and key sequence lengths and head dimensions must match."
        )

    if q.device != k.device:
        raise ValueError("Query and key must be on the same device.")

    if q.dtype != k.dtype:
        raise ValueError("Query and key must have the same dtype.")

    if cos.shape[-1] != q.shape[-1] or sin.shape[-1] != q.shape[-1]:
        raise ValueError("RoPE cache dimension does not match head dimension.")

    if cos.shape != sin.shape:
        raise ValueError("Cosine and sine cache shapes must match.")

    cos = cos.to(device=q.device, dtype=q.dtype)
    sin = sin.to(device=q.device, dtype=q.dtype)

    q_rotated = (q * cos) + (rotate_half(q) * sin)
    k_rotated = (k * cos) + (rotate_half(k) * sin)

    return q_rotated, k_rotated
