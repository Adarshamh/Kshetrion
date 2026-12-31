
"""
Kshetrion SwiGLU Feed-Forward Network.

Implements a gated feed-forward network using:
    - SiLU activation
    - Gate projection
    - Up projection
    - Down projection

Architecture:
    hidden_size: 384
    intermediate_size: 960

Formula:
    output = Down(SiLU(Gate(x)) * Up(x))

Numerical policy:
    - Uses PyTorch native operations.
    - Preserves input dtype according to PyTorch module execution.
    - Leaves mixed-precision handling to the training configuration.
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


logger = logging.getLogger(__name__)


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    Args:
        hidden_size: Input and output feature dimension.
        intermediate_size: Internal expansion dimension.
        bias: Whether linear projections use bias.

    Complexity:
        Initialization:
            Time: O(hidden_size * intermediate_size)
            Space: O(hidden_size * intermediate_size)

        Forward:
            Time: O(B * T * hidden_size * intermediate_size)
            Space: O(B * T * intermediate_size)

        B = batch size
        T = sequence length
    """

    def __init__(
        self,
        hidden_size: int = 384,
        intermediate_size: int = 960,
        bias: bool = False,
    ) -> None:
        super().__init__()

        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool):
            raise TypeError("hidden_size must be an integer.")

        if not isinstance(intermediate_size, int) or isinstance(
            intermediate_size, bool
        ):
            raise TypeError("intermediate_size must be an integer.")

        if hidden_size <= 0:
            raise ValueError("hidden_size must be greater than zero.")

        if intermediate_size <= 0:
            raise ValueError(
                "intermediate_size must be greater than zero."
            )

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # Gate projection.
        self.gate_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )

        # Up projection.
        self.up_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )

        # Down projection.
        self.down_proj = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=bias,
        )

        logger.info(
            "SwiGLU initialized",
            extra={
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "bias": bias,
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the SwiGLU feed-forward transformation.

        Args:
            x: Floating-point tensor with shape (..., hidden_size).

        Returns:
            Tensor with shape (..., hidden_size).

        Complexity:
            Time: O(N * hidden_size * intermediate_size)
            Space: O(N * intermediate_size)

            N = product of all dimensions preceding the final dimension.
        """

        if not isinstance(x, torch.Tensor):
            raise TypeError("SwiGLU input must be a torch.Tensor.")

        if x.ndim < 1:
            raise ValueError(
                "SwiGLU input must have at least one dimension."
            )

        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected final dimension {self.hidden_size}, "
                f"received {x.shape[-1]}."
            )

        if not x.is_floating_point():
            raise TypeError(
                "SwiGLU input must use a floating-point dtype."
            )

        try:
            gate = F.silu(self.gate_proj(x))
            up = self.up_proj(x)

            hidden = gate * up

            return self.down_proj(hidden)

        except Exception:
            logger.exception(
                "SwiGLU forward pass failed",
                extra={
                    "input_shape": tuple(x.shape),
                    "input_dtype": str(x.dtype),
                    "device": str(x.device),
                },
            )
            raise
