
"""
Kshetrion SwiGLU Feed-Forward Network.

Implements a gated feed-forward network using:
    SwiGLU(x) = Down(SiLU(Gate(x)) * Up(x))

Features:
- Separate gate and up projections.
- SiLU activation.
- Configurable intermediate dimension.
- Optional linear biases.
- Structured error logging.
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
        hidden_size:
            Input and output feature dimension.

        intermediate_size:
            Internal feed-forward dimension.

        bias:
            Whether linear projections use bias.

    Complexity:
        Time:
            O(B * T * H * I)

        Space:
            O(B * T * I)

        Where:
            B = batch size
            T = sequence length
            H = hidden size
            I = intermediate size
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
    ) -> None:
        super().__init__()

        dimensions = {
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
        }

        for name, value in dimensions.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")

            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )

        self.up_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )

        self.down_proj = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=bias,
        )

        logger.debug(
            "Initialized SwiGLU: hidden_size=%d, intermediate_size=%d, "
            "bias=%s",
            hidden_size,
            intermediate_size,
            bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the SwiGLU transformation.

        Args:
            x:
                Input tensor shaped (..., hidden_size).

        Returns:
            Output tensor with the same shape as x.

        Complexity:
            Time: O(N * H * I)
            Space: O(N * I)

            N represents the product of all leading dimensions.
        """

        try:
            if not isinstance(x, torch.Tensor):
                raise TypeError(
                    "SwiGLU input must be a torch.Tensor."
                )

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
                    "SwiGLU input must have a floating-point dtype."
                )

            if x.device != self.gate_proj.weight.device:
                raise ValueError(
                    "Input and SwiGLU parameters must use the same device."
                )

            # Gated activation.
            gate = self.gate_proj(x)
            up = self.up_proj(x)

            activated_gate = F.silu(gate)

            # Element-wise gated multiplication.
            hidden = activated_gate * up

            # Project back to model hidden dimension.
            output = self.down_proj(hidden)

            return output

        except Exception:
            logger.exception(
                "SwiGLU forward failed: input_shape=%s, input_dtype=%s",
                getattr(x, "shape", None),
                getattr(x, "dtype", None),
            )
            raise
