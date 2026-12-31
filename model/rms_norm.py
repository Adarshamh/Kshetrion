
"""
Kshetrion RMSNorm.

Implements Root Mean Square Normalization with precision-aware
calculations and learnable scaling weights.
"""

import logging
import math

import torch
import torch.nn as nn


logger = logging.getLogger(__name__)


class RMSNorm(nn.Module):
    """
    Root Mean Square Normalization.

    Calculation policy:
        - FP16/BF16 inputs: calculate in FP32.
        - FP32 inputs: calculate in FP32.
        - FP64 inputs: calculate in FP64.

    The learnable weight follows the module's parameter dtype.
    It is converted to the calculation dtype during forward.

    Args:
        hidden_size: Number of features in the final dimension.
        eps: Small positive constant for numerical stability.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool):
            raise TypeError("hidden_size must be an integer.")

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if not isinstance(eps, (int, float)) or isinstance(eps, bool):
            raise TypeError("eps must be a numeric value.")

        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive.")

        self.hidden_size = hidden_size
        self.eps = float(eps)

        self.weight = nn.Parameter(torch.ones(hidden_size))

        logger.debug(
            "Initialized RMSNorm: hidden_size=%d, eps=%g",
            self.hidden_size,
            self.eps,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize the final dimension of the input tensor.

        Args:
            x: Input tensor with shape (..., hidden_size).

        Returns:
            Normalized tensor with the same shape and dtype as x.

        Complexity:
            Time: O(N * H), where N is the number of vectors
                  and H is hidden_size.
            Space: O(N * H) for intermediate tensor operations.
        """

        try:
            if not isinstance(x, torch.Tensor):
                raise TypeError("RMSNorm input must be a torch.Tensor.")

            if x.ndim == 0:
                raise ValueError("RMSNorm input must have at least one dimension.")

            if x.shape[-1] != self.hidden_size:
                raise ValueError(
                    f"Expected final dimension {self.hidden_size}, "
                    f"received {x.shape[-1]}."
                )

            if not x.is_floating_point():
                raise TypeError("RMSNorm input must have a floating-point dtype.")

            if x.device != self.weight.device:
                raise ValueError(
                    f"Input device {x.device} does not match "
                    f"weight device {self.weight.device}."
                )

            # Preserve FP64 calculations; use FP32 for lower precision.
            calculation_dtype = (
                torch.float64
                if x.dtype == torch.float64
                else torch.float32
            )

            x_calc = x.to(dtype=calculation_dtype)

            variance = torch.mean(
                x_calc * x_calc,
                dim=-1,
                keepdim=True,
            )

            inverse_rms = torch.rsqrt(variance + self.eps)

            normalized = x_calc * inverse_rms

            weight = self.weight.to(dtype=calculation_dtype)

            output = normalized * weight

            return output.to(dtype=x.dtype)

        except Exception:
            logger.exception(
                "RMSNorm forward failed: input_shape=%s, input_dtype=%s",
                getattr(x, "shape", None),
                getattr(x, "dtype", None),
            )
            raise
