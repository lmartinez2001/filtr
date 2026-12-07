"""Optional FLOPs and parameter count auditing via fvcore."""

from __future__ import annotations

import logging
from typing import Optional, Tuple, Union

import torch
from torch import Tensor

try:
    from fvcore.nn import FlopCountAnalysis
except ImportError:
    FlopCountAnalysis = None

logger = logging.getLogger(__name__)


def _format_metric(value: float, unit: str) -> str:
    for threshold, prefix in ((1e9, "G"), (1e6, "M"), (1e3, "K")):
        if value > threshold:
            return f"{value / threshold:.2f} {prefix}{unit}"
    return f"{value} {unit}"


def audit_model_complexity(
    model: torch.nn.Module,
    inputs: Union[Tensor, Tuple[Tensor, ...]],
) -> Tuple[Optional[int], int]:
    """Log total/trainable parameter counts and (when fvcore is installed) 2*MACs FLOPs."""
    params_total = sum(p.numel() for p in model.parameters())
    params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    input_shape = tuple(inputs[0].shape) if isinstance(inputs, tuple) else tuple(inputs.shape)

    logger.info("--- Model Complexity Audit ---")
    logger.info("Input Shape:      %s", input_shape)
    total_flops: Optional[int] = None

    if FlopCountAnalysis is None:
        logger.warning("fvcore is not installed; skipping FLOPs computation.")
    else:
        model.eval()
        mac_count = FlopCountAnalysis(model, inputs).total()
        total_flops = mac_count * 2
        logger.info("Total MACs:       %s", _format_metric(mac_count, "MACs"))
        logger.info("Total FLOPs:      %s (2*MACs)", _format_metric(total_flops, "FLOPs"))

    logger.info("Params (Total):   %s", _format_metric(params_total, "Params"))
    logger.info("Params (Train):   %s", _format_metric(params_trainable, "Params"))
    logger.info("%s", "-" * 30)
    return total_flops, params_trainable
