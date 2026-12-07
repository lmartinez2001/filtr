from __future__ import annotations

import logging
from typing import Optional, Tuple

try:
    from fvcore.nn import FlopCountAnalysis
except ImportError:
    FlopCountAnalysis = None

logger = logging.getLogger(__name__)


def _format_metric(value: float, unit: str) -> str:
    if value > 1e9:
        return f"{value / 1e9:.2f} G{unit}"
    if value > 1e6:
        return f"{value / 1e6:.2f} M{unit}"
    if value > 1e3:
        return f"{value / 1e3:.2f} K{unit}"
    return f"{value} {unit}"


def _log_complexity(
    model,
    inputs,
    input_shape: tuple,
    header: str,
) -> Tuple[Optional[int], int]:
    params_total = sum(p.numel() for p in model.parameters())
    params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if FlopCountAnalysis is None:
        logger.warning(
            "fvcore is not installed; skipping FLOPs computation. "
            "Install fvcore (`pip install fvcore`) to enable FLOPs auditing."
        )
        logger.info("%s", header)
        logger.info("Input Shape:      %s", input_shape)
        logger.info("Params (Total):   %s", _format_metric(params_total, "Params"))
        logger.info("Params (Train):   %s", _format_metric(params_trainable, "Params"))
        logger.info("%s", "-" * 30)
        return None, params_trainable

    model.eval()
    flops_analyzer = FlopCountAnalysis(model, inputs)
    mac_count = flops_analyzer.total()
    total_flops = mac_count * 2

    logger.info("%s", header)
    logger.info("Input Shape:      %s", input_shape)
    logger.info("Total MACs:       %s", _format_metric(mac_count, "MACs"))
    logger.info("Total FLOPs:      %s (Standard: 2*MACs)", _format_metric(total_flops, "FLOPs"))
    logger.info("Params (Total):   %s", _format_metric(params_total, "Params"))
    logger.info("Params (Train):   %s", _format_metric(params_trainable, "Params"))
    logger.info("%s", "-" * 30)
    return total_flops, params_trainable


def get_model_complexity_info(model, tokens, pos):
    return _log_complexity(
        model=model,
        inputs=(tokens, pos),
        input_shape=tuple(tokens.shape),
        header="--- Model Complexity Audit ---",
    )


def get_e2e_model_complexity_info(model, inputs):
    return _log_complexity(
        model=model,
        inputs=inputs,
        input_shape=tuple(inputs.shape),
        header="--- Model Complexity Audit (End-to-End) ---",
    )
