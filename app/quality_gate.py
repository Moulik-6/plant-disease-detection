"""
Lightweight, deterministic Image Quality Gatekeeper (Stage 1) for AgriScan.

Pre-screens uploaded photos before plant-gate and disease inference to catch
underexposed/dark, overexposed/washed-out, and out-of-focus/blurry images with
actionable, farmer-friendly retake guidance.
"""

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np
from PIL import Image, ImageOps

DEFAULT_QUALITY_GATE_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "analysis_size": 160,
    "min_mean_brightness": 35.0,
    "max_mean_brightness": 242.0,
    "underexposed_pixel_max": 20.0,
    "overexposed_pixel_min": 250.0,
    "max_underexposed_ratio": 0.70,
    "max_overexposed_ratio": 0.60,
    "min_blur_score": 3.0,
}

_REJECTION_COPY: Dict[str, Dict[str, str]] = {
    "image_too_dark": {
        "message": (
            "Uploaded photo is too dark to clearly inspect leaf symptoms."
        ),
        "retake_tip": (
            "Move the leaf into brighter indirect daylight or shade-free outdoor light "
            "and retake the photo without casting a shadow over the leaf."
        ),
    },
    "image_overexposed": {
        "message": (
            "Uploaded photo is overexposed or washed out by harsh glare."
        ),
        "retake_tip": (
            "Step out of direct harsh sunlight, avoid camera flash, and hold the leaf "
            "at a slight angle to prevent bright glare before retaking."
        ),
    },
    "image_too_blurry": {
        "message": (
            "Uploaded photo appears out of focus or blurry, hiding fine disease spots."
        ),
        "retake_tip": (
            "Hold the phone steady 15-30 cm from the leaf, tap the leaf on screen to "
            "focus, and wait until the veins and spots look sharp before capturing."
        ),
    },
}


@dataclass(frozen=True)
class QualityGateResult:
    """Result and diagnostic metrics returned by the pre-inference quality gate."""

    passed: bool
    reason: Optional[str]
    message: Optional[str]
    retake_tip: Optional[str]
    blur_score: float
    mean_brightness: float
    overexposed_ratio: float
    underexposed_ratio: float


def _resolve_quality_config(config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Resolves quality_gate settings from either root app config or a quality_gate sub-dict."""
    resolved = dict(DEFAULT_QUALITY_GATE_CONFIG)
    if not isinstance(config, Mapping):
        return resolved

    nested = config.get("quality_gate")
    source = nested if isinstance(nested, Mapping) else config
    for key, default_val in DEFAULT_QUALITY_GATE_CONFIG.items():
        if key in source and source[key] is not None:
            if isinstance(default_val, bool):
                resolved[key] = bool(source[key])
            elif isinstance(default_val, int):
                resolved[key] = int(source[key])
            elif isinstance(default_val, float):
                resolved[key] = float(source[key])
            else:
                resolved[key] = source[key]
    return resolved


def _laplacian_variance(luma: np.ndarray) -> float:
    """Computes variance of the 4-neighbor discrete Laplacian over [0, 255] luma."""
    if luma.shape[0] < 3 or luma.shape[1] < 3:
        return 0.0
    lap = (
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - 4.0 * luma[1:-1, 1:-1]
    )
    return float(np.var(lap))


def check_image_quality(
    image: Image.Image,
    config: Optional[Mapping[str, Any]] = None,
) -> QualityGateResult:
    """
    Checks brightness, exposure clipping, and focus sharpness on a PIL Image
    prior to foliage detection and disease classification.
    """
    cfg = _resolve_quality_config(config)
    analysis_size = max(16, cfg["analysis_size"])

    normalized = ImageOps.exif_transpose(image)
    if normalized.mode != "RGB":
        normalized = normalized.convert("RGB")
    resized = normalized.resize((analysis_size, analysis_size), Image.Resampling.BILINEAR)

    rgb = np.asarray(resized, dtype=np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    mean_brightness = float(np.mean(luma))
    underexposed_ratio = float(np.mean(luma <= cfg["underexposed_pixel_max"]))
    overexposed_ratio = float(np.mean(luma >= cfg["overexposed_pixel_min"]))
    blur_score = _laplacian_variance(luma)

    reason: Optional[str] = None
    if (
        mean_brightness < cfg["min_mean_brightness"]
        or underexposed_ratio > cfg["max_underexposed_ratio"]
    ):
        reason = "image_too_dark"
    elif (
        mean_brightness > cfg["max_mean_brightness"]
        or overexposed_ratio > cfg["max_overexposed_ratio"]
    ):
        reason = "image_overexposed"
    elif blur_score < cfg["min_blur_score"]:
        reason = "image_too_blurry"

    copy = _REJECTION_COPY.get(reason, {}) if reason is not None else {}
    return QualityGateResult(
        passed=(reason is None),
        reason=reason,
        message=copy.get("message"),
        retake_tip=copy.get("retake_tip"),
        blur_score=round(blur_score, 4),
        mean_brightness=round(mean_brightness, 4),
        overexposed_ratio=round(overexposed_ratio, 4),
        underexposed_ratio=round(underexposed_ratio, 4),
    )
