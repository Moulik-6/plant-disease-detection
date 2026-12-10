"""
Lightweight, deterministic Non-Plant Gatekeeper for pre-screening uploaded images
before running the multi-backbone disease classification ensemble.

Uses fast NumPy/PIL HSV color-distribution and texture variance checks to filter
scanned documents, screenshots, blank/flat frames, and clearly non-foliage scenes
while preserving PlantVillage lab photos and heavily lesioned field leaves.
"""

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

DEFAULT_PLANT_GATE_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "analysis_size": 160,
    "hue_min_deg": 35.0,
    "hue_max_deg": 165.0,
    "foliage_min_saturation": 0.15,
    "foliage_min_value": 0.12,
    "exg_min": 0.08,
    "exg_min_saturation": 0.12,
    "exg_min_value": 0.06,
    "achromatic_max_saturation": 0.18,
    "bright_min_value": 0.70,
    "min_foliage_ratio": 0.05,
    "max_bright_achromatic_ratio": 0.85,
    "min_foliage_with_bright_bg": 0.08,
    "max_achromatic_ratio": 0.94,
    "min_color_std": 0.02,
    "flat_foliage_delta": 0.01,
    "max_flat_foliage_ratio": 0.75,
    "min_bright_achromatic_for_flat_ui": 0.45,
}

_REJECTION_MESSAGES: Dict[str, str] = {
    "flat_or_blank_image": (
        "Uploaded image appears blank or uniform without leaf texture. "
        "Please upload a clear, well-lit photo of a single plant leaf."
    ),
    "document_or_achromatic_image": (
        "Uploaded image appears to be a document, screenshot, or neutral scene "
        "rather than a plant leaf. Please upload a clear, well-lit photo of a single plant leaf."
    ),
    "insufficient_foliage": (
        "Uploaded image does not appear to contain plant foliage. "
        "Please upload a clear, well-lit photo of a single plant leaf."
    ),
}


@dataclass(frozen=True)
class PlantGateResult:
    """Result and diagnostic ratios returned by the HSV/ExG non-plant gatekeeper."""

    is_plant: bool
    reason: Optional[str]
    message: Optional[str]
    foliage_ratio: float
    achromatic_ratio: float
    bright_achromatic_ratio: float
    color_std: float
    luma_std: float
    exg_foliage_ratio: float = 0.0

    @property
    def rejection_reason(self) -> Optional[str]:
        return self.reason


def _resolve_gate_config(config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Resolves gatekeeper settings from either the root app config or a plant_gate sub-dict."""
    resolved = dict(DEFAULT_PLANT_GATE_CONFIG)
    if not isinstance(config, Mapping):
        return resolved

    nested = config.get("plant_gate")
    source = nested if isinstance(nested, Mapping) else config
    for key, default_val in DEFAULT_PLANT_GATE_CONFIG.items():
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


def _rgb_to_hsv(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts an (H, W, 3) float32 RGB image in [0, 1] to HSV (H in [0, 360), S/V in [0, 1])."""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    sat = np.zeros_like(cmax, dtype=np.float32)
    nonzero_max = cmax > 1e-6
    sat[nonzero_max] = delta[nonzero_max] / cmax[nonzero_max]

    hue = np.zeros_like(cmax, dtype=np.float32)
    nonzero_delta = delta > 1e-6
    r_mask = nonzero_delta & (cmax == r)
    g_mask = nonzero_delta & (cmax == g)
    b_mask = nonzero_delta & (cmax == b)

    hue[r_mask] = 60.0 * (((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0)
    hue[g_mask] = 60.0 * (((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0)
    hue[b_mask] = 60.0 * (((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0)
    hue = np.mod(hue, 360.0)

    return hue, sat, cmax


def _normalized_excess_green(rgb: np.ndarray) -> np.ndarray:
    """Computes normalized Excess Green (ExG = 2g - r - b) over total RGB intensity."""
    rgb_sum = rgb[..., 0] + rgb[..., 1] + rgb[..., 2]
    safe_sum = np.where(rgb_sum > 1e-6, rgb_sum, 1.0)
    return np.where(
        rgb_sum > 1e-6,
        (2.0 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / safe_sum,
        0.0,
    )


def check_is_plant(
    image: Image.Image,
    config: Optional[Mapping[str, Any]] = None,
) -> PlantGateResult:
    """
    Runs a fast, deterministic HSV + normalized Excess Green (ExG) and variance
    gatekeeper on a PIL Image to reject obvious non-plant images before inference.
    """
    cfg = _resolve_gate_config(config)
    analysis_size = max(16, cfg["analysis_size"])

    normalized = ImageOps.exif_transpose(image)
    if normalized.mode != "RGB":
        normalized = normalized.convert("RGB")
    resized = normalized.resize((analysis_size, analysis_size), Image.Resampling.BILINEAR)

    rgb = np.asarray(resized, dtype=np.float32) / 255.0
    color_std = float(np.max(np.std(rgb, axis=(0, 1))))
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    luma_std = float(np.std(luma))

    hue_deg, sat, val = _rgb_to_hsv(rgb)
    exg = _normalized_excess_green(rgb)

    hsv_foliage_mask = (
        (hue_deg >= cfg["hue_min_deg"])
        & (hue_deg <= cfg["hue_max_deg"])
        & (sat >= cfg["foliage_min_saturation"])
        & (val >= cfg["foliage_min_value"])
    )
    exg_foliage_mask = (
        (exg >= cfg["exg_min"])
        & (sat >= cfg["exg_min_saturation"])
        & (val >= cfg["exg_min_value"])
    )
    foliage_mask = hsv_foliage_mask | exg_foliage_mask

    achromatic_mask = sat <= cfg["achromatic_max_saturation"]
    bright_achromatic_mask = achromatic_mask & (val >= cfg["bright_min_value"])

    foliage_ratio = float(np.mean(foliage_mask))
    exg_foliage_ratio = float(np.mean(exg_foliage_mask))
    achromatic_ratio = float(np.mean(achromatic_mask))
    bright_achromatic_ratio = float(np.mean(bright_achromatic_mask))

    is_document_like = (
        bright_achromatic_ratio > cfg["max_bright_achromatic_ratio"]
        and foliage_ratio < cfg["min_foliage_with_bright_bg"]
    ) or (
        achromatic_ratio > cfg["max_achromatic_ratio"]
        and foliage_ratio < cfg["min_foliage_with_bright_bg"]
    )

    is_flat_green_ui = False
    if (
        not is_document_like
        and bright_achromatic_ratio >= cfg["min_bright_achromatic_for_flat_ui"]
        and foliage_mask.shape[0] >= 3
        and foliage_mask.shape[1] >= 3
    ):
        interior = (
            foliage_mask[1:-1, 1:-1]
            & foliage_mask[:-2, 1:-1]
            & foliage_mask[2:, 1:-1]
            & foliage_mask[1:-1, :-2]
            & foliage_mask[1:-1, 2:]
        )
        if np.any(interior):
            ds = (
                np.abs(sat[1:-1, 1:-1] - sat[:-2, 1:-1])
                + np.abs(sat[1:-1, 1:-1] - sat[2:, 1:-1])
                + np.abs(sat[1:-1, 1:-1] - sat[1:-1, :-2])
                + np.abs(sat[1:-1, 1:-1] - sat[1:-1, 2:])
            )
            dv = (
                np.abs(val[1:-1, 1:-1] - val[:-2, 1:-1])
                + np.abs(val[1:-1, 1:-1] - val[2:, 1:-1])
                + np.abs(val[1:-1, 1:-1] - val[1:-1, :-2])
                + np.abs(val[1:-1, 1:-1] - val[1:-1, 2:])
            )
            delta_tol = float(cfg["flat_foliage_delta"])
            flat_foliage_ratio = float(np.mean((ds[interior] < delta_tol) & (dv[interior] < delta_tol)))
            is_flat_green_ui = flat_foliage_ratio >= float(cfg["max_flat_foliage_ratio"])

    reason: Optional[str] = None
    if color_std < cfg["min_color_std"]:
        reason = "flat_or_blank_image"
    elif is_document_like or is_flat_green_ui:
        reason = "document_or_achromatic_image"
    elif foliage_ratio < cfg["min_foliage_ratio"]:
        reason = "insufficient_foliage"

    return PlantGateResult(
        is_plant=(reason is None),
        reason=reason,
        message=_REJECTION_MESSAGES.get(reason) if reason is not None else None,
        foliage_ratio=round(foliage_ratio, 4),
        achromatic_ratio=round(achromatic_ratio, 4),
        bright_achromatic_ratio=round(bright_achromatic_ratio, 4),
        color_std=round(color_std, 4),
        luma_std=round(luma_std, 4),
        exg_foliage_ratio=round(exg_foliage_ratio, 4),
    )
