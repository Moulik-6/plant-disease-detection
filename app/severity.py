"""
Heuristic Leaf Disease Severity Estimator (Stage 3) for AgriScan.

Estimates relative affected leaf area from HSV/ExG foliage and chlorotic/necrotic
symptom masks, optionally blended with a Grad-CAM saliency heatmap when available.
Reported percentages and tiers are screening proxies rather than pixel-annotated
ground-truth segmentation.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

from app.plant_gate import _normalized_excess_green, _rgb_to_hsv
from app.segmentation import preview

_ANALYSIS_SIZE = 160
_PROXY_NOTE = (
    "Heuristic severity estimated from leaf color/lesion proxy"
    " rather than pixel-segmented ground truth; confirm symptom spread in person."
)
_GRADCAM_PROXY_NOTE = (
    "Heuristic severity estimated from leaf color/lesion and Grad-CAM attention proxy"
    " rather than pixel-segmented ground truth; confirm symptom spread in person."
)


@dataclass(frozen=True)
class SeverityResult:
    """Heuristic leaf disease severity estimate returned after classification."""

    tier: str  # "healthy" | "mild" | "moderate" | "severe" | "unknown"
    affected_area_pct: Optional[float]
    method: str
    note: str
    experimental: Optional[dict] = None


def _fill_leaf_interior(green_mask: np.ndarray) -> np.ndarray:
    """
    Approximates the full leaf blade from green/chlorotic foliage pixels by filling
    interior lesions enclosed between foliage edges horizontally and vertically.
    """
    if not np.any(green_mask):
        return green_mask

    left_seen = np.maximum.accumulate(green_mask, axis=1)
    right_seen = np.maximum.accumulate(green_mask[:, ::-1], axis=1)[:, ::-1]
    horiz_span = left_seen & right_seen

    top_seen = np.maximum.accumulate(green_mask, axis=0)
    bottom_seen = np.maximum.accumulate(green_mask[::-1, :], axis=0)[::-1, :]
    vert_span = top_seen & bottom_seen

    return green_mask | (horiz_span & vert_span)


def _resize_heatmap(gradcam_heatmap: np.ndarray, size: int) -> Optional[np.ndarray]:
    """Normalizes and resizes a 2D Grad-CAM heatmap to (size, size) in [0, 1]."""
    cam = np.asarray(gradcam_heatmap, dtype=np.float32)
    if cam.ndim == 3:
        cam = cam.squeeze()
    if cam.ndim != 2 or cam.size == 0:
        return None

    cam_min = float(np.min(cam))
    cam_max = float(np.max(cam))
    if not np.isfinite(cam_min) or not np.isfinite(cam_max) or (cam_max - cam_min) < 1e-6:
        return None

    norm_cam = (cam - cam_min) / (cam_max - cam_min)
    if norm_cam.shape != (size, size):
        cam_img = Image.fromarray((norm_cam * 255.0).astype(np.uint8), mode="L")
        cam_resized = cam_img.resize((size, size), Image.Resampling.BILINEAR)
        norm_cam = np.asarray(cam_resized, dtype=np.float32) / 255.0
    return np.clip(norm_cam, 0.0, 1.0)


def _pct_to_tier(affected_pct: float) -> str:
    if affected_pct < 15.0:
        return "mild"
    if affected_pct <= 40.0:
        return "moderate"
    return "severe"


def color_masks(rgb: np.ndarray):
    hue_deg, sat, val = _rgb_to_hsv(rgb)
    exg = _normalized_excess_green(rgb)

    # Healthy-to-olive green foliage mask
    green_foliage = (
        (hue_deg >= 58.0) & (hue_deg <= 165.0) & (sat >= 0.15) & (val >= 0.12)
    ) | ((exg >= 0.08) & (sat >= 0.12) & (val >= 0.06))

    # Yellow/chlorotic foliage margin often remains along diseased leaf edges
    chlorotic_foliage = (
        (hue_deg >= 32.0) & (hue_deg < 58.0) & (sat >= 0.18) & (val >= 0.14)
    )

    foliage_seed = green_foliage | chlorotic_foliage
    if not np.any(foliage_seed):
        # Fallback if a severely lesioned leaf has minimal remaining green/olive pixels
        foliage_seed = (sat >= 0.18) & (val >= 0.10) & (val <= 0.90)

    leaf_mask = _fill_leaf_interior(foliage_seed)
    # Symptom pixels inside the leaf blade: chlorosis, rust/brown necrosis, dark lesions,
    # or pale/powdery mildew spots with reduced greenness.
    chlorotic_symptom = (hue_deg >= 20.0) & (hue_deg < 60.0) & (sat >= 0.18) & (val >= 0.15) & (exg < 0.08)
    brown_necrotic = (
        ((hue_deg < 42.0) | (hue_deg >= 330.0))
        & (sat >= 0.15)
        & (val >= 0.08)
        & (val <= 0.78)
        & (exg < 0.06)
    )
    dark_necrotic = (val < 0.20) & (exg < 0.06)
    powdery_pale = (sat < 0.18) & (val >= 0.65) & (exg < 0.05)

    lesion_mask = leaf_mask & (chlorotic_symptom | brown_necrotic | dark_necrotic | powdery_pale) & (~green_foliage)
    return leaf_mask, lesion_mask


def estimate_severity(
    image: Image.Image,
    predicted_class: str,
    healthy: bool,
    status: str,
    gradcam_heatmap: Optional[np.ndarray] = None,
) -> SeverityResult:
    """
    Estimates relative leaf symptom coverage for a classified image.

    Returns `tier="unknown"` when the scan was rejected or unrecognized, `tier="healthy"`
    for healthy predictions, or `"mild"` / `"moderate"` / `"severe"` for diseased predictions.
    """
    if status in ("not_a_plant", "poor_quality", "not_recognised"):
        return SeverityResult(
            tier="unknown",
            affected_area_pct=None,
            method="none",
            note="Severity unavailable because the image could not be reliably diagnosed.",
        )

    if healthy:
        return SeverityResult(
            tier="healthy",
            affected_area_pct=0.0,
            method="classification_healthy",
            note="Prediction indicates healthy foliage with no active disease severity tier.",
        )

    normalized = ImageOps.exif_transpose(image)
    if normalized.mode != "RGB":
        normalized = normalized.convert("RGB")
    resized = normalized.resize((_ANALYSIS_SIZE, _ANALYSIS_SIZE), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32) / 255.0

    leaf_mask, lesion_mask = color_masks(rgb)
    leaf_pixels = int(np.sum(leaf_mask))
    if leaf_pixels == 0:
        return SeverityResult(
            tier="unknown",
            affected_area_pct=None,
            method="hsv_foliage_proxy",
            note="Could not isolate sufficient leaf area to estimate disease severity.",
        )

    color_lesion_pct = 100.0 * float(np.sum(lesion_mask)) / float(leaf_pixels)

    cam_norm = _resize_heatmap(gradcam_heatmap, _ANALYSIS_SIZE) if gradcam_heatmap is not None else None
    if cam_norm is not None:
        # Cross-check with Grad-CAM high-saliency focus inside the leaf region
        cam_focus_pct = 100.0 * float(np.mean(cam_norm[leaf_mask] >= 0.50))
        affected_pct = 0.70 * color_lesion_pct + 0.30 * cam_focus_pct
        method = "hsv_gradcam_proxy"
        note = _GRADCAM_PROXY_NOTE
    else:
        affected_pct = color_lesion_pct
        method = "hsv_foliage_proxy"
        note = _PROXY_NOTE

    affected_pct = round(max(0.0, min(100.0, affected_pct)), 1)
    tier = _pct_to_tier(affected_pct)
    return SeverityResult(
        tier=tier,
        affected_area_pct=affected_pct,
        method=method,
        note=note,
        experimental=preview(rgb, leaf_mask, color_lesion_pct),
    )
