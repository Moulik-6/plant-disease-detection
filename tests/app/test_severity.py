"""
Unit tests for Stage 3 heuristic leaf severity estimator (app/severity.py).
"""

import numpy as np
from PIL import Image, ImageDraw

from app.severity import SeverityResult, estimate_severity


def _make_leaf_with_lesion_fraction(lesion_fraction: float, bg_color=(140, 140, 140)) -> Image.Image:
    """Builds a 160x160 leaf image with a controlled brown/chlorotic lesion fraction."""
    img = Image.new("RGB", (160, 160), color=bg_color)
    draw = ImageDraw.Draw(img)
    # Leaf box: 100x120 = 12,000 px
    x0, y0, x1, y1 = 30, 20, 130, 140
    draw.rectangle([x0, y0, x1, y1], fill=(45, 145, 48))

    if lesion_fraction > 0.0:
        lesion_h = max(1, min(116, int(round(120 * lesion_fraction))))
        draw.rectangle([x0 + 4, y0 + 2, x1 - 4, y0 + 2 + lesion_h], fill=(115, 74, 38))
    return img


def test_severity_returns_unknown_for_rejected_or_unrecognized_statuses():
    leaf = _make_leaf_with_lesion_fraction(0.25)
    for bad_status in ("not_a_plant", "poor_quality", "not_recognised"):
        res = estimate_severity(
            image=leaf,
            predicted_class="Tomato___Early_blight",
            healthy=False,
            status=bad_status,
        )
        assert isinstance(res, SeverityResult)
        assert res.tier == "unknown"
        assert res.affected_area_pct is None


def test_severity_returns_healthy_for_healthy_predictions():
    leaf = _make_leaf_with_lesion_fraction(0.0)
    res = estimate_severity(
        image=leaf,
        predicted_class="Tomato___healthy",
        healthy=True,
        status="confident",
    )
    assert res.tier == "healthy"
    assert res.affected_area_pct == 0.0


def test_severity_maps_mild_moderate_severe_tiers():
    mild_leaf = _make_leaf_with_lesion_fraction(0.08)
    mild_res = estimate_severity(mild_leaf, "Tomato___Early_blight", False, "confident")
    assert mild_res.tier == "mild"
    assert mild_res.affected_area_pct is not None and mild_res.affected_area_pct < 15.0
    assert mild_res.method == "hsv_foliage_proxy"
    assert "proxy" in mild_res.note.lower()

    mod_leaf = _make_leaf_with_lesion_fraction(0.28)
    mod_res = estimate_severity(mod_leaf, "Tomato___Early_blight", False, "uncertain")
    assert mod_res.tier == "moderate"
    assert 15.0 <= mod_res.affected_area_pct <= 40.0

    sev_leaf = _make_leaf_with_lesion_fraction(0.65)
    sev_res = estimate_severity(sev_leaf, "Tomato___Late_blight", False, "confident")
    assert sev_res.tier == "severe"
    assert sev_res.affected_area_pct > 40.0


def test_severity_ignores_surrounding_brown_soil_background():
    """Brown soil surrounding a green leaf blade must not inflate severity to severe."""
    green_leaf_on_soil = _make_leaf_with_lesion_fraction(0.0, bg_color=(68, 50, 38))
    res = estimate_severity(green_leaf_on_soil, "Tomato___Early_blight", False, "confident")
    assert res.tier == "mild"
    assert res.affected_area_pct is not None and res.affected_area_pct < 15.0


def test_severity_blends_gradcam_heatmap_when_provided():
    """Providing a non-constant Grad-CAM heatmap switches method to hsv_gradcam_proxy."""
    leaf = _make_leaf_with_lesion_fraction(0.10)
    cam = np.zeros((224, 224), dtype=np.float32)
    cam[30:190, 40:180] = 0.95

    res = estimate_severity(
        image=leaf,
        predicted_class="Tomato___Early_blight",
        healthy=False,
        status="confident",
        gradcam_heatmap=cam,
    )
    assert res.method == "hsv_gradcam_proxy"
    assert "grad-cam" in res.note.lower()
    assert res.affected_area_pct is not None and res.affected_area_pct > 15.0

    # Constant degenerate heatmap falls back gracefully to hsv_foliage_proxy
    flat_cam = np.ones((224, 224), dtype=np.float32)
    res_flat = estimate_severity(
        image=leaf,
        predicted_class="Tomato___Early_blight",
        healthy=False,
        status="confident",
        gradcam_heatmap=flat_cam,
    )
    assert res_flat.method == "hsv_foliage_proxy"
