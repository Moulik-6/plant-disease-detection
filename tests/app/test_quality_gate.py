"""
Unit tests for Stage 1 photo quality gatekeeper (app/quality_gate.py).
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.quality_gate import QualityGateResult, check_image_quality
from tests.app.conftest import _make_textured_leaf_image
from tests.app.test_api import _make_leaf_image, _make_scanned_document_image


def test_quality_gate_passes_synthetic_leaf_fixtures():
    """All existing synthetic test leaf fixtures pass default quality thresholds."""
    fixtures = [
        _make_textured_leaf_image((128, 128)),
        _make_textured_leaf_image((64, 64)),
        _make_leaf_image((160, 160), bg_color=(145, 145, 145), lesioned=False),
        _make_leaf_image((160, 160), bg_color=(62, 48, 38), lesioned=True),
        _make_leaf_image((64, 64)),
        _make_scanned_document_image(),
    ]
    for img in fixtures:
        res = check_image_quality(img)
        assert isinstance(res, QualityGateResult)
        assert res.passed is True
        assert res.reason is None
        assert res.message is None
        assert res.retake_tip is None
        assert res.blur_score >= 3.0


def test_quality_gate_rejects_too_dark_image():
    """Very dark / underexposed frames fail with image_too_dark and retake guidance."""
    dark = Image.new("RGB", (160, 160), color=(12, 14, 12))
    draw = ImageDraw.Draw(dark)
    draw.rectangle([20, 20, 60, 60], fill=(22, 24, 22))
    res = check_image_quality(dark)

    assert res.passed is False
    assert res.reason == "image_too_dark"
    assert res.message and "dark" in res.message.lower()
    assert res.retake_tip and "light" in res.retake_tip.lower()
    assert res.mean_brightness < 35.0
    assert res.underexposed_ratio >= 0.70


def test_quality_gate_rejects_overexposed_image():
    """Washed-out / glare-clipped images fail with image_overexposed and retake guidance."""
    bright = Image.new("RGB", (160, 160), color=(252, 253, 252))
    draw = ImageDraw.Draw(bright)
    draw.rectangle([40, 40, 120, 120], fill=(248, 250, 248))
    res = check_image_quality(bright)

    assert res.passed is False
    assert res.reason == "image_overexposed"
    assert res.message and "overexposed" in res.message.lower()
    assert res.retake_tip and "glare" in res.retake_tip.lower()
    assert res.mean_brightness > 242.0


def test_quality_gate_rejects_overexposed_ratio_even_with_moderate_mean():
    """Images with >60% clipped white pixels fail even if dark bands pull mean down."""
    arr = np.full((160, 160, 3), 253, dtype=np.uint8)
    arr[:48, :, :] = 40  # 30% dark border, 70% clipped white -> mean ~ 189
    img = Image.fromarray(arr, mode="RGB")
    res = check_image_quality(img)

    assert res.passed is False
    assert res.reason == "image_overexposed"
    assert res.overexposed_ratio > 0.60


def test_quality_gate_rejects_blurry_leaf_photo():
    """Heavily out-of-focus leaf photos fail with image_too_blurry and focus tip."""
    sharp_leaf = _make_textured_leaf_image((160, 160))
    blurry_leaf = sharp_leaf.filter(ImageFilter.GaussianBlur(radius=8))
    res = check_image_quality(blurry_leaf)

    assert res.passed is False
    assert res.reason == "image_too_blurry"
    assert res.message and "blurry" in res.message.lower()
    assert res.retake_tip and "focus" in res.retake_tip.lower()
    assert res.blur_score < 3.0


def test_quality_gate_handles_non_rgb_and_nested_config():
    """Handles grayscale/RGBA inputs and nested quality_gate configuration dicts."""
    gray_leaf = _make_textured_leaf_image((128, 128)).convert("L")
    res_gray = check_image_quality(gray_leaf)
    assert res_gray.passed is True

    strict_cfg = {"quality_gate": {"min_blur_score": 5000.0}}
    res_strict = check_image_quality(_make_textured_leaf_image((128, 128)), config=strict_cfg)
    assert res_strict.passed is False
    assert res_strict.reason == "image_too_blurry"
