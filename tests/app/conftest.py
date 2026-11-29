"""
Pytest fixtures and synthetic model checkpoints for app test suite.
All tests execute on CPU with lightweight random weights without requiring real training runs.
"""

import json
from pathlib import Path
import pytest
from PIL import Image, ImageDraw
import torch

from ml.src.models import build_model
from ml.src.fusion import FusionModel
from ml.src.datasets import load_unified_class_to_idx


@pytest.fixture(scope="session")
def class_to_idx():
    return load_unified_class_to_idx()


@pytest.fixture(scope="session")
def synthetic_checkpoints_dir(tmp_path_factory, class_to_idx):
    """Creates synthetic CPU checkpoints for ResNet50 and Fusion models."""
    d = tmp_path_factory.mktemp("synthetic_models")

    # 1. ResNet50 Checkpoint
    resnet = build_model({"model": {"architecture": "resnet50"}}, num_classes=38, pretrained=False)
    resnet_path = d / "resnet50_best.pth"
    torch.save({
        "model_state": resnet.state_dict(),
        "state_dict": resnet.state_dict(),
        "architecture": "resnet50",
        "class_to_idx": class_to_idx,
        "config": {"model": {"architecture": "resnet50"}},
    }, str(resnet_path))

    # 2. EfficientNetV2-S Checkpoint (for light mode & ensemble tests)
    effnet = build_model({"model": {"architecture": "efficientnet_v2_s"}}, num_classes=38, pretrained=False)
    effnet_path = d / "effnet_best.pth"
    torch.save({
        "model_state": effnet.state_dict(),
        "state_dict": effnet.state_dict(),
        "architecture": "efficientnet_v2_s",
        "class_to_idx": class_to_idx,
        "config": {"model": {"architecture": "efficientnet_v2_s"}},
    }, str(effnet_path))

    # 3. Fusion Checkpoint
    fusion = FusionModel(num_classes=38, mode="concat", pretrained=False)
    fusion_path = d / "fusion_best.pth"
    torch.save({
        "model_state": fusion.state_dict(),
        "state_dict": fusion.state_dict(),
        "architecture": "fusion_concat",
        "class_to_idx": class_to_idx,
        "config": {"model": {"architecture": "fusion_concat", "mode": "concat"}},
    }, str(fusion_path))

    # 4. Calibration JSON (matching calibrate.py operating points)
    calib_path = d / "calibration.json"
    with open(calib_path, "w", encoding="utf-8") as f:
        json.dump({
            "temperature": 0.9078,
            "operating_points": {
                "youden_j": {"threshold": 0.6782},
                "keep_90_known": {"threshold": 0.4290},
                "acc_90_max_cov": {"threshold": 0.8248},
            }
        }, f)

    return {
        "dir": d,
        "resnet_path": str(resnet_path),
        "effnet_path": str(effnet_path),
        "fusion_path": str(fusion_path),
        "calib_path": str(calib_path),
    }


def _make_textured_leaf_image(size=(128, 128), bg_color=(122, 122, 118)) -> Image.Image:
    """Creates a synthetic PlantVillage-like textured leaf image for API integration tests."""
    w, h = size
    img = Image.new("RGB", size, color=bg_color)
    draw = ImageDraw.Draw(img)
    # Leaf blade (green) + chlorotic margin shading + lighter midrib/veins
    draw.ellipse([int(w * 0.2), int(h * 0.14), int(w * 0.8), int(h * 0.86)], fill=(42, 138, 44))
    draw.ellipse([int(w * 0.28), int(h * 0.24), int(w * 0.72), int(h * 0.78)], fill=(68, 156, 52))
    draw.line([(int(w * 0.5), int(h * 0.18)), (int(w * 0.5), int(h * 0.84))], fill=(142, 178, 66), width=max(2, w // 40))
    for dy in (0.35, 0.50, 0.65):
        y = int(h * dy)
        draw.line([(int(w * 0.5), y), (int(w * 0.72), y - int(h * 0.08))], fill=(125, 168, 60), width=max(1, w // 64))
        draw.line([(int(w * 0.5), y), (int(w * 0.28), y - int(h * 0.08))], fill=(125, 168, 60), width=max(1, w // 64))
    return img


@pytest.fixture
def sample_leaf_bytes():
    """Generates in-memory JPEG bytes of a realistic textured green leaf on a neutral background."""
    import io
    img = _make_textured_leaf_image((128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def sample_png_bytes():
    """Generates in-memory PNG bytes of a textured green leaf for testing."""
    import io
    img = _make_textured_leaf_image((64, 64))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
