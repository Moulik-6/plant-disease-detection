"""Integration tests for AgriScan v3 102-class ONNX serving (pure ONNX, no PyTorch runtime)."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from starlette.testclient import TestClient

from app.main import create_app
from app.settings import DEFAULT_CONFIG_PATH, load_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_ONNX_DIR = REPO_ROOT / "runs" / "onnx_3fam_v3"
V3_REQUIRED = (
    V3_ONNX_DIR / "effnetv2_s_fp32.onnx",
    V3_ONNX_DIR / "dinov2_vitb14_int8.onnx",
    V3_ONNX_DIR / "bioclip2_vitl14_int8.onnx",
    V3_ONNX_DIR / "class_map.json",
)


def _has_v3_bundle() -> bool:
    return all(p.is_file() for p in V3_REQUIRED)


def test_v3_config_defaults_load_without_env(monkeypatch):
    """Default app/config.yaml loads v3 ONNX settings cleanly."""
    for key in (
        "APP_MODE",
        "APP_BACKEND",
        "APP_ONNX_DIR",
        "APP_ONNX_MODELS",
        "APP_CHECKPOINTS",
        "APP_CALIBRATION",
        "APP_WEIGHTS",
    ):
        monkeypatch.delenv(key, raising=False)

    s = load_settings(DEFAULT_CONFIG_PATH)
    assert s.backend == "onnx"
    assert s.ensemble_fusion == "geometric"
    assert s.preprocess_mode == "crop"
    assert s.ood_method == "neg_entropy"
    assert s.ood_neg_entropy_threshold == pytest.approx(-2.179649)
    assert s.ort_allow_spinning is False
    assert s.ort_intra_op_num_threads == 4
    assert s.ort_inter_op_num_threads == 1
    assert len(s.active_onnx_models) == 3


@pytest.mark.skipif(not _has_v3_bundle(), reason="runs/onnx_3fam_v3 deploy bundle not present locally")
def test_v3_onnx_bundle_health_classes_predict_ood_and_gradcam_fallback(tmp_path, monkeypatch):
    """End-to-end FastAPI test against runs/onnx_3fam_v3/ without importing PyTorch."""
    for key in (
        "APP_MODE",
        "APP_BACKEND",
        "APP_ONNX_DIR",
        "APP_ONNX_MODELS",
        "APP_CHECKPOINTS",
        "APP_CALIBRATION",
        "APP_WEIGHTS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("APP_DB", str(tmp_path / "v3_smoke.db"))

    cm = json.loads((V3_ONNX_DIR / "class_map.json").read_text(encoding="utf-8"))["class_to_idx"]
    assert len(cm) == 102

    app = create_app()
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        hj = h.json()
        assert hj["backend"] == "onnx"
        assert hj["models_loaded"] == 3
        assert hj["model_names"] == [
            "efficientnet_v2_s",
            "vit_base_patch14_dinov2",
            "bioclip2_vit_l14",
        ]
        assert hj["calibration"]["ood_method"] == "neg_entropy"
        assert hj["calibration"]["ood_threshold"] == pytest.approx(-2.179649)

        c = client.get("/classes")
        assert c.status_code == 200
        classes = c.json()
        assert len(classes) == 102
        crops = {item["crop"] for item in classes}
        assert len(crops) == 27
        assert {"Cotton", "Mango", "Rice", "Sugarcane", "Wheat"}.issubset(crops)

        # Synthetic green noisy OOD frame passes plant_gate and triggers neg_entropy OOD gate
        rng = np.random.default_rng(7)
        arr = np.zeros((256, 256, 3), dtype=np.uint8)
        arr[..., 0] = rng.integers(20, 90, (256, 256))
        arr[..., 1] = rng.integers(100, 180, (256, 256))
        arr[..., 2] = rng.integers(20, 90, (256, 256))
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        r_ood = client.post(
            "/predict",
            files={"image": ("ood.png", buf.getvalue(), "image/png")},
            data={"gradcam": "true", "lang": "te"},
        )
        assert r_ood.status_code == 200
        pj = r_ood.json()
        assert pj["ood_method"] == "neg_entropy"
        assert pj["ood_threshold"] == pytest.approx(-2.179649)
        assert pj["ood_score"] < -2.179649
        assert pj["status"] == "not_recognised"
        assert pj["gradcam_image"] is None
        assert pj["gradcam_available"] is False
        assert "ONNX-only" in (pj.get("gradcam_note") or "")

        # Non-plant document rejected at plant_gate without calling ONNX models
        doc = Image.new("RGB", (256, 256), (240, 240, 240))
        d = ImageDraw.Draw(doc)
        for y in range(20, 220, 16):
            d.rectangle([20, y, 220, y + 3], fill=(30, 30, 30))
        buf_doc = io.BytesIO()
        doc.save(buf_doc, format="PNG")
        r_doc = client.post(
            "/predict",
            files={"image": ("doc.png", buf_doc.getvalue(), "image/png")},
        )
        assert r_doc.status_code == 200
        assert r_doc.json()["status"] == "not_a_plant"
