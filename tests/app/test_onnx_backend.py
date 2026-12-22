"""Tests for APP_BACKEND=onnx in app/settings.py, app/predictor.py, and FastAPI endpoints."""

import io
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw
from pydantic import ValidationError
from starlette.testclient import TestClient

import app.main as app_main_module
from app.main import create_app
from app.predictor import PlantDiseasePredictor
from app.settings import DEFAULT_CONFIG_PATH, load_settings
from ml.src.datasets import load_unified_class_to_idx
from ml.src.models import build_model
from scripts.export_onnx import export_all_checkpoints

REPO_ROOT = Path(__file__).resolve().parents[2]
B_ENSEMBLE_CALIB = REPO_ROOT / "results" / "stage2" / "calibration" / "b_ensemble.json"


def _make_leaf(size=(160, 160)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, color=(122, 122, 118))
    draw = ImageDraw.Draw(img)
    draw.ellipse([int(w * 0.2), int(h * 0.14), int(w * 0.8), int(h * 0.86)], fill=(42, 138, 44))
    draw.line([(w // 2, int(h * 0.18)), (w // 2, int(h * 0.84))], fill=(142, 178, 66), width=3)
    return img


def _build_two_checkpoints_and_onnx(tmp_path: Path):
    class_to_idx = load_unified_class_to_idx()
    num_classes = len(class_to_idx)
    ckpt_paths = []
    for arch in ("resnet50", "efficientnet_v2_s"):
        model = build_model({"model": {"architecture": arch}}, num_classes=num_classes, pretrained=False).eval()
        ckpt_p = tmp_path / f"b_v2_{arch}" / "20261201_000000" / "best.pth"
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "architecture": arch,
                "class_to_idx": class_to_idx,
                "config": {"model": {"architecture": arch}},
            },
            ckpt_p,
        )
        ckpt_paths.append(ckpt_p)

    onnx_dir = tmp_path / "onnx"
    export_all_checkpoints(ckpt_paths, out_dir=onnx_dir, opset_version=17, atol=1e-4, num_verify=1)
    return [str(p) for p in ckpt_paths], onnx_dir


def test_app_backend_settings_default_and_validation(monkeypatch):
    monkeypatch.delenv("APP_BACKEND", raising=False)
    default_s = load_settings(DEFAULT_CONFIG_PATH)
    assert default_s.backend == "onnx"
    assert default_s.gradcam is False

    monkeypatch.setenv("APP_BACKEND", "pytorch")
    pt_s = load_settings(DEFAULT_CONFIG_PATH)
    assert pt_s.backend == "pytorch"

    monkeypatch.setenv("APP_BACKEND", "onnx")
    monkeypatch.setenv("APP_GRADCAM", "1")
    onnx_s = load_settings(DEFAULT_CONFIG_PATH)
    assert onnx_s.backend == "onnx"
    assert onnx_s.gradcam is True

    monkeypatch.setenv("APP_BACKEND", "tensorrt")
    with pytest.raises(ValidationError):
        load_settings(DEFAULT_CONFIG_PATH)


def test_predictor_onnx_parity_and_gradcam_backbone_loading(tmp_path, monkeypatch):
    ckpts, onnx_dir = _build_two_checkpoints_and_onnx(tmp_path)
    monkeypatch.setenv("APP_CHECKPOINTS", ",".join(ckpts))
    monkeypatch.setenv("APP_CALIBRATION", str(B_ENSEMBLE_CALIB))
    monkeypatch.setenv("APP_WEIGHTS", "0.7,0.3")
    monkeypatch.setenv("APP_TTA", "1")
    monkeypatch.setenv("APP_DEVICE", "cpu")

    pt_pred = PlantDiseasePredictor(backend="pytorch")
    ort_pred = PlantDiseasePredictor(backend="onnx", onnx_dir=onnx_dir, gradcam=False)

    assert ort_pred.backend == "onnx"
    assert ort_pred.loaded_model_count == 2
    assert len(ort_pred.onnx_sessions) == 2
    assert ort_pred.models == []  # No PyTorch backbone loaded when gradcam=False
    assert ort_pred.architectures == ["resnet50", "efficientnet_v2_s"]

    img = _make_leaf()
    pt_res = pt_pred.predict(img, include_gradcam=False)
    ort_res = ort_pred.predict(img, include_gradcam=False)

    assert ort_pred.models == []  # Still no PyTorch models loaded after forward inference
    assert ort_res["predicted_class"] == pt_res["predicted_class"]
    assert ort_res["confidence"] == pytest.approx(pt_res["confidence"], abs=1e-4)
    assert ort_res["energy_score"] == pytest.approx(pt_res["energy_score"], abs=1e-4)
    assert [t["class_name"] for t in ort_res["top3"]] == [t["class_name"] for t in pt_res["top3"]]
    for t_ort, t_pt in zip(ort_res["top3"], pt_res["top3"]):
        assert t_ort["confidence"] == pytest.approx(t_pt["confidence"], abs=1e-4)

    # With gradcam=True, ONLY the primary PyTorch backbone (1 of 2) is loaded
    ort_gc = PlantDiseasePredictor(backend="onnx", onnx_dir=onnx_dir, gradcam=True)
    assert ort_gc.loaded_model_count == 2
    assert len(ort_gc.models) == 1
    gc_res = ort_gc.predict(img, include_gradcam=True)
    assert gc_res["gradcam_image"] is not None
    assert gc_res["gradcam_image"].startswith("data:image/png;base64,")


def test_fastapi_predict_and_health_with_app_backend_onnx(tmp_path, monkeypatch):
    ckpts, onnx_dir = _build_two_checkpoints_and_onnx(tmp_path)
    monkeypatch.setenv("APP_BACKEND", "onnx")
    monkeypatch.setenv("APP_ONNX_DIR", str(onnx_dir))
    monkeypatch.setenv("APP_GRADCAM", "0")
    monkeypatch.setenv("APP_CHECKPOINTS", ",".join(ckpts))
    monkeypatch.setenv("APP_CALIBRATION", str(B_ENSEMBLE_CALIB))
    monkeypatch.setenv("APP_DB", str(tmp_path / "onnx_api.db"))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    img = _make_leaf()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    test_app = create_app()
    with TestClient(test_app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["backend"] == "onnx"
        assert "energy_threshold" in h_json["calibration"]
        assert h_json["models_loaded"] == 2
        assert h_json["model_names"] == ["resnet50", "efficientnet_v2_s"]

        assert app_main_module.predictor is not None
        assert app_main_module.predictor.models == []

        resp = client.post("/predict", files={"image": ("leaf.png", img_bytes, "image/png")})
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["status"] in ("confident", "uncertain", "not_recognised")
        assert isinstance(payload["energy_score"], float)
        assert app_main_module.predictor.models == []


def test_onnx_missing_or_partial_falls_back_to_pytorch_and_reports_health(tmp_path, monkeypatch):
    ckpts, onnx_dir = _build_two_checkpoints_and_onnx(tmp_path)
    empty_onnx_dir = tmp_path / "missing_onnx"
    empty_onnx_dir.mkdir()

    # Case 1: Empty/missing ONNX directory falls back to PyTorch cleanly
    monkeypatch.setenv("APP_BACKEND", "onnx")
    monkeypatch.setenv("APP_ONNX_DIR", str(empty_onnx_dir))
    monkeypatch.setenv("APP_GRADCAM", "0")
    monkeypatch.setenv("APP_CHECKPOINTS", ",".join(ckpts))
    monkeypatch.setenv("APP_WEIGHTS", "0.7,0.3")
    monkeypatch.setenv("APP_CALIBRATION", str(B_ENSEMBLE_CALIB))
    monkeypatch.setenv("APP_DB", str(tmp_path / "fallback_api.db"))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    img = _make_leaf()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    test_app = create_app()
    with TestClient(test_app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["backend"] == "pytorch"
        assert h_json["models_loaded"] == 2
        assert h_json["model_names"] == ["resnet50", "efficientnet_v2_s"]

        resp = client.post("/predict", files={"image": ("leaf.png", img_bytes, "image/png")})
        assert resp.status_code == 200
        assert resp.json()["status"] in ("confident", "uncertain", "not_recognised")

    # Case 2: Partial ONNX directory (one model deleted) also falls back to PyTorch
    (onnx_dir / "efficientnet_v2_s.onnx").unlink()
    partial_pred = PlantDiseasePredictor(backend="onnx", onnx_dir=onnx_dir, gradcam=False)
    assert partial_pred.backend == "pytorch"
    assert partial_pred.onnx_sessions == []
    assert partial_pred.loaded_model_count == 2
    assert partial_pred.weights == [0.7, 0.3]


def test_onnx_only_without_checkpoints_gracefully_skips_gradcam(tmp_path, monkeypatch):
    """When ONNX models run without local .pth checkpoints, include_gradcam=True returns None cleanly."""
    ckpts, onnx_dir = _build_two_checkpoints_and_onnx(tmp_path)
    # Remove PyTorch checkpoints so only ONNX files remain
    for p in ckpts:
        Path(p).unlink()

    monkeypatch.setenv("APP_BACKEND", "onnx")
    monkeypatch.setenv("APP_ONNX_DIR", str(onnx_dir))
    monkeypatch.setenv("APP_GRADCAM", "0")
    monkeypatch.setenv("APP_CHECKPOINTS", ",".join(ckpts))
    monkeypatch.setenv("APP_CALIBRATION", str(B_ENSEMBLE_CALIB))
    monkeypatch.setenv("APP_DB", str(tmp_path / "onnx_only.db"))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    img = _make_leaf()
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    test_app = create_app()
    with TestClient(test_app) as client:
        resp = client.post(
            "/predict",
            files={"image": ("leaf.png", buf.getvalue(), "image/png")},
            data={"gradcam": "true"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["gradcam_image"] is None
        assert payload["gradcam_available"] is False
        assert "ONNX-only" in (payload.get("gradcam_note") or "")
