"""
Unit and API tests for typed settings (app/settings.py), weighted ensemble + 2x TTA
(app/predictor.py), decoupled DiagnosisPipeline orchestration (app/pipeline.py),
and structured JSON request logging on /predict.
"""

import io
import json
import logging
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageDraw
from pydantic import ValidationError
from starlette.testclient import TestClient

from app.main import create_app
from app.pipeline import DiagnosisPipeline
from app.predictor import PlantDiseasePredictor
from app.settings import DEFAULT_CONFIG_PATH, load_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
B_ENSEMBLE_CALIB = REPO_ROOT / "results" / "stage2" / "calibration" / "b_ensemble.json"


def _make_textured_leaf(size=(160, 160)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, color=(122, 122, 118))
    draw = ImageDraw.Draw(img)
    draw.ellipse([int(w * 0.2), int(h * 0.14), int(w * 0.8), int(h * 0.86)], fill=(42, 138, 44))
    draw.line([(w // 2, int(h * 0.18)), (w // 2, int(h * 0.84))], fill=(142, 178, 66), width=3)
    return img


def _encode_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _clear_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clears all APP_* environment variables so CI/host env cannot mask YAML configs."""
    for key in list(os.environ):
        if key.startswith("APP_"):
            monkeypatch.delenv(key, raising=False)


def test_default_config_validates_with_pydantic_settings(monkeypatch):
    """Validates repo app/config.yaml loads cleanly into AppSettings with v3 102-class ONNX defaults."""
    _clear_app_env(monkeypatch)

    settings = load_settings(DEFAULT_CONFIG_PATH)
    assert settings.mode == "ensemble"
    assert settings.backend == "onnx"
    assert settings.gradcam is False
    assert len(settings.active_onnx_models) == 3
    assert settings.tta is False
    assert settings.ensemble_fusion == "geometric"
    assert settings.preprocess_mode == "crop"
    assert settings.ood_method == "neg_entropy"
    assert settings.ood_neg_entropy_threshold == pytest.approx(-2.179649)
    assert settings.weights == pytest.approx([0.333333, 0.333333, 0.333334])
    assert settings.normalized_weights() == pytest.approx([0.333333, 0.333333, 0.333334])
    assert settings.ort_allow_spinning is False
    assert settings.ort_intra_op_num_threads == 4
    assert settings.ort_inter_op_num_threads == 1
    assert settings.quality_gate.enabled is True
    assert settings.plant_gate.enabled is True
    assert settings.default_temperature == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"weights": [0.6, 0.4]},  # length 2 != 3 checkpoints
        {"weights": [-0.1, 0.6, 0.5]},  # negative weight
        {"weights": [0.0, 0.0, 0.0]},  # zero-sum weights
        {"default_confident_threshold": 1.25},  # threshold > 1.0
        {"default_uncertain_threshold": 0.90, "default_confident_threshold": 0.50},  # order inverted
        {"default_temperature": 0.0},  # non-positive temperature
        {"mode": "ultra"},  # invalid mode
        {"device": "tpu"},  # invalid device
        {"tta": "not_a_bool"},  # bad boolean type
        {"plant_gate": {"hue_min_deg": 200.0, "hue_max_deg": 100.0}},  # inverted hue range
        {"plant_gate": {"min_foliage_ratio": 1.5}},  # gate ratio > 1.0
        {"quality_gate": {"min_mean_brightness": 220.0, "max_mean_brightness": 100.0}},
        {"quality_gate": {"max_overexposed_ratio": 1.2}},
    ],
)
def test_settings_rejects_invalid_configs_with_validation_error(tmp_path, monkeypatch, bad_patch):
    """Invalid weights length, inverted/out-of-range thresholds, and bad types fail fast."""
    _clear_app_env(monkeypatch)
    base_cfg = {
        "mode": "ensemble",
        "checkpoints": ["a.pth", "b.pth", "c.pth"],
        "default_temperature": 0.9,
        "default_confident_threshold": 0.68,
        "default_uncertain_threshold": 0.43,
    }
    base_cfg.update(bad_patch)
    cfg_file = tmp_path / "bad_cfg.yaml"
    cfg_file.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_settings(cfg_file)


def test_settings_rejects_invalid_env_overrides(monkeypatch):
    """Invalid APP_* environment overrides raise ValidationError cleanly."""
    _clear_app_env(monkeypatch)
    monkeypatch.setenv("APP_WEIGHTS", "0.5,0.5")
    with pytest.raises(ValidationError):
        load_settings(DEFAULT_CONFIG_PATH)

    monkeypatch.delenv("APP_WEIGHTS", raising=False)
    monkeypatch.setenv("APP_TEMPERATURE", "-1.0")
    with pytest.raises(ValidationError):
        load_settings(DEFAULT_CONFIG_PATH)


def test_weighted_ensemble_normalized_math(synthetic_checkpoints_dir, monkeypatch):
    """Weighted ensemble normalizes per-model weights before log-probability temperature scaling."""
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", str(B_ENSEMBLE_CALIB))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    class FixedLogitModel(nn.Module):
        def __init__(self, logits_vec):
            super().__init__()
            self.register_buffer("logits_vec", torch.tensor(logits_vec, dtype=torch.float32))

        def forward(self, x):
            return self.logits_vec.unsqueeze(0).expand(x.shape[0], -1)

    predictor = PlantDiseasePredictor()
    z1 = np.zeros(38, dtype=np.float32)
    z1[0] = 4.0
    z2 = np.zeros(38, dtype=np.float32)
    z2[1] = 3.0

    predictor.models = [FixedLogitModel(z1), FixedLogitModel(z2)]
    predictor.architectures = ["m1", "m2"]
    predictor.weights = [3.0, 1.0]  # Normalizes to [0.75, 0.25]

    img = _make_textured_leaf((64, 64))
    res = predictor.predict(img)

    p1 = np.exp(z1 - np.max(z1))
    p1 /= np.sum(p1)
    p2 = np.exp(z2 - np.max(z2))
    p2 /= np.sum(p2)
    p_weighted = 0.75 * p1 + 0.25 * p2
    log_p = np.log(np.clip(p_weighted, 1e-12, 1.0))
    scaled = log_p / predictor.temperature
    cal_probs = np.exp(scaled - np.max(scaled))
    cal_probs /= np.sum(cal_probs)

    assert res["predicted_class"] == predictor.idx_to_class[0]
    assert res["confidence"] == pytest.approx(float(np.max(cal_probs)), abs=1e-4)


def test_two_x_tta_averages_original_and_flipped_in_logit_space(
    synthetic_checkpoints_dir, monkeypatch
):
    """2x TTA forwards original + horizontal flip and averages logits before softmax/scaling."""
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", str(B_ENSEMBLE_CALIB))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    class AsymmetricHalfModel(nn.Module):
        """Scores left-half brightness as class 0 and right-half brightness as class 1."""

        def __init__(self):
            super().__init__()
            self.seen_inputs = []

        def forward(self, x):
            self.seen_inputs.append(x.detach().clone())
            w = x.shape[-1]
            left_mean = x[:, :, :, : w // 2].mean(dim=(1, 2, 3))
            right_mean = x[:, :, :, w // 2 :].mean(dim=(1, 2, 3))
            logits = torch.zeros((x.shape[0], 38), dtype=x.dtype, device=x.device)
            logits[:, 0] = 4.0 * left_mean
            logits[:, 1] = 2.0 * right_mean
            return logits

    predictor = PlantDiseasePredictor(tta=True)
    asym_model = AsymmetricHalfModel()
    predictor.models = [asym_model]
    predictor.architectures = ["asym"]
    predictor.weights = None

    # Create asymmetric image: bright green left half, dark green right half
    img = Image.new("RGB", (64, 64), color=(10, 40, 10))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 31, 63], fill=(90, 220, 90))

    res = predictor.predict(img)
    assert len(asym_model.seen_inputs) == 2
    assert torch.allclose(
        asym_model.seen_inputs[1], torch.flip(asym_model.seen_inputs[0], dims=[-1])
    )

    with torch.no_grad():
        z_orig = asym_model.seen_inputs[0]
        w = z_orig.shape[-1]
        l_orig = torch.zeros((1, 38))
        l_orig[:, 0] = 4.0 * z_orig[:, :, :, : w // 2].mean()
        l_orig[:, 1] = 2.0 * z_orig[:, :, :, w // 2 :].mean()

        z_flip = asym_model.seen_inputs[1]
        l_flip = torch.zeros((1, 38))
        l_flip[:, 0] = 4.0 * z_flip[:, :, :, : w // 2].mean()
        l_flip[:, 1] = 2.0 * z_flip[:, :, :, w // 2 :].mean()

        avg_logits = 0.5 * (l_orig + l_flip)
        cal_probs = torch.softmax(avg_logits / predictor.temperature, dim=-1)[0].numpy()

    assert res["confidence"] == pytest.approx(float(np.max(cal_probs)), abs=1e-4)


def test_diagnosis_pipeline_stage_timings_and_short_circuit():
    """DiagnosisPipeline short-circuits on non-plant images and records per-stage timings."""

    class SpyPredictor:
        def __init__(self):
            self.predict_calls = 0
            self.gradcam_calls = 0
            self.class_to_idx = {"Apple___healthy": 0}
            self.architectures = ["spy_net"]
            self.mode = "ensemble"
            self.tta = False

        def predict(self, pil_image, include_gradcam=False):
            self.predict_calls += 1
            return {
                "predicted_class": "Apple___healthy",
                "crop": "Apple",
                "condition": "Healthy",
                "healthy": True,
                "confidence": 0.95,
                "status": "confident",
                "top3": [],
                "top_3": [],
                "latency_ms": 1.0,
                "inference_latency_ms": 1.0,
                "model_names": ["spy_net"],
                "caution": "test caution",
                "gradcam_image": None,
            }

        def generate_gradcam(self, pil_image, target_class=None):
            self.gradcam_calls += 1
            return _encode_png(Image.new("RGB", (16, 16), color=(0, 255, 0)))

    spy = SpyPredictor()
    pipe = DiagnosisPipeline(
        predictor=spy,
        gate_config={"enabled": True},
        quality_config={"enabled": False},
    )

    # 1. Flat non-plant frame short-circuits before predictor or Grad-CAM
    blank = Image.new("RGB", (64, 64), color=(250, 250, 250))
    rej = pipe.run(blank, include_gradcam=True, request_id="req-reject")
    assert rej.should_persist is False
    assert rej.payload["status"] == "not_a_plant"
    assert rej.payload["request_id"] == "req-reject"
    assert rej.timings.quality_ms == 0.0
    assert rej.timings.gate_ms >= 0.0
    assert rej.timings.inference_ms == 0.0
    assert rej.timings.gradcam_ms == 0.0
    assert rej.timings.severity_ms == 0.0
    assert rej.timings.total_ms >= rej.timings.gate_ms
    assert spy.predict_calls == 0
    assert spy.gradcam_calls == 0

    # 2. Valid leaf without Grad-CAM runs gate + predict + healthy severity
    leaf = _make_textured_leaf((128, 128))
    ok = pipe.run(leaf, include_gradcam=False, request_id="req-ok")
    assert ok.should_persist is True
    assert ok.payload["status"] == "confident"
    assert ok.payload["severity"]["tier"] == "healthy"
    assert ok.payload["severity"]["affected_area_pct"] == 0.0
    assert ok.timings.gate_ms >= 0.0
    assert ok.timings.inference_ms >= 0.0
    assert ok.timings.gradcam_ms == 0.0
    assert ok.timings.severity_ms >= 0.0
    assert ok.timings.total_ms >= 0.0
    assert spy.predict_calls == 1
    assert spy.gradcam_calls == 0

    # 3. Valid leaf with Grad-CAM populates overlay and timing
    ok_cam = pipe.run(leaf, include_gradcam=True, request_id="req-cam")
    assert ok_cam.should_persist is True
    assert ok_cam.payload["gradcam_image"].startswith("data:image/png;base64,")
    assert ok_cam.timings.gradcam_ms >= 0.0
    assert spy.predict_calls == 2
    assert spy.gradcam_calls == 1


def test_diagnosis_pipeline_quality_short_circuit_and_diseased_severity():
    """Quality gate short-circuits poor photos before plant gate, and diseased predictions get severity."""

    class DiseasedSpyPredictor:
        def __init__(self, healthy: bool = False):
            self.predict_calls = 0
            self.gradcam_calls = 0
            self.healthy = healthy
            self.class_to_idx = {"Tomato___Early_blight": 0, "Tomato___healthy": 1}
            self.architectures = ["spy_net"]
            self.mode = "ensemble"
            self.tta = False

        def predict(self, pil_image, include_gradcam=False):
            self.predict_calls += 1
            return {
                "predicted_class": "Tomato___healthy" if self.healthy else "Tomato___Early_blight",
                "crop": "Tomato",
                "condition": "Healthy" if self.healthy else "Early blight",
                "healthy": self.healthy,
                "confidence": 0.91,
                "status": "confident",
                "top3": [],
                "top_3": [],
                "latency_ms": 1.0,
                "inference_latency_ms": 1.0,
                "model_names": ["spy_net"],
                "caution": "test caution",
                "gradcam_image": None,
            }

        def generate_gradcam_with_heatmap(self, pil_image, target_class=None):
            self.gradcam_calls += 1
            heatmap = np.zeros((224, 224), dtype=np.float32)
            heatmap[50:170, 50:170] = 0.9
            return _encode_png(Image.new("RGB", (16, 16), color=(0, 255, 0))), heatmap

        def generate_gradcam(self, pil_image, target_class=None):
            cam_bytes, _ = self.generate_gradcam_with_heatmap(pil_image, target_class=target_class)
            return cam_bytes

    diseased_spy = DiseasedSpyPredictor(healthy=False)
    pipe = DiagnosisPipeline(
        predictor=diseased_spy,
        quality_config={"enabled": True},
        gate_config={"enabled": True},
    )

    # 1. Dark photo fails Stage 1 quality gate before Stage 2 plant gate or Stage 3 inference
    dark_photo = Image.new("RGB", (128, 128), color=(10, 10, 10))
    poor = pipe.run(dark_photo, include_gradcam=True, request_id="req-dark")
    assert poor.should_persist is False
    assert poor.payload["status"] == "poor_quality"
    assert poor.payload["is_plant"] is None
    assert poor.payload["rejection_reason"] == "image_too_dark"
    assert poor.payload["message"]
    assert poor.payload["retake_tip"]
    assert poor.payload["severity"] is None
    assert poor.timings.quality_ms >= 0.0
    assert poor.timings.gate_ms == 0.0
    assert poor.timings.inference_ms == 0.0
    assert poor.timings.gradcam_ms == 0.0
    assert poor.timings.severity_ms == 0.0
    assert diseased_spy.predict_calls == 0
    assert diseased_spy.gradcam_calls == 0

    # 2. Diseased leaf with lesions produces mild/moderate/severe severity and Grad-CAM blend
    lesioned_leaf = _make_textured_leaf((160, 160))
    draw = ImageDraw.Draw(lesioned_leaf)
    draw.ellipse([52, 48, 108, 112], fill=(108, 72, 40))
    res_diseased = pipe.run(lesioned_leaf, include_gradcam=True, request_id="req-diseased")
    assert res_diseased.should_persist is True
    assert res_diseased.payload["status"] == "confident"
    assert res_diseased.payload["retake_tip"] is None
    sev = res_diseased.payload["severity"]
    assert sev["tier"] in ("mild", "moderate", "severe")
    assert sev["affected_area_pct"] is not None and sev["affected_area_pct"] > 0.0
    assert sev["method"] == "hsv_gradcam_proxy"
    assert res_diseased.timings.severity_ms >= 0.0
    assert res_diseased.timings.advisory_ms >= 0.0
    assert res_diseased.payload["advisory"] is not None
    assert res_diseased.payload["advisory"]["class_name"] == "Tomato___Early_blight"
    assert diseased_spy.predict_calls == 1
    assert diseased_spy.gradcam_calls == 1

    # 3. Healthy prediction returns tier="healthy" and affected_area_pct=0.0
    healthy_pipe = DiagnosisPipeline(
        predictor=DiseasedSpyPredictor(healthy=True),
        quality_config={"enabled": True},
        gate_config={"enabled": True},
    )
    res_healthy = healthy_pipe.run(_make_textured_leaf((160, 160)), include_gradcam=False)
    assert res_healthy.payload["severity"]["tier"] == "healthy"
    assert res_healthy.payload["severity"]["affected_area_pct"] == 0.0
    assert res_healthy.payload["advisory"]["advisory_mode"] == "healthy_maintenance"
    assert res_healthy.payload["advisory"]["chemical_active_ingredients"] == []


def test_predict_emits_structured_log_line_and_supports_tta_and_weights(
    synthetic_checkpoints_dir, tmp_path, monkeypatch, caplog
):
    """/predict emits one structured JSON log line with timings, mode, status, confidence, and tta."""
    cfg_path = tmp_path / "weighted_tta_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "mode": "ensemble",
            "checkpoints": [
                synthetic_checkpoints_dir["resnet_path"],
                synthetic_checkpoints_dir["effnet_path"],
            ],
            "weights": [0.7, 0.3],
            "tta": True,
            "calibration_path": synthetic_checkpoints_dir["calib_path"],
            "db_path": str(tmp_path / "structured.db"),
            "device": "cpu",
            "quality_gate": {"enabled": False},
            "plant_gate": {"enabled": True},
        }),
        encoding="utf-8",
    )

    monkeypatch.delenv("APP_CHECKPOINTS", raising=False)
    monkeypatch.delenv("APP_CALIBRATION", raising=False)
    monkeypatch.setenv("APP_DEVICE", "cpu")
    monkeypatch.setenv("APP_DB", str(tmp_path / "structured.db"))

    test_app = create_app(config_path=cfg_path)
    required_keys = {
        "request_id",
        "mode",
        "status",
        "confidence",
        "tta",
        "quality_ms",
        "gate_ms",
        "inference_ms",
        "gradcam_ms",
        "severity_ms",
        "advisory_ms",
        "total_ms",
    }

    with TestClient(test_app) as client:
        with caplog.at_level(logging.INFO, logger="app.main"):
            caplog.clear()
            leaf_bytes = _encode_png(_make_textured_leaf((128, 128)))
            resp = client.post(
                "/predict",
                files={"image": ("leaf.png", leaf_bytes, "image/png")},
                data={"gradcam": "true"},
            )
            assert resp.status_code == 200
            body = resp.json()

            predict_logs = [
                json.loads(rec.getMessage())
                for rec in caplog.records
                if rec.name == "app.main" and rec.getMessage().startswith("{")
            ]
            assert len(predict_logs) == 1
            entry = predict_logs[0]
            assert required_keys.issubset(entry.keys())
            assert entry["request_id"] == body["request_id"]
            assert entry["mode"] == "ensemble"
            assert entry["status"] == body["status"]
            assert entry["confidence"] == body["confidence"]
            assert entry["tta"] is True
            assert entry["gate_ms"] >= 0.0
            assert entry["inference_ms"] >= 0.0
            assert entry["gradcam_ms"] >= 0.0
            assert entry["total_ms"] >= 0.0
            assert body["gradcam_image"].startswith("data:image/png;base64,")

            # Also verify non-plant rejection logs a single structured line with zero inference/gradcam
            caplog.clear()
            blank_bytes = _encode_png(Image.new("RGB", (64, 64), color=(240, 240, 240)))
            rej_resp = client.post(
                "/predict",
                files={"image": ("blank.png", blank_bytes, "image/png")},
            )
            assert rej_resp.status_code == 200
            rej_logs = [
                json.loads(rec.getMessage())
                for rec in caplog.records
                if rec.name == "app.main" and rec.getMessage().startswith("{")
            ]
            assert len(rej_logs) == 1
            assert rej_logs[0]["status"] == "not_a_plant"
            assert rej_logs[0]["inference_ms"] == 0.0
            assert rej_logs[0]["gradcam_ms"] == 0.0
