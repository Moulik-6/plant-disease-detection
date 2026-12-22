"""
Integration and Unit Tests for Plant Disease Detection API.
Verifies all endpoints, error handling, status threshold logic,
Grad-CAM explainability, and fusion model constraints.
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageDraw
from starlette.testclient import TestClient

import app.main as app_module
from app.main import app, create_app, resolve_cors_origins
from app.plant_gate import check_is_plant
from app.predictor import PlantDiseasePredictor

REPO_ROOT = Path(__file__).resolve().parents[2]
B_ENSEMBLE_CALIB = REPO_ROOT / "results" / "stage2" / "calibration" / "b_ensemble.json"
B_EFFNET_CALIB = REPO_ROOT / "results" / "stage2" / "calibration" / "b_effnet.json"


@pytest.fixture
def client(synthetic_checkpoints_dir, tmp_path, monkeypatch):
    """Configures environment and creates a TestClient with ResNet50 checkpoint."""
    test_db = str(tmp_path / "test_app.db")

    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", synthetic_checkpoints_dir["calib_path"])
    monkeypatch.setenv("APP_DB", test_db)
    monkeypatch.setenv("APP_DEVICE", "cpu")
    monkeypatch.setenv("APP_STORE_IMAGES", "0")

    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """Verifies /health reports ok status, mode, device, loaded models, and calibration thresholds."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["mode"] == "ensemble"
    assert data["backend"] == "pytorch"
    assert data["device"] == "cpu"
    assert data["models_loaded"] >= 1
    assert data["weights"] == pytest.approx([1.0])
    assert "resnet50" in data["model_names"]
    assert "calibration" in data
    assert data["temperature"] == pytest.approx(0.9078)
    assert data["threshold"] == pytest.approx(0.6782)
    assert data["confident_threshold"] == pytest.approx(0.6782)
    assert data["uncertain_threshold"] == pytest.approx(0.4290)
    assert data["thresholds"]["confident"] == pytest.approx(0.6782)
    assert data["thresholds"]["uncertain"] == pytest.approx(0.4290)
    assert data["calibration"]["confident_threshold"] == pytest.approx(0.6782)
    assert data["calibration"]["uncertain_threshold"] == pytest.approx(0.4290)
    assert "youden_j" in data["calibration"]["operating_points"]
    assert "keep_90_known" in data["calibration"]["operating_points"]


def test_classes_endpoint(client):
    """Verifies /classes returns all 38 classes with parsed crop, condition, and health flag."""
    response = client.get("/classes")
    assert response.status_code == 200
    classes = response.json()
    assert isinstance(classes, list)
    assert len(classes) == 38

    # Verify schema structure of items
    for item in classes:
        assert "class_name" in item
        assert "crop" in item
        assert "condition" in item
        assert "healthy" in item
        assert isinstance(item["healthy"], bool)

    # Check known class
    tomato_lb = [c for c in classes if c["class_name"] == "Tomato___Late_blight"]
    assert len(tomato_lb) == 1
    assert tomato_lb[0]["crop"] == "Tomato"
    assert tomato_lb[0]["condition"] == "Late blight"
    assert tomato_lb[0]["healthy"] is False


def test_predict_valid_jpeg(client, sample_leaf_bytes):
    """Verifies /predict with valid JPEG returns top-1, top-3 differential, and latency."""
    files = {"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")}
    response = client.post("/predict", files=files, data={"gradcam": "false"})
    assert response.status_code == 200
    data = response.json()

    assert "predicted_class" in data
    assert data["is_plant"] is True
    assert "crop" in data
    assert "condition" in data
    assert "healthy" in data
    assert "confidence" in data
    assert "status" in data
    assert data["status"] in ("confident", "uncertain", "not_recognised")

    # Top-3 Differential Diagnoses
    assert "top3" in data
    assert len(data["top3"]) == 3
    for diag in data["top3"]:
        assert "class_name" in diag
        assert "crop" in diag
        assert "condition" in diag
        assert "healthy" in diag
        assert "confidence" in diag

    assert "latency_ms" in data
    assert data["latency_ms"] > 0
    assert "caution" in data
    assert data["gradcam_image"] is None


def test_predict_with_gradcam(client, sample_leaf_bytes):
    """Verifies /predict with gradcam=true returns base64 data URI heatmap overlay."""
    files = {"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")}
    response = client.post("/predict", files=files, data={"gradcam": "true"})
    assert response.status_code == 200
    data = response.json()

    assert data["gradcam_image"] is not None
    assert data["gradcam_image"].startswith("data:image/png;base64,")


def test_gradcam_endpoint(client, sample_leaf_bytes):
    """Verifies /gradcam returns raw image/png bytes with valid PNG magic header."""
    files = {"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")}
    response = client.post("/gradcam", files=files)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    # Check PNG magic bytes: \x89PNG\r\n\x1a\n
    assert response.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_reject_corrupt_image(client):
    """Verifies uploading corrupt non-image bytes returns 400 Bad Request."""
    corrupt_bytes = b"NOT_A_VALID_IMAGE_HEADER_RANDOM_GARBAGE"
    files = {"image": ("corrupt.jpg", corrupt_bytes, "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert "Invalid or corrupt" in response.json().get("detail", "") or "not a valid" in response.json().get("detail", "")


def test_reject_empty_file(client):
    """Verifies uploading empty 0-byte file returns 400 Bad Request."""
    files = {"image": ("empty.jpg", b"", "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert "empty" in response.json().get("detail", "").lower()


def test_reject_unsupported_format(client):
    """Verifies uploading non-supported image format (e.g. BMP) returns 400."""
    img = Image.new("RGB", (32, 32), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    bmp_bytes = buf.getvalue()

    files = {"image": ("leaf.bmp", bmp_bytes, "image/bmp")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert "Unsupported image format" in response.json().get("detail", "")


def test_reject_oversized_file(client):
    """Verifies uploading a file over 5 MB returns 413 Payload Too Large."""
    # 5 MB + 1024 bytes of dummy payload
    oversized_bytes = b"0" * (5 * 1024 * 1024 + 1024)
    files = {"image": ("huge.jpg", oversized_bytes, "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 413
    assert "exceeds maximum limit" in response.json().get("detail", "").lower()


def test_status_threshold_logic(synthetic_checkpoints_dir, monkeypatch):
    """Unit test verifying operating-point threshold rules & env overrides using PlantDiseasePredictor."""
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", str(B_ENSEMBLE_CALIB))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    predictor = PlantDiseasePredictor()
    assert predictor.mode == "ensemble"
    assert predictor.temperature == pytest.approx(0.90779107, rel=1e-5)
    assert predictor.confident_threshold == pytest.approx(0.67819631, rel=1e-5)
    assert predictor.uncertain_threshold == pytest.approx(0.42896834, rel=1e-5)

    assert predictor.classify_confidence(0.90) == "confident"
    assert predictor.classify_confidence(predictor.confident_threshold) == "confident"
    assert predictor.classify_confidence(0.678) == "uncertain"
    assert predictor.classify_confidence(0.55) == "uncertain"
    assert predictor.classify_confidence(predictor.uncertain_threshold) == "uncertain"
    assert predictor.classify_confidence(0.428) == "not_recognised"
    assert predictor.classify_confidence(0.10) == "not_recognised"

    # Configurable overrides via environment variables
    monkeypatch.setenv("APP_TEMPERATURE", "1.5")
    monkeypatch.setenv("APP_CONFIDENT_THRESHOLD", "0.75")
    monkeypatch.setenv("APP_UNCERTAIN_THRESHOLD", "0.35")
    custom_predictor = PlantDiseasePredictor()
    assert custom_predictor.temperature == pytest.approx(1.5)
    assert custom_predictor.confident_threshold == pytest.approx(0.75)
    assert custom_predictor.uncertain_threshold == pytest.approx(0.35)
    assert custom_predictor.classify_confidence(0.75) == "confident"
    assert custom_predictor.classify_confidence(0.50) == "uncertain"
    assert custom_predictor.classify_confidence(0.34) == "not_recognised"


def test_app_mode_light_endpoint(synthetic_checkpoints_dir, tmp_path, monkeypatch, sample_leaf_bytes):
    """Verifies APP_MODE=light selects only EfficientNet checkpoint and b_effnet.json thresholds."""
    light_cfg = tmp_path / "light_config.yaml"
    light_cfg.write_text(
        yaml.safe_dump({
            "mode": "ensemble",
            "checkpoints": [
                synthetic_checkpoints_dir["resnet_path"],
                synthetic_checkpoints_dir["effnet_path"],
            ],
            "light_checkpoints": [synthetic_checkpoints_dir["effnet_path"]],
            "calibration_path": str(B_ENSEMBLE_CALIB),
            "light_calibration_path": str(B_EFFNET_CALIB),
            "db_path": str(tmp_path / "light_app.db"),
            "device": "cpu",
        }),
        encoding="utf-8",
    )

    monkeypatch.delenv("APP_CHECKPOINTS", raising=False)
    monkeypatch.delenv("APP_CALIBRATION", raising=False)
    monkeypatch.setenv("APP_MODE", "light")
    monkeypatch.setenv("APP_DB", str(tmp_path / "light_app.db"))

    # Load predictor directly with config override and also test via FastAPI TestClient
    light_predictor = PlantDiseasePredictor(config_path=light_cfg)
    assert light_predictor.mode == "light"
    assert len(light_predictor.models) == 1
    assert light_predictor.architectures == ["efficientnet_v2_s"]
    assert light_predictor.temperature == pytest.approx(1.06752441, rel=1e-5)
    assert light_predictor.confident_threshold == pytest.approx(0.80423635, rel=1e-5)
    assert light_predictor.uncertain_threshold == pytest.approx(0.50241256, rel=1e-5)

    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["effnet_path"])
    monkeypatch.setenv("APP_DEVICE", "cpu")
    with TestClient(app) as light_client:
        h = light_client.get("/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["mode"] == "light"
        assert hdata["models_loaded"] == 1
        assert hdata["model_names"] == ["efficientnet_v2_s"]
        assert hdata["temperature"] == pytest.approx(0.9094516382000827, rel=1e-5)
        assert hdata["confident_threshold"] == pytest.approx(0.836335301399231, rel=1e-5)
        assert hdata["uncertain_threshold"] == pytest.approx(0.46765726804733276, rel=1e-5)

        pred = light_client.post("/predict", files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")})
        assert pred.status_code == 200


def test_default_config_yaml_b_models_and_calibration():
    """Verifies app/config.yaml specifies v3 102-class ONNX defaults and app/config.v2.yaml keeps v2."""
    cfg_path = REPO_ROOT / "app" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["mode"] == "ensemble"
    assert cfg["backend"] == "onnx"
    assert cfg["gradcam"] is False
    assert cfg["ensemble_fusion"] == "geometric"
    assert cfg["preprocess_mode"] == "crop"
    assert cfg["ood_method"] == "neg_entropy"
    assert cfg["ood_neg_entropy_threshold"] == pytest.approx(-2.179649)
    assert len(cfg["onnx_models"]) == 3
    assert any("effnetv2_s_fp32.onnx" in p for p in cfg["onnx_models"])
    assert any("dinov2_vitb14_int8.onnx" in p for p in cfg["onnx_models"])
    assert any("bioclip2_vitl14_int8.onnx" in p for p in cfg["onnx_models"])
    assert cfg["weights"] == pytest.approx([0.333333, 0.333333, 0.333334])
    assert cfg["calibration_path"] == "results/v3_ensemble_eval.json"
    assert cfg["ort_allow_spinning"] is False
    assert cfg["ort_intra_op_num_threads"] == 4
    assert cfg["ort_inter_op_num_threads"] == 1
    assert cfg["plant_gate"]["enabled"] is True

    v2_path = REPO_ROOT / "app" / "config.v2.yaml"
    with open(v2_path, "r", encoding="utf-8") as f:
        v2_cfg = yaml.safe_load(f)
    assert v2_cfg["calibration_path"] == "results/stage3/b_v2_ensemble.json"
    assert v2_cfg["weights"] == pytest.approx(
        [0.23103831256354718, 0.3035288108202008, 0.46543287661625204]
    )


def test_ensemble_calibration_math_matches_calibrate_py(synthetic_checkpoints_dir, monkeypatch):
    """Verifies predictor averages member probabilities first, then applies log temperature scaling."""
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
    z1[0] = 3.0
    z2 = np.zeros(38, dtype=np.float32)
    z2[1] = 2.5
    predictor.models = [FixedLogitModel(z1), FixedLogitModel(z2)]
    predictor.architectures = ["m1", "m2"]

    img = Image.new("RGB", (64, 64), color=(0, 128, 0))
    res = predictor.predict(img)

    # Exact calibrate.py pipeline: average softmax probs -> log -> divide by T -> softmax
    p1 = np.exp(z1) / np.sum(np.exp(z1))
    p2 = np.exp(z2) / np.sum(np.exp(z2))
    p_avg = 0.5 * (p1 + p2)
    log_p = np.log(np.clip(p_avg, 1e-12, 1.0))
    scaled = log_p / predictor.temperature
    cal_probs = np.exp(scaled - np.max(scaled))
    cal_probs /= np.sum(cal_probs)

    assert res["confidence"] == pytest.approx(float(np.max(cal_probs)), abs=1e-4)


def test_history_flow(client, sample_leaf_bytes):
    """Verifies predictions are recorded to SQLite and cleared via DELETE /history."""
    # 1. Clear initial history
    del_res = client.delete("/history")
    assert del_res.status_code == 200

    # Verify history is empty
    hist_res = client.get("/history")
    assert hist_res.status_code == 200
    assert len(hist_res.json()) == 0

    # 2. Make prediction
    files = {"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")}
    pred_res = client.post("/predict", files=files)
    assert pred_res.status_code == 200
    pred_data = pred_res.json()

    # 3. Check history has 1 entry
    hist_res = client.get("/history")
    assert hist_res.status_code == 200
    history = hist_res.json()
    assert len(history) == 1
    item = history[0]
    assert item["predicted_class"] == pred_data["predicted_class"]
    assert item["crop"] == pred_data["crop"]
    assert item["condition"] == pred_data["condition"]
    assert item["confidence"] == pred_data["confidence"]
    assert item["status"] == pred_data["status"]
    assert "resnet50" in item["model_name"]
    # Image storage disabled by default
    assert item["image_path"] is None

    # 4. Clear history
    del_res = client.delete("/history")
    assert del_res.status_code == 200
    assert del_res.json()["count"] == 1

    # Verify history empty again
    hist_res = client.get("/history")
    assert len(hist_res.json()) == 0


def test_fusion_model_returns_501_on_gradcam(synthetic_checkpoints_dir, tmp_path, monkeypatch, sample_leaf_bytes):
    """Verifies that an ensemble containing a FusionModel returns HTTP 501 on /gradcam."""
    test_db = str(tmp_path / "fusion_app.db")
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["fusion_path"])
    monkeypatch.setenv("APP_DB", test_db)
    monkeypatch.setenv("APP_DEVICE", "cpu")

    with TestClient(app) as fusion_client:
        files = {"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")}
        response = fusion_client.post("/gradcam", files=files)
        assert response.status_code == 501
        detail = response.json().get("detail", "")
        assert "dual backbones" in detail.lower() or "fusion" in detail.lower()


def test_unloaded_predictor_returns_503(synthetic_checkpoints_dir, tmp_path, monkeypatch, sample_leaf_bytes):
    """Verifies /health, /predict, and /gradcam return HTTP 503 when no models or predictor are loaded."""
    monkeypatch.setenv("APP_CHECKPOINTS", str(tmp_path / "nonexistent_checkpoint.pth"))
    monkeypatch.setenv("APP_CALIBRATION", synthetic_checkpoints_dir["calib_path"])
    monkeypatch.setenv("APP_DB", str(tmp_path / "unloaded_app.db"))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    test_app = create_app()
    with TestClient(test_app) as unloaded_client:
        h_resp = unloaded_client.get("/health")
        assert h_resp.status_code == 503
        h_data = h_resp.json()
        assert h_data["status"] == "error"
        assert h_data["models_loaded"] == 0

        files = {"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")}
        assert unloaded_client.post("/predict", files=files).status_code == 503
        assert unloaded_client.post("/gradcam", files=files).status_code == 503

        # Simulate predictor is None directly
        monkeypatch.setattr(app_module, "predictor", None)
        h_none = unloaded_client.get("/health")
        assert h_none.status_code == 503
        assert h_none.json()["status"] == "error"
        assert h_none.json()["models_loaded"] == 0
        assert unloaded_client.post("/predict", files=files).status_code == 503
        assert unloaded_client.post("/gradcam", files=files).status_code == 503


def test_cors_policy_disabled_wildcard_and_explicit(synthetic_checkpoints_dir, tmp_path, monkeypatch):
    """Verifies CORS stays disabled when empty, disables credentials on '*', and merges config+env."""
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", synthetic_checkpoints_dir["calib_path"])
    monkeypatch.setenv("APP_DB", str(tmp_path / "cors_app.db"))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    # 1. Default / empty -> CORS disabled (no CORSMiddleware attached, no ACAO header)
    monkeypatch.delenv("APP_CORS_ORIGINS", raising=False)
    empty_cfg = tmp_path / "cors_empty.yaml"
    empty_cfg.write_text(yaml.safe_dump({"cors_origins": []}), encoding="utf-8")
    app_disabled = create_app(config_path=empty_cfg)
    assert not any(m.cls.__name__ == "CORSMiddleware" for m in app_disabled.user_middleware)
    with TestClient(app_disabled) as c:
        resp = c.get("/classes", headers={"Origin": "https://evil.example"})
        assert resp.status_code == 200
        assert "access-control-allow-origin" not in resp.headers

    # 2. Wildcard '*' -> CORSMiddleware attached with allow_credentials=False
    monkeypatch.setenv("APP_CORS_ORIGINS", " * ")
    app_wildcard = create_app(config_path=empty_cfg)
    cors_mw = [m for m in app_wildcard.user_middleware if m.cls.__name__ == "CORSMiddleware"]
    assert len(cors_mw) == 1
    assert cors_mw[0].kwargs["allow_credentials"] is False
    with TestClient(app_wildcard) as c:
        resp = c.get("/classes", headers={"Origin": "https://any.example"})
        assert resp.headers.get("access-control-allow-origin") == "*"
        assert resp.headers.get("access-control-allow-credentials") != "true"

    # 3. Explicit origins merged & deduplicated from APP_CORS_ORIGINS + config['cors_origins']
    monkeypatch.setenv("APP_CORS_ORIGINS", " https://a.example , , https://b.example ")
    explicit_cfg = tmp_path / "cors_explicit.yaml"
    explicit_cfg.write_text(
        yaml.safe_dump({"cors_origins": ["https://b.example", "https://c.example"]}),
        encoding="utf-8",
    )
    resolved = resolve_cors_origins({"cors_origins": ["https://b.example", "https://c.example"]})
    assert resolved == ["https://a.example", "https://b.example", "https://c.example"]

    app_explicit = create_app(config_path=explicit_cfg)
    cors_mw_exp = [m for m in app_explicit.user_middleware if m.cls.__name__ == "CORSMiddleware"]
    assert len(cors_mw_exp) == 1
    assert cors_mw_exp[0].kwargs["allow_credentials"] is True
    with TestClient(app_explicit) as c:
        allowed_resp = c.get("/classes", headers={"Origin": "https://c.example"})
        assert allowed_resp.headers.get("access-control-allow-origin") == "https://c.example"
        assert allowed_resp.headers.get("access-control-allow-credentials") == "true"

        blocked_resp = c.get("/classes", headers={"Origin": "https://untrusted.example"})
        assert "access-control-allow-origin" not in blocked_resp.headers


@pytest.mark.parametrize("img_fmt,expected_ext,mime", [
    ("PNG", ".png", "image/png"),
    ("WEBP", ".webp", "image/webp"),
    ("JPEG", ".jpg", "image/jpeg"),
])
def test_store_images_preserves_verified_extension(
    synthetic_checkpoints_dir, tmp_path, monkeypatch, img_fmt, expected_ext, mime
):
    """Verifies APP_STORE_IMAGES=1 saves validated uploads with matching .png/.webp/.jpg extension."""
    upload_dir = tmp_path / "uploads"
    cfg_path = tmp_path / "store_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "checkpoints": [synthetic_checkpoints_dir["resnet_path"]],
            "calibration_path": synthetic_checkpoints_dir["calib_path"],
            "db_path": str(tmp_path / "store_app.db"),
            "store_images": 1,
            "upload_dir": str(upload_dir),
            "device": "cpu",
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", synthetic_checkpoints_dir["calib_path"])
    monkeypatch.setenv("APP_DB", str(tmp_path / "store_app.db"))
    monkeypatch.setenv("APP_STORE_IMAGES", "1")
    monkeypatch.setenv("APP_DEVICE", "cpu")

    img = _make_leaf_image((64, 64))
    buf = io.BytesIO()
    img.save(buf, format=img_fmt)
    raw_bytes = buf.getvalue()

    test_app = create_app(config_path=cfg_path)
    with TestClient(test_app) as store_client:
        res = store_client.post(
            "/predict",
            files={"image": (f"leaf{expected_ext}", raw_bytes, mime)},
            data={"gradcam": "false"},
        )
        assert res.status_code == 200
        history = store_client.get("/history").json()
        assert len(history) == 1
        saved_path = Path(history[0]["image_path"])
        assert saved_path.suffix == expected_ext
        assert saved_path.is_file()
        assert saved_path.read_bytes() == raw_bytes


def _encode_image(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_leaf_image(size=(160, 160), bg_color=(118, 118, 115), lesioned: bool = False) -> Image.Image:
    """Creates a synthetic textured leaf on gray or dark-soil background."""
    w, h = size
    img = Image.new("RGB", size, color=bg_color)
    draw = ImageDraw.Draw(img)
    draw.ellipse([int(w * 0.18), int(h * 0.12), int(w * 0.82), int(h * 0.88)], fill=(45, 138, 46))
    if lesioned:
        # Heavy brown lesion core retaining chlorotic/olive margins and leaf edge
        draw.ellipse([int(w * 0.26), int(h * 0.22), int(w * 0.74), int(h * 0.78)], fill=(104, 72, 42))
        draw.ellipse([int(w * 0.30), int(h * 0.34), int(w * 0.56), int(h * 0.62)], fill=(142, 152, 48))
    else:
        draw.ellipse([int(w * 0.28), int(h * 0.24), int(w * 0.72), int(h * 0.78)], fill=(86, 164, 54))
    draw.line([(w // 2, int(h * 0.16)), (w // 2, int(h * 0.84))], fill=(148, 184, 68), width=max(2, w // 45))
    return img


def _make_scanned_document_image(size=(200, 240), with_small_stamp: bool = False) -> Image.Image:
    """Creates a bright white scanned page with dark horizontal text lines."""
    w, h = size
    img = Image.new("RGB", size, color=(248, 248, 246))
    draw = ImageDraw.Draw(img)
    for y in range(36, h - 24, 24):
        line_w = int(w * (0.72 if (y // 24) % 3 else 0.52))
        draw.rectangle([20, y, 20 + line_w, y + 2], fill=(32, 34, 38))
    if with_small_stamp:
        # Small green logo/header bar (~6% pixels) on a >85% bright white certificate
        draw.rectangle([20, 8, 145, 31], fill=(38, 145, 58))
    return img


def test_plant_gate_unit_classifications():
    """Unit tests verifying check_is_plant across documents, flat/dark frames, and textured leaves."""
    doc_img = _make_scanned_document_image(with_small_stamp=True)
    doc_res = check_is_plant(doc_img)
    assert doc_res.is_plant is False
    assert doc_res.reason == "document_or_achromatic_image"
    assert doc_res.bright_achromatic_ratio > 0.85
    assert 0.05 <= doc_res.foliage_ratio < 0.08

    flat_green = Image.new("RGB", (128, 128), color=(34, 139, 34))
    flat_res = check_is_plant(flat_green)
    assert flat_res.is_plant is False
    assert flat_res.reason == "flat_or_blank_image"

    dark_blank = Image.new("RGB", (128, 128), color=(8, 8, 8))
    dark_res = check_is_plant(dark_blank)
    assert dark_res.is_plant is False
    assert dark_res.reason == "flat_or_blank_image"

    warm_wood = Image.new("RGB", (128, 128), color=(155, 102, 62))
    draw_wood = ImageDraw.Draw(warm_wood)
    for x in range(0, 128, 16):
        draw_wood.line([(x, 0), (x, 128)], fill=(125, 78, 44), width=3)
    wood_res = check_is_plant(warm_wood)
    assert wood_res.is_plant is False
    assert wood_res.reason == "insufficient_foliage"

    lab_leaf = _make_leaf_image((160, 160), bg_color=(175, 175, 175), lesioned=False)
    lab_res = check_is_plant(lab_leaf)
    assert lab_res.is_plant is True
    assert lab_res.reason is None

    soil_lesioned = _make_leaf_image((160, 160), bg_color=(62, 48, 38), lesioned=True)
    soil_res = check_is_plant(soil_lesioned)
    assert soil_res.is_plant is True
    assert soil_res.reason is None

    # Shaded dark leaf (V ~= 0.10, below HSV foliage_min_value=0.12) registers via ExG = 2g - r - b
    shaded_leaf = Image.new("RGB", (160, 160), color=(90, 74, 60))
    draw_shaded = ImageDraw.Draw(shaded_leaf)
    draw_shaded.ellipse([30, 25, 130, 135], fill=(16, 26, 15))
    shaded_res = check_is_plant(shaded_leaf)
    assert shaded_res.is_plant is True
    assert shaded_res.exg_foliage_ratio >= 0.05

    # Deep dark shadow noise (V < 0.06) is excluded from ExG and rejected as blank/insufficient
    dark_shadow = Image.new("RGB", (160, 160), color=(4, 9, 4))
    draw_shadow = ImageDraw.Draw(dark_shadow)
    draw_shadow.rectangle([0, 0, 80, 160], fill=(12, 12, 12))
    shadow_res = check_is_plant(dark_shadow)
    assert shadow_res.is_plant is False
    assert shadow_res.exg_foliage_ratio == 0.0


def test_predict_rejects_scanned_document_skips_ensemble_and_db(client, monkeypatch):
    """Scanned white document with text lines is rejected cleanly without calling ensemble or logging DB."""
    client.delete("/history")

    ensemble_calls = []
    original_predict = app_module.predictor.predict

    def spy_predict(*args, **kwargs):
        ensemble_calls.append((args, kwargs))
        return original_predict(*args, **kwargs)

    monkeypatch.setattr(app_module.predictor, "predict", spy_predict)

    doc_bytes = _encode_image(_make_scanned_document_image(), fmt="JPEG")
    resp = client.post(
        "/predict",
        files={"image": ("certificate.jpg", doc_bytes, "image/jpeg")},
        data={"gradcam": "true"},
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] == "not_a_plant"
    assert data["is_plant"] is False
    assert data["confidence"] == 0.0
    assert data["top3"] == []
    assert data["top_predictions"] == []
    assert data["gradcam_image"] is None
    assert data["rejection_reason"] == "document_or_achromatic_image"
    assert data["message"]
    assert len(ensemble_calls) == 0
    assert client.get("/history").json() == []


def test_predict_rejects_flat_and_dark_frames_without_db_or_upload_storage(
    synthetic_checkpoints_dir, tmp_path, monkeypatch
):
    """Solid flat colors and blank dark frames return not_a_plant and write neither DB rows nor upload files."""
    upload_dir = tmp_path / "gate_uploads"
    db_file = tmp_path / "gate_test.db"
    cfg_path = tmp_path / "gate_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "checkpoints": [synthetic_checkpoints_dir["resnet_path"]],
            "calibration_path": synthetic_checkpoints_dir["calib_path"],
            "db_path": str(db_file),
            "store_images": 1,
            "upload_dir": str(upload_dir),
            "device": "cpu",
            "quality_gate": {"enabled": False},
            "plant_gate": {"enabled": True},
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", synthetic_checkpoints_dir["calib_path"])
    monkeypatch.setenv("APP_DB", str(db_file))
    monkeypatch.setenv("APP_STORE_IMAGES", "1")
    monkeypatch.setenv("APP_DEVICE", "cpu")

    test_app = create_app(config_path=cfg_path)
    with TestClient(test_app) as gate_client:
        for img in (
            Image.new("RGB", (96, 96), color=(34, 139, 34)),
            Image.new("RGB", (96, 96), color=(6, 6, 6)),
        ):
            payload = _encode_image(img, fmt="PNG")
            resp = gate_client.post("/predict", files={"image": ("flat.png", payload, "image/png")})
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "not_a_plant"
            assert body["is_plant"] is False
            assert body["rejection_reason"] == "flat_or_blank_image"
            assert body["confidence"] == 0.0
            assert body["gradcam_image"] is None

        assert gate_client.get("/history").json() == []
        assert list(upload_dir.glob("*")) == []


def test_predict_accepts_leaf_on_gray_and_soil_background(client):
    """Textured green/yellow-green leaf images on gray lab or dark soil pass to the ensemble."""
    client.delete("/history")
    for bg_color, lesioned in [((145, 145, 145), False), ((62, 48, 38), True)]:
        leaf_bytes = _encode_image(_make_leaf_image((160, 160), bg_color=bg_color, lesioned=lesioned), fmt="PNG")
        resp = client.post("/predict", files={"image": ("leaf.png", leaf_bytes, "image/png")})
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_plant"] is True
        assert body["status"] in ("confident", "uncertain", "not_recognised")
        assert len(body["top3"]) == 3

    assert len(client.get("/history").json()) == 2


def test_predict_plant_gate_disabled_bypasses_filter(synthetic_checkpoints_dir, tmp_path, monkeypatch):
    """Setting plant_gate.enabled=false routes even non-plant images straight to the ensemble."""
    cfg_path = tmp_path / "gate_off.yaml"
    db_file = tmp_path / "gate_off.db"
    cfg_path.write_text(
        yaml.safe_dump({
            "checkpoints": [synthetic_checkpoints_dir["resnet_path"]],
            "calibration_path": synthetic_checkpoints_dir["calib_path"],
            "db_path": str(db_file),
            "device": "cpu",
            "plant_gate": {"enabled": False},
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", synthetic_checkpoints_dir["calib_path"])
    monkeypatch.setenv("APP_DB", str(db_file))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    test_app = create_app(config_path=cfg_path)
    with TestClient(test_app) as off_client:
        doc_bytes = _encode_image(_make_scanned_document_image(), fmt="JPEG")
        resp = off_client.post("/predict", files={"image": ("doc.jpg", doc_bytes, "image/jpeg")})
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_plant"] is True
        assert body["status"] in ("confident", "uncertain", "not_recognised")


def test_static_ui_safety_and_localization():
    """Verifies static UI strings are localized across en/te/hi and app.js avoids innerHTML."""
    strings_path = REPO_ROOT / "app" / "static" / "strings.json"
    app_js_path = REPO_ROOT / "app" / "static" / "app.js"
    index_html_path = REPO_ROOT / "app" / "static" / "index.html"

    strings = json.loads(strings_path.read_text(encoding="utf-8"))
    required_keys = (
        "confirm_clear_history",
        "error_clear_history",
        "error_load_history",
        "capture_tip",
        "request_gradcam_toggle",
        "request_weather_toggle",
        "plot_id_label",
        "plot_id_placeholder",
        "status_not_a_plant",
        "status_poor_quality",
        "poor_quality_title",
        "not_a_plant_title",
        "not_a_plant_message",
        "severity_heading",
        "weather_heading",
        "weather_safe",
        "weather_hold",
        "advisory_heading",
        "feedback_prompt",
        "feedback_correct",
        "feedback_incorrect",
        "history_plot_placeholder",
        "history_filter_btn",
    )
    for lang in ("en", "te", "hi"):
        for key in required_keys:
            assert key in strings[lang] and strings[lang][key].strip()

    js_text = app_js_path.read_text(encoding="utf-8")
    html_text = index_html_path.read_text(encoding="utf-8")
    assert "innerHTML" not in js_text
    assert "not_a_plant" in js_text
    assert "poor_quality" in js_text
    assert "/feedback" in js_text
    assert 'data-i18n="capture_tip"' in html_text
    assert 'id="gradcam-request-toggle"' in html_text
    assert 'id="weather-request-toggle"' in html_text
    assert 'id="plot-id-input"' in html_text
    assert 'id="feedback-section"' in html_text
    assert 'id="history-plot-filter"' in html_text


def test_predict_rejects_poor_quality_without_db_and_populates_severity(client, sample_leaf_bytes):
    """Poor-quality photos return status='poor_quality' with retake_tip and skip DB; valid leaves return severity."""
    from PIL import ImageFilter

    client.delete("/history")

    blurry_leaf = _make_leaf_image((160, 160), lesioned=True).filter(ImageFilter.GaussianBlur(radius=6))
    blurry_bytes = _encode_image(blurry_leaf, fmt="PNG")
    rej_resp = client.post("/predict", files={"image": ("blurry.png", blurry_bytes, "image/png")})
    assert rej_resp.status_code == 200
    rej_data = rej_resp.json()
    assert rej_data["status"] == "poor_quality"
    assert rej_data["is_plant"] is None
    assert rej_data["rejection_reason"] == "image_too_blurry"
    assert rej_data["message"]
    assert rej_data["retake_tip"]
    assert rej_data["severity"] is None
    assert client.get("/history").json() == []

    ok_resp = client.post(
        "/predict",
        files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")},
        data={"gradcam": "true"},
    )
    assert ok_resp.status_code == 200
    ok_data = ok_resp.json()
    assert ok_data["status"] in ("confident", "uncertain", "not_recognised")
    assert ok_data["retake_tip"] is None
    assert ok_data["severity"] is not None
    assert ok_data["severity"]["tier"] in ("healthy", "mild", "moderate", "severe", "unknown")
    assert ok_data["advisory"] is not None
    assert ok_data["weather"] is None


def test_plot_id_history_migration_and_filtering(synthetic_checkpoints_dir, tmp_path, monkeypatch, sample_leaf_bytes):
    """Legacy SQLite DB without plot_id migrates safely and GET /history filters by plot_id."""
    import sqlite3

    legacy_db = tmp_path / "legacy.db"
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.execute(
            """
            CREATE TABLE history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                model_name TEXT NOT NULL,
                image_path TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO history (created_at, predicted_class, confidence, status, model_name, image_path)
            VALUES ('2026-01-01T00:00:00+00:00', 'Tomato___healthy', 0.91, 'confident', 'resnet50', NULL)
            """
        )
        conn.commit()

    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", synthetic_checkpoints_dir["calib_path"])
    monkeypatch.setenv("APP_DB", str(legacy_db))
    monkeypatch.setenv("APP_FEEDBACK_DIR", str(tmp_path / "fb"))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    test_app = create_app()
    with TestClient(test_app) as c:
        r_a = c.post(
            "/predict",
            files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")},
            data={"plot_id": "plot-A"},
        )
        assert r_a.status_code == 200

        r_b = c.post(
            "/predict",
            files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")},
            data={"plot_id": "plot-B"},
        )
        assert r_b.status_code == 200

        all_hist = c.get("/history").json()
        assert len(all_hist) == 3

        only_a = c.get("/history", params={"plot_id": "plot-A"}).json()
        assert len(only_a) == 1
        assert only_a[0]["plot_id"] == "plot-A"
        assert "severity_tier" in only_a[0]
        assert "affected_area_pct" in only_a[0]
        assert only_a[0]["severity_tier"] == r_a.json()["severity"]["tier"]

        only_b = c.get("/history", params={"plot_id": "plot-B"}).json()
        assert len(only_b) == 1
        assert only_b[0]["plot_id"] == "plot-B"


def test_predict_localized_advisory_and_enriched_telemetry_log(client, sample_leaf_bytes, caplog):
    """POST /predict supports lang=te/hi and emits enriched backend/crop/energy telemetry."""
    import logging

    with caplog.at_level(logging.INFO, logger="app.main"):
        caplog.clear()
        res_te = client.post(
            "/predict",
            files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")},
            data={"lang": "te", "crop": "Tomato"},
        )
        assert res_te.status_code == 200
        body_te = res_te.json()
        assert body_te["advisory"] is not None
        assert any("\u0c00" <= ch <= "\u0c7f" for ch in body_te["advisory"]["summary"])

        logs = [
            json.loads(rec.getMessage())
            for rec in caplog.records
            if rec.name == "app.main" and rec.getMessage().startswith("{")
        ]
        assert len(logs) == 1
        assert logs[0]["backend"] == "pytorch"
        assert logs[0]["crop_filter"] == "Tomato"
        assert isinstance(logs[0]["needs_crop_confirmation"], bool)
        assert "energy_score" in logs[0]

    res_hi = client.post(
        "/predict",
        files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")},
        data={"lang": "hi"},
    )
    assert res_hi.status_code == 200
    body_hi = res_hi.json()
    assert body_hi["advisory"] is not None
    assert any("\u0900" <= ch <= "\u097f" for ch in body_hi["advisory"]["summary"])


def test_predict_with_mocked_weather_and_graceful_fallback(client, sample_leaf_bytes, monkeypatch):
    """Optional lat/lon populates weather on /predict and degrades gracefully on error."""
    import urllib.error
    import urllib.request

    class _FakeResp:
        def __init__(self, payload: dict):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=2.5: _FakeResp({
            "hourly": {
                "precipitation_probability": [15] * 48,
                "wind_speed_10m": [10.0] * 48,
                "relative_humidity_2m": [84] * 48,
            }
        }),
    )

    resp = client.post(
        "/predict",
        files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")},
        data={"lat": "17.385", "lon": "78.4867"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["weather"] is not None
    assert body["weather"]["available"] is True
    assert body["weather"]["spray_safe"] is True
    assert body["weather"]["fungal_risk_alert"] is True
    assert body["weather"]["source"] == "open-meteo"

    # Network failure still returns 200 with available=False
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=2.5: (_ for _ in ()).throw(urllib.error.URLError("offline")),
    )
    resp_offline = client.post(
        "/predict",
        files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")},
        data={"lat": "17.385", "lon": "78.4867"},
    )
    assert resp_offline.status_code == 200
    body_offline = resp_offline.json()
    assert body_offline["weather"]["available"] is False
    assert body_offline["weather"]["spray_safe"] is None


def test_feedback_endpoint_persists_sqlite_and_jsonl(synthetic_checkpoints_dir, tmp_path, monkeypatch):
    """POST /feedback writes to SQLite feedback table and appends JSONL to feedback_dir."""
    from app.db import get_feedback

    db_file = tmp_path / "fb_app.db"
    fb_dir = tmp_path / "feedback_out"
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", synthetic_checkpoints_dir["calib_path"])
    monkeypatch.setenv("APP_DB", str(db_file))
    monkeypatch.setenv("APP_FEEDBACK_DIR", str(fb_dir))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    test_app = create_app()
    with TestClient(test_app) as fb_client:
        res = fb_client.post(
            "/feedback",
            json={
                "request_id": "req-123",
                "predicted_class": "Tomato___Early_blight",
                "is_correct": False,
                "corrected_label": "Tomato___Septoria_leaf_spot",
                "notes": "Small gray centers with black pycnidia",
                "plot_id": "north-plot-2",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "recorded"
        assert body["is_correct"] is False
        assert body["corrected_label"] == "Tomato___Septoria_leaf_spot"
        assert body["plot_id"] == "north-plot-2"
        assert body["queued_jsonl"] is True

        rows = get_feedback(str(db_file), plot_id="north-plot-2")
        assert len(rows) == 1
        assert rows[0]["request_id"] == "req-123"
        assert rows[0]["corrected_label"] == "Tomato___Septoria_leaf_spot"

        jsonl_path = fb_dir / "feedback_queue.jsonl"
        assert jsonl_path.is_file()
        lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1
        assert lines[0]["predicted_class"] == "Tomato___Early_blight"
        assert lines[0]["plot_id"] == "north-plot-2"


def test_calibration_weights_auto_loaded_unless_overridden(synthetic_checkpoints_dir, tmp_path, monkeypatch):
    """Calibration JSON weights auto-load when APP_WEIGHTS is unset and length matches checkpoints."""
    calib_with_weights = tmp_path / "calib_weights.json"
    calib_with_weights.write_text(
        json.dumps({
            "temperature": 0.8220,
            "operating_points": {
                "youden_j": {"threshold": 0.7858},
                "keep_90_known": {"threshold": 0.4325},
            },
            "weights": [0.25, 0.75],
        }),
        encoding="utf-8",
    )
    two_ckpts = f"{synthetic_checkpoints_dir['resnet_path']},{synthetic_checkpoints_dir['effnet_path']}"
    monkeypatch.setenv("APP_CHECKPOINTS", two_ckpts)
    monkeypatch.setenv("APP_CALIBRATION", str(calib_with_weights))
    monkeypatch.setenv("APP_DEVICE", "cpu")
    monkeypatch.delenv("APP_WEIGHTS", raising=False)

    auto_predictor = PlantDiseasePredictor()
    assert auto_predictor._resolve_model_weights() == pytest.approx([0.25, 0.75])

    # Explicit APP_WEIGHTS takes precedence over calibration JSON weights
    monkeypatch.setenv("APP_WEIGHTS", "0.9,0.1")
    override_predictor = PlantDiseasePredictor()
    assert override_predictor._resolve_model_weights() == pytest.approx([0.9, 0.1])

    # Mismatched calibration weights length is ignored safely
    monkeypatch.delenv("APP_WEIGHTS", raising=False)
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    single_predictor = PlantDiseasePredictor()
    assert single_predictor._resolve_model_weights() == pytest.approx([1.0])


def test_crop_masking_and_hierarchical_crop_sum_guardrail(synthetic_checkpoints_dir, tmp_path, monkeypatch):
    """Tests crop masking (Corn cannot return Apple) and crop-sum ambiguity downgrade."""
    calib = tmp_path / "calib.json"
    calib.write_text(
        json.dumps({
            "temperature": 1.0,
            "operating_points": {
                "youden_j": {"threshold": 0.50},
                "keep_90_known": {"threshold": 0.30},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", str(calib))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    class AmbiguousLogitModel(nn.Module):
        def __init__(self, logits_vec):
            super().__init__()
            self.register_buffer("logits_vec", torch.tensor(logits_vec, dtype=torch.float32))

        def forward(self, x):
            return self.logits_vec.unsqueeze(0).expand(x.shape[0], -1)

    predictor = PlantDiseasePredictor()
    c2i = predictor.class_to_idx
    apple_idx = c2i["Apple___Apple_scab"]
    corn_nlb = c2i["Corn_(maize)___Northern_Leaf_Blight"]
    corn_rust = c2i["Corn_(maize)___Common_rust_"]

    # Case 1: Top-1 class is Apple (prob ~0.52 >= 0.50), while Corn sum across 2 classes (~0.45) makes margin < 0.25
    logits = np.full(len(c2i), -10.0, dtype=np.float32)
    logits[apple_idx] = 2.0
    logits[corn_nlb] = 1.2
    logits[corn_rust] = 1.15
    predictor.models = [AmbiguousLogitModel(logits)]
    predictor.architectures = ["fixed"]

    img = _make_leaf_image((128, 128))
    auto_res = predictor.predict(img)
    assert auto_res["predicted_class"] == "Apple___Apple_scab"
    assert auto_res["status"] == "uncertain"
    assert auto_res["needs_crop_confirmation"] is True
    assert auto_res["crop_filter"] is None
    assert len(auto_res["candidate_crops"]) == 2
    assert {c["crop"] for c in auto_res["candidate_crops"]} == {"Apple", "Corn (maize)"}

    # Case 2: Supplying crop="Corn (maize)" masks Apple out and returns Corn confidently
    corn_res = predictor.predict(img, crop="Corn (maize)")
    assert corn_res["crop"] == "Corn (maize)"
    assert corn_res["predicted_class"] == "Corn_(maize)___Northern_Leaf_Blight"
    assert corn_res["crop_filter"] == "Corn (maize)"
    assert corn_res["needs_crop_confirmation"] is False
    assert all(item["crop"] == "Corn (maize)" for item in corn_res["top3"])

    # Case 3: Top-1 class is Apple, but argmax P(Crop) is Corn (two Corn classes sum higher than Apple)
    logits_flip = np.full(len(c2i), -10.0, dtype=np.float32)
    logits_flip[apple_idx] = 2.0
    logits_flip[corn_nlb] = 1.65
    logits_flip[corn_rust] = 1.65
    predictor.models = [AmbiguousLogitModel(logits_flip)]
    flip_res = predictor.predict(img)
    assert flip_res["predicted_class"] == "Apple___Apple_scab"
    assert flip_res["status"] == "uncertain"
    assert flip_res["needs_crop_confirmation"] is True
    assert flip_res["candidate_crops"][0]["crop"] == "Corn (maize)"


def test_predict_endpoint_crop_filter_and_validation(client, sample_leaf_bytes):
    """POST /predict supports crop filter form parameter and rejects invalid crops with HTTP 400."""
    files = {"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")}
    resp = client.post(
        "/predict",
        files=files,
        data={"gradcam": "false", "crop": "Corn (maize)"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["crop"] == "Corn (maize)"
    assert body["crop_filter"] == "Corn (maize)"
    assert body["needs_crop_confirmation"] is False
    assert all(item["crop"] == "Corn (maize)" for item in body["top3"])

    bad_resp = client.post(
        "/predict",
        files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")},
        data={"crop": "Banana"},
    )
    assert bad_resp.status_code == 400


def test_plant_gate_rejects_flat_green_ui_card():
    """Hardened plant_gate rejects synthetic flat green UI graphics on bright neutral backgrounds."""
    green_ui = Image.new("RGB", (224, 224), color=(240, 244, 242))
    draw = ImageDraw.Draw(green_ui)
    draw.rectangle([20, 40, 200, 90], fill=(45, 165, 75))
    draw.rectangle([20, 120, 160, 170], fill=(35, 145, 65))
    res = check_is_plant(green_ui)
    assert res.is_plant is False
    assert res.reason == "document_or_achromatic_image"


def test_energy_ood_gating_crop_filter_invariance_and_fallback(
    synthetic_checkpoints_dir, tmp_path, monkeypatch, sample_leaf_bytes
):
    """Tests Energy OOD gating, crop_filter energy invariance, /health metadata, and fallback."""

    class FixedLogitModel(nn.Module):
        def __init__(self, logits_vec):
            super().__init__()
            self.register_buffer("logits_vec", torch.tensor(logits_vec, dtype=torch.float32))

        def forward(self, x):
            return self.logits_vec.unsqueeze(0).expand(x.shape[0], -1)

    calib_energy = tmp_path / "calib_energy.json"
    calib_energy.write_text(
        json.dumps({
            "temperature": 0.8220,
            "operating_points": {
                "youden_j": {"threshold": 0.7858},
                "keep_90_known": {"threshold": 0.4325},
            },
            "energy_threshold": 4.0256,
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", str(calib_energy))
    monkeypatch.setenv("APP_DEVICE", "cpu")

    predictor = PlantDiseasePredictor()
    assert predictor.energy_threshold == pytest.approx(4.0256)
    c2i = predictor.class_to_idx
    apple_idx = c2i["Apple___Apple_scab"]
    corn_nlb = c2i["Corn_(maize)___Northern_Leaf_Blight"]
    img = _make_leaf_image((128, 128))

    # 1. Low-energy logit vector with high MSP (~0.92 >= 0.7858) -> demoted to not_recognised
    low_energy_logits = np.full(len(c2i), -3.0, dtype=np.float32)
    low_energy_logits[apple_idx] = 2.0
    predictor.models = [FixedLogitModel(low_energy_logits)]
    predictor.architectures = ["fixed"]
    low_res = predictor.predict(img)
    assert low_res["confidence"] >= 0.7858
    assert low_res["energy_score"] < 4.0256
    assert low_res["status"] == "not_recognised"
    assert low_res["needs_crop_confirmation"] is False

    # 2. Ambiguous multi-crop low-energy vector also stays not_recognised with needs_crop_confirmation=False
    ambig_low_logits = np.full(len(c2i), -3.0, dtype=np.float32)
    ambig_low_logits[apple_idx] = 2.0
    ambig_low_logits[corn_nlb] = 1.5
    predictor.models = [FixedLogitModel(ambig_low_logits)]
    ambig_res = predictor.predict(img)
    assert ambig_res["energy_score"] < 4.0256
    assert ambig_res["status"] == "not_recognised"
    assert ambig_res["needs_crop_confirmation"] is False

    # 3. High-energy logit vector passes Energy gate; crop_filter masking leaves energy_score identical
    high_energy_logits = np.full(len(c2i), -2.0, dtype=np.float32)
    high_energy_logits[apple_idx] = 5.5
    high_energy_logits[corn_nlb] = 2.0
    predictor.models = [FixedLogitModel(high_energy_logits)]
    auto_res = predictor.predict(img)
    crop_res = predictor.predict(img, crop="Corn (maize)")
    assert auto_res["energy_score"] > 4.0256
    assert auto_res["status"] == "confident"
    assert crop_res["energy_score"] == pytest.approx(auto_res["energy_score"], abs=1e-6)

    # 4. Graceful fallback when energy_threshold is absent from calibration JSON
    calib_legacy = tmp_path / "calib_no_energy.json"
    calib_legacy.write_text(
        json.dumps({
            "temperature": 0.8220,
            "operating_points": {
                "youden_j": {"threshold": 0.7858},
                "keep_90_known": {"threshold": 0.4325},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_CALIBRATION", str(calib_legacy))
    legacy_pred = PlantDiseasePredictor()
    assert legacy_pred.energy_threshold is None
    legacy_pred.models = [FixedLogitModel(low_energy_logits)]
    legacy_pred.architectures = ["fixed"]
    legacy_res = legacy_pred.predict(img)
    assert legacy_res["status"] == "confident"
    assert isinstance(legacy_res["energy_score"], float)

    # 5. FastAPI /health and /predict expose energy_threshold & energy_score
    monkeypatch.setenv("APP_CALIBRATION", str(calib_energy))
    monkeypatch.setenv("APP_DB", str(tmp_path / "energy_api.db"))
    test_app = create_app()
    with TestClient(test_app) as energy_client:
        h = energy_client.get("/health").json()
        assert h["calibration"]["energy_threshold"] == pytest.approx(4.0256)
        p = energy_client.post("/predict", files={"image": ("leaf.jpg", sample_leaf_bytes, "image/jpeg")}).json()
        assert isinstance(p["energy_score"], float)


def test_v3_geometric_fusion_and_neg_entropy_ood_gate(
    synthetic_checkpoints_dir, tmp_path, monkeypatch
):
    """Verifies geometric mean fusion, linear_mean_negative_entropy OOD gating, and v3 102-class labels."""
    from app.labels import get_all_classes

    v3_classes = get_all_classes()
    assert len(v3_classes) == 102
    assert any(c["class_name"] == "Rice___Leaf_blast" for c in v3_classes)

    class FixedLogitModel(nn.Module):
        def __init__(self, logits_vec):
            super().__init__()
            self.register_buffer("logits_vec", torch.tensor(logits_vec, dtype=torch.float32))

        def forward(self, x):
            return self.logits_vec.unsqueeze(0).expand(x.shape[0], -1)

    monkeypatch.setenv("APP_CHECKPOINTS", synthetic_checkpoints_dir["resnet_path"])
    monkeypatch.setenv("APP_CALIBRATION", str(REPO_ROOT / "results" / "v3_ensemble_eval.json"))
    monkeypatch.setenv("APP_ENSEMBLE_FUSION", "geometric")
    monkeypatch.setenv("APP_OOD_METHOD", "neg_entropy")
    monkeypatch.setenv("APP_TEMPERATURE", "1.0")
    monkeypatch.setenv("APP_CONFIDENT_THRESHOLD", "0.60")
    monkeypatch.setenv("APP_UNCERTAIN_THRESHOLD", "0.30")
    monkeypatch.setenv("APP_DEVICE", "cpu")

    predictor = PlantDiseasePredictor()
    assert predictor.ood_method == "neg_entropy"
    assert predictor.neg_entropy_threshold == pytest.approx(-2.179649)
    assert predictor.ensemble_fusion == "geometric"

    img = _make_leaf_image((128, 128))
    c2i = predictor.class_to_idx
    n_cls = len(c2i)

    # Peaked ID logits -> neg_entropy close to 0 (> -2.179649) -> confident
    id_logits = np.full(n_cls, -5.0, dtype=np.float32)
    id_logits[0] = 6.0
    predictor.models = [FixedLogitModel(id_logits), FixedLogitModel(id_logits)]
    predictor.architectures = ["m1", "m2"]
    predictor.weights = [0.5, 0.5]
    id_res = predictor.predict(img)
    assert id_res["ood_method"] == "neg_entropy"
    assert id_res["ood_score"] > -2.179649
    assert id_res["status"] == "confident"

    # Flat/uncertain logits across many classes -> neg_entropy < -2.179649 -> not_recognised
    ood_logits = np.zeros(n_cls, dtype=np.float32)
    predictor.models = [FixedLogitModel(ood_logits), FixedLogitModel(ood_logits)]
    ood_res = predictor.predict(img)
    assert ood_res["ood_score"] < -2.179649
    assert ood_res["status"] == "not_recognised"
