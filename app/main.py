"""
FastAPI Application for Plant Disease Detection.
Serves prediction APIs, Grad-CAM visualizations, diagnosis history,
and the responsive mobile-first static interface.
"""

import io
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import anyio
import yaml
from fastapi import (
    APIRouter,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.db import clear_history, get_history, init_db, save_prediction
from app.labels import get_all_classes, parse_label
from app.plant_gate import check_is_plant
from app.predictor import PlantDiseasePredictor
from app.schemas import (
    CalibrationInfo,
    ClassItem,
    DeleteHistoryResponse,
    HealthResponse,
    HistoryItem,
    LoadedModelInfo,
    PredictionResponse,
)

logger = logging.getLogger("app.main")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
FORMAT_EXTENSIONS: Dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}

# Global predictor and config references
predictor: Optional[PlantDiseasePredictor] = None
app_config: Dict[str, Any] = {}
db_path: str = "app.db"
store_images: bool = False
upload_dir: Path = Path("app/uploads")
max_upload_bytes: int = 5 * 1024 * 1024  # 5 MB
max_image_pixels: int = 25_000_000      # 25 MP


def load_raw_app_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads raw YAML configuration dictionary from config_path or default app config."""
    target = config_path or DEFAULT_CONFIG_PATH
    if not target.is_file():
        return {}
    with open(target, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_cors_origins(config: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Parses APP_CORS_ORIGINS and merges with config['cors_origins'], preserving order
    and deduplicating entries. Returns [] when CORS is disabled.
    """
    env_raw = os.environ.get("APP_CORS_ORIGINS", "")
    env_origins = [o.strip() for o in env_raw.split(",") if o.strip()]

    cfg_raw = (config or {}).get("cors_origins", [])
    if isinstance(cfg_raw, str):
        cfg_origins = [o.strip() for o in cfg_raw.split(",") if o.strip()]
    elif isinstance(cfg_raw, (list, tuple, set)):
        cfg_origins = [str(o).strip() for o in cfg_raw if str(o).strip()]
    else:
        cfg_origins = []

    merged: List[str] = []
    seen = set()
    for origin in [*env_origins, *cfg_origins]:
        if origin not in seen:
            seen.add(origin)
            merged.append(origin)
    return merged


def configure_cors(target_app: FastAPI, origins: List[str]) -> None:
    """Attaches CORSMiddleware only when origins is non-empty; disables credentials for '*'."""
    if not origins:
        return
    target_app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=("*" not in origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )


def _require_loaded_predictor() -> PlantDiseasePredictor:
    """Ensures predictor is initialized with at least one loaded model checkpoint."""
    if predictor is None or len(predictor.models) == 0:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model service unavailable: no model checkpoints loaded.",
        )
    return predictor


def _unloaded_health_response() -> JSONResponse:
    """Builds HTTP 503 HealthResponse payload when predictor or checkpoints are unavailable."""
    if predictor is None:
        thresholds_map = {"confident": 0.5, "uncertain": 0.25}
        calib_info = CalibrationInfo(
            temperature=1.0,
            threshold=0.5,
            confident_threshold=0.5,
            uncertain_threshold=0.25,
            thresholds=thresholds_map,
            operating_points=None,
            source=None,
        )
        payload = HealthResponse(
            status="error",
            mode="ensemble",
            device="cpu",
            models_loaded=0,
            model_names=[],
            loaded_models=[],
            calibration=calib_info,
            temperature=1.0,
            threshold=0.5,
            confident_threshold=0.5,
            uncertain_threshold=0.25,
            thresholds=thresholds_map,
        )
    else:
        thresholds_map = {
            "confident": predictor.confident_threshold,
            "uncertain": predictor.uncertain_threshold,
        }
        calib_info = CalibrationInfo(
            temperature=predictor.temperature,
            threshold=predictor.confident_threshold,
            confident_threshold=predictor.confident_threshold,
            uncertain_threshold=predictor.uncertain_threshold,
            thresholds=thresholds_map,
            operating_points=predictor.operating_points or None,
            source=str(predictor.calibration_path) if predictor.calibration_path else None,
        )
        payload = HealthResponse(
            status="error",
            mode=predictor.mode,
            device=str(predictor.device),
            models_loaded=0,
            model_names=[],
            loaded_models=[],
            calibration=calib_info,
            temperature=predictor.temperature,
            threshold=predictor.confident_threshold,
            confident_threshold=predictor.confident_threshold,
            uncertain_threshold=predictor.uncertain_threshold,
            thresholds=thresholds_map,
        )
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload.model_dump())


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Application startup and shutdown lifecycle management."""
    global predictor, app_config, db_path, store_images, upload_dir, max_upload_bytes, max_image_pixels

    cfg_path = getattr(fastapi_app.state, "config_path", None)
    predictor = PlantDiseasePredictor(config_path=cfg_path)
    app_config = predictor.raw_config

    db_path = os.environ.get("APP_DB", app_config.get("db_path", "app.db"))
    init_db(db_path)

    env_store = os.environ.get("APP_STORE_IMAGES", str(app_config.get("store_images", 0))).strip().lower()
    store_images = env_store in ("1", "true", "yes")

    cfg_upload_dir = app_config.get("upload_dir", "app/uploads")
    upload_dir = Path(cfg_upload_dir)
    if store_images:
        upload_dir.mkdir(parents=True, exist_ok=True)

    max_upload_bytes = int(app_config.get("max_upload_bytes", 5242880))
    max_image_pixels = int(app_config.get("max_image_pixels", 25000000))

    logger.info(
        "Plant Disease Detection service ready. Mode=%s, Device=%s, Models=%d, T=%.4f, Confident>=%.4f, Uncertain>=%.4f, StoreImages=%s",
        predictor.mode, predictor.device, len(predictor.models),
        predictor.temperature, predictor.confident_threshold, predictor.uncertain_threshold, store_images,
    )
    yield


async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled error processing %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error", "detail": "An internal error occurred during processing."},
    )


async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail if isinstance(exc.detail, str) else "Error", "detail": exc.detail},
    )


async def validate_and_load_image(file: UploadFile) -> Image.Image:
    """
    Validates uploaded file size, checks MIME/magic bytes using Pillow,
    and returns verified PIL Image with raw bytes and detected format attached.
    """
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum limit of {max_upload_bytes // (1024 * 1024)} MB.",
        )

    try:
        test_img = Image.open(io.BytesIO(contents))
        img_format = test_img.format
        test_img.verify()

        pil_img = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid or readable image file.",
        )

    normalized_fmt = (img_format or "").upper()
    if normalized_fmt not in FORMAT_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format: {img_format}. Allowed formats: {', '.join(FORMAT_EXTENSIONS.keys())}.",
        )

    width, height = pil_img.size
    if width * height > max_image_pixels:
        raise HTTPException(
            status_code=400,
            detail=f"Image resolution ({width}x{height}) exceeds maximum limit of {max_image_pixels} pixels.",
        )

    pil_img._raw_bytes = contents
    pil_img._img_format = normalized_fmt
    return pil_img


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def get_health():
    """Returns system status, mode, loaded model architectures, device, and calibration thresholds."""
    if predictor is None or len(predictor.models) == 0:
        return _unloaded_health_response()

    loaded_info = [
        LoadedModelInfo(architecture=arch, path=p)
        for arch, p in zip(predictor.architectures, predictor.loaded_model_paths)
    ]
    thresholds_map = {
        "confident": predictor.confident_threshold,
        "uncertain": predictor.uncertain_threshold,
    }
    calib_info = CalibrationInfo(
        temperature=predictor.temperature,
        threshold=predictor.confident_threshold,
        confident_threshold=predictor.confident_threshold,
        uncertain_threshold=predictor.uncertain_threshold,
        thresholds=thresholds_map,
        operating_points=predictor.operating_points or None,
        source=str(predictor.calibration_path) if predictor.calibration_path else None,
    )
    return HealthResponse(
        status="ok",
        mode=predictor.mode,
        device=str(predictor.device),
        models_loaded=len(predictor.models),
        model_names=predictor.architectures,
        loaded_models=loaded_info,
        calibration=calib_info,
        temperature=predictor.temperature,
        threshold=predictor.confident_threshold,
        confident_threshold=predictor.confident_threshold,
        uncertain_threshold=predictor.uncertain_threshold,
        thresholds=thresholds_map,
    )


@router.get("/classes", response_model=List[ClassItem])
async def get_classes():
    """Returns list of all 38 unified classes with crop, condition, and healthy indicator."""
    classes = get_all_classes()
    return [ClassItem(**c) for c in classes]


@router.post("/predict", response_model=PredictionResponse)
async def predict_disease(
    image: UploadFile = File(...),
    gradcam: bool = Form(False),
):
    """
    Classifies a crop leaf image, returning predicted disease, confidence,
    status classification, top-3 differential diagnoses, and optional Grad-CAM overlay.
    """
    active_predictor = _require_loaded_predictor()
    pil_img = await validate_and_load_image(image)

    gate_cfg = app_config.get("plant_gate") if isinstance(app_config.get("plant_gate"), dict) else {}
    if gate_cfg.get("enabled", True):
        t_gate = time.perf_counter()
        gate_res = await anyio.to_thread.run_sync(check_is_plant, pil_img, gate_cfg)
        if not gate_res.is_plant:
            gate_latency_ms = round((time.perf_counter() - t_gate) * 1000.0, 2)
            caution = str(app_config.get(
                "caution_text",
                "This diagnosis is a preliminary screening aid and not a certified expert diagnosis. For severe crop symptoms, consult a certified local agricultural extension officer or agronomist.",
            ))
            logger.info(
                "Rejected non-plant upload (%s): foliage=%.4f bright_ach=%.4f std=%.4f",
                gate_res.reason,
                gate_res.foliage_ratio,
                gate_res.bright_achromatic_ratio,
                gate_res.color_std,
            )
            return PredictionResponse(
                request_id=str(uuid.uuid4()),
                is_plant=False,
                predicted_class="Not_a_plant",
                crop="Unknown",
                condition="Not a plant leaf",
                healthy=False,
                confidence=0.0,
                status="not_a_plant",
                top3=[],
                top_3=[],
                top_predictions=[],
                latency_ms=gate_latency_ms,
                inference_latency_ms=0.0,
                model_names=[],
                caution=caution,
                gradcam_image=None,
                rejection_reason=gate_res.reason,
                message=gate_res.message,
            )

    try:
        result = await anyio.to_thread.run_sync(active_predictor.predict, pil_img, gradcam)
    except NotImplementedError as e:
        raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

    saved_img_path = None
    if store_images and hasattr(pil_img, "_raw_bytes"):
        ext = FORMAT_EXTENSIONS.get(getattr(pil_img, "_img_format", "JPEG"), ".jpg")
        filename = f"{uuid.uuid4().hex}{ext}"
        target_path = upload_dir / filename
        try:
            with open(target_path, "wb") as f:
                f.write(pil_img._raw_bytes)
            saved_img_path = str(target_path)
        except Exception as e:
            logger.warning("Failed to store image to %s: %s", target_path, e)

    model_repr = "+".join(active_predictor.architectures) if active_predictor.architectures else "unknown"
    save_prediction(
        db_path=db_path,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        status=result["status"],
        model_name=model_repr,
        image_path=saved_img_path,
    )

    req_id = str(uuid.uuid4())
    result["request_id"] = req_id
    result.setdefault("is_plant", True)
    return PredictionResponse(**result)


@router.post("/gradcam")
async def generate_gradcam_overlay(image: UploadFile = File(...)):
    """
    Generates and returns Grad-CAM heatmap overlay as image/png bytes directly.
    Returns HTTP 501 Not Implemented if the ensemble contains a fusion model.
    """
    active_predictor = _require_loaded_predictor()
    pil_img = await validate_and_load_image(image)

    try:
        cam_bytes = await anyio.to_thread.run_sync(active_predictor.generate_gradcam, pil_img)
    except NotImplementedError as e:
        raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

    return Response(content=cam_bytes, media_type="image/png")


@router.get("/history", response_model=List[HistoryItem])
async def list_history(limit: int = Query(50, ge=1, le=500)):
    """Retrieves recent diagnosis predictions from the SQLite database."""
    raw_items = get_history(db_path, limit=limit)
    history_items = []
    for item in raw_items:
        crop, cond, healthy = parse_label(item["predicted_class"])
        ts = item.get("created_at", "")
        history_items.append(
            HistoryItem(
                id=item["id"],
                timestamp=ts,
                created_at=ts,
                predicted_class=item["predicted_class"],
                crop=crop,
                condition=cond,
                healthy=healthy,
                confidence=float(item["confidence"]),
                status=item["status"],
                model_name=item["model_name"],
                image_path=item.get("image_path"),
            )
        )
    return history_items


@router.delete("/history", response_model=DeleteHistoryResponse)
async def delete_history():
    """Clears all records from the diagnosis history database."""
    deleted_count = clear_history(db_path, upload_dir=str(upload_dir) if store_images else None)
    return DeleteHistoryResponse(status="deleted", count=deleted_count)


def create_app(config_path: Optional[Path] = None) -> FastAPI:
    """Application factory wiring lifespan, optional CORS policy, API routes, and static UI."""
    application = FastAPI(
        title="Plant Disease Detection API",
        description="High-precision plant disease screening and differential diagnosis API with Grad-CAM explainability.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.config_path = config_path

    raw_cfg = load_raw_app_config(config_path)
    configure_cors(application, resolve_cors_origins(raw_cfg))

    application.add_exception_handler(Exception, global_exception_handler)
    application.add_exception_handler(HTTPException, http_exception_handler)
    application.include_router(router)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        application.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

    return application


app = create_app()
