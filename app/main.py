"""
FastAPI Application for Plant Disease Detection.
Serves prediction APIs, Grad-CAM visualizations, diagnosis history,
and the responsive mobile-first static interface.
"""

import io
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import anyio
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

from app.db import clear_history, get_history, init_db, save_feedback, save_prediction
from app.labels import get_all_classes, get_class_info, parse_label
from app.pipeline import DiagnosisPipeline
from app.predictor import PlantDiseasePredictor
from app.schemas import (
    CalibrationInfo,
    ClassItem,
    DeleteHistoryResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    HistoryItem,
    LoadedModelInfo,
    PredictionResponse,
)
from app.settings import (
    AppSettings,
    load_settings,
    merge_cors_origins,
)
from app.weather import check_spray_weather

logger = logging.getLogger("app.main")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

FORMAT_EXTENSIONS: Dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}

# Global predictor, pipeline, and config references
predictor: Optional[PlantDiseasePredictor] = None
pipeline: Optional[DiagnosisPipeline] = None
app_settings: Optional[AppSettings] = None
app_config: Dict[str, Any] = {}
db_path: str = "app.db"
store_images: bool = False
upload_dir: Path = Path("app/uploads")
feedback_dir: Path = Path("app")
weather_timeout_sec: float = 2.5
max_upload_bytes: int = 5 * 1024 * 1024  # 5 MB
max_image_pixels: int = 25_000_000      # 25 MP


def resolve_cors_origins(config: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Parses APP_CORS_ORIGINS and merges with config['cors_origins'], preserving order
    and deduplicating entries. Returns [] when CORS is disabled.
    """
    return merge_cors_origins(
        env_raw=os.environ.get("APP_CORS_ORIGINS", ""),
        cfg_raw=(config or {}).get("cors_origins", []),
    )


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
    if predictor is None or predictor.loaded_model_count == 0:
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
            backend="pytorch",
            device="cpu",
            models_loaded=0,
            model_names=[],
            weights=[],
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
            energy_threshold=getattr(predictor, "energy_threshold", None),
            source=str(predictor.calibration_path) if predictor.calibration_path else None,
        )
        payload = HealthResponse(
            status="error",
            mode=predictor.mode,
            backend=predictor.backend,
            device=str(predictor.device),
            models_loaded=0,
            model_names=[],
            weights=[],
            loaded_models=[],
            calibration=calib_info,
            temperature=predictor.temperature,
            threshold=predictor.confident_threshold,
            confident_threshold=predictor.confident_threshold,
            uncertain_threshold=predictor.uncertain_threshold,
            thresholds=thresholds_map,
        )
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload.model_dump())


def _get_active_pipeline(active_predictor: PlantDiseasePredictor) -> DiagnosisPipeline:
    """Returns initialized DiagnosisPipeline aligned with the active predictor."""
    if pipeline is not None and pipeline.predictor is active_predictor:
        return pipeline
    return DiagnosisPipeline(predictor=active_predictor, settings=app_settings)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Application startup and shutdown lifecycle management."""
    global predictor, pipeline, app_settings, app_config
    global db_path, store_images, upload_dir, feedback_dir, weather_timeout_sec, max_upload_bytes, max_image_pixels

    cfg_path = getattr(fastapi_app.state, "config_path", None)
    app_settings = load_settings(config_path=cfg_path)
    predictor = PlantDiseasePredictor(config_path=cfg_path, settings=app_settings)
    pipeline = DiagnosisPipeline(predictor=predictor, settings=app_settings)
    app_config = predictor.raw_config

    db_path = app_settings.db_path
    init_db(db_path)

    store_images = app_settings.store_images
    upload_dir = Path(app_settings.upload_dir)
    if store_images:
        upload_dir.mkdir(parents=True, exist_ok=True)

    feedback_dir = Path(app_settings.feedback_dir)
    weather_timeout_sec = app_settings.weather_timeout_sec
    max_upload_bytes = app_settings.max_upload_bytes
    max_image_pixels = app_settings.max_image_pixels

    logger.info(
        "Plant Disease Detection service ready. Mode=%s, Backend=%s, Device=%s, Models=%d, TTA=%s, "
        "T=%.4f, Confident>=%.4f, Uncertain>=%.4f, StoreImages=%s",
        predictor.mode,
        predictor.backend,
        predictor.device,
        predictor.loaded_model_count,
        predictor.tta,
        predictor.temperature,
        predictor.confident_threshold,
        predictor.uncertain_threshold,
        store_images,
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
    if predictor is None or predictor.loaded_model_count == 0:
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
        energy_threshold=getattr(predictor, "energy_threshold", None),
        ood_method=getattr(predictor, "ood_method", None),
        ood_threshold=(
            getattr(predictor, "neg_entropy_threshold", None)
            if getattr(predictor, "ood_method", "energy") == "neg_entropy"
            else (
                float(predictor.vim_react_sidecar["fused_threshold"])
                if getattr(predictor, "vim_react_active", False)
                and getattr(predictor, "vim_react_sidecar", None) is not None
                else getattr(predictor, "energy_threshold", None)
            )
        ),
        ood_neg_entropy_threshold=getattr(predictor, "neg_entropy_threshold", None),
        source=str(predictor.calibration_path) if predictor.calibration_path else None,
    )
    return HealthResponse(
        status="ok",
        mode=predictor.mode,
        backend=predictor.backend,
        device=str(predictor.device),
        models_loaded=predictor.loaded_model_count,
        model_names=predictor.architectures,
        weights=[round(float(w), 6) for w in predictor._resolve_model_weights()],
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
    """Returns list of all unified classes with crop, condition, and healthy indicator."""
    if predictor is not None and predictor.idx_to_class:
        classes = [
            get_class_info(predictor.idx_to_class[idx])
            for idx in sorted(predictor.idx_to_class.keys())
        ]
    else:
        yaml_path = Path(app_settings.unified_classes_path) if app_settings is not None else None
        classes = get_all_classes(yaml_path=yaml_path)
    return [ClassItem(**c) for c in classes]


def _persist_prediction(
    pil_img: Image.Image,
    active_predictor: PlantDiseasePredictor,
    payload: Dict[str, Any],
    plot_id: Optional[str] = None,
) -> None:
    """Persists validated upload (when enabled) and diagnosis metadata to SQLite."""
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
    sev = payload.get("severity") if isinstance(payload.get("severity"), dict) else {}
    save_prediction(
        db_path=db_path,
        predicted_class=payload["predicted_class"],
        confidence=payload["confidence"],
        status=payload["status"],
        model_name=model_repr,
        image_path=saved_img_path,
        plot_id=plot_id,
        severity_tier=sev.get("tier"),
        affected_area_pct=sev.get("affected_area_pct"),
    )


def _emit_predict_log(
    pipeline_res: Any,
    active_predictor: PlantDiseasePredictor,
) -> None:
    """Emits one structured JSON log line per /predict request."""
    log_payload: Dict[str, Any] = {
        "event": "predict",
        "request_id": pipeline_res.request_id,
        "mode": active_predictor.mode,
        "backend": getattr(active_predictor, "backend", "pytorch"),
        "status": pipeline_res.payload["status"],
        "confidence": pipeline_res.payload["confidence"],
        "tta": bool(getattr(active_predictor, "tta", False)),
        "crop_filter": pipeline_res.payload.get("crop_filter"),
        "needs_crop_confirmation": bool(pipeline_res.payload.get("needs_crop_confirmation", False)),
        "energy_score": pipeline_res.payload.get("energy_score"),
        "ood_score": pipeline_res.payload.get("ood_score"),
        "ood_method": pipeline_res.payload.get("ood_method"),
        "ood_threshold": pipeline_res.payload.get("ood_threshold"),
        "quality_ms": pipeline_res.timings.quality_ms,
        "gate_ms": pipeline_res.timings.gate_ms,
        "inference_ms": pipeline_res.timings.inference_ms,
        "gradcam_ms": pipeline_res.timings.gradcam_ms,
        "severity_ms": pipeline_res.timings.severity_ms,
        "advisory_ms": pipeline_res.timings.advisory_ms,
        "total_ms": pipeline_res.timings.total_ms,
    }
    if pipeline_res.payload.get("rejection_reason") is not None:
        log_payload["rejection_reason"] = pipeline_res.payload["rejection_reason"]
    logger.info("%s", json.dumps(log_payload, sort_keys=True))


@router.post("/predict", response_model=PredictionResponse)
async def predict_disease(
    image: UploadFile = File(...),
    gradcam: bool = Form(False),
    plot_id: Optional[str] = Form(None),
    lat: Optional[float] = Form(None),
    lon: Optional[float] = Form(None),
    crop: Optional[str] = Form(None),
    lang: Optional[str] = Form("en"),
):
    """
    Classifies a crop leaf image, returning predicted disease, confidence,
    status classification, top-3 differential diagnoses, severity proxy,
    IPM advisory, optional local weather spray window, and optional Grad-CAM overlay.
    """
    active_predictor = _require_loaded_predictor()
    pil_img = await validate_and_load_image(image)
    active_pipeline = _get_active_pipeline(active_predictor)
    resolved_lang = lang.strip() if isinstance(lang, str) and lang.strip() else "en"

    try:
        pipeline_res = await anyio.to_thread.run_sync(
            active_pipeline.run, pil_img, gradcam, None, crop, resolved_lang
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except NotImplementedError as e:
        raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

    if lat is not None and lon is not None and pipeline_res.should_persist:
        weather_res = await anyio.to_thread.run_sync(
            check_spray_weather,
            lat,
            lon,
            pipeline_res.payload.get("condition"),
            weather_timeout_sec,
        )
        pipeline_res.payload["weather"] = asdict(weather_res)

    _emit_predict_log(pipeline_res, active_predictor)

    norm_plot_id = plot_id.strip() if isinstance(plot_id, str) and plot_id.strip() else None
    if pipeline_res.should_persist:
        _persist_prediction(pil_img, active_predictor, pipeline_res.payload, plot_id=norm_plot_id)

    return PredictionResponse(**pipeline_res.payload)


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
async def list_history(
    limit: int = Query(50, ge=1, le=500),
    plot_id: Optional[str] = Query(None),
):
    """Retrieves recent diagnosis predictions from the SQLite database, optionally filtered by plot_id."""
    raw_items = get_history(db_path, limit=limit, plot_id=plot_id)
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
                plot_id=item.get("plot_id"),
                severity_tier=item.get("severity_tier"),
                affected_area_pct=item.get("affected_area_pct"),
            )
        )
    return history_items


@router.delete("/history", response_model=DeleteHistoryResponse)
async def delete_history():
    """Clears all records from the diagnosis history database."""
    deleted_count = clear_history(db_path, upload_dir=str(upload_dir) if store_images else None)
    return DeleteHistoryResponse(status="deleted", count=deleted_count)


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(payload: FeedbackRequest):
    """Records diagnosis verification/correction to SQLite and appends an active-learning JSONL queue entry."""
    pred_cls = payload.predicted_class.strip()
    if not pred_cls:
        raise HTTPException(status_code=400, detail="predicted_class must not be empty.")

    record = save_feedback(
        db_path=db_path,
        predicted_class=pred_cls,
        is_correct=payload.is_correct,
        request_id=payload.request_id,
        corrected_label=payload.corrected_label,
        notes=payload.notes,
        plot_id=payload.plot_id,
    )

    queued_jsonl = False
    queue_path = feedback_dir / "feedback_queue.jsonl"
    try:
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        with open(queue_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        queued_jsonl = True
    except Exception as exc:
        logger.warning("Failed to append feedback JSONL to %s: %s", queue_path, exc)

    return FeedbackResponse(
        id=record["id"],
        status="recorded",
        request_id=record["request_id"],
        predicted_class=record["predicted_class"],
        corrected_label=record["corrected_label"],
        is_correct=record["is_correct"],
        notes=record["notes"],
        plot_id=record["plot_id"],
        created_at=record["created_at"],
        queued_jsonl=queued_jsonl,
    )


def create_app(config_path: Optional[Path] = None) -> FastAPI:
    """Application factory wiring validated settings, optional CORS policy, routes, and static UI."""
    settings = load_settings(config_path=config_path)

    application = FastAPI(
        title="Plant Disease Detection API",
        description="High-precision plant disease screening and differential diagnosis API with Grad-CAM explainability.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.config_path = config_path

    configure_cors(application, settings.cors_origins)

    application.add_exception_handler(Exception, global_exception_handler)
    application.add_exception_handler(HTTPException, http_exception_handler)
    application.include_router(router)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        application.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

    return application


app = create_app()
