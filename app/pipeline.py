"""
Decoupled inference pipeline orchestrating image quality pre-screening,
non-plant gatekeeping, ensemble inference, optional Grad-CAM generation,
heuristic severity estimation, and per-stage latency telemetry.
"""

import base64
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np
from PIL import Image

from app.advisory import AdvisoryResult, get_advisory
from app.plant_gate import PlantGateResult, check_is_plant
from app.quality_gate import QualityGateResult, check_image_quality
from app.settings import DEFAULT_CAUTION_TEXT, AppSettings
from app.severity import SeverityResult, estimate_severity


@dataclass(frozen=True)
class StageTimings:
    """Elapsed wall-clock times (ms) for each diagnosis pipeline stage."""

    gate_ms: float
    inference_ms: float
    gradcam_ms: float
    total_ms: float
    quality_ms: float = 0.0
    severity_ms: float = 0.0
    advisory_ms: float = 0.0


@dataclass(frozen=True)
class PipelineResult:
    """Structured output returned by DiagnosisPipeline.run."""

    request_id: str
    payload: Dict[str, Any]
    timings: StageTimings
    should_persist: bool
    gate_result: Optional[PlantGateResult] = None
    quality_result: Optional[QualityGateResult] = None
    severity_result: Optional[SeverityResult] = None
    advisory_result: Optional[AdvisoryResult] = None


class DiagnosisPipeline:
    """Runs quality gate -> plant gatekeeper -> predictor -> optional Grad-CAM -> severity."""

    def __init__(
        self,
        predictor: Any,
        settings: Optional[AppSettings] = None,
        gate_config: Optional[Mapping[str, Any]] = None,
        caution_text: Optional[str] = None,
        quality_config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.predictor = predictor
        self.settings = settings

        if quality_config is not None:
            self.quality_config: Dict[str, Any] = dict(quality_config)
        elif settings is not None:
            self.quality_config = settings.quality_gate.model_dump()
        elif isinstance(getattr(predictor, "raw_config", None), Mapping):
            qg = predictor.raw_config.get("quality_gate")
            self.quality_config = dict(qg) if isinstance(qg, Mapping) else {}
        else:
            self.quality_config = {}

        if gate_config is not None:
            self.gate_config: Dict[str, Any] = dict(gate_config)
        elif settings is not None:
            self.gate_config = settings.plant_gate.model_dump()
        elif isinstance(getattr(predictor, "raw_config", None), Mapping):
            pg = predictor.raw_config.get("plant_gate")
            self.gate_config = dict(pg) if isinstance(pg, Mapping) else {}
        else:
            self.gate_config = {}

        if caution_text is not None:
            self.caution_text = caution_text
        elif settings is not None:
            self.caution_text = settings.caution_text
        elif isinstance(getattr(predictor, "raw_config", None), Mapping):
            self.caution_text = str(
                predictor.raw_config.get("caution_text", DEFAULT_CAUTION_TEXT)
            )
        else:
            self.caution_text = DEFAULT_CAUTION_TEXT

    def run(
        self,
        pil_image: Image.Image,
        include_gradcam: bool = False,
        request_id: Optional[str] = None,
        crop: Optional[str] = None,
        lang: str = "en",
    ) -> PipelineResult:
        """Executes configured stages and returns response payload, timings, and DB flag."""
        req_id = request_id or str(uuid.uuid4())
        t_total_0 = time.perf_counter()

        quality_ms = 0.0
        quality_result: Optional[QualityGateResult] = None
        if self.quality_config.get("enabled", True):
            t_qual_0 = time.perf_counter()
            quality_result = check_image_quality(pil_image, self.quality_config)
            quality_ms = round((time.perf_counter() - t_qual_0) * 1000.0, 2)

            if not quality_result.passed:
                total_ms = round((time.perf_counter() - t_total_0) * 1000.0, 2)
                poor_quality_payload: Dict[str, Any] = {
                    "request_id": req_id,
                    "is_plant": None,
                    "predicted_class": "Poor_quality",
                    "crop": "Unknown",
                    "condition": "Poor image quality",
                    "healthy": False,
                    "confidence": 0.0,
                    "status": "poor_quality",
                    "top3": [],
                    "top_3": [],
                    "top_predictions": [],
                    "latency_ms": total_ms,
                    "inference_latency_ms": 0.0,
                    "model_names": [],
                    "caution": self.caution_text,
                    "gradcam_image": None,
                    "rejection_reason": quality_result.reason,
                    "message": quality_result.message,
                    "retake_tip": quality_result.retake_tip,
                    "severity": None,
                    "advisory": None,
                    "weather": None,
                }
                return PipelineResult(
                    request_id=req_id,
                    payload=poor_quality_payload,
                    timings=StageTimings(
                        gate_ms=0.0,
                        inference_ms=0.0,
                        gradcam_ms=0.0,
                        total_ms=total_ms,
                        quality_ms=quality_ms,
                        severity_ms=0.0,
                        advisory_ms=0.0,
                    ),
                    should_persist=False,
                    gate_result=None,
                    quality_result=quality_result,
                    severity_result=None,
                    advisory_result=None,
                )

        gate_ms = 0.0
        gate_result: Optional[PlantGateResult] = None
        if self.gate_config.get("enabled", True):
            t_gate_0 = time.perf_counter()
            gate_result = check_is_plant(pil_image, self.gate_config)
            gate_ms = round((time.perf_counter() - t_gate_0) * 1000.0, 2)

            if not gate_result.is_plant:
                total_ms = round((time.perf_counter() - t_total_0) * 1000.0, 2)
                rejected_payload: Dict[str, Any] = {
                    "request_id": req_id,
                    "is_plant": False,
                    "predicted_class": "Not_a_plant",
                    "crop": "Unknown",
                    "condition": "Not a plant leaf",
                    "healthy": False,
                    "confidence": 0.0,
                    "status": "not_a_plant",
                    "top3": [],
                    "top_3": [],
                    "top_predictions": [],
                    "latency_ms": total_ms,
                    "inference_latency_ms": 0.0,
                    "model_names": [],
                    "caution": self.caution_text,
                    "gradcam_image": None,
                    "rejection_reason": gate_result.reason,
                    "message": gate_result.message,
                    "retake_tip": None,
                    "severity": None,
                    "advisory": None,
                    "weather": None,
                }
                return PipelineResult(
                    request_id=req_id,
                    payload=rejected_payload,
                    timings=StageTimings(
                        gate_ms=gate_ms,
                        inference_ms=0.0,
                        gradcam_ms=0.0,
                        total_ms=total_ms,
                        quality_ms=quality_ms,
                        severity_ms=0.0,
                        advisory_ms=0.0,
                    ),
                    should_persist=False,
                    gate_result=gate_result,
                    quality_result=quality_result,
                    severity_result=None,
                    advisory_result=None,
                )

        t_inf_0 = time.perf_counter()
        if crop is not None and str(crop).strip():
            pred = self.predictor.predict(pil_image, include_gradcam=False, crop=crop)
        else:
            pred = self.predictor.predict(pil_image, include_gradcam=False)
        inference_ms = round((time.perf_counter() - t_inf_0) * 1000.0, 2)

        gradcam_ms = 0.0
        gradcam_b64: Optional[str] = None
        gradcam_heatmap: Optional[np.ndarray] = None
        gradcam_available = pred.get("gradcam_available")
        gradcam_note = pred.get("gradcam_note")
        if include_gradcam:
            can_gc = getattr(self.predictor, "can_generate_gradcam", None)
            if callable(can_gc) and not can_gc():
                gradcam_available = False
                gradcam_note = (
                    "Grad-CAM heatmap is unavailable in ONNX-only serving without local PyTorch checkpoints."
                )
            else:
                t_cam_0 = time.perf_counter()
                class_to_idx = getattr(self.predictor, "class_to_idx", None)
                target_idx = (
                    class_to_idx.get(pred.get("predicted_class"))
                    if isinstance(class_to_idx, Mapping)
                    else None
                )
                cam_with_map = getattr(self.predictor, "generate_gradcam_with_heatmap", None)
                if callable(cam_with_map):
                    cam_bytes, gradcam_heatmap = cam_with_map(pil_image, target_class=target_idx)
                else:
                    cam_bytes = self.predictor.generate_gradcam(pil_image, target_class=target_idx)
                gradcam_b64 = f"data:image/png;base64,{base64.b64encode(cam_bytes).decode('utf-8')}"
                gradcam_available = True
                gradcam_ms = round((time.perf_counter() - t_cam_0) * 1000.0, 2)

        t_sev_0 = time.perf_counter()
        severity_result = estimate_severity(
            image=pil_image,
            predicted_class=str(pred.get("predicted_class", "")),
            healthy=bool(pred.get("healthy", False)),
            status=str(pred.get("status", "")),
            gradcam_heatmap=gradcam_heatmap,
        )
        severity_ms = round((time.perf_counter() - t_sev_0) * 1000.0, 2)

        t_adv_0 = time.perf_counter()
        advisory_result = get_advisory(
            predicted_class=str(pred.get("predicted_class", "")),
            healthy=bool(pred.get("healthy", False)),
            status=str(pred.get("status", "")),
            severity_tier=severity_result.tier,
            lang=lang,
        )
        advisory_ms = round((time.perf_counter() - t_adv_0) * 1000.0, 2)

        total_ms = round((time.perf_counter() - t_total_0) * 1000.0, 2)
        payload = dict(pred)
        payload["request_id"] = req_id
        payload["is_plant"] = True
        payload["gradcam_image"] = gradcam_b64
        if gradcam_available is not None:
            payload["gradcam_available"] = gradcam_available
        if gradcam_note is not None:
            payload["gradcam_note"] = gradcam_note
        payload["inference_latency_ms"] = inference_ms
        payload["latency_ms"] = total_ms
        payload["retake_tip"] = None
        payload["severity"] = asdict(severity_result)
        payload["advisory"] = asdict(advisory_result) if advisory_result is not None else None
        payload["weather"] = None

        return PipelineResult(
            request_id=req_id,
            payload=payload,
            timings=StageTimings(
                gate_ms=gate_ms,
                inference_ms=inference_ms,
                gradcam_ms=gradcam_ms,
                total_ms=total_ms,
                quality_ms=quality_ms,
                severity_ms=severity_ms,
                advisory_ms=advisory_ms,
            ),
            should_persist=True,
            gate_result=gate_result,
            quality_result=quality_result,
            severity_result=severity_result,
            advisory_result=advisory_result,
        )
