"""
Decoupled inference pipeline orchestrating non-plant pre-screening, ensemble inference,
optional Grad-CAM generation, and per-stage latency telemetry.
"""

import base64
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from PIL import Image

from app.plant_gate import PlantGateResult, check_is_plant
from app.settings import DEFAULT_CAUTION_TEXT, AppSettings


@dataclass(frozen=True)
class StageTimings:
    """Elapsed wall-clock times (ms) for each diagnosis pipeline stage."""

    gate_ms: float
    inference_ms: float
    gradcam_ms: float
    total_ms: float


@dataclass(frozen=True)
class PipelineResult:
    """Structured output returned by DiagnosisPipeline.run."""

    request_id: str
    payload: Dict[str, Any]
    timings: StageTimings
    should_persist: bool
    gate_result: Optional[PlantGateResult] = None


class DiagnosisPipeline:
    """Runs plant gatekeeper -> predictor inference -> optional Grad-CAM with stage timings."""

    def __init__(
        self,
        predictor: Any,
        settings: Optional[AppSettings] = None,
        gate_config: Optional[Mapping[str, Any]] = None,
        caution_text: Optional[str] = None,
    ) -> None:
        self.predictor = predictor
        self.settings = settings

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
    ) -> PipelineResult:
        """Executes configured stages and returns response payload, timings, and DB flag."""
        req_id = request_id or str(uuid.uuid4())
        t_total_0 = time.perf_counter()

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
                }
                return PipelineResult(
                    request_id=req_id,
                    payload=rejected_payload,
                    timings=StageTimings(
                        gate_ms=gate_ms,
                        inference_ms=0.0,
                        gradcam_ms=0.0,
                        total_ms=total_ms,
                    ),
                    should_persist=False,
                    gate_result=gate_result,
                )

        t_inf_0 = time.perf_counter()
        pred = self.predictor.predict(pil_image, include_gradcam=False)
        inference_ms = round((time.perf_counter() - t_inf_0) * 1000.0, 2)

        gradcam_ms = 0.0
        gradcam_b64: Optional[str] = None
        if include_gradcam:
            t_cam_0 = time.perf_counter()
            class_to_idx = getattr(self.predictor, "class_to_idx", None)
            target_idx = (
                class_to_idx.get(pred.get("predicted_class"))
                if isinstance(class_to_idx, Mapping)
                else None
            )
            cam_bytes = self.predictor.generate_gradcam(pil_image, target_class=target_idx)
            gradcam_b64 = f"data:image/png;base64,{base64.b64encode(cam_bytes).decode('utf-8')}"
            gradcam_ms = round((time.perf_counter() - t_cam_0) * 1000.0, 2)

        total_ms = round((time.perf_counter() - t_total_0) * 1000.0, 2)
        payload = dict(pred)
        payload["request_id"] = req_id
        payload["is_plant"] = True
        payload["gradcam_image"] = gradcam_b64
        payload["inference_latency_ms"] = inference_ms
        payload["latency_ms"] = total_ms

        return PipelineResult(
            request_id=req_id,
            payload=payload,
            timings=StageTimings(
                gate_ms=gate_ms,
                inference_ms=inference_ms,
                gradcam_ms=gradcam_ms,
                total_ms=total_ms,
            ),
            should_persist=True,
            gate_result=gate_result,
        )
