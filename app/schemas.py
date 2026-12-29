"""
Pydantic data schemas for the Plant Disease Detection API.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LoadedModelInfo(BaseModel):
    architecture: str = Field(..., examples=["effnetv2_s_fp32"])
    path: str = Field(..., examples=["runs/onnx_3fam_v3/effnetv2_s_fp32.onnx"])


class CalibrationInfo(BaseModel):
    temperature: float = Field(1.0, examples=[1.0])
    threshold: float = Field(0.60, examples=[0.60])
    confident_threshold: float = Field(0.60, examples=[0.60])
    uncertain_threshold: float = Field(0.30, examples=[0.30])
    thresholds: Dict[str, float] = Field(default_factory=dict)
    operating_points: Optional[Dict[str, Any]] = None
    energy_threshold: Optional[float] = Field(default=None, examples=[4.0256])
    ood_method: Optional[str] = Field(default=None, examples=["neg_entropy"])
    ood_threshold: Optional[float] = Field(default=None, examples=[-2.179649])
    ood_neg_entropy_threshold: Optional[float] = Field(default=None, examples=[-2.179649])
    source: Optional[str] = Field(None, examples=["results/v3_ensemble_eval.json"])


class HealthResponse(BaseModel):
    status: str = Field("ok", examples=["ok"])
    mode: str = Field("ensemble", examples=["ensemble"])
    backend: str = Field("onnx", examples=["onnx"])
    device: str = Field(..., examples=["cpu"])
    models_loaded: int = Field(..., examples=[3])
    model_names: List[str] = Field(
        default_factory=list,
        examples=[["efficientnet_v2_s", "vit_base_patch14_dinov2", "bioclip2_vit_l14"]],
    )
    weights: List[float] = Field(default_factory=list)
    loaded_models: List[LoadedModelInfo] = Field(default_factory=list)
    calibration: CalibrationInfo
    temperature: float = Field(..., examples=[1.0])
    threshold: float = Field(..., examples=[0.60])
    confident_threshold: float = Field(..., examples=[0.60])
    uncertain_threshold: float = Field(..., examples=[0.30])
    thresholds: Dict[str, float] = Field(default_factory=dict)


class ClassItem(BaseModel):
    class_name: str = Field(..., examples=["Tomato___Late_blight"])
    crop: str = Field(..., examples=["Tomato"])
    condition: str = Field(..., examples=["Late blight"])
    healthy: bool = Field(..., examples=[False])


class Top3Item(BaseModel):
    class_name: str = Field(..., examples=["Tomato___Late_blight"])
    crop: str = Field(..., examples=["Tomato"])
    condition: str = Field(..., examples=["Late blight"])
    healthy: bool = Field(..., examples=[False])
    confidence: float = Field(..., examples=[0.9234])
    probability: float = Field(..., examples=[0.9234])


class CropCandidate(BaseModel):
    crop: str = Field(..., examples=["Corn (maize)"])
    probability: float = Field(..., examples=[0.6123])


class MaskPreview(BaseModel):
    mask: str
    area: float
    baseline: float


class ModelVote(BaseModel):
    model: str
    crop: str
    condition: str
    agrees: bool


class SeverityInfo(BaseModel):
    experimental: Optional[MaskPreview] = None
    tier: str = Field(..., examples=["moderate"])
    affected_area_pct: Optional[float] = Field(default=None, examples=[24.5])
    method: str = Field(..., examples=["hsv_foliage_proxy"])
    note: str


class AdvisoryInfo(BaseModel):
    class_name: str
    crop: str
    condition: str
    healthy: bool
    advisory_mode: str = Field(..., examples=["cultural_first"])
    summary: str
    symptoms_to_verify: List[str] = Field(default_factory=list)
    cultural_controls: List[str] = Field(default_factory=list)
    organic_biological: List[str] = Field(default_factory=list)
    chemical_active_ingredients: List[str] = Field(default_factory=list)
    prevention: List[str] = Field(default_factory=list)
    triage_steps: List[str] = Field(default_factory=list)
    safety_note: str


class WeatherInfo(BaseModel):
    available: bool
    spray_safe: Optional[bool] = None
    spray_advice: str
    fungal_risk_alert: bool = False
    max_precip_prob_24h: Optional[float] = None
    max_wind_kmh_24h: Optional[float] = None
    max_humidity_48h: Optional[float] = None
    blight_conducive_48h: bool = False
    blight_risk_hours_48h: int = 0
    min_temp_c_48h: Optional[float] = None
    max_temp_c_48h: Optional[float] = None
    source: str = "open-meteo"
    note: Optional[str] = None


class PredictionResponse(BaseModel):
    model_votes: List[ModelVote] = Field(default_factory=list)
    request_id: Optional[str] = Field(default=None, examples=["f81d4fae-7dec-11d0-a765-00a0c91e6bf6"])
    is_plant: Optional[bool] = Field(
        default=True,
        description="Whether the uploaded image passed the pre-inference non-plant leaf gatekeeper",
    )
    predicted_class: str = Field(..., examples=["Tomato___Late_blight"])
    crop: str = Field(..., examples=["Tomato"])
    condition: str = Field(..., examples=["Late blight"])
    healthy: bool = Field(..., examples=[False])
    confidence: float = Field(..., examples=[0.9234])
    status: str = Field(
        ...,
        examples=["confident"],
        description="'confident', 'uncertain', 'not_recognised', 'not_a_plant', or 'poor_quality'",
    )
    top3: List[Top3Item] = Field(default_factory=list)
    top_3: Optional[List[Top3Item]] = Field(default=None)
    top_predictions: Optional[List[Top3Item]] = Field(default=None)
    crop_filter: Optional[str] = Field(default=None, examples=["Corn (maize)"])
    needs_crop_confirmation: bool = Field(default=False)
    candidate_crops: List[CropCandidate] = Field(default_factory=list)
    latency_ms: float = Field(..., examples=[42.5])
    inference_latency_ms: float = Field(..., examples=[42.5])
    model_names: List[str] = Field(default_factory=list)
    caution: str = Field(
        ...,
        examples=["This diagnosis is a preliminary screening aid and not a certified expert diagnosis. For severe crop symptoms, consult a certified local agricultural extension officer or agronomist."],
    )
    gradcam_image: Optional[str] = Field(
        default=None,
        description="data:image/png;base64 string if gradcam was requested and available",
    )
    gradcam_available: Optional[bool] = Field(
        default=None,
        description="Whether Grad-CAM saliency generation is available for the active runtime models",
    )
    gradcam_note: Optional[str] = Field(
        default=None,
        description="Informational note when Grad-CAM is unavailable in ONNX-only serving",
    )
    energy_score: Optional[float] = Field(
        default=None,
        description="Unmasked ensemble Helmholtz energy score T * logsumexp(logits / T) (higher = known)",
    )
    ood_score: Optional[float] = Field(
        default=None,
        description="Active OOD score (higher = more likely in-distribution)",
    )
    ood_method: Optional[str] = Field(
        default=None,
        description="Active OOD gating method ('energy', 'neg_entropy', or 'vim_react')",
    )
    ood_threshold: Optional[float] = Field(
        default=None,
        description="Threshold for active OOD gating (score < threshold triggers not_recognised)",
    )
    rejection_reason: Optional[str] = Field(
        default=None,
        description="Short reason code when rejected before model inference",
    )
    message: Optional[str] = Field(
        default=None,
        description="Human-readable guidance message when rejected before model inference",
    )
    retake_tip: Optional[str] = Field(
        default=None,
        description="Actionable photography retake tip when rejected by the quality gate",
    )
    severity: Optional[SeverityInfo] = Field(
        default=None,
        description="Heuristic leaf severity proxy for diagnosed images",
    )
    advisory: Optional[AdvisoryInfo] = Field(
        default=None,
        description="Grounded 102-class IPM advisory or uncertain triage guidance",
    )
    weather: Optional[WeatherInfo] = Field(
        default=None,
        description="Optional Open-Meteo local spray-window and humidity risk advisory",
    )


class HistoryItem(BaseModel):
    id: int
    timestamp: str
    created_at: str
    predicted_class: str
    crop: str
    condition: str
    healthy: bool
    confidence: float
    status: str
    model_name: str
    image_path: Optional[str] = None
    plot_id: Optional[str] = None
    severity_tier: Optional[str] = None
    affected_area_pct: Optional[float] = None


class DeleteHistoryResponse(BaseModel):
    status: str = Field("deleted", examples=["deleted"])
    count: int = Field(..., examples=[5])


class FeedbackRequest(BaseModel):
    request_id: Optional[str] = None
    predicted_class: str = Field(..., min_length=1)
    is_correct: bool
    corrected_label: Optional[str] = None
    notes: Optional[str] = None
    plot_id: Optional[str] = None


class FeedbackResponse(BaseModel):
    id: int
    status: str = Field("recorded", examples=["recorded"])
    request_id: Optional[str] = None
    predicted_class: str
    corrected_label: Optional[str] = None
    is_correct: bool
    notes: Optional[str] = None
    plot_id: Optional[str] = None
    created_at: str
    queued_jsonl: bool = True
