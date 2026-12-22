"""
Typed configuration models and environment-override loading for AgriScan.
Validates YAML settings and APP_* overrides via Pydantic v2 before startup.
"""

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
DEFAULT_CAUTION_TEXT = (
    "This diagnosis is a preliminary screening aid and not a certified expert diagnosis. "
    "For severe crop symptoms, consult a certified local agricultural extension officer or "
    "agronomist."
)


def parse_bool_value(value: Any, field_name: str = "boolean") -> bool:
    """Parses booleans from native bool, 0/1 ints, or standard string flags."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"Invalid boolean value for {field_name}: {value!r}")


def parse_csv_items(raw: Any) -> List[str]:
    """Parses comma-separated strings or sequences into trimmed non-empty strings."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [item.strip() for item in raw.split(",") if item.strip()]
    if isinstance(raw, (list, tuple, set)):
        return [str(item).strip() for item in raw if str(item).strip()]
    raise ValueError(f"Expected string or list of strings, got {type(raw).__name__}")


def merge_cors_origins(
    env_raw: str = "",
    cfg_raw: Any = None,
) -> List[str]:
    """Merges APP_CORS_ORIGINS and config cors_origins in order without duplicates."""
    env_origins = parse_csv_items(env_raw)
    cfg_origins = parse_csv_items(cfg_raw)

    merged: List[str] = []
    seen = set()
    for origin in [*env_origins, *cfg_origins]:
        if origin not in seen:
            seen.add(origin)
            merged.append(origin)
    return merged


def _validate_weight_list(weights: List[float], label: str = "weights") -> List[float]:
    if not weights:
        raise ValueError(f"{label} cannot be an empty list; omit or set null for uniform weights.")
    cleaned = [float(w) for w in weights]
    if not all(math.isfinite(w) and w >= 0.0 for w in cleaned):
        raise ValueError(f"All entries in {label} must be finite and >= 0.0.")
    if sum(cleaned) <= 0.0:
        raise ValueError(f"Sum of {label} must be strictly positive.")
    return cleaned


class QualityGateSettings(BaseModel):
    """Typed configuration for the pre-inference photo quality gatekeeper."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    analysis_size: int = Field(default=160, ge=16, le=2048)
    min_mean_brightness: float = Field(default=35.0, ge=0.0, le=255.0)
    max_mean_brightness: float = Field(default=242.0, ge=0.0, le=255.0)
    underexposed_pixel_max: float = Field(default=20.0, ge=0.0, le=255.0)
    overexposed_pixel_min: float = Field(default=250.0, ge=0.0, le=255.0)
    max_underexposed_ratio: float = Field(default=0.70, ge=0.0, le=1.0)
    max_overexposed_ratio: float = Field(default=0.60, ge=0.0, le=1.0)
    min_blur_score: float = Field(default=3.0, ge=0.0)

    @field_validator("enabled", mode="before")
    @classmethod
    def _validate_enabled(cls, v: Any) -> bool:
        return parse_bool_value(v, "quality_gate.enabled")

    @model_validator(mode="after")
    def _validate_ranges(self) -> "QualityGateSettings":
        if self.min_mean_brightness > self.max_mean_brightness:
            raise ValueError(
                "quality_gate.min_mean_brightness must be <= quality_gate.max_mean_brightness."
            )
        if self.underexposed_pixel_max > self.overexposed_pixel_min:
            raise ValueError(
                "quality_gate.underexposed_pixel_max must be <= quality_gate.overexposed_pixel_min."
            )
        return self


class PlantGateSettings(BaseModel):
    """Typed configuration for the pre-inference HSV/ExG non-plant gatekeeper."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    analysis_size: int = Field(default=160, ge=16, le=2048)
    hue_min_deg: float = Field(default=35.0, ge=0.0, le=360.0)
    hue_max_deg: float = Field(default=165.0, ge=0.0, le=360.0)
    foliage_min_saturation: float = Field(default=0.15, ge=0.0, le=1.0)
    foliage_min_value: float = Field(default=0.12, ge=0.0, le=1.0)
    exg_min: float = Field(default=0.08, ge=-2.0, le=2.0)
    exg_min_saturation: float = Field(default=0.12, ge=0.0, le=1.0)
    exg_min_value: float = Field(default=0.06, ge=0.0, le=1.0)
    achromatic_max_saturation: float = Field(default=0.18, ge=0.0, le=1.0)
    bright_min_value: float = Field(default=0.70, ge=0.0, le=1.0)
    min_foliage_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    max_bright_achromatic_ratio: float = Field(default=0.85, ge=0.0, le=1.0)
    min_foliage_with_bright_bg: float = Field(default=0.08, ge=0.0, le=1.0)
    max_achromatic_ratio: float = Field(default=0.94, ge=0.0, le=1.0)
    min_color_std: float = Field(default=0.02, ge=0.0, le=1.0)
    flat_foliage_delta: float = Field(default=0.01, ge=0.0, le=1.0)
    max_flat_foliage_ratio: float = Field(default=0.75, ge=0.0, le=1.0)
    min_bright_achromatic_for_flat_ui: float = Field(default=0.45, ge=0.0, le=1.0)

    @field_validator("enabled", mode="before")
    @classmethod
    def _validate_enabled(cls, v: Any) -> bool:
        return parse_bool_value(v, "plant_gate.enabled")

    @model_validator(mode="after")
    def _validate_ranges(self) -> "PlantGateSettings":
        if self.hue_min_deg > self.hue_max_deg:
            raise ValueError("plant_gate.hue_min_deg must be <= plant_gate.hue_max_deg.")
        return self


class ModeSettings(BaseModel):
    """Optional nested mode block (`modes.ensemble` / `modes.light`)."""

    model_config = ConfigDict(extra="forbid")

    checkpoints: List[str] = Field(default_factory=list)
    weights: Optional[List[float]] = None
    calibration_path: Optional[str] = None
    tta: Optional[bool] = None

    @field_validator("checkpoints", mode="before")
    @classmethod
    def _coerce_checkpoints(cls, v: Any) -> List[str]:
        return parse_csv_items(v)

    @field_validator("weights")
    @classmethod
    def _check_weights(cls, v: Optional[List[float]]) -> Optional[List[float]]:
        if v is None:
            return None
        return _validate_weight_list(v, "mode.weights")

    @field_validator("tta", mode="before")
    @classmethod
    def _validate_tta(cls, v: Any) -> Optional[bool]:
        if v is None:
            return None
        return parse_bool_value(v, "mode.tta")

    @model_validator(mode="after")
    def _check_weights_match_checkpoints(self) -> "ModeSettings":
        if self.weights is not None and len(self.weights) != len(self.checkpoints):
            raise ValueError(
                f"weights length ({len(self.weights)}) must match checkpoints length "
                f"({len(self.checkpoints)})."
            )
        return self


class CalibrationSettings(BaseModel):
    """Typed fallback calibration & operating-point thresholds."""

    model_config = ConfigDict(extra="forbid")

    path: Optional[str] = None
    light_path: Optional[str] = None
    temperature: float = Field(default=0.9078, gt=0.0)
    confident_threshold: float = Field(default=0.6782, ge=0.0, le=1.0)
    uncertain_threshold: float = Field(default=0.4290, ge=0.0, le=1.0)
    light_temperature: float = Field(default=1.0675, gt=0.0)
    light_confident_threshold: float = Field(default=0.8042, ge=0.0, le=1.0)
    light_uncertain_threshold: float = Field(default=0.5024, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_finite_and_order(self) -> "CalibrationSettings":
        vals = (
            self.temperature,
            self.confident_threshold,
            self.uncertain_threshold,
            self.light_temperature,
            self.light_confident_threshold,
            self.light_uncertain_threshold,
        )
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("Calibration temperature and thresholds must be finite numbers.")
        if self.uncertain_threshold > self.confident_threshold:
            raise ValueError("uncertain_threshold must be <= confident_threshold.")
        if self.light_uncertain_threshold > self.light_confident_threshold:
            raise ValueError("light_uncertain_threshold must be <= light_confident_threshold.")
        return self


class AppSettings(BaseModel):
    """Root application configuration combining YAML fields and APP_* environment overrides."""

    model_config = ConfigDict(extra="ignore")

    mode: str = "ensemble"
    backend: str = "pytorch"
    gradcam: bool = False
    checkpoints: List[str] = Field(default_factory=list)
    light_checkpoints: List[str] = Field(default_factory=list)
    onnx_dir: str = "runs/onnx"
    onnx_models: List[str] = Field(default_factory=list)
    ort_allow_spinning: bool = False
    ort_intra_op_num_threads: int = Field(default=4, ge=0, le=128)
    ort_inter_op_num_threads: int = Field(default=1, ge=0, le=64)
    unified_classes_path: str = "ml/configs/labels/unified_classes_v3.yaml"
    ensemble_fusion: str = "arithmetic"
    preprocess_mode: str = "squash"
    ood_method: str = "energy"
    ood_neg_entropy_threshold: Optional[float] = None
    ood_use_vim_react: bool = False
    vim_react_sidecar_path: Optional[str] = None
    weights: Optional[List[float]] = None
    light_weights: Optional[List[float]] = None
    tta: bool = False

    calibration_path: Optional[str] = None
    light_calibration_path: Optional[str] = None
    modes: Dict[str, ModeSettings] = Field(default_factory=dict)
    calibration: Optional[CalibrationSettings] = None

    default_temperature: float = Field(default=0.9078, gt=0.0)
    default_confident_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    default_uncertain_threshold: float = Field(default=0.4290, ge=0.0, le=1.0)
    default_threshold: float = Field(default=0.6782, ge=0.0, le=1.0)

    light_default_temperature: float = Field(default=1.0675, gt=0.0)
    light_default_confident_threshold: float = Field(default=0.8042, ge=0.0, le=1.0)
    light_default_uncertain_threshold: float = Field(default=0.5024, ge=0.0, le=1.0)

    db_path: str = "app.db"
    device: str = "auto"
    store_images: bool = False
    upload_dir: str = "app/uploads"
    feedback_dir: str = "app"
    weather_timeout_sec: float = Field(default=2.5, gt=0.0, le=30.0)
    max_upload_bytes: int = Field(default=5242880, gt=0)
    max_image_pixels: int = Field(default=25000000, gt=0)
    cors_origins: List[str] = Field(default_factory=list)
    quality_gate: QualityGateSettings = Field(default_factory=QualityGateSettings)
    plant_gate: PlantGateSettings = Field(default_factory=PlantGateSettings)
    caution_text: str = DEFAULT_CAUTION_TEXT

    # Resolved active overrides populated by env or nested calibration
    checkpoints_override: Optional[List[str]] = None
    onnx_models_override: Optional[List[str]] = None
    weights_override: Optional[List[float]] = None
    calibration_override: Optional[str] = None
    temperature_override: Optional[float] = Field(default=None, gt=0.0)
    confident_threshold_override: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    uncertain_threshold_override: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ood_neg_entropy_threshold_override: Optional[float] = None

    @field_validator("mode", mode="before")
    @classmethod
    def _validate_mode(cls, v: Any) -> str:
        raw = str(v if v is not None else "ensemble").strip().lower()
        if raw in ("ensemble", "default", "full", ""):
            return "ensemble"
        if raw == "light":
            return "light"
        raise ValueError(f"Unsupported APP_MODE '{raw}'. Expected 'ensemble' or 'light'.")

    @field_validator("device", mode="before")
    @classmethod
    def _validate_device(cls, v: Any) -> str:
        raw = str(v if v is not None else "auto").strip().lower()
        if raw not in ("auto", "cpu", "cuda"):
            raise ValueError(f"Unsupported device '{raw}'. Expected 'auto', 'cpu', or 'cuda'.")
        return raw

    @field_validator("backend", mode="before")
    @classmethod
    def _validate_backend(cls, v: Any) -> str:
        raw = str(v if v is not None else "pytorch").strip().lower()
        if raw in ("pytorch", "torch", "pt", ""):
            return "pytorch"
        if raw in ("onnx", "onnxruntime", "ort"):
            return "onnx"
        raise ValueError(f"Unsupported APP_BACKEND '{raw}'. Expected 'pytorch' or 'onnx'.")

    @field_validator("ensemble_fusion", mode="before")
    @classmethod
    def _validate_ensemble_fusion(cls, v: Any) -> str:
        raw = str(v if v is not None else "arithmetic").strip().lower()
        if raw in ("arithmetic", "linear", "mean", ""):
            return "arithmetic"
        if raw in ("geometric", "geo", "log_prob"):
            return "geometric"
        raise ValueError(
            f"Unsupported ensemble_fusion '{raw}'. Expected 'arithmetic' or 'geometric'."
        )

    @field_validator("preprocess_mode", mode="before")
    @classmethod
    def _validate_preprocess_mode(cls, v: Any) -> str:
        raw = str(v if v is not None else "squash").strip().lower()
        if raw in ("squash", "resize", ""):
            return "squash"
        if raw in ("crop", "center_crop"):
            return "crop"
        if raw == "auto":
            return "auto"
        raise ValueError(
            f"Unsupported preprocess_mode '{raw}'. Expected 'squash', 'crop', or 'auto'."
        )

    @field_validator("ood_method", mode="before")
    @classmethod
    def _validate_ood_method(cls, v: Any) -> str:
        raw = str(v if v is not None else "energy").strip().lower()
        if raw in ("energy", ""):
            return "energy"
        if raw in ("neg_entropy", "negative_entropy", "linear_mean_negative_entropy"):
            return "neg_entropy"
        if raw in ("vim_react", "vim"):
            return "vim_react"
        raise ValueError(
            f"Unsupported ood_method '{raw}'. Expected 'energy', 'neg_entropy', or 'vim_react'."
        )

    @field_validator(
        "checkpoints",
        "light_checkpoints",
        "onnx_models",
        "cors_origins",
        mode="before",
    )
    @classmethod
    def _coerce_lists(cls, v: Any) -> List[str]:
        return parse_csv_items(v)

    @field_validator("weights", "light_weights", "weights_override", mode="before")
    @classmethod
    def _validate_weights(cls, v: Any, info) -> Optional[List[float]]:
        if v is None:
            return None
        if isinstance(v, str):
            v = parse_csv_items(v)
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"{info.field_name} must be a list of floats.")
        return _validate_weight_list([float(x) for x in v], info.field_name)

    @field_validator(
        "temperature_override",
        "confident_threshold_override",
        "uncertain_threshold_override",
        "ood_neg_entropy_threshold",
        "ood_neg_entropy_threshold_override",
    )
    @classmethod
    def _check_finite_override(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not math.isfinite(v):
            raise ValueError("Numeric override must be finite.")
        return v

    @field_validator(
        "tta",
        "store_images",
        "gradcam",
        "ort_allow_spinning",
        "ood_use_vim_react",
        mode="before",
    )
    @classmethod
    def _validate_flags(cls, v: Any, info) -> bool:
        return parse_bool_value(v, info.field_name)

    @model_validator(mode="after")
    def _sync_and_validate(self) -> "AppSettings":
        # Merge nested modes dict if supplied
        if "ensemble" in self.modes:
            ens_mode = self.modes["ensemble"]
            if ens_mode.checkpoints and not self.checkpoints:
                self.checkpoints = list(ens_mode.checkpoints)
            if ens_mode.weights is not None and self.weights is None:
                self.weights = list(ens_mode.weights)
            if ens_mode.calibration_path is not None and self.calibration_path is None:
                self.calibration_path = ens_mode.calibration_path
            if ens_mode.tta is not None:
                self.tta = ens_mode.tta

        if "light" in self.modes:
            light_mode = self.modes["light"]
            if light_mode.checkpoints and not self.light_checkpoints:
                self.light_checkpoints = list(light_mode.checkpoints)
            if light_mode.weights is not None and self.light_weights is None:
                self.light_weights = list(light_mode.weights)
            if light_mode.calibration_path is not None and self.light_calibration_path is None:
                self.light_calibration_path = light_mode.calibration_path
            if light_mode.tta is not None and self.mode == "light":
                self.tta = light_mode.tta

        # Apply nested calibration sub-object if provided
        if self.calibration is not None:
            self.default_temperature = self.calibration.temperature
            self.default_confident_threshold = self.calibration.confident_threshold
            self.default_uncertain_threshold = self.calibration.uncertain_threshold
            self.light_default_temperature = self.calibration.light_temperature
            self.light_default_confident_threshold = self.calibration.light_confident_threshold
            self.light_default_uncertain_threshold = self.calibration.light_uncertain_threshold
            if self.calibration.path is not None and self.calibration_path is None:
                self.calibration_path = self.calibration.path
            if self.calibration.light_path is not None and self.light_calibration_path is None:
                self.light_calibration_path = self.calibration.light_path

        if self.default_confident_threshold is None:
            self.default_confident_threshold = self.default_threshold

        # Validate finite floats and threshold ordering
        float_fields = (
            self.default_temperature,
            self.default_confident_threshold,
            self.default_uncertain_threshold,
            self.default_threshold,
            self.light_default_temperature,
            self.light_default_confident_threshold,
            self.light_default_uncertain_threshold,
        )
        if not all(math.isfinite(val) for val in float_fields):
            raise ValueError("Configured temperatures and thresholds must be finite numbers.")

        if self.default_uncertain_threshold > self.default_confident_threshold:
            raise ValueError(
                f"default_uncertain_threshold ({self.default_uncertain_threshold}) must be "
                f"<= default_confident_threshold ({self.default_confident_threshold})."
            )
        if self.light_default_uncertain_threshold > self.light_default_confident_threshold:
            raise ValueError(
                f"light_default_uncertain_threshold ({self.light_default_uncertain_threshold}) "
                f"must be <= light_default_confident_threshold "
                f"({self.light_default_confident_threshold})."
            )
        if (
            self.confident_threshold_override is not None
            and self.uncertain_threshold_override is not None
            and self.uncertain_threshold_override > self.confident_threshold_override
        ):
            raise ValueError(
                "uncertain_threshold override must be <= confident_threshold override."
            )

        # Determine resolved model list for the active mode/backend
        if self.backend == "onnx" and self.mode != "light":
            resolved_models = self.active_onnx_models
            has_explicit_models = self.onnx_models_override is not None or bool(self.onnx_models)
        else:
            resolved_models = self.active_checkpoints
            has_explicit_models = True

        # Validate YAML/base weights only when they govern an explicit model list
        if (
            self.weights is not None
            and self.mode != "light"
            and self.weights_override is None
            and self.checkpoints_override is None
            and self.onnx_models_override is None
            and has_explicit_models
        ):
            ref_len = (
                len(self.onnx_models)
                if (self.backend == "onnx" and self.onnx_models)
                else len(self.checkpoints)
            )
            if len(self.weights) != ref_len:
                raise ValueError(
                    f"weights length ({len(self.weights)}) must match model count ({ref_len})."
                )
        if self.light_weights is not None and len(self.light_weights) != len(
            self.light_checkpoints
        ):
            raise ValueError(
                f"light_weights length ({len(self.light_weights)}) must match light_checkpoints "
                f"length ({len(self.light_checkpoints)})."
            )
        active_w = self.active_weights
        if active_w is not None and (has_explicit_models or len(resolved_models) > 0):
            if len(active_w) != len(resolved_models):
                raise ValueError(
                    f"Active weights length ({len(active_w)}) must match active model count "
                    f"({len(resolved_models)})."
                )

        return self

    @property
    def active_checkpoints(self) -> List[str]:
        if self.checkpoints_override is not None:
            return list(self.checkpoints_override)
        if self.mode == "light":
            return list(self.light_checkpoints)
        return list(self.checkpoints)

    @property
    def active_onnx_models(self) -> List[str]:
        if self.onnx_models_override is not None:
            return list(self.onnx_models_override)
        return list(self.onnx_models)

    @property
    def active_weights(self) -> Optional[List[float]]:
        if self.weights_override is not None:
            return list(self.weights_override)
        # If checkpoints/ONNX models were overridden without APP_WEIGHTS, default uniform
        if self.checkpoints_override is not None or self.onnx_models_override is not None:
            return None
        if self.backend == "onnx" and self.mode != "light" and not self.active_onnx_models:
            return None
        return self.light_weights if self.mode == "light" else self.weights

    @property
    def active_calibration_path(self) -> Optional[str]:
        if self.calibration_override is not None:
            return self.calibration_override
        return self.light_calibration_path if self.mode == "light" else self.calibration_path

    @property
    def active_default_temperature(self) -> float:
        return (
            self.light_default_temperature
            if self.mode == "light"
            else self.default_temperature
        )

    @property
    def active_default_confident_threshold(self) -> float:
        if self.mode == "light":
            return self.light_default_confident_threshold
        assert self.default_confident_threshold is not None
        return self.default_confident_threshold

    @property
    def active_default_uncertain_threshold(self) -> float:
        return (
            self.light_default_uncertain_threshold
            if self.mode == "light"
            else self.default_uncertain_threshold
        )

    def normalized_weights(self, num_models: Optional[int] = None) -> List[float]:
        """Returns normalized weights summing to 1.0 (or uniform 1/N when unset)."""
        w = self.active_weights
        if w is None:
            if num_models is not None:
                n = num_models
            elif self.backend == "onnx" and self.mode != "light" and self.active_onnx_models:
                n = len(self.active_onnx_models)
            else:
                n = len(self.active_checkpoints)
            if n <= 0:
                return []
            return [1.0 / n] * n
        if num_models is not None and len(w) != num_models:
            raise ValueError(
                f"Configured weights length ({len(w)}) does not match model count ({num_models})."
            )
        total = sum(w)
        return [float(val) / total for val in w]


def load_raw_yaml_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Loads raw YAML configuration dictionary from config_path or default app config."""
    target = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not target.is_file():
        return {}
    with open(target, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at top level of {target}, got {type(loaded).__name__}")
    return loaded


def load_settings(
    config_path: Optional[Union[str, Path]] = None,
    raw_config: Optional[Dict[str, Any]] = None,
    env: Optional[Mapping[str, str]] = None,
    apply_env_overrides: bool = True,
) -> AppSettings:
    """
    Loads YAML config (or validates an explicit raw dict), merges APP_* environment overrides,
    and returns a validated AppSettings object (raising pydantic.ValidationError on invalid input).
    """
    data = dict(raw_config) if raw_config is not None else load_raw_yaml_config(config_path)
    environ = env if env is not None else os.environ

    if apply_env_overrides:
        has_onnx_models_env = bool(environ.get("APP_ONNX_MODELS", "").strip())
        has_onnx_dir_env = bool(environ.get("APP_ONNX_DIR", "").strip())
        has_ckpts_env = bool(environ.get("APP_CHECKPOINTS", "").strip())
        has_backend_env = bool(environ.get("APP_BACKEND", "").strip())
        cfg_backend = str(data.get("backend", "pytorch")).strip().lower()

        if (has_onnx_dir_env or has_ckpts_env) and not has_onnx_models_env:
            # Ensure config.yaml's explicit onnx_models do not hijack APP_ONNX_DIR / APP_CHECKPOINTS overrides
            data["onnx_models"] = []
        if has_ckpts_env or has_onnx_dir_env or has_onnx_models_env:
            data.pop("weights", None)
        elif has_backend_env and environ["APP_BACKEND"].strip().lower() != cfg_backend:
            data.pop("weights", None)
        if has_ckpts_env and not has_backend_env and not has_onnx_dir_env and not has_onnx_models_env:
            data["backend"] = "pytorch"
        if has_ckpts_env:
            # Preserve legacy arithmetic/squash/energy behavior when overriding with explicit .pth checkpoints
            # unless the caller also explicitly requests v3 fusion/preprocess/OOD modes.
            if not environ.get("APP_ENSEMBLE_FUSION", "").strip():
                data["ensemble_fusion"] = "arithmetic"
            if not environ.get("APP_PREPROCESS_MODE", "").strip():
                data["preprocess_mode"] = "squash"
            if not environ.get("APP_OOD_METHOD", "").strip():
                data["ood_method"] = "energy"
            if not environ.get("APP_OOD_NEG_ENTROPY_THRESHOLD", "").strip():
                data["ood_neg_entropy_threshold"] = None

        if "APP_MODE" in environ and environ["APP_MODE"].strip() != "":
            data["mode"] = environ["APP_MODE"].strip()
        if "APP_BACKEND" in environ and environ["APP_BACKEND"].strip() != "":
            data["backend"] = environ["APP_BACKEND"].strip()
        if "APP_GRADCAM" in environ and environ["APP_GRADCAM"].strip() != "":
            data["gradcam"] = environ["APP_GRADCAM"].strip()
        if "APP_ONNX_DIR" in environ and environ["APP_ONNX_DIR"].strip() != "":
            data["onnx_dir"] = environ["APP_ONNX_DIR"].strip()
        if "APP_ONNX_MODELS" in environ and environ["APP_ONNX_MODELS"].strip() != "":
            data["onnx_models_override"] = parse_csv_items(environ["APP_ONNX_MODELS"])
        if "APP_ORT_ALLOW_SPINNING" in environ and environ["APP_ORT_ALLOW_SPINNING"].strip() != "":
            data["ort_allow_spinning"] = environ["APP_ORT_ALLOW_SPINNING"].strip()
        if "APP_ORT_INTRA_OP_THREADS" in environ and environ["APP_ORT_INTRA_OP_THREADS"].strip() != "":
            data["ort_intra_op_num_threads"] = int(environ["APP_ORT_INTRA_OP_THREADS"].strip())
        if "APP_ORT_INTER_OP_THREADS" in environ and environ["APP_ORT_INTER_OP_THREADS"].strip() != "":
            data["ort_inter_op_num_threads"] = int(environ["APP_ORT_INTER_OP_THREADS"].strip())
        if "APP_UNIFIED_CLASSES" in environ and environ["APP_UNIFIED_CLASSES"].strip() != "":
            data["unified_classes_path"] = environ["APP_UNIFIED_CLASSES"].strip()
        if "APP_ENSEMBLE_FUSION" in environ and environ["APP_ENSEMBLE_FUSION"].strip() != "":
            data["ensemble_fusion"] = environ["APP_ENSEMBLE_FUSION"].strip()
        if "APP_PREPROCESS_MODE" in environ and environ["APP_PREPROCESS_MODE"].strip() != "":
            data["preprocess_mode"] = environ["APP_PREPROCESS_MODE"].strip()
        if "APP_OOD_METHOD" in environ and environ["APP_OOD_METHOD"].strip() != "":
            data["ood_method"] = environ["APP_OOD_METHOD"].strip()
        if "APP_OOD_NEG_ENTROPY_THRESHOLD" in environ and environ["APP_OOD_NEG_ENTROPY_THRESHOLD"].strip() != "":
            data["ood_neg_entropy_threshold_override"] = environ["APP_OOD_NEG_ENTROPY_THRESHOLD"].strip()
        if "APP_OOD_USE_VIM_REACT" in environ and environ["APP_OOD_USE_VIM_REACT"].strip() != "":
            data["ood_use_vim_react"] = environ["APP_OOD_USE_VIM_REACT"].strip()
        if "APP_VIM_REACT_SIDECAR" in environ and environ["APP_VIM_REACT_SIDECAR"].strip() != "":
            data["vim_react_sidecar_path"] = environ["APP_VIM_REACT_SIDECAR"].strip()
        if "APP_DEVICE" in environ and environ["APP_DEVICE"].strip() != "":
            data["device"] = environ["APP_DEVICE"].strip()
        if "APP_DB" in environ and environ["APP_DB"].strip() != "":
            data["db_path"] = environ["APP_DB"].strip()
        if "APP_UPLOAD_DIR" in environ and environ["APP_UPLOAD_DIR"].strip() != "":
            data["upload_dir"] = environ["APP_UPLOAD_DIR"].strip()
        if "APP_FEEDBACK_DIR" in environ and environ["APP_FEEDBACK_DIR"].strip() != "":
            data["feedback_dir"] = environ["APP_FEEDBACK_DIR"].strip()
        if "APP_STORE_IMAGES" in environ and environ["APP_STORE_IMAGES"].strip() != "":
            data["store_images"] = environ["APP_STORE_IMAGES"].strip()
        if "APP_TTA" in environ and environ["APP_TTA"].strip() != "":
            data["tta"] = environ["APP_TTA"].strip()
        if "APP_CHECKPOINTS" in environ and environ["APP_CHECKPOINTS"].strip() != "":
            data["checkpoints_override"] = parse_csv_items(environ["APP_CHECKPOINTS"])
        if "APP_WEIGHTS" in environ and environ["APP_WEIGHTS"].strip() != "":
            data["weights_override"] = parse_csv_items(environ["APP_WEIGHTS"])
        if "APP_CALIBRATION" in environ and environ["APP_CALIBRATION"].strip() != "":
            data["calibration_override"] = environ["APP_CALIBRATION"].strip()
        if "APP_TEMPERATURE" in environ and environ["APP_TEMPERATURE"].strip() != "":
            data["temperature_override"] = environ["APP_TEMPERATURE"].strip()

        conf_env = environ.get("APP_CONFIDENT_THRESHOLD", "").strip()
        if not conf_env:
            conf_env = environ.get("APP_THRESHOLD", "").strip()
        if conf_env:
            data["confident_threshold_override"] = conf_env

        unc_env = environ.get("APP_UNCERTAIN_THRESHOLD", "").strip()
        if unc_env:
            data["uncertain_threshold_override"] = unc_env

        if "APP_CORS_ORIGINS" in environ:
            data["cors_origins"] = merge_cors_origins(
                env_raw=environ.get("APP_CORS_ORIGINS", ""),
                cfg_raw=data.get("cors_origins", []),
            )

    return AppSettings.model_validate(data)
