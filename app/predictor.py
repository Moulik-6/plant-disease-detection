"""
Model Predictor and Inference Engine for Plant Disease Detection.
Handles checkpoint loading, EXIF-aware preprocessing, calibrated ensembling,
and Grad-CAM explainability.
"""

import base64
import copy
import io
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from app.labels import parse_label
from app.ood import load_vim_react_sidecar, score_vim_react_batch
from app.settings import (
    DEFAULT_CAUTION_TEXT,
    DEFAULT_CONFIG_PATH,
    AppSettings,
    _validate_weight_list,
    load_settings,
)
from ml.src.fusion import FusionModel
from ml.src.model_zoo import load_checkpoint_model

logger = logging.getLogger("app.predictor")


class PlantDiseasePredictor:
    """
    Loads one or more trained model checkpoints, performs temperature-scaled
    ensemble inference with optional weights and 2x TTA, and generates Grad-CAM overlays.
    """

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        checkpoint_paths: Optional[List[str]] = None,
        calibration_path: Optional[Union[str, Path]] = None,
        device_str: Optional[str] = None,
        threshold: Optional[float] = None,
        confident_threshold: Optional[float] = None,
        uncertain_threshold: Optional[float] = None,
        temperature: Optional[float] = None,
        mode: Optional[str] = None,
        weights: Optional[List[float]] = None,
        tta: Optional[bool] = None,
        settings: Optional[AppSettings] = None,
        backend: Optional[str] = None,
        onnx_dir: Optional[Union[str, Path]] = None,
        onnx_paths: Optional[List[str]] = None,
        gradcam: Optional[bool] = None,
        ood_use_vim_react: Optional[bool] = None,
        vim_react_sidecar_path: Optional[Union[str, Path]] = None,
    ):
        # 1. Load & validate typed configuration (YAML + APP_* env overrides)
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.settings = settings if settings is not None else load_settings(config_path=self.config_path)
        self.raw_config: Dict[str, Any] = self.settings.model_dump()

        # 2. Resolve inference mode ("ensemble" or "light") and backend ("pytorch" or "onnx")
        if mode is not None:
            raw_mode = str(mode).strip().lower()
            if raw_mode in ("ensemble", "default", "full", ""):
                self.mode = "ensemble"
            elif raw_mode == "light":
                self.mode = "light"
            else:
                raise ValueError(f"Unsupported APP_MODE '{raw_mode}'. Expected 'ensemble' or 'light'.")
        else:
            self.mode = self.settings.mode

        if backend is not None:
            raw_backend = str(backend).strip().lower()
            if raw_backend in ("pytorch", "torch", "pt", ""):
                self.backend = "pytorch"
            elif raw_backend in ("onnx", "onnxruntime", "ort"):
                self.backend = "onnx"
            else:
                raise ValueError(
                    f"Unsupported APP_BACKEND '{raw_backend}'. Expected 'pytorch' or 'onnx'."
                )
        else:
            self.backend = self.settings.backend

        self.gradcam_enabled: bool = bool(
            gradcam if gradcam is not None else self.settings.gradcam
        )
        self.ood_use_vim_react: bool = bool(
            ood_use_vim_react
            if ood_use_vim_react is not None
            else self.settings.ood_use_vim_react
        )
        raw_sidecar = (
            vim_react_sidecar_path
            if vim_react_sidecar_path is not None
            else self.settings.vim_react_sidecar_path
        )
        sidecar_str = str(raw_sidecar or "").strip()
        self.vim_react_sidecar_path: Optional[Path] = (
            Path(sidecar_str) if sidecar_str and sidecar_str.lower() not in ("none", "null") else None
        )
        self.vim_react_sidecar: Optional[Dict[str, Any]] = None
        self.vim_react_active: bool = False
        self.onnx_dir: Path = Path(onnx_dir) if onnx_dir is not None else Path(self.settings.onnx_dir)
        if onnx_paths is not None:
            self.explicit_onnx_paths: Optional[List[str]] = [
                str(p).strip() for p in onnx_paths if str(p).strip()
            ]
        elif self.settings.active_onnx_models:
            self.explicit_onnx_paths = list(self.settings.active_onnx_models)
        else:
            self.explicit_onnx_paths = None

        # 3. Resolve PyTorch Device
        if device_str is not None:
            cfg_device = str(device_str).strip().lower()
            if cfg_device not in ("auto", "cpu", "cuda"):
                raise ValueError(f"Unsupported device '{cfg_device}'. Expected 'auto', 'cpu', or 'cuda'.")
        else:
            cfg_device = self.settings.device

        if cfg_device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif cfg_device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cpu")

        # 4. Resolve Checkpoint Paths, optional Weights, and 2x TTA
        self._explicit_weights_configured: bool = (weights is not None) or (
            self.settings.weights_override is not None
        )
        self._calibration_weights: Optional[List[float]] = None

        if checkpoint_paths is not None:
            self.ckpt_paths = [str(p).strip() for p in checkpoint_paths if str(p).strip()]
        elif self.settings.checkpoints_override is not None:
            self.ckpt_paths = list(self.settings.checkpoints_override)
        elif self.mode == "light":
            self.ckpt_paths = list(self.settings.light_checkpoints)
        else:
            self.ckpt_paths = list(self.settings.checkpoints)

        if weights is not None:
            validated_w = _validate_weight_list(list(weights), "weights")
            if len(validated_w) != len(self.ckpt_paths):
                raise ValueError(
                    f"weights length ({len(validated_w)}) must match checkpoints length "
                    f"({len(self.ckpt_paths)})."
                )
            self.weights: Optional[List[float]] = validated_w
        elif checkpoint_paths is not None:
            self.weights = None
        else:
            if self.settings.weights_override is not None:
                mode_w: Optional[List[float]] = list(self.settings.weights_override)
            elif self.settings.checkpoints_override is not None:
                mode_w = None
            elif self.mode == "light":
                mode_w = list(self.settings.light_weights) if self.settings.light_weights is not None else None
            else:
                mode_w = list(self.settings.weights) if self.settings.weights is not None else None

            if mode_w is not None and len(mode_w) != len(self.ckpt_paths):
                raise ValueError(
                    f"weights length ({len(mode_w)}) must match checkpoints length "
                    f"({len(self.ckpt_paths)})."
                )
            self.weights = mode_w

        self.tta: bool = bool(tta if tta is not None else self.settings.tta)

        # 5. Resolve Calibration & Operating-Point Thresholds
        if calibration_path is not None:
            raw_calib_spec: Optional[Union[str, Path]] = calibration_path
        elif self.settings.calibration_override is not None:
            raw_calib_spec = self.settings.calibration_override
        elif self.mode == "light":
            raw_calib_spec = self.settings.light_calibration_path
        else:
            raw_calib_spec = self.settings.calibration_path

        calib_str = str(raw_calib_spec or "").strip()
        if calib_str.lower() in ("", "none", "null"):
            self.calibration_path: Optional[Path] = None
        else:
            calib_file = Path(calib_str)
            self.calibration_path = calib_file if calib_file.is_file() else None
            if self.calibration_path is None:
                logger.warning("Calibration file not found at %s. Falling back to mode defaults.", calib_file)

        if self.mode == "light":
            self.temperature: float = self.settings.light_default_temperature
            self.confident_threshold: float = self.settings.light_default_confident_threshold
            self.uncertain_threshold: float = self.settings.light_default_uncertain_threshold
        else:
            self.temperature = self.settings.default_temperature
            conf_default = self.settings.default_confident_threshold
            self.confident_threshold = conf_default if conf_default is not None else self.settings.default_threshold
            self.uncertain_threshold = self.settings.default_uncertain_threshold

        self.operating_points: Dict[str, Any] = {}
        self.energy_threshold: Optional[float] = None

        if self.calibration_path and self.calibration_path.exists():
            self._load_calibration(self.calibration_path)

        # Apply explicit constructor or validated env overrides
        temp_override = self.settings.temperature_override
        conf_override = self.settings.confident_threshold_override
        unc_override = self.settings.uncertain_threshold_override

        if temperature is not None:
            self.temperature = float(temperature)
        elif temp_override is not None:
            self.temperature = temp_override

        resolved_conf_override = confident_threshold if confident_threshold is not None else threshold
        if resolved_conf_override is not None:
            self.confident_threshold = float(resolved_conf_override)
            if uncertain_threshold is None and unc_override is None and "keep_90_known" not in self.operating_points:
                self.uncertain_threshold = 0.5 * self.confident_threshold
        elif conf_override is not None:
            self.confident_threshold = conf_override
            if uncertain_threshold is None and unc_override is None and "keep_90_known" not in self.operating_points:
                self.uncertain_threshold = 0.5 * self.confident_threshold

        if uncertain_threshold is not None:
            self.uncertain_threshold = float(uncertain_threshold)
        elif unc_override is not None:
            self.uncertain_threshold = unc_override

        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0 and finite, got {self.temperature}.")
        if not (0.0 <= self.uncertain_threshold <= self.confident_threshold <= 1.0):
            raise ValueError(
                f"Invalid thresholds: uncertain={self.uncertain_threshold}, "
                f"confident={self.confident_threshold}."
            )

        self.threshold: float = self.confident_threshold

        # 6. Load Models (PyTorch default, or ONNX Runtime CPU with optional PyTorch Grad-CAM)
        self.models: List[torch.nn.Module] = []
        self.onnx_sessions: List[Any] = []
        self.onnx_input_names: List[str] = []
        self.onnx_output_names: List[str] = []
        self.onnx_output_names_all: List[List[str]] = []
        self.primary_ckpt_path: Optional[str] = None
        self.model_configs: List[Dict[str, Any]] = []
        self.architectures: List[str] = []
        self.loaded_model_paths: List[str] = []
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}

        if self.backend == "onnx":
            preferred_device = self.device
            configured_weights = list(self.weights) if self.weights is not None else None
            self.device = torch.device("cpu")
            self._load_onnx_models()
            expected_count = (
                len(self.explicit_onnx_paths)
                if self.explicit_onnx_paths is not None
                else len(self.ckpt_paths)
            )
            has_pytorch_fallback = any(
                not p.lower().endswith(".onnx") and Path(p).is_file() for p in self.ckpt_paths
            )
            onnx_incomplete = (
                len(self.onnx_sessions) == 0
                or (expected_count > 0 and len(self.onnx_sessions) < expected_count and has_pytorch_fallback)
            )
            if onnx_incomplete:
                logger.warning(
                    "ONNX backend requested but models are missing/incomplete (%d/%d loaded); "
                    "falling back to PyTorch backend.",
                    len(self.onnx_sessions),
                    expected_count,
                )
                self.onnx_sessions.clear()
                self.onnx_input_names.clear()
                self.onnx_output_names.clear()
                self.onnx_output_names_all.clear()
                self.architectures.clear()
                self.loaded_model_paths.clear()
                self.class_to_idx.clear()
                self.idx_to_class.clear()
                self.primary_ckpt_path = None
                self.weights = configured_weights
                self.backend = "pytorch"
                self.device = preferred_device
                self._load_all_models()
        else:
            self._load_all_models()

        self._apply_calibration_weights()
        self._init_vim_react_ood()

        # ImageNet constants
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    @staticmethod
    def _extract_threshold(entry: Any) -> Optional[float]:
        """Extracts a scalar float threshold from a numeric value or operating-point dict."""
        if isinstance(entry, (int, float)):
            return float(entry)
        if isinstance(entry, dict) and "threshold" in entry:
            return float(entry["threshold"])
        return None

    def _load_calibration(self, calib_path: Path) -> None:
        """Parses temperature and operating-point thresholds from calibration JSON."""
        try:
            with open(calib_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Resolve temperature
            if "temperature" in data:
                self.temperature = float(data["temperature"])
            elif "calibration" in data and isinstance(data["calibration"], dict) and "temperature" in data["calibration"]:
                self.temperature = float(data["calibration"]["temperature"])
            elif "T" in data:
                self.temperature = float(data["T"])
            elif "optimal_temperature" in data:
                self.temperature = float(data["optimal_temperature"])
            elif "scaling" in data and isinstance(data["scaling"], dict):
                self.temperature = float(data["scaling"].get("temperature", self.temperature))

            # Store operating points metadata and extract Youden J & Keep-90%-Known thresholds
            op = data.get("operating_points") if isinstance(data.get("operating_points"), dict) else {}
            th = data.get("thresholds") if isinstance(data.get("thresholds"), dict) else {}
            if op:
                self.operating_points = copy.deepcopy(op)

            conf_th: Optional[float] = None
            for cand in (op.get("youden_j"), th.get("youden_j"), th.get("confident"), data.get("confident_threshold"), data.get("threshold")):
                conf_th = self._extract_threshold(cand)
                if conf_th is not None:
                    break

            unc_th: Optional[float] = None
            for cand in (op.get("keep_90_known"), th.get("keep_90_known"), th.get("uncertain"), data.get("uncertain_threshold")):
                unc_th = self._extract_threshold(cand)
                if unc_th is not None:
                    break

            if conf_th is not None:
                self.confident_threshold = conf_th
            if unc_th is not None:
                self.uncertain_threshold = unc_th
            elif conf_th is not None:
                # Fallback for simple calibration JSONs without keep_90_known
                self.uncertain_threshold = 0.5 * self.confident_threshold

            raw_weights = data.get("weights")
            if isinstance(raw_weights, list) and raw_weights:
                try:
                    self._calibration_weights = _validate_weight_list(
                        raw_weights, "calibration.weights"
                    )
                except ValueError as w_err:
                    logger.warning("Ignoring invalid weights in %s: %s", calib_path, w_err)

            raw_energy_th = data.get("energy_threshold")
            if raw_energy_th is not None:
                try:
                    energy_val = float(raw_energy_th)
                    if math.isfinite(energy_val):
                        self.energy_threshold = energy_val
                except (TypeError, ValueError):
                    logger.warning(
                        "Ignoring invalid energy_threshold in %s: %r",
                        calib_path,
                        raw_energy_th,
                    )

            self.threshold = self.confident_threshold
            logger.info(
                "Loaded calibration from %s: T=%.4f, confident>=%.4f, uncertain>=%.4f, energy>=%s",
                calib_path,
                self.temperature,
                self.confident_threshold,
                self.uncertain_threshold,
                f"{self.energy_threshold:.4f}" if self.energy_threshold is not None else "disabled",
            )
        except Exception as e:
            logger.warning("Failed to parse calibration JSON at %s: %s. Using defaults.", calib_path, e)

    def _apply_calibration_weights(self) -> None:
        """Applies calibration JSON simplex weights when no explicit weights or APP_WEIGHTS were supplied."""
        if self._explicit_weights_configured or self._calibration_weights is None:
            return
        n_loaded = self.loaded_model_count
        if n_loaded == 0:
            return
        if len(self._calibration_weights) == n_loaded:
            self.weights = list(self._calibration_weights)
            logger.info("Applied ensemble weights from calibration JSON: %s", self.weights)
        else:
            logger.warning(
                "Calibration weights length (%d) does not match loaded model count (%d); keeping %s.",
                len(self._calibration_weights),
                n_loaded,
                self.weights if self.weights is not None else "uniform 1/N",
            )

    def classify_confidence(self, confidence: float) -> str:
        """
        Categorizes top calibrated probability using operating-point thresholds:
          - confident:      confidence >= confident_threshold (Youden J)
          - uncertain:      uncertain_threshold <= confidence < confident_threshold (keep >= 90% known)
          - not_recognised: confidence < uncertain_threshold
        """
        if confidence >= self.confident_threshold:
            return "confident"
        if confidence >= self.uncertain_threshold:
            return "uncertain"
        return "not_recognised"

    def _load_all_models(self) -> None:
        """Loads all specified checkpoints into memory, preserving aligned model weights."""
        loaded_weights: List[float] = []
        configured_weights = self.weights
        for idx, ckpt_str in enumerate(self.ckpt_paths):
            ckpt_p = Path(ckpt_str)
            if not ckpt_p.is_file():
                logger.warning("Checkpoint not found, skipping: %s", ckpt_p)
                continue
            try:
                model, m_cfg, arch, c_to_i, i_to_c = load_checkpoint_model(ckpt_p, device=self.device)
                self.models.append(model)
                self.model_configs.append(m_cfg)
                self.architectures.append(arch)
                self.loaded_model_paths.append(str(ckpt_p))
                if configured_weights is not None:
                    loaded_weights.append(configured_weights[idx])

                if not self.class_to_idx:
                    self.class_to_idx = c_to_i
                    self.idx_to_class = i_to_c
                logger.info("Loaded model '%s' from %s", arch, ckpt_p)
            except Exception as e:
                logger.error("Error loading checkpoint %s: %s", ckpt_p, e, exc_info=True)

        if configured_weights is not None and loaded_weights:
            self.weights = loaded_weights

        # Fallback if no checkpoints could be loaded
        if not self.class_to_idx:
            from ml.src.datasets import load_unified_class_to_idx
            self.class_to_idx = load_unified_class_to_idx()
            self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

    @property
    def loaded_model_count(self) -> int:
        """Returns number of loaded inference models for the active backend."""
        if self.backend == "onnx":
            return len(self.onnx_sessions)
        return len(self.models)

    @staticmethod
    def _infer_arch_from_path(path_str: str) -> Optional[str]:
        norm = str(path_str).lower().replace("\\", "/")
        for candidate in (
            "efficientnet_v2_s",
            "efficientnet_b0",
            "resnet50",
            "vit_b_16",
            "fusion_concat",
            "fusion_gated",
        ):
            if candidate in norm:
                return candidate
        return None

    def _resolve_onnx_model_path(self, ckpt_str: str) -> Optional[Path]:
        raw_p = Path(ckpt_str)
        if ckpt_str.lower().endswith(".onnx") and raw_p.is_file():
            return raw_p
        sibling = raw_p.with_suffix(".onnx")
        if sibling.is_file():
            return sibling
        parent_name = raw_p.parent.parent.name if raw_p.parent.parent else ""
        if parent_name:
            cand = self.onnx_dir / f"{parent_name}.onnx"
            if cand.is_file():
                return cand
        arch = self._infer_arch_from_path(ckpt_str)
        if arch:
            cand = self.onnx_dir / f"{arch}.onnx"
            if cand.is_file():
                return cand
        stem_cand = self.onnx_dir / f"{raw_p.stem}.onnx"
        if stem_cand.is_file():
            return stem_cand
        return None

    def _load_primary_pytorch_model(self) -> None:
        """Loads only the primary PyTorch backbone on CPU/device for Grad-CAM saliency."""
        if self.models:
            return
        candidates: List[str] = []
        if self.primary_ckpt_path:
            candidates.append(self.primary_ckpt_path)
        for p in self.ckpt_paths:
            if p not in candidates and not p.lower().endswith(".onnx"):
                candidates.append(p)

        for ckpt_str in candidates:
            ckpt_p = Path(ckpt_str)
            if not ckpt_p.is_file():
                continue
            model, m_cfg, arch, c_to_i, i_to_c = load_checkpoint_model(ckpt_p, device=self.device)
            self.models = [model]
            self.model_configs = [m_cfg]
            if not self.architectures:
                self.architectures = [arch]
            if not self.class_to_idx:
                self.class_to_idx = c_to_i
                self.idx_to_class = i_to_c
            self.primary_ckpt_path = str(ckpt_p)
            logger.info("Loaded primary PyTorch backbone '%s' for Grad-CAM from %s", arch, ckpt_p)
            return
        raise RuntimeError(
            "Primary PyTorch checkpoint not available for Grad-CAM in ONNX mode."
        )

    def _load_onnx_models(self) -> None:
        """Loads ONNX Runtime CPUExecutionProvider sessions; keeps PyTorch unloaded unless gradcam=True."""
        import onnxruntime as ort

        configured_weights = self.weights
        loaded_weights: List[float] = []
        candidate_specs = (
            list(self.explicit_onnx_paths)
            if self.explicit_onnx_paths is not None
            else list(self.ckpt_paths)
        )

        for idx, spec in enumerate(candidate_specs):
            onnx_p = (
                Path(spec)
                if self.explicit_onnx_paths is not None
                else self._resolve_onnx_model_path(spec)
            )
            if onnx_p is None or not onnx_p.is_file():
                logger.warning("ONNX model not found for '%s', skipping.", spec)
                continue
            try:
                sess_options = ort.SessionOptions()
                sess_options.add_session_config_entry(
                    "session.intra_op.allow_spinning",
                    "1" if self.settings.ort_allow_spinning else "0",
                )
                sess = ort.InferenceSession(
                    str(onnx_p),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
                meta_map = sess.get_modelmeta().custom_metadata_map or {}
                arch = (
                    meta_map.get("architecture")
                    or self._infer_arch_from_path(str(onnx_p))
                    or self._infer_arch_from_path(spec)
                    or onnx_p.stem
                )
                if not self.class_to_idx and "class_to_idx" in meta_map:
                    parsed = json.loads(meta_map["class_to_idx"])
                    if isinstance(parsed, dict) and parsed:
                        self.class_to_idx = {str(k): int(v) for k, v in parsed.items()}
                        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

                if self.primary_ckpt_path is None:
                    if not spec.lower().endswith(".onnx") and Path(spec).is_file():
                        self.primary_ckpt_path = spec
                    elif meta_map.get("source_checkpoint") and Path(meta_map["source_checkpoint"]).is_file():
                        self.primary_ckpt_path = meta_map["source_checkpoint"]

                self.onnx_sessions.append(sess)
                self.onnx_input_names.append(sess.get_inputs()[0].name)
                sess_outputs = [o.name for o in sess.get_outputs()]
                self.onnx_output_names.append(sess_outputs[0])
                self.onnx_output_names_all.append(sess_outputs)
                self.architectures.append(arch)
                self.loaded_model_paths.append(str(onnx_p))
                if configured_weights is not None and idx < len(configured_weights):
                    loaded_weights.append(configured_weights[idx])
                logger.info("Loaded ONNX session '%s' (CPUExecutionProvider) from %s", arch, onnx_p)
            except Exception as e:
                logger.error("Error loading ONNX model %s: %s", onnx_p, e, exc_info=True)

        if configured_weights is not None and loaded_weights:
            self.weights = loaded_weights

        if self.primary_ckpt_path is None and self.ckpt_paths:
            for p in self.ckpt_paths:
                if not p.lower().endswith(".onnx") and Path(p).is_file():
                    self.primary_ckpt_path = p
                    break

        if not self.class_to_idx:
            from ml.src.datasets import load_unified_class_to_idx
            self.class_to_idx = load_unified_class_to_idx()
            self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        if self.gradcam_enabled and self.onnx_sessions:
            self._load_primary_pytorch_model()

    def _resolve_model_weights(self) -> List[float]:
        """Returns normalized positive weights aligned with loaded models (default uniform 1/N)."""
        n_models = self.loaded_model_count
        if n_models == 0:
            return []
        if self.weights is None:
            return [1.0 / n_models] * n_models
        validated = _validate_weight_list(list(self.weights), "weights")
        if len(validated) != n_models:
            raise ValueError(
                f"Ensemble weights length ({len(validated)}) does not match loaded model count "
                f"({n_models})."
            )
        total = float(sum(validated))
        return [w / total for w in validated]

    def _forward_member_logits(self, model: torch.nn.Module, tensor: torch.Tensor) -> torch.Tensor:
        """Evaluates one model, averaging original + horizontal-flip logits when TTA is enabled."""
        logits = model(tensor)
        if not self.tta:
            return logits
        flipped = torch.flip(tensor, dims=[-1])
        logits_flip = model(flipped)
        return 0.5 * (logits + logits_flip)

    def preprocess_image(self, pil_image: Image.Image) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Preprocesses a PIL Image exactly matching ml/evaluate.py:
        1. Applies EXIF orientation.
        2. Converts to RGB.
        3. Squash resizes to 224x224.
        4. Scales to float32 in [0, 1].
        5. Normalizes with ImageNet mean and std.
        6. Returns (1, 3, 224, 224) tensor and (224, 224, 3) float32 RGB array.
        """
        # 1. EXIF orientation correction
        img = ImageOps.exif_transpose(pil_image)

        # 2. Convert to RGB
        if img.mode != "RGB":
            img = img.convert("RGB")

        # 3. Squash resize to 224x224
        img_resized = img.resize((224, 224), Image.Resampling.BILINEAR)

        # 4. Float RGB in [0, 1]
        rgb_float = np.float32(img_resized) / 255.0

        # 5. ImageNet normalization
        norm_img = (rgb_float - self.mean) / self.std

        # 6. Permute to (1, 3, H, W)
        tensor = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).float()
        return tensor.to(self.device), rgb_float

    @staticmethod
    def _numpy_softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    def _compute_energy_score_from_logits(self, raw_ensemble_logits: np.ndarray) -> float:
        """Computes Helmholtz ID energy score T * logsumexp(logits / T) (higher = known)."""
        t_val = max(1e-5, float(self.temperature))
        logits_t = torch.as_tensor(raw_ensemble_logits, dtype=torch.float64)
        if logits_t.ndim == 1:
            logits_t = logits_t.unsqueeze(0)
        return float((t_val * torch.logsumexp(logits_t / t_val, dim=-1))[0].item())

    def _init_vim_react_ood(self) -> None:
        """Activates ViM+ReAct OOD gating only when dual-output ONNX sessions and a matching sidecar exist."""
        self.vim_react_sidecar = None
        self.vim_react_active = False
        if not self.ood_use_vim_react:
            return
        if self.backend != "onnx" or not self.onnx_sessions:
            logger.warning(
                "ood_use_vim_react=True requires active ONNX sessions; falling back to Energy+MSP."
            )
            return
        if not all(len(names) >= 2 for names in self.onnx_output_names_all):
            logger.warning(
                "ood_use_vim_react=True requires dual-output (logits, features) ONNX models; "
                "falling back to Energy+MSP."
            )
            return
        if self.vim_react_sidecar_path is None or not self.vim_react_sidecar_path.is_file():
            logger.warning(
                "ViM+ReAct sidecar not found at %s; falling back to Energy+MSP.",
                self.vim_react_sidecar_path,
            )
            return
        try:
            sidecar = load_vim_react_sidecar(self.vim_react_sidecar_path)
        except Exception as exc:
            logger.warning(
                "Failed to load ViM+ReAct sidecar (%s); falling back to Energy+MSP: %s",
                self.vim_react_sidecar_path,
                exc,
            )
            return

        members = sidecar["members"]
        if len(members) != len(self.onnx_sessions):
            logger.warning(
                "ViM+ReAct sidecar model count (%d) != loaded ONNX count (%d); "
                "falling back to Energy+MSP.",
                len(members),
                len(self.onnx_sessions),
            )
            return

        if list(sidecar["model_names"]) != list(self.architectures):
            logger.warning(
                "ViM+ReAct sidecar architectures %s != loaded %s; falling back to Energy+MSP.",
                sidecar["model_names"],
                self.architectures,
            )
            return

        for sess, m_params in zip(self.onnx_sessions, members):
            feat_shape = sess.get_outputs()[1].shape
            if len(feat_shape) >= 2 and isinstance(feat_shape[-1], int):
                if int(feat_shape[-1]) != int(m_params["u"].shape[0]):
                    logger.warning(
                        "ViM+ReAct sidecar feature dim (%d) != ONNX feature dim (%d); "
                        "falling back to Energy+MSP.",
                        int(m_params["u"].shape[0]),
                        int(feat_shape[-1]),
                    )
                    return

        self.vim_react_sidecar = sidecar
        self.vim_react_active = True
        logger.info(
            "Activated ViM+ReAct OOD gate from %s (threshold=%.4f).",
            self.vim_react_sidecar_path,
            float(sidecar["fused_threshold"]),
        )

    def _compute_onnx_inference(
        self, tensor: torch.Tensor
    ) -> Tuple[np.ndarray, float, Optional[float]]:
        """Runs ONNX inference and returns (scaled_logits, energy_score, optional_vim_react_score)."""
        if not self.onnx_sessions:
            raise RuntimeError("No ONNX sessions loaded in PlantDiseasePredictor.")

        norm_weights = self._resolve_model_weights()
        input_np = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np.float32)
        flipped_np = (
            np.ascontiguousarray(input_np[..., ::-1], dtype=np.float32) if self.tta else None
        )

        use_features = self.vim_react_active and self.vim_react_sidecar is not None
        weighted_probs: Optional[np.ndarray] = None
        weighted_logits: Optional[np.ndarray] = None
        member_logits_list: List[np.ndarray] = []
        member_features_list: List[np.ndarray] = []

        for sess, in_name, out_names, weight in zip(
            self.onnx_sessions, self.onnx_input_names, self.onnx_output_names_all, norm_weights
        ):
            req_outputs = out_names[:2] if use_features else [out_names[0]]
            outs = sess.run(req_outputs, {in_name: input_np})
            logits = outs[0].astype(np.float64)
            feats = outs[1].astype(np.float64) if use_features else None
            if flipped_np is not None:
                outs_flip = sess.run(req_outputs, {in_name: flipped_np})
                logits = 0.5 * (logits + outs_flip[0].astype(np.float64))
                if use_features and feats is not None:
                    feats = 0.5 * (feats + outs_flip[1].astype(np.float64))

            member_probs = self._numpy_softmax(logits)
            prob_term = weight * member_probs
            logit_term = weight * logits
            weighted_probs = prob_term if weighted_probs is None else weighted_probs + prob_term
            weighted_logits = logit_term if weighted_logits is None else weighted_logits + logit_term
            if use_features and feats is not None:
                member_logits_list.append(logits)
                member_features_list.append(feats)

        assert weighted_probs is not None and weighted_logits is not None
        energy_score = self._compute_energy_score_from_logits(weighted_logits)
        ens_logits = np.log(np.clip(weighted_probs, 1e-12, None))
        scaled_logits = (ens_logits / max(1e-5, self.temperature))[0]

        vim_react_score: Optional[float] = None
        if use_features and self.vim_react_sidecar is not None:
            ood_res = score_vim_react_batch(
                member_features_list,
                member_logits_list,
                self.vim_react_sidecar,
                weights=norm_weights,
                temperature=self.temperature,
            )
            vim_react_score = float(ood_res["fused_score"][0])

        return scaled_logits, energy_score, vim_react_score

    def _compute_onnx_scaled_logits_and_energy(
        self, tensor: torch.Tensor
    ) -> Tuple[np.ndarray, float]:
        """Runs calibrated weighted-ensemble ONNX inference and returns (scaled_logits, energy_score)."""
        scaled_logits, energy_score, _ = self._compute_onnx_inference(tensor)
        return scaled_logits, energy_score

    def _compute_onnx_scaled_logits(self, tensor: torch.Tensor) -> np.ndarray:
        """Runs calibrated weighted-ensemble inference via ONNX Runtime and returns temperature-scaled logits."""
        return self._compute_onnx_scaled_logits_and_energy(tensor)[0]

    def _predict_onnx_probs(self, tensor: torch.Tensor) -> np.ndarray:
        """Runs calibrated weighted-ensemble inference via ONNX Runtime CPUExecutionProvider."""
        return self._numpy_softmax(self._compute_onnx_scaled_logits(tensor))

    def _compute_pytorch_scaled_logits_and_energy(
        self, tensor: torch.Tensor
    ) -> Tuple[np.ndarray, float]:
        """Runs calibrated weighted-ensemble PyTorch inference and returns (scaled_logits, energy_score)."""
        if not self.models:
            raise RuntimeError("No model checkpoints loaded in PlantDiseasePredictor.")

        norm_weights = self._resolve_model_weights()
        weighted_probs: Optional[torch.Tensor] = None
        weighted_logits: Optional[torch.Tensor] = None
        with torch.no_grad():
            for model, weight in zip(self.models, norm_weights):
                member_logits = self._forward_member_logits(model, tensor)
                member_probs = F.softmax(member_logits, dim=-1)
                prob_term = weight * member_probs
                logit_term = weight * member_logits.to(dtype=torch.float64)
                weighted_probs = prob_term if weighted_probs is None else weighted_probs + prob_term
                weighted_logits = (
                    logit_term if weighted_logits is None else weighted_logits + logit_term
                )

            assert weighted_probs is not None and weighted_logits is not None
            energy_score = self._compute_energy_score_from_logits(
                weighted_logits.detach().cpu().numpy()
            )
            ens_logits = torch.log(torch.clamp(weighted_probs, min=1e-12))
            scaled = ens_logits / max(1e-5, self.temperature)
            return scaled[0].cpu().numpy().astype(np.float64), energy_score

    def _compute_pytorch_scaled_logits(self, tensor: torch.Tensor) -> np.ndarray:
        """Runs calibrated weighted-ensemble PyTorch inference and returns temperature-scaled logits."""
        return self._compute_pytorch_scaled_logits_and_energy(tensor)[0]

    def _resolve_crop_filter(self, crop: Optional[str]) -> Optional[str]:
        """Normalizes an optional crop filter string to a canonical crop name or None (auto-detect)."""
        if crop is None:
            return None
        raw = str(crop).strip()
        if not raw or raw.lower() in ("auto", "auto-detect", "all"):
            return None
        canonical_crops = sorted({parse_label(c)[0] for c in self.idx_to_class.values()})
        lower_map = {c.lower(): c for c in canonical_crops}
        if raw.lower() in lower_map:
            return lower_map[raw.lower()]
        prefix_matches = [c for c in canonical_crops if c.lower().startswith(raw.lower())]
        if len(prefix_matches) == 1:
            return prefix_matches[0]
        raise ValueError(
            f"Unsupported crop '{crop}'. Valid options: {', '.join(canonical_crops)}."
        )

    def predict(
        self,
        pil_image: Image.Image,
        include_gradcam: bool = False,
        crop: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Runs model inference, computes calibrated ensemble predictions (with optional
        crop conditioning and hierarchical crop-sum ambiguity guardrail), and determines
        diagnostic confidence status.
        """
        t0 = time.perf_counter()
        crop_filter = self._resolve_crop_filter(crop)
        tensor, _ = self.preprocess_image(pil_image)

        vim_react_score: Optional[float] = None
        if self.backend == "onnx":
            scaled_logits, energy_score, vim_react_score = self._compute_onnx_inference(tensor)
        else:
            scaled_logits, energy_score = self._compute_pytorch_scaled_logits_and_energy(tensor)

        if crop_filter is not None:
            crop_mask = np.array(
                [
                    parse_label(self.idx_to_class.get(i, f"Class_{i}"))[0] == crop_filter
                    for i in range(len(scaled_logits))
                ],
                dtype=bool,
            )
            if not np.any(crop_mask):
                raise ValueError(f"No classes found matching crop '{crop_filter}'.")
            masked_logits = np.where(crop_mask, scaled_logits, -np.inf)
            avg_probs = self._numpy_softmax(masked_logits)
            top3_indices = [int(i) for i in np.argsort(avg_probs)[::-1] if crop_mask[int(i)]][:3]
        else:
            avg_probs = self._numpy_softmax(scaled_logits)
            top3_indices = [int(i) for i in np.argsort(avg_probs)[::-1][:3]]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        pred_idx = int(np.argmax(avg_probs))
        confidence = float(avg_probs[pred_idx])
        pred_class = self.idx_to_class.get(pred_idx, f"Class_{pred_idx}")
        pred_crop, condition, healthy = parse_label(pred_class)

        status = self.classify_confidence(confidence)
        if self.vim_react_active and self.vim_react_sidecar is not None and vim_react_score is not None:
            if vim_react_score < float(self.vim_react_sidecar["fused_threshold"]):
                status = "not_recognised"
        elif self.energy_threshold is not None and energy_score < self.energy_threshold:
            status = "not_recognised"
        needs_crop_confirmation = False
        candidate_crops: List[Dict[str, Any]] = []

        if crop_filter is None:
            crop_sums: Dict[str, float] = {}
            for idx, prob in enumerate(avg_probs):
                c_name = parse_label(self.idx_to_class.get(idx, f"Class_{idx}"))[0]
                crop_sums[c_name] = crop_sums.get(c_name, 0.0) + float(prob)
            sorted_crops = sorted(crop_sums.items(), key=lambda kv: (-kv[1], kv[0]))
            candidate_crops = [
                {"crop": c, "probability": float(round(p, 4))} for c, p in sorted_crops[:2]
            ]
            top_sum_crop = sorted_crops[0][0]
            top_sum_prob = sorted_crops[0][1]
            second_sum_prob = sorted_crops[1][1] if len(sorted_crops) > 1 else 0.0
            crop_margin = top_sum_prob - second_sum_prob

            if status in ("confident", "uncertain") and (
                top_sum_crop != pred_crop or crop_margin < 0.25
            ):
                if status == "confident":
                    status = "uncertain"
                needs_crop_confirmation = True

        # Differential Diagnoses (Top 3)
        top3_list = []
        for idx in top3_indices:
            cls_name = self.idx_to_class.get(int(idx), f"Class_{idx}")
            t_crop, t_cond, t_healthy = parse_label(cls_name)
            prob_val = float(round(float(avg_probs[idx]), 4))
            top3_list.append({
                "class_name": cls_name,
                "crop": t_crop,
                "condition": t_cond,
                "healthy": t_healthy,
                "confidence": prob_val,
                "probability": prob_val,
            })

        # Grad-CAM if requested
        gradcam_b64 = None
        if include_gradcam:
            cam_bytes = self.generate_gradcam(pil_image, target_class=pred_idx)
            gradcam_b64 = f"data:image/png;base64,{base64.b64encode(cam_bytes).decode('utf-8')}"

        caution = str(self.raw_config.get("caution_text", DEFAULT_CAUTION_TEXT))

        return {
            "predicted_class": pred_class,
            "crop": pred_crop,
            "condition": condition,
            "healthy": healthy,
            "confidence": float(round(confidence, 4)),
            "status": status,
            "crop_filter": crop_filter,
            "needs_crop_confirmation": needs_crop_confirmation,
            "candidate_crops": candidate_crops,
            "top3": top3_list,
            "top_3": top3_list,
            "latency_ms": latency_ms,
            "inference_latency_ms": latency_ms,
            "model_names": self.architectures,
            "caution": caution,
            "gradcam_image": gradcam_b64,
            "energy_score": float(round(energy_score, 6)),
        }

    def generate_gradcam_with_heatmap(
        self, pil_image: Image.Image, target_class: Optional[int] = None
    ) -> Tuple[bytes, np.ndarray]:
        """
        Generates Grad-CAM heatmap overlay and returns both PNG bytes and the
        (224, 224) float32 grayscale saliency map.
        Raises NotImplementedError if any model is a dual-backbone fusion model.
        """
        if self.backend == "onnx" and not self.models:
            self._load_primary_pytorch_model()

        if not self.models:
            raise RuntimeError("No models loaded for Grad-CAM.")

        # Check for fusion models
        for model, arch in zip(self.models, self.architectures):
            if isinstance(model, FusionModel) or arch.lower().startswith("fusion"):
                raise NotImplementedError("Grad-CAM across dual backbones is not supported.")

        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        from ml.analysis.gradcam import get_target_layers_and_transform

        # Use primary model for Grad-CAM
        primary_model = self.models[0]
        arch = self.architectures[0]

        tensor, rgb_float = self.preprocess_image(pil_image)

        if target_class is None:
            with torch.no_grad():
                out = primary_model(tensor)
                target_class = int(torch.argmax(out, dim=1).item())

        target_layers, reshape_transform = get_target_layers_and_transform(primary_model, arch)

        # Run GradCAM with gradients enabled
        primary_model.zero_grad()
        with GradCAM(model=primary_model, target_layers=target_layers, reshape_transform=reshape_transform) as cam:
            targets = [ClassifierOutputTarget(int(target_class))]
            grayscale_cam = cam(input_tensor=tensor, targets=targets)
            grayscale_cam = grayscale_cam[0, :]

        # Overlay heatmap (opacity = 0.6 => image_weight = 0.4)
        visualization = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True, image_weight=0.4)

        buf = io.BytesIO()
        pil_vis = Image.fromarray(visualization)
        pil_vis.save(buf, format="PNG")
        return buf.getvalue(), np.asarray(grayscale_cam, dtype=np.float32)

    def generate_gradcam(self, pil_image: Image.Image, target_class: Optional[int] = None) -> bytes:
        """
        Generates Grad-CAM heatmap overlay for the input image.
        Returns PNG bytes directly.
        Raises NotImplementedError if any model is a dual-backbone fusion model.
        """
        cam_bytes, _ = self.generate_gradcam_with_heatmap(pil_image, target_class=target_class)
        return cam_bytes
