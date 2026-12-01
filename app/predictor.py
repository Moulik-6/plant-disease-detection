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
    ):
        # 1. Load & validate typed configuration (YAML + APP_* env overrides)
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.settings = settings if settings is not None else load_settings(config_path=self.config_path)
        self.raw_config: Dict[str, Any] = self.settings.model_dump()

        # 2. Resolve inference mode ("ensemble" or "light")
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

        # 6. Load Models
        self.models: List[torch.nn.Module] = []
        self.model_configs: List[Dict[str, Any]] = []
        self.architectures: List[str] = []
        self.loaded_model_paths: List[str] = []
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}

        self._load_all_models()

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

            self.threshold = self.confident_threshold
            logger.info(
                "Loaded calibration from %s: T=%.4f, confident>=%.4f, uncertain>=%.4f",
                calib_path, self.temperature, self.confident_threshold, self.uncertain_threshold,
            )
        except Exception as e:
            logger.warning("Failed to parse calibration JSON at %s: %s. Using defaults.", calib_path, e)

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

    def _resolve_model_weights(self) -> List[float]:
        """Returns normalized positive weights aligned with loaded models (default uniform 1/N)."""
        n_models = len(self.models)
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

    def predict(self, pil_image: Image.Image, include_gradcam: bool = False) -> Dict[str, Any]:
        """
        Runs model inference, computes calibrated ensemble predictions,
        and determines diagnostic confidence status.
        """
        t0 = time.perf_counter()
        tensor, rgb_float = self.preprocess_image(pil_image)

        if not self.models:
            # If no model is loaded (e.g., bare initialization), raise error
            raise RuntimeError("No model checkpoints loaded in PlantDiseasePredictor.")

        # Ensemble calibrated inference matching ml/analysis/calibrate.py:
        # optional per-model 2x TTA in logit space -> weighted probability mixture
        # -> log-probabilities -> temperature scaling -> softmax
        norm_weights = self._resolve_model_weights()
        weighted_probs: Optional[torch.Tensor] = None
        with torch.no_grad():
            for model, weight in zip(self.models, norm_weights):
                member_logits = self._forward_member_logits(model, tensor)
                member_probs = F.softmax(member_logits, dim=-1)
                term = weight * member_probs
                weighted_probs = term if weighted_probs is None else weighted_probs + term

            assert weighted_probs is not None
            ens_logits = torch.log(torch.clamp(weighted_probs, min=1e-12))
            cal_probs = F.softmax(ens_logits / max(1e-5, self.temperature), dim=-1)
            avg_probs = cal_probs[0].cpu().numpy()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        pred_idx = int(np.argmax(avg_probs))
        confidence = float(avg_probs[pred_idx])
        pred_class = self.idx_to_class.get(pred_idx, f"Class_{pred_idx}")
        crop, condition, healthy = parse_label(pred_class)

        status = self.classify_confidence(confidence)

        # Differential Diagnoses (Top 3)
        top3_indices = np.argsort(avg_probs)[::-1][:3]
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
            "crop": crop,
            "condition": condition,
            "healthy": healthy,
            "confidence": float(round(confidence, 4)),
            "status": status,
            "top3": top3_list,
            "top_3": top3_list,
            "latency_ms": latency_ms,
            "inference_latency_ms": latency_ms,
            "model_names": self.architectures,
            "caution": caution,
            "gradcam_image": gradcam_b64,
        }

    def generate_gradcam_with_heatmap(
        self, pil_image: Image.Image, target_class: Optional[int] = None
    ) -> Tuple[bytes, np.ndarray]:
        """
        Generates Grad-CAM heatmap overlay and returns both PNG bytes and the
        (224, 224) float32 grayscale saliency map.
        Raises NotImplementedError if any model is a dual-backbone fusion model.
        """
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
