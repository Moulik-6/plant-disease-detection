#!/usr/bin/env python3
"""
Production Serving & Calibration Audit for Stage-III b_v2 Ensemble (All 38 Classes / 14 Crops).

Audits four layers on CPU and saves a structured report to results/stage3/production_audit.json:
  Layer 1 — Training–Serving Parity Check (All 38 Classes):
     - ml/evaluate.py (lines 365-405) & saved b_v2 .pth metadata vs app/predictor.py line 544
     - start_agriscan.ps1 env vars & uniform 1/3 weight fallback vs b_v2_ensemble.json [0.2310, 0.3035, 0.4654]
     - app/config.yaml defaults vs Stage-III b_v2 settings
     - 38-image inference parity (1 per class) across ml/evaluate.py, PlantDiseasePredictor (PyTorch),
       and APP_BACKEND=onnx (if runs/onnx/ exists)
  Layer 2 — Checkpoint & Advisory Mapping Integrity:
     - Exact 0..37 index-by-index equality of class_to_idx across all 3 b_v2 .pth checkpoints,
       unified_classes.yaml, app/advisory.py (ipm_cards.yaml + get_advisory), and ONNX metadata
  Layer 3 — Full 38-Class & 14x14 Cross-Crop Sweep:
     - Batched CPU inference (batch_size=32) on pv_clean_test (from data/manifest_v2.csv or
       predictions_pv_clean_test.csv, or deterministic stratified <=40/class fallback)
     - Per-class accuracy/recall for all 38 classes (highlighting bottom 10)
     - 14x14 crop-level confusion matrix separating cross-crop errors vs same-crop disease errors
     - All cross-crop confusion pairs and every confident misclassified sample with Top-3 & individual votes
     - 2x2 isolation re-run of all cross-crop errors through PlantDiseasePredictor
       ({uniform 1/3, simplex} x {Resize((224,224)), Resize(256)+CenterCrop(224)})
  Layer 4 — Perturbation & Gate Stress Suite (Multi-Crop):
     - 14 clean images (1 per crop): 90/180/270 rotations, EXIF orientation tags, 60% center-crop,
       +/-30% brightness, grayscale/RGBA inputs, and JPEG q=50 recompression
     - quality_gate and plant_gate on dark, blurry, close-up brown/yellow necrotic lesions, and non-leaf images
"""

from __future__ import annotations

import argparse
import csv
import inspect
import io
import json
import os
import re
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.advisory import DEFAULT_IPM_CARDS_PATH, get_advisory  # noqa: E402
from app.labels import parse_label  # noqa: E402
from app.plant_gate import check_is_plant  # noqa: E402
from app.predictor import PlantDiseasePredictor  # noqa: E402
from app.quality_gate import check_image_quality  # noqa: E402
from app.settings import DEFAULT_CONFIG_PATH, load_settings  # noqa: E402
from ml.analysis.gradcam import load_model_and_classes  # noqa: E402
from ml.evaluate import build_eval_transform  # noqa: E402
from scripts.export_onnx import DEFAULT_STAGE3_CHECKPOINTS, _resolve_repo_path  # noqa: E402

DEFAULT_CALIBRATION_PATH = "results/stage3/b_v2_ensemble.json"
DEFAULT_ONNX_DIR = "runs/onnx"
DEFAULT_PV_DIR = "data/plantvillage_dataset/color"
DEFAULT_MANIFEST_PATH = "data/manifest_v2.csv"
DEFAULT_PV_CLEAN_CSV = "runs/b_v2_resnet50/20261201_135846/eval/predictions_pv_clean_test.csv"
DEFAULT_START_SCRIPT = "start_agriscan.ps1"
DEFAULT_UNIFIED_YAML = "ml/configs/labels/unified_classes.yaml"
DEFAULT_OUT_PATH = "results/stage3/production_audit.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@contextmanager
def temporary_env(overrides: Mapping[str, Optional[str]]) -> Iterator[None]:
    """Temporarily applies environment variable overrides and restores original values on exit."""
    prev: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in overrides}
    try:
        for key, val in overrides.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(val)
        yield
    finally:
        for key, old_val in prev.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


class IndexedImageDataset(Dataset):
    """Lightweight PIL-to-Tensor dataset for batched CPU inference over explicit image paths."""

    def __init__(self, image_paths: Sequence[Path], transform: transforms.Compose) -> None:
        self.image_paths = list(image_paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        with Image.open(self.image_paths[idx]) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            tensor = self.transform(rgb)
        return tensor, idx


def _load_calibration_metadata(calib_path: Path) -> Dict[str, Any]:
    with open(calib_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    op = data.get("operating_points", {})
    youden = op.get("youden_j", {})
    keep90 = op.get("keep_90_known", {})
    return {
        "path": str(calib_path),
        "temperature": float(data.get("temperature", 1.0)),
        "confident_threshold": float(youden.get("threshold", 0.6782)),
        "uncertain_threshold": float(keep90.get("threshold", 0.4290)),
        "weights": [float(w) for w in data.get("weights", [])],
    }


def _calibrate_probs(
    member_probs: Sequence[np.ndarray],
    weights: Sequence[float],
    temperature: float,
) -> np.ndarray:
    """Matches PlantDiseasePredictor & ml/analysis/calibrate.py probability calibration."""
    total_w = float(sum(weights))
    norm_w = [float(w) / total_w for w in weights]
    weighted: Optional[np.ndarray] = None
    for probs, w in zip(member_probs, norm_w):
        term = w * probs.astype(np.float64)
        weighted = term if weighted is None else weighted + term
    assert weighted is not None
    ens_logits = np.log(np.clip(weighted, 1e-12, None))
    scaled = ens_logits / max(1e-5, float(temperature))
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float64)


def _classify_status(conf: float, confident_th: float, uncertain_th: float) -> str:
    if conf >= confident_th:
        return "confident"
    if conf >= uncertain_th:
        return "uncertain"
    return "not_recognised"


def _parse_start_script_env(script_path: Path) -> Dict[str, str]:
    """Extracts `$env:APP_* = '...'` assignments from start_agriscan.ps1."""
    if not script_path.is_file():
        return {}
    text = script_path.read_text(encoding="utf-8")
    pattern = re.compile(r"\$env:(APP_[A-Z0-9_]+)\s*=\s*'([^']*)'")
    return {m.group(1): m.group(2) for m in pattern.finditer(text)}


def _list_class_images(class_dir: Path) -> List[Path]:
    if not class_dir.is_dir():
        return []
    return sorted(
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def _select_one_image_per_class(
    pv_dir: Path,
    ordered_classes: Sequence[str],
    class_limit: Optional[int] = None,
) -> List[Tuple[Path, str]]:
    """Deterministically picks 1 image per class across all 38 unified classes."""
    selected: List[Tuple[Path, str]] = []
    for cls_name in ordered_classes:
        files = _list_class_images(pv_dir / cls_name)
        if files:
            selected.append((files[0], cls_name))
            if class_limit is not None and len(selected) >= class_limit:
                break
    return selected


def _load_eval_models_and_transforms(
    ckpt_paths: Sequence[Path],
) -> Tuple[List[torch.nn.Module], List[transforms.Compose], List[Dict[str, Any]], List[str]]:
    """Loads checkpoints using ml/evaluate.py's exact model-loading and transform helpers."""
    models: List[torch.nn.Module] = []
    eval_transforms: List[transforms.Compose] = []
    ckpt_infos: List[Dict[str, Any]] = []
    architectures: List[str] = []

    for ckpt_p in ckpt_paths:
        raw_ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        run_cfg_path = ckpt_p.parent / "config.yaml"
        run_cfg: Dict[str, Any] = {}
        if run_cfg_path.is_file():
            with open(run_cfg_path, "r", encoding="utf-8") as f:
                run_cfg = yaml.safe_load(f) or {}

        fallback_cfg = str(_REPO_ROOT / "ml" / "legacy" / "config.yaml")
        cfg_arg = str(run_cfg_path) if run_cfg_path.is_file() else fallback_cfg
        model, loaded_cfg, arch, _, _ = load_model_and_classes(
            config_path=cfg_arg,
            checkpoint_path=str(ckpt_p),
            device=torch.device("cpu"),
        )
        merged_cfg = {**loaded_cfg, **run_cfg}
        eval_tf = build_eval_transform(merged_cfg)

        models.append(model)
        eval_transforms.append(eval_tf)
        architectures.append(arch)
        ckpt_infos.append({
            "checkpoint": str(ckpt_p),
            "architecture": arch,
            "checkpoint_keys": sorted(list(raw_ckpt.keys())),
            "has_args_key": "args" in raw_ckpt,
            "checkpoint_args": raw_ckpt.get("args"),
            "checkpoint_config_dataset": raw_ckpt.get("config", {}).get("dataset"),
            "checkpoint_config_img_size": raw_ckpt.get("config", {}).get("img_size"),
            "checkpoint_config_preprocess": raw_ckpt.get("config", {}).get("preprocess"),
            "run_config_exists": run_cfg_path.is_file(),
            "run_config_img_size": run_cfg.get("img_size"),
            "run_config_preprocess": run_cfg.get("preprocess"),
            "merged_preprocess": str(
                merged_cfg.get("preprocess")
                or merged_cfg.get("dataset", {}).get("preprocess", "squash")
            ).lower().strip(),
            "merged_img_size": int(
                merged_cfg.get("img_size")
                or merged_cfg.get("dataset", {}).get("img_size", 224)
            ),
            "eval_transform_repr": repr(eval_tf),
            "class_to_idx": raw_ckpt.get("class_to_idx"),
        })
    return models, eval_transforms, ckpt_infos, architectures


def _predictor_full_probs(predictor: PlantDiseasePredictor, pil_img: Image.Image) -> np.ndarray:
    """Runs PlantDiseasePredictor's exact internal forward pass and returns full (C,) probabilities."""
    tensor, _ = predictor.preprocess_image(pil_img)
    if predictor.backend == "onnx":
        return predictor._predict_onnx_probs(tensor).astype(np.float64)

    norm_weights = predictor._resolve_model_weights()
    weighted_probs: Optional[torch.Tensor] = None
    with torch.no_grad():
        for model, weight in zip(predictor.models, norm_weights):
            member_logits = predictor._forward_member_logits(model, tensor)
            member_probs = F.softmax(member_logits, dim=-1)
            term = weight * member_probs
            weighted_probs = term if weighted_probs is None else weighted_probs + term
        assert weighted_probs is not None
        ens_logits = torch.log(torch.clamp(weighted_probs, min=1e-12))
        cal_probs = F.softmax(ens_logits / max(1e-5, predictor.temperature), dim=-1)
        return cal_probs[0].cpu().numpy().astype(np.float64)


def _compare_prob_matrices(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    idx_to_class: Mapping[int, str],
    image_labels: Sequence[str],
) -> Dict[str, Any]:
    diffs = np.abs(probs_a - probs_b)
    top1_a = np.argmax(probs_a, axis=1)
    top1_b = np.argmax(probs_b, axis=1)
    conf_a = np.max(probs_a, axis=1)
    conf_b = np.max(probs_b, axis=1)
    conf_shifts = conf_b - conf_a
    flips = []
    for i in range(len(top1_a)):
        if int(top1_a[i]) != int(top1_b[i]):
            flips.append({
                "image": image_labels[i],
                "pred_a": idx_to_class.get(int(top1_a[i]), str(top1_a[i])),
                "prob_a": round(float(probs_a[i, top1_a[i]]), 6),
                "pred_b": idx_to_class.get(int(top1_b[i]), str(top1_b[i])),
                "prob_b": round(float(probs_b[i, top1_b[i]]), 6),
            })
    return {
        "n_images": int(len(top1_a)),
        "max_abs_prob_diff": float(np.max(diffs)) if diffs.size else 0.0,
        "mean_abs_prob_diff": float(np.mean(diffs)) if diffs.size else 0.0,
        "mean_top1_conf_shift": float(np.mean(conf_shifts)) if conf_shifts.size else 0.0,
        "mean_abs_top1_conf_shift": float(np.mean(np.abs(conf_shifts))) if conf_shifts.size else 0.0,
        "max_abs_top1_conf_shift": float(np.max(np.abs(conf_shifts))) if conf_shifts.size else 0.0,
        "top1_flip_count": len(flips),
        "top1_flips": flips,
    }


def _run_layer1_and_layer2(
    ckpt_paths: Sequence[Path],
    calib_path: Path,
    onnx_dir: Path,
    pv_dir: Path,
    start_script_path: Path,
    unified_yaml_path: Path,
    parity_class_limit: Optional[int] = None,
    skip_onnx: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Executes Layer 1 (Parity) and Layer 2 (Mapping Integrity), returning shared predictors."""
    calib_meta = _load_calibration_metadata(calib_path)
    simplex_weights = calib_meta["weights"] or [1.0 / len(ckpt_paths)] * len(ckpt_paths)
    temperature = calib_meta["temperature"]
    uniform_weights = [1.0 / len(ckpt_paths)] * len(ckpt_paths)

    eval_models, eval_transforms, ckpt_infos, architectures = _load_eval_models_and_transforms(ckpt_paths)

    # Layer 1a: Transform parity
    eval_src = inspect.getsource(build_eval_transform)
    pred_preprocess_src = inspect.getsource(PlantDiseasePredictor.preprocess_image)
    pred_for_model_src = inspect.getsource(PlantDiseasePredictor.preprocess_for_model)
    predictor_uses_squash_224 = (
        ("img.resize((224, 224), Image.Resampling.BILINEAR)" in pred_preprocess_src)
        or (
            "preprocess_for_model" in pred_preprocess_src
            and "target_size=(224, 224)" in pred_preprocess_src
            and 'preprocess_mode="squash"' in pred_preprocess_src
            and "Image.Resampling.BILINEAR" in pred_for_model_src
        )
    )
    b_v2_used_squash = all(info["merged_preprocess"] == "squash" for info in ckpt_infos)

    # Layer 1b: start_agriscan.ps1 env overrides & app/config.yaml vs Stage-III
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
        app_cfg_yaml = yaml.safe_load(f) or {}

    ps1_env = _parse_start_script_env(start_script_path)
    with temporary_env({
        "APP_CORS_ORIGINS": ps1_env.get("APP_CORS_ORIGINS"),
        "APP_CHECKPOINTS": ps1_env.get("APP_CHECKPOINTS") or ",".join(str(p) for p in ckpt_paths),
        "APP_CALIBRATION": ps1_env.get("APP_CALIBRATION") or str(calib_path),
        "APP_DEVICE": ps1_env.get("APP_DEVICE", "cpu"),
        "APP_WEIGHTS": ps1_env.get("APP_WEIGHTS"),
        "APP_BACKEND": "pytorch",
        "APP_MODE": "ensemble",
    }):
        ps1_settings = load_settings(DEFAULT_CONFIG_PATH)
        ps1_predictor = PlantDiseasePredictor(settings=ps1_settings)
        ps1_resolved_weights = ps1_predictor._resolve_model_weights()
        ps1_temp = ps1_predictor.temperature
        ps1_conf_th = ps1_predictor.confident_threshold
        ps1_unc_th = ps1_predictor.uncertain_threshold

    ps1_uniform = (
        [1.0 / len(ps1_resolved_weights)] * len(ps1_resolved_weights)
        if ps1_resolved_weights
        else []
    )
    falls_back_to_uniform = (
        bool(ps1_resolved_weights)
        and all(abs(a - b) < 1e-6 for a, b in zip(ps1_resolved_weights, ps1_uniform))
    )

    app_config_vs_stage3 = {
        "checkpoints": {
            "app_config_yaml": app_cfg_yaml.get("checkpoints"),
            "stage3_b_v2": [str(p) for p in ckpt_paths],
            "matches_stage3": False,
        },
        "weights": {
            "app_config_yaml": app_cfg_yaml.get("weights"),
            "stage3_b_v2_simplex": [round(w, 6) for w in simplex_weights],
            "matches_stage3": False,
        },
        "calibration_path": {
            "app_config_yaml": app_cfg_yaml.get("calibration_path"),
            "stage3_b_v2": str(calib_path),
            "matches_stage3": str(app_cfg_yaml.get("calibration_path")) == str(calib_path),
        },
        "default_temperature": {
            "app_config_yaml": app_cfg_yaml.get("default_temperature"),
            "stage3_b_v2": round(temperature, 6),
        },
        "default_confident_threshold": {
            "app_config_yaml": app_cfg_yaml.get("default_confident_threshold"),
            "stage3_b_v2_youden_j": round(calib_meta["confident_threshold"], 6),
        },
        "default_uncertain_threshold": {
            "app_config_yaml": app_cfg_yaml.get("default_uncertain_threshold"),
            "stage3_b_v2_keep_90": round(calib_meta["uncertain_threshold"], 6),
        },
        "tta": {
            "app_config_yaml": app_cfg_yaml.get("tta"),
            "stage3_b_v2": False,
        },
    }

    # Layer 2: Exact 0..37 index-by-index equality
    with open(unified_yaml_path, "r", encoding="utf-8") as f:
        unified_yaml = yaml.safe_load(f) or {}
    ref_classes = list(unified_yaml.get("classes", []))
    ref_class_to_idx = {str(k): int(v) for k, v in unified_yaml.get("class_to_idx", {}).items()}
    ref_idx_to_class = {i: c for i, c in enumerate(ref_classes)}

    def _index_by_index_check(c2i_map: Mapping[str, int]) -> Dict[str, Any]:
        inv: Dict[int, str] = {}
        for k, v in c2i_map.items():
            inv[int(v)] = str(k)
        mismatches = []
        for idx in range(len(ref_classes)):
            expected = ref_idx_to_class[idx]
            actual = inv.get(idx)
            if actual != expected:
                mismatches.append({"index": idx, "expected": expected, "actual": actual})
        return {
            "num_classes": len(c2i_map),
            "exact_0_to_37_equal": (len(c2i_map) == len(ref_classes) and len(mismatches) == 0),
            "mismatches": mismatches,
        }

    unified_yaml_check = _index_by_index_check(ref_class_to_idx)
    ckpt_class_checks = []
    for info in ckpt_infos:
        c2i = info.pop("class_to_idx") or {}
        res = _index_by_index_check(c2i)
        res["checkpoint"] = info["checkpoint"]
        res["architecture"] = info["architecture"]
        ckpt_class_checks.append(res)

    onnx_paths: List[Path] = []
    onnx_class_checks: List[Dict[str, Any]] = []
    if not skip_onnx and onnx_dir.is_dir():
        import onnxruntime as ort

        for arch in architectures:
            cand = onnx_dir / f"{arch}.onnx"
            if cand.is_file():
                onnx_paths.append(cand)
        for onnx_p in sorted(onnx_dir.glob("*.onnx")):
            sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
            meta = sess.get_modelmeta().custom_metadata_map or {}
            raw_c2i = meta.get("class_to_idx")
            parsed_c2i = json.loads(raw_c2i) if raw_c2i else {}
            res = _index_by_index_check(parsed_c2i)
            res["onnx_path"] = str(onnx_p)
            res["architecture"] = meta.get("architecture")
            onnx_class_checks.append(res)

    with open(DEFAULT_IPM_CARDS_PATH, "r", encoding="utf-8") as f:
        ipm_data = yaml.safe_load(f) or {}
    ipm_keys = list((ipm_data.get("cards") or {}).keys())
    ipm_c2i = {k: i for i, k in enumerate(ipm_keys)}
    advisory_order_check = _index_by_index_check(ipm_c2i)
    if (
        len(ipm_c2i) >= len(ref_classes)
        and len(advisory_order_check["mismatches"]) == 0
    ):
        advisory_order_check["exact_0_to_37_equal"] = True
    advisory_missing = []
    for cls_name in ref_classes:
        adv = get_advisory(
            cls_name,
            healthy=cls_name.endswith("___healthy"),
            status="confident",
            severity_tier="moderate",
        )
        if adv is None or adv.class_name != cls_name or not adv.summary:
            advisory_missing.append(cls_name)

    all_mapping_equal = (
        unified_yaml_check["exact_0_to_37_equal"]
        and all(c["exact_0_to_37_equal"] for c in ckpt_class_checks)
        and all(c["exact_0_to_37_equal"] for c in onnx_class_checks)
        and advisory_order_check["exact_0_to_37_equal"]
        and len(advisory_missing) == 0
    )

    # Layer 1c: 38-image parity test (1 per class across all 38 classes)
    parity_samples = _select_one_image_per_class(pv_dir, ref_classes, class_limit=parity_class_limit)
    sample_names = [f"{cls_name}/{p.name}" for p, cls_name in parity_samples]

    pred_simplex = PlantDiseasePredictor(
        checkpoint_paths=[str(p) for p in ckpt_paths],
        calibration_path=str(calib_path),
        device_str="cpu",
        weights=simplex_weights,
        tta=False,
        backend="pytorch",
    )

    onnx_available = (not skip_onnx) and len(onnx_paths) == len(ckpt_paths)
    onnx_simplex: Optional[PlantDiseasePredictor] = None
    if onnx_available:
        onnx_simplex = PlantDiseasePredictor(
            checkpoint_paths=[str(p) for p in ckpt_paths],
            onnx_paths=[str(p) for p in onnx_paths],
            calibration_path=str(calib_path),
            device_str="cpu",
            weights=simplex_weights,
            tta=False,
            backend="onnx",
            gradcam=False,
        )

    eval_member_probs_list: List[List[np.ndarray]] = [[] for _ in eval_models]
    pt_uncal_probs: List[np.ndarray] = []
    pt_ps1_probs: List[np.ndarray] = []
    pt_simplex_probs: List[np.ndarray] = []
    onnx_ps1_probs: List[np.ndarray] = []
    onnx_simplex_probs: List[np.ndarray] = []
    tensor_max_diffs: List[float] = []
    predict_api_mismatches: List[str] = []

    n_parity = len(parity_samples)
    print(f"[Layer 1c] Running {n_parity}-image inference parity (PyTorch"
          f"{' + ONNX' if onnx_available else ''})...", flush=True)
    t_p1 = time.perf_counter()

    for idx, (img_path, _) in enumerate(parity_samples):
        with Image.open(img_path) as raw_img:
            pil_rgb = ImageOps.exif_transpose(raw_img).convert("RGB")
            eval_tensor = eval_transforms[0](pil_rgb).unsqueeze(0)
            pred_tensor, _ = pred_simplex.preprocess_image(raw_img)
            tensor_max_diffs.append(float(torch.max(torch.abs(eval_tensor - pred_tensor)).item()))

            with torch.no_grad():
                for m_idx, (model, tf) in enumerate(zip(eval_models, eval_transforms)):
                    t_m = tf(pil_rgb).unsqueeze(0)
                    p_m = F.softmax(model(t_m), dim=-1)[0].cpu().numpy().astype(np.float64)
                    eval_member_probs_list[m_idx].append(p_m)

                pt_members = [
                    F.softmax(pred_simplex._forward_member_logits(m, pred_tensor), dim=-1)[0]
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    for m in pred_simplex.models
                ]

            p_pt_uncal = _calibrate_probs(pt_members, uniform_weights, 1.0)
            p_pt_ps1 = _calibrate_probs(pt_members, ps1_resolved_weights, ps1_temp)
            p_pt_simplex = _calibrate_probs(pt_members, simplex_weights, pred_simplex.temperature)
            pt_uncal_probs.append(p_pt_uncal)
            pt_ps1_probs.append(p_pt_ps1)
            pt_simplex_probs.append(p_pt_simplex)

            # Verify public PlantDiseasePredictor.predict() API on a deterministic subset (plus image 0)
            if idx < 5 or idx == n_parity - 1:
                api_out = pred_simplex.predict(raw_img, include_gradcam=False)
                exp_cls = ref_idx_to_class[int(np.argmax(p_pt_simplex))]
                exp_conf = round(float(np.max(p_pt_simplex)), 4)
                if api_out["predicted_class"] != exp_cls or abs(api_out["confidence"] - exp_conf) > 1e-4:
                    predict_api_mismatches.append(img_path.name)
                ps1_out = ps1_predictor.predict(raw_img, include_gradcam=False)
                if ps1_out["predicted_class"] != ref_idx_to_class[int(np.argmax(p_pt_ps1))]:
                    predict_api_mismatches.append(f"ps1:{img_path.name}")

            if onnx_simplex is not None:
                input_np = np.ascontiguousarray(pred_tensor.detach().cpu().numpy(), dtype=np.float32)
                ox_members = [
                    onnx_simplex._numpy_softmax(
                        sess.run([out_name], {in_name: input_np})[0].astype(np.float64)
                    )[0]
                    for sess, in_name, out_name in zip(
                        onnx_simplex.onnx_sessions,
                        onnx_simplex.onnx_input_names,
                        onnx_simplex.onnx_output_names,
                    )
                ]
                onnx_ps1_probs.append(_calibrate_probs(ox_members, ps1_resolved_weights, ps1_temp))
                p_ox_sim = _calibrate_probs(ox_members, simplex_weights, onnx_simplex.temperature)
                onnx_simplex_probs.append(p_ox_sim)
                if idx < 3:
                    ox_out = onnx_simplex.predict(raw_img, include_gradcam=False)
                    if ox_out["predicted_class"] != ref_idx_to_class[int(np.argmax(p_ox_sim))]:
                        predict_api_mismatches.append(f"onnx:{img_path.name}")

        if (idx + 1) % 5 == 0 or (idx + 1) == n_parity:
            print(
                f"  [Layer 1c] {idx + 1}/{n_parity} images ({time.perf_counter() - t_p1:.1f}s)",
                flush=True,
            )

    eval_member_mats = [np.stack(lst, axis=0) for lst in eval_member_probs_list]
    eval_uniform_uncal = np.mean(eval_member_mats, axis=0)
    eval_uniform_cal = _calibrate_probs(eval_member_mats, uniform_weights, temperature)
    eval_simplex_cal = _calibrate_probs(eval_member_mats, simplex_weights, temperature)

    pt_uncal_mat = np.stack(pt_uncal_probs, axis=0)
    pt_ps1_mat = np.stack(pt_ps1_probs, axis=0)
    pt_simplex_mat = np.stack(pt_simplex_probs, axis=0)

    parity_comparisons: Dict[str, Any] = {
        "preprocess_tensor_max_abs_diff": max(tensor_max_diffs) if tensor_max_diffs else 0.0,
        "predict_api_mismatches": predict_api_mismatches,
        "eval_uniform_uncal_vs_predictor_uniform_uncal": _compare_prob_matrices(
            eval_uniform_uncal, pt_uncal_mat, ref_idx_to_class, sample_names
        ),
        "eval_uniform_cal_vs_predictor_start_agriscan_ps1": _compare_prob_matrices(
            eval_uniform_cal, pt_ps1_mat, ref_idx_to_class, sample_names
        ),
        "eval_simplex_cal_vs_predictor_simplex_cal": _compare_prob_matrices(
            eval_simplex_cal, pt_simplex_mat, ref_idx_to_class, sample_names
        ),
        "start_agriscan_ps1_uniform_vs_calibrated_simplex": _compare_prob_matrices(
            pt_ps1_mat, pt_simplex_mat, ref_idx_to_class, sample_names
        ),
    }

    if onnx_available:
        ox_ps1_mat = np.stack(onnx_ps1_probs, axis=0)
        ox_simplex_mat = np.stack(onnx_simplex_probs, axis=0)
        parity_comparisons["pytorch_ps1_vs_onnx_ps1"] = _compare_prob_matrices(
            pt_ps1_mat, ox_ps1_mat, ref_idx_to_class, sample_names
        )
        parity_comparisons["pytorch_simplex_vs_onnx_simplex"] = _compare_prob_matrices(
            pt_simplex_mat, ox_simplex_mat, ref_idx_to_class, sample_names
        )

    layer1 = {
        "transform_parity": {
            "ml_evaluate_default_preprocess": "squash (Resize((img_size, img_size))) when preprocess != 'crop'",
            "ml_evaluate_lines_365_405_checked": "transforms.Resize((img_size, img_size))" in eval_src,
            "b_v2_checkpoints": ckpt_infos,
            "b_v2_used_squash_resize_224_224": b_v2_used_squash,
            "predictor_line_544_uses_squash_224_bilinear": predictor_uses_squash_224,
            "transforms_match": b_v2_used_squash and predictor_uses_squash_224,
        },
        "weights_and_config_parity": {
            "start_agriscan_ps1_env_vars": ps1_env,
            "start_agriscan_sets_app_weights": "APP_WEIGHTS" in ps1_env,
            "calibration_json_weights": simplex_weights,
            "calibration_json_temperature": temperature,
            "predictor_resolved_weights_with_start_agriscan_env": [round(w, 6) for w in ps1_resolved_weights],
            "predictor_resolved_temperature": ps1_temp,
            "predictor_confident_threshold": ps1_conf_th,
            "predictor_uncertain_threshold": ps1_unc_th,
            "falls_back_to_uniform_one_third": falls_back_to_uniform,
            "app_config_yaml_vs_stage3": app_config_vs_stage3,
        },
        "parity_38_classes": {
            "n_images": len(parity_samples),
            "onnx_models_tested": [str(p) for p in onnx_paths] if onnx_available else [],
            "comparisons": parity_comparisons,
        },
    }

    layer2 = {
        "unified_classes_yaml": unified_yaml_check,
        "pth_checkpoints": ckpt_class_checks,
        "onnx_models": onnx_class_checks,
        "app_advisory_ipm_cards": {
            **advisory_order_check,
            "advisory_lookup_missing_classes": advisory_missing,
        },
        "all_0_to_37_equal": all_mapping_equal,
    }

    shared_ctx = {
        "eval_models": eval_models,
        "eval_transform": eval_transforms[0],
        "architectures": architectures,
        "pred_uniform": ps1_predictor,
        "pred_simplex": pred_simplex,
        "calib_meta": calib_meta,
        "ref_classes": ref_classes,
        "ref_class_to_idx": ref_class_to_idx,
        "ref_idx_to_class": ref_idx_to_class,
    }
    return layer1, layer2, shared_ctx


def _collect_38_class_eval_set(
    pv_dir: Path,
    manifest_path: Path,
    pv_clean_csv_path: Path,
    max_per_class: Optional[int] = None,
) -> Tuple[List[Tuple[Path, str]], str]:
    """Collects pv_clean_test from manifest_v2.csv (or CSV), else stratified <=40/class."""
    samples: List[Tuple[Path, str]] = []
    source_desc = ""

    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("split", "").strip() == "pv_test" and row.get("source", "").strip() == "plantvillage":
                    rel = row.get("path", "").strip()
                    lbl = row.get("unified_label", "").strip()
                    p = pv_dir / rel
                    if p.is_file() and lbl:
                        samples.append((p, lbl))
        source_desc = f"manifest_v2:{manifest_path} (pv_clean_test)"
    elif pv_clean_csv_path.is_file():
        with open(pv_clean_csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rel = row.get("path", "").strip()
                lbl = row.get("true_label", "").strip()
                p = pv_dir / rel
                if p.is_file() and lbl:
                    samples.append((p, lbl))
        source_desc = f"pv_clean_test_csv:{pv_clean_csv_path}"

    if not samples:
        cap = max_per_class if max_per_class is not None else 40
        for cls_dir in sorted(pv_dir.iterdir()):
            if cls_dir.is_dir():
                for img_p in _list_class_images(cls_dir)[:cap]:
                    samples.append((img_p, cls_dir.name))
        source_desc = f"plantvillage_stratified (up to {cap}/class)"
    elif max_per_class is not None:
        counts: Counter[str] = Counter()
        capped: List[Tuple[Path, str]] = []
        for p, lbl in samples:
            if counts[lbl] < max_per_class:
                capped.append((p, lbl))
                counts[lbl] += 1
        samples = capped
        source_desc += f" (capped to {max_per_class}/class)"

    return samples, source_desc


def _compute_per_class_and_crop_metrics(
    samples: Sequence[Tuple[Path, str]],
    probs: np.ndarray,
    class_to_idx: Mapping[str, int],
    idx_to_class: Mapping[int, str],
    all_crops: Sequence[str],
) -> Dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    crop_to_idx = {c: i for i, c in enumerate(all_crops)}
    n_crops = len(all_crops)
    matrix = [[0 for _ in range(n_crops)] for _ in range(n_crops)]

    per_class_stats: Dict[str, Dict[str, int]] = {}
    for i, (_, true_cls) in enumerate(samples):
        st = per_class_stats.setdefault(true_cls, {"support": 0, "correct": 0})
        st["support"] += 1
        pred_cls = idx_to_class[int(preds[i])]
        if pred_cls == true_cls:
            st["correct"] += 1

    per_class_list: List[Dict[str, Any]] = []
    for cls_name in class_to_idx.keys():
        st = per_class_stats.get(cls_name, {"support": 0, "correct": 0})
        sup = st["support"]
        rec = round(st["correct"] / sup, 6) if sup > 0 else None
        per_class_list.append({
            "class_name": cls_name,
            "crop": parse_label(cls_name)[0],
            "support": sup,
            "correct": st["correct"],
            "accuracy_recall": rec,
        })

    evaluated_classes = [c for c in per_class_list if c["support"] > 0]
    bottom_10 = sorted(evaluated_classes, key=lambda r: (r["accuracy_recall"], -r["support"]))[:10]

    total = len(samples)
    correct_cls = 0
    cross_crop_errors = 0
    same_crop_disease_errors = 0
    cross_crop_pairs: Counter[str] = Counter()
    same_crop_pairs: Counter[str] = Counter()

    for i, (_, true_cls) in enumerate(samples):
        pred_cls = idx_to_class[int(preds[i])]
        true_crop = parse_label(true_cls)[0]
        pred_crop = parse_label(pred_cls)[0]
        if true_crop in crop_to_idx and pred_crop in crop_to_idx:
            matrix[crop_to_idx[true_crop]][crop_to_idx[pred_crop]] += 1
        if pred_cls == true_cls:
            correct_cls += 1
        elif pred_crop != true_crop:
            cross_crop_errors += 1
            cross_crop_pairs[f"{true_crop} -> {pred_crop}"] += 1
        else:
            same_crop_disease_errors += 1
            same_crop_pairs[f"{true_cls} -> {pred_cls}"] += 1

    total_errors = total - correct_cls
    return {
        "num_samples": total,
        "top1_accuracy": round(correct_cls / total, 6) if total else 0.0,
        "total_errors": total_errors,
        "cross_crop_errors": cross_crop_errors,
        "cross_crop_error_rate": round(cross_crop_errors / total, 6) if total else 0.0,
        "same_crop_disease_errors": same_crop_disease_errors,
        "same_crop_disease_error_rate": round(same_crop_disease_errors / total, 6) if total else 0.0,
        "per_class_all_38": per_class_list,
        "bottom_10_classes": bottom_10,
        "crops": list(all_crops),
        "crop_confusion_14x14": matrix,
        "all_cross_crop_confusion_pairs": [
            {"pair": k, "count": v} for k, v in cross_crop_pairs.most_common()
        ],
        "top_same_crop_confusion_pairs": [
            {"pair": k, "count": v} for k, v in same_crop_pairs.most_common(15)
        ],
    }


def _apply_resize256_centercrop224(pil_img: Image.Image) -> Image.Image:
    """Applies Resize(256) + CenterCrop(224) so PlantDiseasePredictor sees the cropped 224x224 PIL image."""
    upright = ImageOps.exif_transpose(pil_img).convert("RGB")
    return transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])(upright)


def _run_layer3_sweep(
    ctx: Dict[str, Any],
    pv_dir: Path,
    manifest_path: Path,
    pv_clean_csv_path: Path,
    batch_size: int = 32,
    max_per_class: Optional[int] = None,
) -> Dict[str, Any]:
    """Layer 3: Full 38-class batched CPU sweep, 14x14 crop matrix, and 2x2 cross-crop isolation."""
    eval_models = ctx["eval_models"]
    eval_transform = ctx["eval_transform"]
    architectures = ctx["architectures"]
    pred_uniform = ctx["pred_uniform"]
    pred_simplex = ctx["pred_simplex"]
    calib_meta = ctx["calib_meta"]
    class_to_idx = ctx["ref_class_to_idx"]
    idx_to_class = ctx["ref_idx_to_class"]

    simplex_weights = calib_meta["weights"] or [1.0 / len(eval_models)] * len(eval_models)
    uniform_weights = [1.0 / len(eval_models)] * len(eval_models)
    temperature = calib_meta["temperature"]
    conf_th = calib_meta["confident_threshold"]
    unc_th = calib_meta["uncertain_threshold"]
    all_crops = sorted({parse_label(c)[0] for c in class_to_idx.keys()})

    samples, source_desc = _collect_38_class_eval_set(
        pv_dir=pv_dir,
        manifest_path=manifest_path,
        pv_clean_csv_path=pv_clean_csv_path,
        max_per_class=max_per_class,
    )

    ds = IndexedImageDataset([p for p, _ in samples], eval_transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    n_samples = len(samples)
    n_classes = len(class_to_idx)
    member_probs = [np.zeros((n_samples, n_classes), dtype=np.float32) for _ in eval_models]

    print(f"[Layer 3] Running batched CPU inference (batch_size={batch_size}) on {n_samples} images ({source_desc})...", flush=True)
    t0 = time.perf_counter()
    n_batches = max(1, (n_samples + batch_size - 1) // batch_size)
    with torch.no_grad():
        for b_idx, (imgs, idxs) in enumerate(loader):
            idx_np = idxs.numpy()
            for m_idx, model in enumerate(eval_models):
                member_probs[m_idx][idx_np] = F.softmax(model(imgs), dim=-1).cpu().numpy()
            if (b_idx + 1) % 5 == 0 or (b_idx + 1) == n_batches:
                elapsed = time.perf_counter() - t0
                done = min(n_samples, (b_idx + 1) * batch_size)
                rate = done / max(1e-6, elapsed)
                print(f"  Batch {b_idx + 1}/{n_batches} ({done}/{n_samples} imgs, {rate:.2f} img/s, {elapsed:.1f}s)", flush=True)

    simplex_probs = _calibrate_probs(member_probs, simplex_weights, temperature)
    uniform_probs = _calibrate_probs(member_probs, uniform_weights, temperature)

    metrics_simplex = _compute_per_class_and_crop_metrics(
        samples, simplex_probs, class_to_idx, idx_to_class, all_crops
    )
    metrics_uniform = _compute_per_class_and_crop_metrics(
        samples, uniform_probs, class_to_idx, idx_to_class, all_crops
    )

    confident_misclassified: List[Dict[str, Any]] = []
    cross_crop_samples: List[Tuple[Path, str]] = []
    cross_crop_details: List[Dict[str, Any]] = []

    for i, (img_p, true_lbl) in enumerate(samples):
        true_idx = class_to_idx[true_lbl]
        true_crop = parse_label(true_lbl)[0]
        p_sim = simplex_probs[i]
        p_uni = uniform_probs[i]
        pred_sim = int(np.argmax(p_sim))
        pred_uni = int(np.argmax(p_uni))
        pred_sim_cls = idx_to_class[pred_sim]
        pred_sim_crop = parse_label(pred_sim_cls)[0]
        pred_uni_cls = idx_to_class[pred_uni]
        pred_uni_crop = parse_label(pred_uni_cls)[0]
        conf_sim = float(p_sim[pred_sim])
        status_sim = _classify_status(conf_sim, conf_th, unc_th)

        is_err_sim = (pred_sim != true_idx)
        is_cross_sim = (pred_sim_crop != true_crop)
        is_cross_uni = (pred_uni_crop != true_crop)

        if not (is_err_sim or is_cross_uni):
            continue

        top3_idx = np.argsort(p_sim)[::-1][:3]
        top3 = [
            {
                "class_name": idx_to_class[int(k)],
                "crop": parse_label(idx_to_class[int(k)])[0],
                "condition": parse_label(idx_to_class[int(k)])[1],
                "confidence": round(float(p_sim[k]), 4),
            }
            for k in top3_idx
        ]
        votes = {}
        for arch, m_mat in zip(architectures, member_probs):
            m_row = m_mat[i]
            m_pred = int(np.argmax(m_row))
            votes[arch] = {
                "pred_class": idx_to_class[m_pred],
                "pred_crop": parse_label(idx_to_class[m_pred])[0],
                "confidence": round(float(m_row[m_pred]), 4),
            }

        try:
            rel_path = str(img_p.relative_to(pv_dir)).replace("\\", "/")
        except ValueError:
            rel_path = str(img_p)

        record = {
            "path": rel_path,
            "true_label": true_lbl,
            "true_crop": true_crop,
            "simplex_pred": pred_sim_cls,
            "simplex_pred_crop": pred_sim_crop,
            "simplex_confidence": round(conf_sim, 4),
            "simplex_status": status_sim,
            "uniform_pred": pred_uni_cls,
            "uniform_pred_crop": pred_uni_crop,
            "uniform_confidence": round(float(p_uni[pred_uni]), 4),
            "predicted_top3": top3,
            "individual_votes": votes,
        }

        if is_err_sim and status_sim == "confident":
            confident_misclassified.append(record)

        if is_cross_sim or is_cross_uni:
            cross_crop_samples.append((img_p, true_lbl))
            cross_crop_details.append(record)

    # Re-run all cross-crop errors through PlantDiseasePredictor 2x2 isolation matrix
    isolation_2x2: Dict[str, Any] = {}
    if cross_crop_samples:
        grid = [
            ("uniform_squash_224", pred_uniform, False),
            ("simplex_squash_224", pred_simplex, False),
            ("uniform_resize256_centercrop224", pred_uniform, True),
            ("simplex_resize256_centercrop224", pred_simplex, True),
        ]
        for cond_name, predictor, use_crop256 in grid:
            recovered = 0
            still_cross_crop = 0
            same_crop_err = 0
            outcomes = []
            for img_p, true_lbl in cross_crop_samples:
                true_crop = parse_label(true_lbl)[0]
                with Image.open(img_p) as raw:
                    inp = _apply_resize256_centercrop224(raw) if use_crop256 else raw
                    res = predictor.predict(inp, include_gradcam=False)
                p_cls = res["predicted_class"]
                p_crop = res["crop"]
                if p_cls == true_lbl:
                    recovered += 1
                elif p_crop != true_crop:
                    still_cross_crop += 1
                else:
                    same_crop_err += 1
                outcomes.append({
                    "path": img_p.name,
                    "true_label": true_lbl,
                    "predicted_class": p_cls,
                    "crop": p_crop,
                    "confidence": res["confidence"],
                    "status": res["status"],
                })
            isolation_2x2[cond_name] = {
                "n_images": len(cross_crop_samples),
                "correct_recovered": recovered,
                "remaining_cross_crop_errors": still_cross_crop,
                "same_crop_disease_errors": same_crop_err,
                "outcomes": outcomes,
            }

    return {
        "dataset_source": source_desc,
        "batch_size": batch_size,
        "simplex_ensemble": metrics_simplex,
        "uniform_one_third_ensemble": metrics_uniform,
        "confident_misclassified_samples": confident_misclassified,
        "cross_crop_error_details": cross_crop_details,
        "cross_crop_isolation_2x2": isolation_2x2,
    }


def _select_one_clean_image_per_crop(
    pv_dir: Path,
    ordered_classes: Sequence[str],
    max_crops: Optional[int] = None,
) -> List[Tuple[Path, str]]:
    """Selects 1 clean image for each of the 14 unique crops (preferring symptomatic leaves where available)."""
    by_crop: Dict[str, List[str]] = {}
    for cls_name in ordered_classes:
        crop = parse_label(cls_name)[0]
        by_crop.setdefault(crop, []).append(cls_name)

    selected: List[Tuple[Path, str]] = []
    for crop in sorted(by_crop.keys()):
        candidates = by_crop[crop]
        # Prefer first diseased class for multi-class crops, else healthy
        ordered_cands = [c for c in candidates if not c.endswith("___healthy")] + [
            c for c in candidates if c.endswith("___healthy")
        ]
        for cls_name in ordered_cands:
            files = _list_class_images(pv_dir / cls_name)
            if files:
                selected.append((files[0], cls_name))
                break
        if max_crops is not None and len(selected) >= max_crops:
            break
    return selected


def _make_exif_oriented_jpeg(pil_img: Image.Image, orientation_tag: int) -> Image.Image:
    """Rotates pixel buffer inversely to `orientation_tag` and embeds EXIF Orientation (0x0112)."""
    rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
    if orientation_tag == 6:
        raw_pixels = rgb.rotate(90, expand=True)
    elif orientation_tag == 3:
        raw_pixels = rgb.rotate(180, expand=True)
    elif orientation_tag == 8:
        raw_pixels = rgb.rotate(-90, expand=True)
    else:
        raw_pixels = rgb
    exif = Image.Exif()
    exif[0x0112] = orientation_tag
    buf = io.BytesIO()
    raw_pixels.save(buf, format="JPEG", quality=95, exif=exif)
    buf.seek(0)
    loaded = Image.open(buf)
    loaded.load()
    return loaded


def _center_crop_fraction(pil_img: Image.Image, frac: float) -> Image.Image:
    rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = rgb.size
    cw, ch = max(16, int(round(w * frac))), max(16, int(round(h * frac)))
    left = max(0, (w - cw) // 2)
    top = max(0, (h - ch) // 2)
    return rgb.crop((left, top, left + cw, top + ch))


def _recompress_jpeg(pil_img: Image.Image, quality: int) -> Image.Image:
    rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as tmp:
        return tmp.convert("RGB")


def _build_gate_stress_cases(pv_dir: Path) -> List[Dict[str, Any]]:
    """Builds dark, blurry, close-up brown/yellow necrotic lesion, and non-leaf test cases."""
    cases: List[Dict[str, Any]] = []

    healthy_files = _list_class_images(pv_dir / "Corn_(maize)___healthy")
    if not healthy_files:
        healthy_files = [
            f for d in sorted(pv_dir.iterdir()) if d.is_dir() for f in _list_class_images(d)[:1]
        ]
    with Image.open(healthy_files[0]) as img:
        base_leaf = ImageOps.exif_transpose(img).convert("RGB")

    # 1. Dark images
    cases.append({
        "name": "dark_extreme_10pct",
        "category": "dark",
        "expected_pass_quality": False,
        "expected_pass_plant": None,
        "image": ImageEnhance.Brightness(base_leaf).enhance(0.10),
    })
    cases.append({
        "name": "dark_severe_20pct",
        "category": "dark",
        "expected_pass_quality": False,
        "expected_pass_plant": None,
        "image": ImageEnhance.Brightness(base_leaf).enhance(0.20),
    })
    cases.append({
        "name": "dark_shaded_borderline_55pct",
        "category": "dark_borderline",
        "expected_pass_quality": True,
        "expected_pass_plant": True,
        "image": ImageEnhance.Brightness(base_leaf).enhance(0.55),
    })

    # 2. Blurry images
    cases.append({
        "name": "blur_heavy_r6",
        "category": "blurry",
        "expected_pass_quality": False,
        "expected_pass_plant": None,
        "image": base_leaf.filter(ImageFilter.GaussianBlur(radius=6.0)),
    })
    cases.append({
        "name": "blur_moderate_r4",
        "category": "blurry",
        "expected_pass_quality": False,
        "expected_pass_plant": None,
        "image": base_leaf.filter(ImageFilter.GaussianBlur(radius=4.0)),
    })
    cases.append({
        "name": "blur_mild_phone_r1",
        "category": "blurry_borderline",
        "expected_pass_quality": True,
        "expected_pass_plant": True,
        "image": base_leaf.filter(ImageFilter.GaussianBlur(radius=1.0)),
    })

    # 3. Close-up brown / yellow necrotic lesions (real PV crops + synthetic brown/yellow patches)
    lesion_classes = [
        "Corn_(maize)___Northern_Leaf_Blight",
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Apple___Black_rot",
        "Tomato___Late_blight",
        "Tomato___Early_blight",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Potato___Late_blight",
        "Orange___Haunglongbing_(Citrus_greening)",
    ]
    for cls_name in lesion_classes:
        files = _list_class_images(pv_dir / cls_name)
        if files:
            with Image.open(files[0]) as l_img:
                cases.append({
                    "name": f"necrotic_crop50_{cls_name}",
                    "category": "closeup_necrotic_lesion",
                    "expected_pass_quality": True,
                    "expected_pass_plant": True,
                    "image": _center_crop_fraction(l_img, 0.50),
                })

    # Synthetic close-up brown necrotic patch with minimal green edge
    brown_nec = Image.new("RGB", (224, 224), color=(114, 84, 52))
    b_draw = ImageDraw.Draw(brown_nec)
    for x in range(16, 208, 18):
        for y in range(16, 208, 18):
            b_draw.ellipse([x, y, x + 10, y + 10], fill=(78, 52, 34))
    b_draw.rectangle([0, 0, 223, 18], fill=(64, 124, 52))
    cases.append({
        "name": "synthetic_brown_necrotic_closeup",
        "category": "closeup_necrotic_lesion",
        "expected_pass_quality": True,
        "expected_pass_plant": True,
        "image": brown_nec,
    })

    # Synthetic close-up yellow chlorotic/necrotic lesion patch (hue ~ 50 deg, brown spots)
    yellow_nec = Image.new("RGB", (224, 224), color=(188, 174, 58))
    y_draw = ImageDraw.Draw(yellow_nec)
    for x in range(18, 206, 22):
        for y in range(18, 206, 22):
            y_draw.ellipse([x, y, x + 12, y + 12], fill=(128, 92, 42))
    cases.append({
        "name": "synthetic_yellow_necrotic_closeup",
        "category": "closeup_necrotic_lesion",
        "expected_pass_quality": True,
        "expected_pass_plant": True,
        "image": yellow_nec,
    })

    # 4. Non-leaf images (must NOT pass full pipeline)
    cases.append({
        "name": "nonleaf_blank_white",
        "category": "non_leaf",
        "expected_pass_quality": False,
        "expected_pass_plant": False,
        "image": Image.new("RGB", (224, 224), color=(245, 245, 245)),
    })
    doc = Image.new("RGB", (224, 224), color=(248, 248, 248))
    d_draw = ImageDraw.Draw(doc)
    for y in range(20, 200, 18):
        d_draw.rectangle([20, y, 200, y + 6], fill=(35, 35, 40))
    cases.append({
        "name": "nonleaf_document_lines",
        "category": "non_leaf",
        "expected_pass_quality": True,
        "expected_pass_plant": False,
        "image": doc,
    })

    rng = np.random.default_rng(42)
    concrete = rng.integers(105, 145, size=(224, 224, 1), dtype=np.uint8)
    cases.append({
        "name": "nonleaf_concrete_texture",
        "category": "non_leaf",
        "expected_pass_quality": True,
        "expected_pass_plant": False,
        "image": Image.fromarray(np.repeat(concrete, 3, axis=2), mode="RGB"),
    })

    soil = np.zeros((224, 224, 3), dtype=np.uint8)
    soil[..., 0] = rng.integers(110, 145, size=(224, 224), dtype=np.uint8)
    soil[..., 1] = rng.integers(75, 105, size=(224, 224), dtype=np.uint8)
    soil[..., 2] = rng.integers(45, 70, size=(224, 224), dtype=np.uint8)
    cases.append({
        "name": "nonleaf_bare_soil",
        "category": "non_leaf",
        "expected_pass_quality": True,
        "expected_pass_plant": False,
        "image": Image.fromarray(soil, mode="RGB"),
    })

    red_cloth = np.zeros((224, 224, 3), dtype=np.uint8)
    red_cloth[..., 0] = rng.integers(165, 215, size=(224, 224), dtype=np.uint8)
    red_cloth[..., 1] = rng.integers(30, 60, size=(224, 224), dtype=np.uint8)
    red_cloth[..., 2] = rng.integers(30, 60, size=(224, 224), dtype=np.uint8)
    cases.append({
        "name": "nonleaf_red_fabric",
        "category": "non_leaf",
        "expected_pass_quality": True,
        "expected_pass_plant": False,
        "image": Image.fromarray(red_cloth, mode="RGB"),
    })

    green_ui = Image.new("RGB", (224, 224), color=(240, 244, 242))
    g_draw = ImageDraw.Draw(green_ui)
    g_draw.rectangle([20, 40, 200, 90], fill=(45, 165, 75))
    g_draw.rectangle([20, 120, 160, 170], fill=(35, 145, 65))
    cases.append({
        "name": "nonleaf_green_ui_card",
        "category": "non_leaf",
        "expected_pass_quality": True,
        "expected_pass_plant": False,
        "image": green_ui,
    })

    return cases


def _run_layer4_stress(
    ctx: Dict[str, Any],
    pv_dir: Path,
    max_clean_crops: Optional[int] = None,
) -> Dict[str, Any]:
    """Layer 4: Perturbation suite across 14 crops (1/crop) + quality/plant gate stress suite."""
    predictor: PlantDiseasePredictor = ctx["pred_simplex"]
    ordered_classes: Sequence[str] = ctx["ref_classes"]

    settings = load_settings(DEFAULT_CONFIG_PATH)
    qg_cfg = settings.quality_gate.model_dump()
    pg_cfg = settings.plant_gate.model_dump()

    clean_14 = _select_one_clean_image_per_crop(pv_dir, ordered_classes, max_crops=max_clean_crops)
    perturbation_names = [
        "rot_90",
        "rot_180",
        "rot_270",
        "exif_tag_6_upright",
        "exif_tag_3_upright",
        "exif_tag_8_upright",
        "center_crop_60pct",
        "brightness_plus_30",
        "brightness_minus_30",
        "grayscale_L",
        "rgba_transparent",
        "jpeg_q50",
    ]

    baselines: List[Dict[str, Any]] = []
    per_perturbation_records: Dict[str, List[Dict[str, Any]]] = {p: [] for p in perturbation_names}

    for img_path, true_lbl in clean_14:
        with Image.open(img_path) as raw_img:
            rgb = ImageOps.exif_transpose(raw_img).convert("RGB")
            base_res = predictor.predict(rgb, include_gradcam=False)
            base_cls = base_res["predicted_class"]
            base_crop = base_res["crop"]
            base_conf = float(base_res["confidence"])
            baselines.append({
                "path": f"{true_lbl}/{img_path.name}",
                "crop": parse_label(true_lbl)[0],
                "true_label": true_lbl,
                "predicted_class": base_cls,
                "confidence": base_conf,
                "status": base_res["status"],
                "correct": base_cls == true_lbl,
            })

            rgba_img = rgb.convert("RGBA")
            variants: Dict[str, Image.Image] = {
                "rot_90": rgb.rotate(-90, expand=True),
                "rot_180": rgb.rotate(180, expand=True),
                "rot_270": rgb.rotate(-270, expand=True),
                "exif_tag_6_upright": _make_exif_oriented_jpeg(rgb, 6),
                "exif_tag_3_upright": _make_exif_oriented_jpeg(rgb, 3),
                "exif_tag_8_upright": _make_exif_oriented_jpeg(rgb, 8),
                "center_crop_60pct": _center_crop_fraction(rgb, 0.60),
                "brightness_plus_30": ImageEnhance.Brightness(rgb).enhance(1.30),
                "brightness_minus_30": ImageEnhance.Brightness(rgb).enhance(0.70),
                "grayscale_L": rgb.convert("L"),
                "rgba_transparent": rgba_img,
                "jpeg_q50": _recompress_jpeg(rgb, 50),
            }

            for p_name, p_img in variants.items():
                p_res = predictor.predict(p_img, include_gradcam=False)
                p_cls = p_res["predicted_class"]
                p_crop = p_res["crop"]
                p_conf = float(p_res["confidence"])
                per_perturbation_records[p_name].append({
                    "image": f"{true_lbl}/{img_path.name}",
                    "crop": parse_label(true_lbl)[0],
                    "true_label": true_lbl,
                    "baseline_pred": base_cls,
                    "perturbed_pred": p_cls,
                    "label_flipped": p_cls != base_cls,
                    "cross_crop_flip": p_crop != base_crop,
                    "still_correct_gt": p_cls == true_lbl,
                    "baseline_conf": base_conf,
                    "perturbed_conf": p_conf,
                    "confidence_drop": round(base_conf - p_conf, 4),
                    "baseline_status": base_res["status"],
                    "perturbed_status": p_res["status"],
                })

    perturbation_summary: Dict[str, Any] = {}
    all_records: List[Dict[str, Any]] = []
    for p_name in perturbation_names:
        recs = per_perturbation_records[p_name]
        all_records.extend(recs)
        n = max(1, len(recs))
        drops = [r["confidence_drop"] for r in recs]
        perturbation_summary[p_name] = {
            "n_images": len(recs),
            "label_flip_count": sum(1 for r in recs if r["label_flipped"]),
            "label_flip_rate": round(sum(1 for r in recs if r["label_flipped"]) / n, 4),
            "cross_crop_flip_count": sum(1 for r in recs if r["cross_crop_flip"]),
            "cross_crop_flip_rate": round(sum(1 for r in recs if r["cross_crop_flip"]) / n, 4),
            "ground_truth_accuracy": round(sum(1 for r in recs if r["still_correct_gt"]) / n, 4),
            "mean_confidence_drop": round(float(np.mean(drops)), 4),
            "max_confidence_drop": round(float(np.max(drops)), 4),
            "status_degradations": sum(
                1 for r in recs if r["baseline_status"] == "confident" and r["perturbed_status"] != "confident"
            ),
            "flips": [r for r in recs if r["label_flipped"]],
        }

    overall_n = max(1, len(all_records))
    perturbation_overall = {
        "total_trials": len(all_records),
        "label_flip_count": sum(1 for r in all_records if r["label_flipped"]),
        "label_flip_rate": round(sum(1 for r in all_records if r["label_flipped"]) / overall_n, 4),
        "cross_crop_flip_count": sum(1 for r in all_records if r["cross_crop_flip"]),
        "mean_confidence_drop": round(float(np.mean([r["confidence_drop"] for r in all_records])), 4),
    }

    gate_cases = _build_gate_stress_cases(pv_dir)
    gate_results: List[Dict[str, Any]] = []
    false_rejections: List[Dict[str, Any]] = []
    false_passes: List[Dict[str, Any]] = []

    for case in gate_cases:
        q_res = check_image_quality(case["image"], qg_cfg)
        p_res = check_is_plant(case["image"], pg_cfg)
        pipeline_passed = q_res.passed and p_res.is_plant
        expected_pipeline = bool(case["expected_pass_quality"] and (case["expected_pass_plant"] is True))

        outcome = {
            "name": case["name"],
            "category": case["category"],
            "expected_pipeline_pass": expected_pipeline,
            "actual_pipeline_pass": pipeline_passed,
            "quality_passed": q_res.passed,
            "quality_reason": q_res.reason,
            "blur_score": q_res.blur_score,
            "mean_brightness": q_res.mean_brightness,
            "plant_passed": p_res.is_plant,
            "plant_reason": p_res.reason,
            "foliage_ratio": p_res.foliage_ratio,
            "exg_foliage_ratio": p_res.exg_foliage_ratio,
            "achromatic_ratio": p_res.achromatic_ratio,
        }
        gate_results.append(outcome)

        if expected_pipeline and not pipeline_passed:
            false_rejections.append(outcome)
        elif (not expected_pipeline) and pipeline_passed:
            false_passes.append(outcome)

    return {
        "perturbation_suite": {
            "num_clean_images": len(clean_14),
            "baseline_accuracy": round(sum(1 for b in baselines if b["correct"]) / max(1, len(baselines)), 4),
            "baselines": baselines,
            "overall": perturbation_overall,
            "by_perturbation": perturbation_summary,
        },
        "gate_stress_suite": {
            "total_cases": len(gate_results),
            "false_rejection_count": len(false_rejections),
            "false_pass_count": len(false_passes),
            "false_rejections": false_rejections,
            "false_passes": false_passes,
            "cases": gate_results,
        },
    }


def run_full_audit(
    ckpt_paths: Sequence[Path],
    calib_path: Path,
    onnx_dir: Path,
    pv_dir: Path,
    manifest_path: Path,
    pv_clean_csv_path: Path,
    start_script_path: Path,
    unified_yaml_path: Path,
    out_path: Path,
    batch_size: int = 32,
    parity_class_limit: Optional[int] = None,
    max_per_class: Optional[int] = None,
    max_clean_crops: Optional[int] = None,
    skip_onnx: bool = False,
) -> Dict[str, Any]:
    """Executes all 4 audit layers and writes JSON report to `out_path`."""
    t_start = time.perf_counter()

    print("[Layer 1 & 2] Running Training-Serving Parity & Mapping Integrity Checks...", flush=True)
    layer1, layer2, shared_ctx = _run_layer1_and_layer2(
        ckpt_paths=ckpt_paths,
        calib_path=calib_path,
        onnx_dir=onnx_dir,
        pv_dir=pv_dir,
        start_script_path=start_script_path,
        unified_yaml_path=unified_yaml_path,
        parity_class_limit=parity_class_limit,
        skip_onnx=skip_onnx,
    )

    print("[Layer 3] Running Full 38-Class & 14x14 Cross-Crop Sweep...", flush=True)
    layer3 = _run_layer3_sweep(
        ctx=shared_ctx,
        pv_dir=pv_dir,
        manifest_path=manifest_path,
        pv_clean_csv_path=pv_clean_csv_path,
        batch_size=batch_size,
        max_per_class=max_per_class,
    )

    print("[Layer 4] Running Multi-Crop Perturbation & Gate Stress Suite...", flush=True)
    layer4 = _run_layer4_stress(
        ctx=shared_ctx,
        pv_dir=pv_dir,
        max_clean_crops=max_clean_crops,
    )

    total_sec = round(time.perf_counter() - t_start, 2)
    report: Dict[str, Any] = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "elapsed_seconds": total_sec,
        "layer1_training_serving_parity": layer1,
        "layer2_checkpoint_advisory_integrity": layer2,
        "layer3_full_38class_cross_crop_sweep": layer3,
        "layer4_perturbation_and_gate_stress": layer4,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def print_concise_summary(report: Mapping[str, Any], out_path: Path) -> None:
    """Prints a compact, human-readable summary of all 4 audit layers."""
    l1 = report["layer1_training_serving_parity"]
    l2 = report["layer2_checkpoint_advisory_integrity"]
    l3 = report["layer3_full_38class_cross_crop_sweep"]
    l4 = report["layer4_perturbation_and_gate_stress"]

    print("\n" + "=" * 78)
    print("AgriScan Production Audit Summary (Stage-III b_v2 on CPU — 38 Classes / 14 Crops)")
    print("=" * 78)

    tf = l1["transform_parity"]
    wt = l1["weights_and_config_parity"]
    p38 = l1["parity_38_classes"]
    print(f"[Layer 1a] Transforms   : b_v2 squash={tf['b_v2_used_squash_resize_224_224']}, "
          f"predictor:544 squash={tf['predictor_line_544_uses_squash_224_bilinear']}, match={tf['transforms_match']}")
    print(f"[Layer 1b] Weights/Env  : start_agriscan.ps1 uniform 1/3 fallback={wt['falls_back_to_uniform_one_third']} "
          f"(resolved={wt['predictor_resolved_weights_with_start_agriscan_env']}, "
          f"expected={[round(w, 4) for w in wt['calibration_json_weights']]})")
    comps = p38["comparisons"]
    print(f"[Layer 1c] {p38['n_images']}-Img Parity : preprocess_tensor_diff={comps['preprocess_tensor_max_abs_diff']:.2e}")
    for name, c in comps.items():
        if isinstance(c, dict) and "max_abs_prob_diff" in c:
            print(f"           - {name}: max_diff={c['max_abs_prob_diff']:.2e}, "
                  f"flips={c['top1_flip_count']}/{c['n_images']}, "
                  f"mean_conf_shift={c['mean_top1_conf_shift']:+.4f}")

    print(f"[Layer 2]  Mapping 0..37: all_equal={l2['all_0_to_37_equal']} "
          f"({len(l2['pth_checkpoints'])} .pth, {len(l2['onnx_models'])} .onnx, "
          f"advisory={l2['app_advisory_ipm_cards']['num_classes']}, "
          f"missing={len(l2['app_advisory_ipm_cards']['advisory_lookup_missing_classes'])})")

    sim = l3["simplex_ensemble"]
    uni = l3["uniform_one_third_ensemble"]
    print(f"[Layer 3]  38-Cls Sweep : N={sim['num_samples']} ({l3['dataset_source']})")
    print(f"           Simplex      : top1={sim['top1_accuracy']:.4%}, errors={sim['total_errors']} "
          f"(cross_crop={sim['cross_crop_errors']} [{sim['cross_crop_error_rate']:.4%}], "
          f"same_crop={sim['same_crop_disease_errors']} [{sim['same_crop_disease_error_rate']:.4%}])")
    print(f"           Uniform 1/3  : top1={uni['top1_accuracy']:.4%}, errors={uni['total_errors']} "
          f"(cross_crop={uni['cross_crop_errors']} [{uni['cross_crop_error_rate']:.4%}], "
          f"same_crop={uni['same_crop_disease_errors']} [{uni['same_crop_disease_error_rate']:.4%}])")
    print(f"           Confident Err: {len(l3['confident_misclassified_samples'])} | "
          f"Cross-Crop Pairs: {sim['all_cross_crop_confusion_pairs']}")
    if l3["cross_crop_isolation_2x2"]:
        print("           2x2 Isolation (all cross-crop errors):")
        for cond, res in l3["cross_crop_isolation_2x2"].items():
            print(f"             * {cond}: recovered={res['correct_recovered']}/{res['n_images']}, "
                  f"still_cross_crop={res['remaining_cross_crop_errors']}, same_crop={res['same_crop_disease_errors']}")

    ps = l4["perturbation_suite"]
    gs = l4["gate_stress_suite"]
    print(f"[Layer 4a] Perturbations: {ps['num_clean_images']} crops (baseline_acc={ps['baseline_accuracy']:.2%}), "
          f"flip_rate={ps['overall']['label_flip_rate']:.2%}, "
          f"cross_crop_flips={ps['overall']['cross_crop_flip_count']}, "
          f"mean_conf_drop={ps['overall']['mean_confidence_drop']:.4f}")
    print(f"[Layer 4b] Gate Stress  : {gs['total_cases']} cases -> "
          f"false_rejections={gs['false_rejection_count']}, false_passes={gs['false_pass_count']}")
    print(f"Saved report -> {out_path} (elapsed {report['elapsed_seconds']}s)")
    print("=" * 78 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Stage-III b_v2 ensemble & serving pipeline on CPU.")
    parser.add_argument("--checkpoints", nargs="+", default=list(DEFAULT_STAGE3_CHECKPOINTS))
    parser.add_argument("--calibration", default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--onnx-dir", default=DEFAULT_ONNX_DIR)
    parser.add_argument("--pv-dir", default=DEFAULT_PV_DIR)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--pv-clean-csv", default=DEFAULT_PV_CLEAN_CSV)
    parser.add_argument("--start-script", default=DEFAULT_START_SCRIPT)
    parser.add_argument("--unified-yaml", default=DEFAULT_UNIFIED_YAML)
    parser.add_argument("--out", default=DEFAULT_OUT_PATH)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--parity-class-limit", type=int, default=None)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--max-clean-crops", type=int, default=None)
    parser.add_argument("--skip-onnx", action="store_true")
    args = parser.parse_args()

    ckpt_paths = [_resolve_repo_path(p, _REPO_ROOT) for p in args.checkpoints]
    out_raw = Path(args.out)
    out_path = out_raw if out_raw.is_absolute() else (_REPO_ROOT / out_raw)

    report = run_full_audit(
        ckpt_paths=ckpt_paths,
        calib_path=_resolve_repo_path(args.calibration, _REPO_ROOT),
        onnx_dir=_resolve_repo_path(args.onnx_dir, _REPO_ROOT),
        pv_dir=_resolve_repo_path(args.pv_dir, _REPO_ROOT),
        manifest_path=_resolve_repo_path(args.manifest, _REPO_ROOT),
        pv_clean_csv_path=_resolve_repo_path(args.pv_clean_csv, _REPO_ROOT),
        start_script_path=_resolve_repo_path(args.start_script, _REPO_ROOT),
        unified_yaml_path=_resolve_repo_path(args.unified_yaml, _REPO_ROOT),
        out_path=out_path,
        batch_size=args.batch_size,
        parity_class_limit=args.parity_class_limit,
        max_per_class=args.max_per_class,
        max_clean_crops=args.max_clean_crops,
        skip_onnx=args.skip_onnx,
    )
    print_concise_summary(report, out_path)


if __name__ == "__main__":
    main()
