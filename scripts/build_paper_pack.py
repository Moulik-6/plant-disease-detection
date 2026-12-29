#!/usr/bin/env python3
"""
Unattended Paper Pack & Deployment Prep Builder for AgriScan.

Aggregates Stage-I, Regime B v1 (results/stage2/), and Regime B v2 (results/stage3/)
evaluation + calibration JSONs, benchmarks local CPU per-stage latency, generates
publication-ready Markdown/LaTeX tables and 300-DPI figures in results/paper_pack/,
and optionally writes an updated v2 app config with a DiagnosisPipeline CPU smoke check.
"""

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.advisory import get_advisory  # noqa: E402
from app.labels import parse_label  # noqa: E402
from app.pipeline import DiagnosisPipeline  # noqa: E402
from app.plant_gate import check_is_plant  # noqa: E402
from app.predictor import PlantDiseasePredictor  # noqa: E402
from app.quality_gate import check_image_quality  # noqa: E402
from app.settings import load_raw_yaml_config, load_settings  # noqa: E402
from app.severity import estimate_severity  # noqa: E402
from ml.analysis.benchmark_latency import get_cpu_name  # noqa: E402
from ml.analysis.calibrate import (  # noqa: E402
    apply_temperature,
    combine_member_arrays,
    combine_member_probs,
    compute_ece,
    compute_energy_ood_auroc,
    load_eval_members_logits,
    probs_to_logits,
    split_other_pool_by_group,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_paper_pack")

BACKBONE_ORDER: Tuple[str, ...] = (
    "resnet50",
    "efficientnet_v2_s",
    "vit_b_16",
    "ensemble",
)
DISPLAY_ARCH: Dict[str, str] = {
    "resnet50": "ResNet-50",
    "efficientnet_v2_s": "EfficientNetV2-S",
    "vit_b_16": "ViT-B/16",
    "ensemble": "3-Model Ensemble",
}
SPLIT_NAMES: Tuple[str, ...] = ("pv_clean_test", "field_val", "field_test", "other_pool")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _read_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Failed to parse JSON at %s: %s", path, exc)
        return None


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        out = float(val)
        return out if np.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _fmt_pct(val: Optional[float], decimals: int = 2, suffix: str = "%") -> str:
    if val is None or not np.isfinite(val):
        return "--"
    return f"{val * 100.0:.{decimals}f}{suffix}"


def _fmt_num(val: Optional[float], decimals: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "--"
    return f"{val:.{decimals}f}"


def _fmt_int(val: Optional[int]) -> str:
    if val is None:
        return "--"
    return f"{val:,}"


def _tex_escape(text: str) -> str:
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    )
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def _canonical_arch(raw: str) -> Optional[str]:
    norm = str(raw or "").strip().lower()
    if not norm:
        return None
    if "ensemble" in norm or "summary_b" in norm:
        return "ensemble"
    if "resnet50" in norm or "resnet" in norm:
        return "resnet50"
    if "efficientnet" in norm or "effnet" in norm:
        return "efficientnet_v2_s"
    if "vit" in norm:
        return "vit_b_16"
    return None


def _rel_repo_path(path: Path, repo_root: Path = _REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def compute_brier_score(probs: np.ndarray, targets: np.ndarray) -> Optional[float]:
    """Computes multi-class Brier score: mean_i sum_c (p_{i,c} - y_{i,c})^2."""
    if probs.ndim != 2 or len(probs) == 0 or len(probs) != len(targets):
        return None
    valid_mask = (targets >= 0) & (targets < probs.shape[1])
    if not np.any(valid_mask):
        return None
    p = np.asarray(probs[valid_mask], dtype=np.float64)
    t = np.asarray(targets[valid_mask], dtype=int)
    p_true = p[np.arange(len(t)), t]
    sq_err = np.sum(p ** 2, axis=1) - 2.0 * p_true + 1.0
    return float(np.mean(sq_err))


def compute_fpr_at_95(known_scores: np.ndarray, unknown_scores: np.ndarray) -> Optional[float]:
    """Computes False Positive Rate (unknown accepted) at 95% True Positive Rate (known accepted)."""
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        return None
    y_true = np.concatenate([np.ones(len(known_scores)), np.zeros(len(unknown_scores))])
    scores = np.concatenate([known_scores, unknown_scores])
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, scores)
    idxs = np.where(tpr >= 0.95)[0]
    if len(idxs) == 0:
        return float(fpr[-1])
    return float(fpr[idxs[0]])


# ---------------------------------------------------------------------------
# Prediction CSV & Eval Directory Loaders
# ---------------------------------------------------------------------------


def _load_predictions_csv_rows(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not csv_path.is_file():
        return rows
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader):
            path_val = str(r.get("path", "") or f"row_{idx}").strip().replace("\\", "/")
            true_idx = _safe_int(r.get("true_idx"))
            pred_idx = _safe_int(r.get("pred_idx"))
            raw_corr = str(r.get("correct", "")).strip()
            if raw_corr in ("1", "True", "true"):
                correct = 1
            elif raw_corr in ("0", "False", "false"):
                correct = 0
            elif true_idx is not None and pred_idx is not None and true_idx >= 0:
                correct = int(true_idx == pred_idx)
            else:
                correct = 0

            rows.append({
                "path": path_val,
                "source": str(r.get("source", "")).strip().lower(),
                "true_label": str(r.get("true_label", "")).strip(),
                "true_idx": true_idx if true_idx is not None else -1,
                "pred_label": str(r.get("pred_label", "")).strip(),
                "pred_idx": pred_idx if pred_idx is not None else -1,
                "confidence": _safe_float(r.get("confidence")) or 0.0,
                "correct": correct,
                "group_id": str(r.get("group_id", "")).strip() or path_val,
            })
    return rows


def _load_eval_arrays(
    eval_dirs: Sequence[Path],
    set_name: str,
    weights: Optional[List[float]] = None,
) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]]]:
    """Loads and optionally averages probs_<set>.npy + predictions_<set>.csv across eval dirs."""
    member_probs: List[np.ndarray] = []
    meta_ref: List[Dict[str, Any]] = []

    for ed in eval_dirs:
        prob_p = ed / f"probs_{set_name}.npy"
        csv_p = ed / f"predictions_{set_name}.csv"
        if not prob_p.is_file() or not csv_p.is_file():
            return None, []
        probs = np.load(prob_p)
        meta = _load_predictions_csv_rows(csv_p)
        if probs.ndim != 2 or len(probs) == 0 or len(probs) != len(meta):
            return None, []
        if not meta_ref:
            meta_ref = meta
        elif len(meta) != len(meta_ref):
            return None, []
        member_probs.append(probs)

    if not member_probs:
        return None, []
    try:
        use_w = weights if (weights is not None and len(weights) == len(member_probs)) else None
        combined = combine_member_probs(member_probs, weights=use_w)
        return combined, meta_ref
    except Exception as exc:
        logger.warning("Could not combine member probs for %s: %s", set_name, exc)
        return None, []


def _load_eval_logits(
    eval_dirs: Sequence[Path],
    set_name: str,
    weights: Optional[List[float]] = None,
) -> Optional[np.ndarray]:
    """Loads and optionally averages raw logits_<set>.npy across eval dirs when present."""
    try:
        member_logits = load_eval_members_logits(list(eval_dirs), set_name)
        if not member_logits:
            return None
        use_w = weights if (weights is not None and len(weights) == len(member_logits)) else None
        return combine_member_arrays(member_logits, weights=use_w)
    except Exception as exc:
        logger.warning("Could not load/combine raw logits for %s: %s", set_name, exc)
        return None


def _compute_metrics_from_eval_dirs(
    eval_dirs: Sequence[Path],
    temperature: Optional[float] = None,
    weights: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Computes split metrics, Brier, MSP AUROC, Energy OOD AUROC, and FPR@95 from eval dirs."""
    out: Dict[str, Any] = {"sets": {}, "ood": {}}
    loaded_sets: Dict[str, Tuple[np.ndarray, List[Dict[str, Any]]]] = {}

    for split_name in SPLIT_NAMES:
        probs, meta = _load_eval_arrays(eval_dirs, split_name, weights=weights)
        if probs is None or not meta:
            continue
        loaded_sets[split_name] = (probs, meta)

        if split_name == "other_pool":
            conf = np.max(probs, axis=1)
            out["sets"][split_name] = {
                "num_samples": len(probs),
                "share_confidence_ge_0.7": float(np.mean(conf >= 0.7)),
                "share_confidence_ge_0.9": float(np.mean(conf >= 0.9)),
                "mean_max_prob": float(np.mean(conf)),
            }
            continue

        targets = np.array([r["true_idx"] for r in meta], dtype=int)
        preds = np.argmax(probs, axis=1)
        conf = np.max(probs, axis=1)
        correct = (preds == targets)
        present = np.unique(targets[targets >= 0])
        macro_f1 = (
            float(f1_score(targets, preds, labels=present, average="macro", zero_division=0))
            if len(present) > 0
            else None
        )
        brier = compute_brier_score(probs, targets)
        ece = compute_ece(conf, correct, num_bins=15)

        cal_ece = None
        cal_brier = None
        if temperature is not None and temperature > 0.0:
            cal_probs = apply_temperature(probs_to_logits(probs), temperature)
            cal_conf = np.max(cal_probs, axis=1)
            cal_corr = (np.argmax(cal_probs, axis=1) == targets)
            cal_ece = compute_ece(cal_conf, cal_corr, num_bins=15)
            cal_brier = compute_brier_score(cal_probs, targets)

        out["sets"][split_name] = {
            "num_samples": len(targets),
            "top1_all": float(np.mean(correct)),
            "macro_f1": macro_f1,
            "ece": ece,
            "ece_calibrated": cal_ece,
            "brier": brier,
            "brier_calibrated": cal_brier,
        }

    # OOD evaluation on field_test vs other_pool (preferring unknown_test group split)
    if "field_test" in loaded_sets and "other_pool" in loaded_sets:
        ft_probs, _ = loaded_sets["field_test"]
        op_probs, op_meta = loaded_sets["other_pool"]

        t_val = float(temperature) if (temperature is not None and temperature > 0.0) else 1.0
        ft_logits = probs_to_logits(ft_probs)
        op_logits = probs_to_logits(op_probs)
        ft_cal = apply_temperature(ft_logits, t_val) if temperature is not None else ft_probs
        op_cal = apply_temperature(op_logits, t_val) if temperature is not None else op_probs

        try:
            _, u_test_probs, _, _ = split_other_pool_by_group(op_cal, op_meta, seed=42)
            if len(u_test_probs) == 0:
                u_test_probs = op_cal
        except Exception:
            u_test_probs = op_cal

        known_msp = np.max(ft_cal, axis=1)
        unknown_msp = np.max(u_test_probs, axis=1)
        y_dom = np.concatenate([np.ones(len(known_msp)), np.zeros(len(unknown_msp))])
        msp_scores = np.concatenate([known_msp, unknown_msp])

        msp_auroc = float(roc_auc_score(y_dom, msp_scores)) if len(np.unique(y_dom)) == 2 else None
        fpr95_msp = compute_fpr_at_95(known_msp, unknown_msp)

        energy_auroc: Optional[float] = None
        ft_raw_logits = _load_eval_logits(eval_dirs, "field_test", weights=weights)
        op_raw_logits = _load_eval_logits(eval_dirs, "other_pool", weights=weights)
        if (
            ft_raw_logits is not None
            and op_raw_logits is not None
            and len(ft_raw_logits) == len(ft_probs)
            and len(op_raw_logits) == len(op_probs)
        ):
            try:
                _, u_test_raw_logits, _, _ = split_other_pool_by_group(
                    op_raw_logits, op_meta, seed=42
                )
                if len(u_test_raw_logits) == 0:
                    u_test_raw_logits = op_raw_logits
            except Exception:
                u_test_raw_logits = op_raw_logits
            if len(ft_raw_logits) > 0 and len(u_test_raw_logits) > 0:
                energy_auroc = compute_energy_ood_auroc(
                    ft_raw_logits, u_test_raw_logits, temperature=t_val
                )

        out["ood"] = {
            "msp_auroc": msp_auroc,
            "energy_auroc": energy_auroc,
            "fpr95": fpr95_msp,
            "uncalibrated_probs": ft_probs,
            "calibrated_probs": ft_cal,
            "targets": np.array([r["true_idx"] for r in loaded_sets["field_test"][1]], dtype=int),
        }

    return out


# ---------------------------------------------------------------------------
# Artifact Discovery & Ingestion
# ---------------------------------------------------------------------------


def load_ingest_audit(
    ingest_summary_path: Optional[Path],
    stage3_dir: Path,
) -> Dict[str, Any]:
    """Loads PlantWild v2 zero-leakage ingestion audit JSON gracefully."""
    candidates: List[Path] = []
    if ingest_summary_path is not None:
        candidates.append(ingest_summary_path)
    candidates.extend([
        stage3_dir / "plantwild_v2_ingest_summary.json",
        stage3_dir / "manifest_v2_summary.json",
    ])
    if stage3_dir.is_dir():
        candidates.extend(sorted(stage3_dir.glob("*ingest*summary*.json")))
    candidates.append(_REPO_ROOT / "data" / "manifest_v2_summary.json")

    for cand in candidates:
        data = _read_json(cand)
        if data is not None:
            return {"source_path": str(cand), "found": True, **data}

    return {"source_path": None, "found": False}


def load_stage1_metrics(stage1_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Loads Stage-I PlantVillage and PlantDoc zero-shot metrics from results/stage1/."""
    pv_json = _read_json(stage1_dir / "metrics.json") or {}
    pd_json = _read_json(stage1_dir / "plantdoc" / "metrics.json") or {}
    pv_models = pv_json.get("models", pv_json)
    pd_models = pd_json.get("models", {})

    key_map = {
        "resnet50": "resnet50",
        "efficientnet_v2_s": "efficientnet_v2",
        "vit_b_16": "vit",
        "ensemble": "ensemble",
    }
    summary: Dict[str, Dict[str, Any]] = {}
    for arch, s1_key in key_map.items():
        pv_entry = pv_models.get(s1_key, {}) if isinstance(pv_models, dict) else {}
        pd_entry = pd_models.get(s1_key, {}) if isinstance(pd_models, dict) else {}
        summary[arch] = {
            "lab_top1": _safe_float(pv_entry.get("accuracy")),
            "lab_macro_f1": _safe_float(pv_entry.get("macro_f1")),
            "field_top1": _safe_float(pd_entry.get("top1_accuracy_all_38")),
            "field_macro_f1": _safe_float(pd_entry.get("macro_f1_all_38")),
        }
    return summary


def _empty_model_record(regime: str, arch: str, label: str) -> Dict[str, Any]:
    return {
        "regime": regime,
        "arch": arch,
        "label": label,
        "available": False,
        "eval_dirs": [],
        "calibration": {},
        "sets": {s: {} for s in SPLIT_NAMES},
        "ood": {},
        "plot_arrays": {},
    }


def _apply_calibration_payload(rec: Dict[str, Any], calib: Dict[str, Any]) -> None:
    cal_block = calib.get("calibration", {}) if isinstance(calib.get("calibration"), dict) else {}
    fv = cal_block.get("field_val", {}) if isinstance(cal_block.get("field_val"), dict) else {}
    ft = cal_block.get("field_test", {}) if isinstance(cal_block.get("field_test"), dict) else {}

    rec["calibration"] = {
        "temperature": _safe_float(calib.get("temperature") or cal_block.get("temperature")),
        "weights": calib.get("weights"),
        "operating_points": calib.get("operating_points", {}),
        "risk_coverage_curve": calib.get("risk_coverage_curve", []),
        "ece_before_val": _safe_float(fv.get("ece_before")),
        "ece_after_val": _safe_float(fv.get("ece_after")),
        "ece_before_test": _safe_float(ft.get("ece_before")),
        "ece_after_test": _safe_float(ft.get("ece_after")),
        "nll_before_test": _safe_float(ft.get("nll_before")),
        "nll_after_test": _safe_float(ft.get("nll_after")),
    }
    rec["available"] = True

    if fv:
        rec["sets"]["field_val"].setdefault("top1_all", _safe_float(fv.get("accuracy")))
        rec["sets"]["field_val"].setdefault("ece", _safe_float(fv.get("ece_before")))
        rec["sets"]["field_val"]["ece_calibrated"] = _safe_float(fv.get("ece_after"))
        rec["sets"]["field_val"].setdefault("num_samples", _safe_int(fv.get("n_samples")))
    if ft:
        rec["sets"]["field_test"].setdefault("top1_all", _safe_float(ft.get("accuracy")))
        rec["sets"]["field_test"].setdefault("ece", _safe_float(ft.get("ece_before")))
        rec["sets"]["field_test"]["ece_calibrated"] = _safe_float(ft.get("ece_after"))
        rec["sets"]["field_test"].setdefault("num_samples", _safe_int(ft.get("n_samples")))

    for dst_k, src_keys in (
        ("msp_auroc", ("auroc_known_vs_unknown", "msp_auroc")),
        ("energy_auroc", ("energy_auroc_known_vs_unknown", "energy_auroc")),
        ("fpr95", ("fpr95", "fpr_at_95")),
    ):
        for sk in src_keys:
            val = _safe_float(calib.get(sk))
            if val is not None:
                rec["ood"][dst_k] = val
                break


def _merge_eval_metrics_json(rec: Dict[str, Any], metrics_json: Dict[str, Any]) -> None:
    sets_block = metrics_json.get("sets", {})
    if not isinstance(sets_block, dict):
        return
    rec["available"] = True
    for split_name in SPLIT_NAMES:
        s_data = sets_block.get(split_name)
        if not isinstance(s_data, dict):
            continue
        target = rec["sets"][split_name]
        if split_name == "other_pool":
            for k in ("num_samples", "share_confidence_ge_0.7", "share_confidence_ge_0.9", "mean_max_prob"):
                if k in s_data and s_data[k] is not None:
                    target[k] = s_data[k]
        else:
            for k in ("num_samples", "top1_all", "macro_f1", "ece", "brier", "brier_score"):
                if k in s_data and s_data[k] is not None:
                    dst_k = "brier" if k == "brier_score" else k
                    target[dst_k] = _safe_float(s_data[k]) if dst_k != "num_samples" else _safe_int(s_data[k])
            b_ci = s_data.get("bootstrap_ci_95")
            if isinstance(b_ci, dict):
                target["ci95_low"] = _safe_float(b_ci.get("ci_lower"))
                target["ci95_high"] = _safe_float(b_ci.get("ci_upper"))
            by_src = s_data.get("by_source")
            if isinstance(by_src, dict):
                target["by_source"] = by_src
            if "per_class" in s_data:
                target["per_class"] = s_data["per_class"]
            if "top_confusion_pairs" in s_data:
                target["top_confusion_pairs"] = s_data["top_confusion_pairs"]

    # Optional OOD keys inside metrics JSON
    for dst_k, src_keys in (
        ("msp_auroc", ("msp_auroc", "auroc_known_vs_unknown")),
        ("energy_auroc", ("energy_auroc", "energy_auroc_known_vs_unknown")),
        ("fpr95", ("fpr95", "fpr_at_95")),
    ):
        for sk in src_keys:
            if sk in metrics_json and metrics_json[sk] is not None:
                val = _safe_float(metrics_json[sk])
                if val is not None:
                    rec["ood"][dst_k] = val
                    break


def _enrich_from_local_eval_dirs(rec: Dict[str, Any]) -> None:
    raw_dirs = rec.get("calib_eval_dirs") or rec.get("eval_dirs", [])
    eval_dirs = [Path(p) for p in raw_dirs if Path(p).is_dir()]
    if not eval_dirs and rec.get("calib_eval_dirs"):
        eval_dirs = [Path(p) for p in rec.get("eval_dirs", []) if Path(p).is_dir()]
    if not eval_dirs:
        return
    temp = _safe_float(rec.get("calibration", {}).get("temperature"))
    weights = rec.get("calibration", {}).get("weights")
    computed = _compute_metrics_from_eval_dirs(eval_dirs, temperature=temp, weights=weights)
    for split_name, s_data in computed.get("sets", {}).items():
        target = rec["sets"][split_name]
        for k, v in s_data.items():
            if v is not None and target.get(k) is None:
                target[k] = v
    ood = computed.get("ood", {})
    for k in ("msp_auroc", "energy_auroc", "fpr95"):
        if ood.get(k) is not None and rec["ood"].get(k) is None:
            rec["ood"][k] = ood[k]
    if "uncalibrated_probs" in ood and "targets" in ood:
        rec["plot_arrays"] = {
            "uncal_probs": ood["uncalibrated_probs"],
            "cal_probs": ood.get("calibrated_probs"),
            "targets": ood["targets"],
        }


def load_v1_regime_b(stage2_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Loads Regime B v1 metrics & calibration summaries from results/stage2/."""
    records = {
        arch: _empty_model_record("Regime B v1", arch, f"{DISPLAY_ARCH[arch]} (v1)")
        for arch in BACKBONE_ORDER
    }

    summary_csv = stage2_dir / "summary_table.csv"
    if summary_csv.is_file():
        with open(summary_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                run_name = str(row.get("run", "")).strip()
                if not run_name.startswith("b_mixed_"):
                    continue
                if run_name == "b_mixed_ensemble_effnet_vit":
                    continue
                arch = _canonical_arch(run_name)
                if arch is None:
                    continue
                rec = records[arch]
                rec["available"] = True
                pv_top1 = _safe_float(row.get("pv_clean_top1"))
                ft_top1 = _safe_float(row.get("field_test_top1"))
                ft_f1 = _safe_float(row.get("macro_f1"))
                ft_ece = _safe_float(row.get("ece"))
                unk_09 = _safe_float(row.get("unknown_conf_ge_0.9"))
                if pv_top1 is not None:
                    rec["sets"]["pv_clean_test"]["top1_all"] = pv_top1
                if ft_top1 is not None:
                    rec["sets"]["field_test"]["top1_all"] = ft_top1
                    rec["sets"]["field_test"]["ci95_low"] = _safe_float(row.get("ci95_low"))
                    rec["sets"]["field_test"]["ci95_high"] = _safe_float(row.get("ci95_high"))
                if ft_f1 is not None:
                    rec["sets"]["field_test"]["macro_f1"] = ft_f1
                if ft_ece is not None:
                    rec["sets"]["field_test"]["ece"] = ft_ece
                if unk_09 is not None:
                    rec["sets"]["other_pool"]["share_confidence_ge_0.9"] = unk_09

    # Load calibration JSONs in stage2/calibration/
    cal_dir = stage2_dir / "calibration"
    if cal_dir.is_dir():
        for cal_file in sorted(cal_dir.glob("*.json")):
            calib = _read_json(cal_file)
            if not calib:
                continue
            arch = _canonical_arch(cal_file.stem) or _canonical_arch(calib.get("name", ""))
            if arch is None:
                continue
            _apply_calibration_payload(records[arch], calib)

    # Load any metrics.json under stage2_dir
    if stage2_dir.is_dir():
        for m_file in sorted(stage2_dir.rglob("metrics.json")):
            m_data = _read_json(m_file)
            if not m_data:
                continue
            arch = (
                "ensemble"
                if "ensemble_targets" in m_data
                else _canonical_arch(
                    str(m_data.get("architecture") or m_data.get("target_name") or m_file.parent.parent.name)
                )
            )
            if arch and arch in records:
                _merge_eval_metrics_json(records[arch], m_data)
                if (m_file.parent / "probs_field_test.npy").is_file():
                    records[arch]["eval_dirs"].append(str(m_file.parent))

    for rec in records.values():
        _enrich_from_local_eval_dirs(rec)

    return records


V2_PRIMARY_RUN_DIRS: Dict[str, str] = {
    "resnet50": "b_v2_resnet50",
    "efficientnet_v2_s": "b_v2_efficientnet_v2_s",
    "vit_b_16": "b_v2_vit_b_16",
}

V2_ABLATION_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("full_efficientnet_v2_s", "EfficientNetV2-S (v2, full)", "b_v2_efficientnet_v2_s"),
    ("ablation_no_phone", "No Phone Augmentations", "b_v2_ablation_no_phone_efficientnet_v2_s"),
    ("ablation_no_ema_cutmix", "No EMA & CutMix", "b_v2_ablation_no_ema_cutmix_efficientnet_v2_s"),
    ("light_efficientnet_b0", "EfficientNet-B0 (v2 light)", "b_v2_light_efficientnet_b0"),
    ("ensemble_notta", "3-Model Ensemble (v2, TTA=False)", "b_v2_ensemble"),
    ("ensemble_tta", "3-Model Ensemble (v2, TTA=True)", "b_v2_ensemble_tta"),
)


def _match_primary_v2_name(raw: str) -> Optional[str]:
    """Matches strictly against primary Regime B v2 run names (never ablations, light, or TTA)."""
    norm = str(raw or "").strip().lower().split("/")[0]
    if not norm:
        return None
    if norm in ("b_v2_resnet50", "resnet50"):
        return "resnet50"
    if norm in ("b_v2_efficientnet_v2_s", "efficientnet_v2_s"):
        return "efficientnet_v2_s"
    if norm in ("b_v2_vit_b_16", "vit_b_16"):
        return "vit_b_16"
    if norm in ("b_v2_ensemble", "ensemble"):
        return "ensemble"
    return None


def _match_primary_v2_calib_name(stem: str, calib_name: str = "") -> Optional[str]:
    """Matches strictly against primary Regime B v2 calibration JSON names."""
    for candidate in (stem, calib_name):
        norm = str(candidate or "").strip().lower()
        if not norm:
            continue
        if any(tok in norm for tok in ("ablation", "light", "_tta", "efficientnet_b0")):
            continue
        if norm in ("b_v2_ensemble", "ensemble"):
            return "ensemble"
        if norm in ("b_v2_resnet50", "b_v2_resnet", "resnet50"):
            return "resnet50"
        if norm in ("b_v2_efficientnet_v2_s", "b_v2_effnet", "efficientnet_v2_s"):
            return "efficientnet_v2_s"
        if norm in ("b_v2_vit_b_16", "b_v2_vit", "vit_b_16"):
            return "vit_b_16"
    return None


def _safe_is_dir(path: Path) -> bool:
    """Checks `path.is_dir()`, returning False on unreadable paths (`OSError`)."""
    try:
        return path.is_dir()
    except OSError:
        return False


def _resolve_eval_dir_path(raw_ed: str, runs_dir: Path) -> Optional[Path]:
    """Resolves a local or remote (/home/ubuntu/.../runs/...) eval directory path."""
    ed_p = Path(raw_ed)
    if _safe_is_dir(ed_p):
        return ed_p
    if "runs" in ed_p.parts:
        idx = ed_p.parts.index("runs")
        local_ed = runs_dir.parent / Path(*ed_p.parts[idx:])
        if _safe_is_dir(local_ed):
            return local_ed
    return None


def _latest_run_dir_exact(runs_dir: Path, run_name: str) -> Optional[Path]:
    """Returns the latest timestamped (or flat) run directory matching `runs_dir / run_name`."""
    if not runs_dir.is_dir():
        return None
    run_root = runs_dir / run_name
    if not run_root.is_dir():
        return None
    subdirs = sorted(
        [
            d
            for d in run_root.iterdir()
            if d.is_dir() and d.name != "eval" and not d.name.startswith("eval.")
        ],
        key=lambda p: p.name,
        reverse=True,
    )
    for cand in [*subdirs, run_root]:
        if (cand / "best.pth").is_file() or (cand / "eval").is_dir():
            return cand
    return None


def _latest_v2_run_dir(runs_dir: Path, arch: str) -> Optional[Path]:
    run_name = V2_PRIMARY_RUN_DIRS.get(arch)
    if not run_name:
        return None
    return _latest_run_dir_exact(runs_dir, run_name)


def load_v2_regime_b(stage3_dir: Path, runs_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Discovers and loads primary Regime B v2 evaluation & calibration metrics from stage3_dir & runs/."""
    records = {
        arch: _empty_model_record("Regime B v2", arch, f"{DISPLAY_ARCH[arch]} (v2)")
        for arch in BACKBONE_ORDER
    }

    # 1. Optional summary_table.csv in stage3_dir (primary runs only)
    summary_csv = stage3_dir / "summary_table.csv"
    if summary_csv.is_file():
        with open(summary_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                arch = _match_primary_v2_name(row.get("run", ""))
                if arch is None:
                    continue
                rec = records[arch]
                rec["available"] = True
                for dst, src in (
                    ("pv_clean_test", "pv_clean_top1"),
                    ("field_test", "field_test_top1"),
                ):
                    val = _safe_float(row.get(src))
                    if val is not None:
                        rec["sets"][dst]["top1_all"] = val
                for src, key in (("macro_f1", "macro_f1"), ("ece", "ece"), ("brier", "brier")):
                    val = _safe_float(row.get(src))
                    if val is not None:
                        rec["sets"]["field_test"][key] = val
                unk_09 = _safe_float(row.get("unknown_conf_ge_0.9"))
                if unk_09 is not None:
                    rec["sets"]["other_pool"]["share_confidence_ge_0.9"] = unk_09

    # 2. Load exact metrics.json for each primary backbone and b_v2_ensemble (never ablations or _tta)
    for arch in ("resnet50", "efficientnet_v2_s", "vit_b_16"):
        run_name = V2_PRIMARY_RUN_DIRS[arch]
        metric_cands: List[Path] = []
        latest_dir = _latest_v2_run_dir(runs_dir, arch)
        if latest_dir is not None:
            metric_cands.extend([latest_dir / "eval" / "metrics.json", latest_dir / "metrics.json"])
        if stage3_dir.is_dir():
            metric_cands.extend([
                stage3_dir / run_name / "eval" / "metrics.json",
                stage3_dir / run_name / "metrics.json",
            ])
        for m_file in metric_cands:
            m_data = _read_json(m_file)
            if not m_data:
                continue
            _merge_eval_metrics_json(records[arch], m_data)
            eval_dir = m_file.parent
            if str(eval_dir) not in records[arch]["eval_dirs"] and (eval_dir / "probs_field_test.npy").is_file():
                records[arch]["eval_dirs"].append(str(eval_dir))
            break

    if stage3_dir.is_dir():
        ens_metric_cands = [
            stage3_dir / "b_v2_ensemble" / "eval" / "metrics.json",
            stage3_dir / "b_v2_ensemble" / "metrics.json",
            stage3_dir / "ensemble" / "eval" / "metrics.json",
            stage3_dir / "ensemble" / "metrics.json",
            stage3_dir / "metrics.json",
        ]
        for m_file in ens_metric_cands:
            m_data = _read_json(m_file)
            if not m_data:
                continue
            _merge_eval_metrics_json(records["ensemble"], m_data)
            eval_dir = m_file.parent
            if str(eval_dir) not in records["ensemble"]["eval_dirs"] and (eval_dir / "probs_field_test.npy").is_file():
                records["ensemble"]["eval_dirs"].append(str(eval_dir))
            break

    # 3. Scan stage3_dir for primary calibration JSONs (never b_v2_light, ablations, or _tta)
    calib_candidates: List[Path] = []
    if stage3_dir.is_dir():
        calib_candidates.extend(sorted(stage3_dir.rglob("*.json")))
    for c_file in calib_candidates:
        if c_file.name in ("metrics.json", "plantwild_v2_ingest_summary.json", "comparison_summary.json"):
            continue
        calib = _read_json(c_file)
        if not calib or ("temperature" not in calib and "calibration" not in calib):
            continue
        arch = _match_primary_v2_calib_name(c_file.stem, str(calib.get("name", "")))
        if arch and arch in records:
            _apply_calibration_payload(records[arch], calib)
            records[arch]["calibration"]["source_file"] = str(c_file)
            resolved_eds: List[str] = []
            for ed in calib.get("eval_dirs", []):
                ed_p = _resolve_eval_dir_path(str(ed), runs_dir)
                if ed_p is not None and str(ed_p) not in resolved_eds:
                    resolved_eds.append(str(ed_p))
            if resolved_eds:
                if not records[arch]["eval_dirs"]:
                    records[arch]["eval_dirs"].extend(resolved_eds)
                else:
                    records[arch]["calib_eval_dirs"] = resolved_eds

    # 4. If ensemble lacks direct eval_dirs, synthesize from 3 backbone eval_dirs if all exist
    ens_rec = records["ensemble"]
    if not ens_rec["eval_dirs"]:
        member_dirs: List[str] = []
        for m_arch in ("resnet50", "efficientnet_v2_s", "vit_b_16"):
            m_eds = records[m_arch].get("eval_dirs", [])
            if m_eds:
                member_dirs.append(m_eds[0])
        if len(member_dirs) == 3:
            ens_rec["eval_dirs"] = member_dirs

    for rec in records.values():
        _enrich_from_local_eval_dirs(rec)

    return records


def load_v2_ablations(
    stage3_dir: Path,
    runs_dir: Path,
    v2_records: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Loads Regime B v2 ablations, lightweight EfficientNet-B0, and TTA=False vs TTA=True records."""
    ablations: Dict[str, Dict[str, Any]] = {}

    def _copy_record(src: Dict[str, Any], new_label: str) -> Dict[str, Any]:
        return {
            **src,
            "label": new_label,
            "calibration": dict(src.get("calibration", {})),
            "sets": {k: dict(v) for k, v in src.get("sets", {}).items()},
            "ood": dict(src.get("ood", {})),
            "eval_dirs": list(src.get("eval_dirs", [])),
        }

    # 1. Full EfficientNetV2-S (v2) reference row
    ablations["full_efficientnet_v2_s"] = _copy_record(
        v2_records["efficientnet_v2_s"],
        "EfficientNetV2-S (v2, full)",
    )

    # 2. Ablation & lightweight single-model runs under runs/
    single_specs = (
        ("ablation_no_phone", "No Phone Augmentations", "b_v2_ablation_no_phone_efficientnet_v2_s", "efficientnet_v2_s", ()),
        ("ablation_no_ema_cutmix", "No EMA & CutMix", "b_v2_ablation_no_ema_cutmix_efficientnet_v2_s", "efficientnet_v2_s", ()),
        ("light_efficientnet_b0", "EfficientNet-B0 (v2 light)", "b_v2_light_efficientnet_b0", "efficientnet_b0", ("b_v2_light.json",)),
    )
    for key, label, run_name, arch_name, calib_names in single_specs:
        rec = _empty_model_record("Regime B v2 Ablation", arch_name, label)
        run_dir = _latest_run_dir_exact(runs_dir, run_name)
        if run_dir is not None:
            for m_file in (run_dir / "eval" / "metrics.json", run_dir / "metrics.json"):
                m_data = _read_json(m_file)
                if m_data:
                    _merge_eval_metrics_json(rec, m_data)
                    ed = m_file.parent
                    if (ed / "probs_field_test.npy").is_file() and str(ed) not in rec["eval_dirs"]:
                        rec["eval_dirs"].append(str(ed))
                    break

        if stage3_dir.is_dir():
            for cname in calib_names:
                for c_file in (stage3_dir / cname, stage3_dir / "calibration" / cname):
                    calib = _read_json(c_file)
                    if calib and ("temperature" in calib or "calibration" in calib):
                        _apply_calibration_payload(rec, calib)
                        rec["calibration"]["source_file"] = str(c_file)
                        for ed in calib.get("eval_dirs", []):
                            ed_p = _resolve_eval_dir_path(str(ed), runs_dir)
                            if ed_p is not None and str(ed_p) not in rec["eval_dirs"]:
                                rec["eval_dirs"].append(str(ed_p))
                        break
                if rec["calibration"]:
                    break

        _enrich_from_local_eval_dirs(rec)
        ablations[key] = rec

    # 3. 3-Model Ensemble (v2, TTA=False) vs (v2, TTA=True)
    ablations["ensemble_notta"] = _copy_record(
        v2_records["ensemble"],
        "3-Model Ensemble (v2, TTA=False)",
    )

    tta_rec = _empty_model_record("Regime B v2 Ablation", "ensemble", "3-Model Ensemble (v2, TTA=True)")
    if stage3_dir.is_dir():
        for m_file in (
            stage3_dir / "b_v2_ensemble_tta" / "eval" / "metrics.json",
            stage3_dir / "b_v2_ensemble_tta" / "metrics.json",
        ):
            m_data = _read_json(m_file)
            if m_data:
                _merge_eval_metrics_json(tta_rec, m_data)
                ed = m_file.parent
                if (ed / "probs_field_test.npy").is_file() and str(ed) not in tta_rec["eval_dirs"]:
                    tta_rec["eval_dirs"].append(str(ed))
                break
        for c_file in (
            stage3_dir / "b_v2_ensemble_tta.json",
            stage3_dir / "calibration" / "b_v2_ensemble_tta.json",
        ):
            calib = _read_json(c_file)
            if calib and ("temperature" in calib or "calibration" in calib):
                _apply_calibration_payload(tta_rec, calib)
                tta_rec["calibration"]["source_file"] = str(c_file)
                break
    _enrich_from_local_eval_dirs(tta_rec)
    ablations["ensemble_tta"] = tta_rec

    return ablations


# ---------------------------------------------------------------------------
# Field-Test Error & Per-Crop Breakdown Extractor
# ---------------------------------------------------------------------------


def extract_field_test_diagnostics(
    v2_records: Dict[str, Dict[str, Any]],
    v1_records: Dict[str, Dict[str, Any]],
    stage2_dir: Path,
    stage3_dir: Path,
) -> Dict[str, Any]:
    """
    Extracts per-crop Macro-F1 (or recall fallback) and top confused pairs on field_test.
    Prioritizes v2 ensemble predictions CSV -> v2 single predictions CSV -> v2 metrics.json
    -> v1 error_analysis CSV/summary.md.
    """
    # 1. Search for predictions_field_test.csv (preferring v2 ensemble)
    csv_candidates: List[Tuple[str, Path]] = []
    for label_prefix, recs in (("v2", v2_records), ("v1", v1_records)):
        for arch in ("ensemble", "efficientnet_v2_s", "resnet50", "vit_b_16"):
            for ed in recs[arch].get("eval_dirs", []):
                cand = Path(ed) / "predictions_field_test.csv"
                if cand.is_file():
                    csv_candidates.append((f"{recs[arch]['label']}", cand))
    if stage3_dir.is_dir():
        for p in sorted(stage3_dir.rglob("predictions_field_test.csv")):
            csv_candidates.append(("Regime B v2", p))

    for source_label, csv_path in csv_candidates:
        rows = _load_predictions_csv_rows(csv_path)
        valid_rows = [r for r in rows if r["true_idx"] >= 0 and r["pred_idx"] >= 0]
        if not valid_rows:
            continue

        targets = np.array([r["true_idx"] for r in valid_rows], dtype=int)
        preds = np.array([r["pred_idx"] for r in valid_rows], dtype=int)
        idx_to_label: Dict[int, str] = {}
        for r in valid_rows:
            if r["true_label"]:
                idx_to_label[r["true_idx"]] = r["true_label"]
            if r["pred_label"]:
                idx_to_label[r["pred_idx"]] = r["pred_label"]

        present_classes = sorted(set(targets.tolist()))
        per_class_f1 = f1_score(targets, preds, labels=present_classes, average=None, zero_division=0)
        crop_scores: Dict[str, List[float]] = {}
        crop_support: Dict[str, int] = {}
        for cls_idx, f1_val in zip(present_classes, per_class_f1):
            cls_name = idx_to_label.get(cls_idx, f"Class_{cls_idx}")
            crop, _, _ = parse_label(cls_name)
            crop_scores.setdefault(crop, []).append(float(f1_val))
        for r in valid_rows:
            cls_name = r["true_label"] or idx_to_label.get(r["true_idx"], "")
            crop, _, _ = parse_label(cls_name)
            crop_support[crop] = crop_support.get(crop, 0) + 1

        per_crop = [
            {
                "crop": crop,
                "macro_f1": float(np.mean(vals)),
                "num_classes": len(vals),
                "support": crop_support.get(crop, 0),
            }
            for crop, vals in crop_scores.items()
        ]
        per_crop.sort(key=lambda x: x["macro_f1"], reverse=True)

        errors = [r for r in valid_rows if r["correct"] == 0]
        pair_counts: Dict[Tuple[str, str], int] = {}
        for r in errors:
            t_lbl = r["true_label"] or idx_to_label.get(r["true_idx"], str(r["true_idx"]))
            p_lbl = r["pred_label"] or idx_to_label.get(r["pred_idx"], str(r["pred_idx"]))
            pair_counts[(t_lbl, p_lbl)] = pair_counts.get((t_lbl, p_lbl), 0) + 1
        sorted_pairs = sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)
        total_err = len(errors)
        top_pairs = [
            {
                "true_class": t_lbl,
                "pred_class": p_lbl,
                "count": cnt,
                "share_pct": (cnt / total_err * 100.0) if total_err > 0 else 0.0,
            }
            for (t_lbl, p_lbl), cnt in sorted_pairs[:10]
        ]

        return {
            "source_label": source_label,
            "metric_type": "Macro-F1",
            "per_crop": per_crop,
            "top_pairs": top_pairs,
            "total_samples": len(valid_rows),
            "total_errors": total_err,
        }

    # 2. Fallback: metrics.json per_class & top_confusion_pairs (v2 then v1)
    for recs in (v2_records, v1_records):
        for arch in ("ensemble", "efficientnet_v2_s", "resnet50", "vit_b_16"):
            ft = recs[arch]["sets"].get("field_test", {})
            per_cls = ft.get("per_class")
            pairs = ft.get("top_confusion_pairs")
            if isinstance(per_cls, dict) and per_cls:
                crop_recalls: Dict[str, List[float]] = {}
                crop_sup: Dict[str, int] = {}
                for cls_name, stats in per_cls.items():
                    crop, _, _ = parse_label(cls_name)
                    score = _safe_float(stats.get("f1") if "f1" in stats else stats.get("recall"))
                    if score is not None:
                        crop_recalls.setdefault(crop, []).append(score)
                    crop_sup[crop] = crop_sup.get(crop, 0) + int(stats.get("support", 0))
                per_crop = [
                    {
                        "crop": c,
                        "macro_f1": float(np.mean(vs)),
                        "num_classes": len(vs),
                        "support": crop_sup.get(c, 0),
                    }
                    for c, vs in crop_recalls.items()
                ]
                per_crop.sort(key=lambda x: x["macro_f1"], reverse=True)
                return {
                    "source_label": recs[arch]["label"],
                    "metric_type": "Macro-Recall (fallback)",
                    "per_crop": per_crop,
                    "top_pairs": pairs[:10] if isinstance(pairs, list) else [],
                    "total_samples": ft.get("num_samples") or 0,
                    "total_errors": sum(p.get("count", 0) for p in (pairs or [])),
                }

    # 3. Fallback: stage2/error_analysis/b_effnet/per_class_recall.csv + summary.md
    ea_dir = stage2_dir / "error_analysis" / "b_effnet"
    per_cls_csv = ea_dir / "per_class_recall.csv"
    if per_cls_csv.is_file():
        crop_recalls = {}
        crop_sup = {}
        total_n = 0
        total_err = 0
        with open(per_cls_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cls_name = row.get("class_name", "").strip()
                rec_val = _safe_float(row.get("recall"))
                tot = _safe_int(row.get("total")) or 0
                err = _safe_int(row.get("errors")) or 0
                total_n += tot
                total_err += err
                if cls_name and rec_val is not None:
                    crop, _, _ = parse_label(cls_name)
                    crop_recalls.setdefault(crop, []).append(rec_val)
                    crop_sup[crop] = crop_sup.get(crop, 0) + tot
        per_crop = [
            {
                "crop": c,
                "macro_f1": float(np.mean(vs)),
                "num_classes": len(vs),
                "support": crop_sup.get(c, 0),
            }
            for c, vs in crop_recalls.items()
        ]
        per_crop.sort(key=lambda x: x["macro_f1"], reverse=True)
        top_pairs: List[Dict[str, Any]] = []
        sum_md = ea_dir / "summary.md"
        if sum_md.is_file():
            for line in sum_md.read_text(encoding="utf-8").splitlines():
                if line.startswith("| ") and "`" in line and line.split("|")[1].strip().isdigit():
                    parts = [p.strip() for p in line.strip("|").split("|")]
                    if len(parts) >= 5:
                        t_cls = parts[1].strip("` ")
                        p_cls = parts[2].strip("` ")
                        cnt = _safe_int(parts[3]) or 0
                        share = _safe_float(parts[4].rstrip("%")) or 0.0
                        top_pairs.append({
                            "true_class": t_cls,
                            "pred_class": p_cls,
                            "count": cnt,
                            "share_pct": share,
                        })
        return {
            "source_label": "EfficientNetV2-S (v1 error analysis)",
            "metric_type": "Macro-Recall (v1 fallback)",
            "per_crop": per_crop,
            "top_pairs": top_pairs[:10],
            "total_samples": total_n,
            "total_errors": total_err,
        }

    return {
        "source_label": "Unavailable",
        "metric_type": "Macro-F1",
        "per_crop": [],
        "top_pairs": [],
        "total_samples": 0,
        "total_errors": 0,
    }


# ---------------------------------------------------------------------------
# Local CPU Latency Benchmarking
# ---------------------------------------------------------------------------


def _make_sample_leaf_image(size: Tuple[int, int] = (256, 256)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, color=(122, 122, 118))
    draw = ImageDraw.Draw(img)
    draw.ellipse([int(w * 0.18), int(h * 0.12), int(w * 0.82), int(h * 0.88)], fill=(42, 138, 44))
    draw.ellipse([int(w * 0.28), int(h * 0.22), int(w * 0.72), int(h * 0.78)], fill=(68, 156, 52))
    draw.ellipse([int(w * 0.42), int(h * 0.45), int(w * 0.56), int(h * 0.58)], fill=(136, 94, 42))
    draw.line([(w // 2, int(h * 0.16)), (w // 2, int(h * 0.84))], fill=(142, 178, 66), width=3)
    return img


def _time_callable(fn: Callable[[], Any], warmup: int, runs: int) -> Dict[str, Any]:
    for _ in range(max(0, warmup)):
        fn()
    samples_ms: List[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples_ms, dtype=np.float64)
    med = float(np.median(arr))
    p10 = float(np.percentile(arr, 10))
    p90 = float(np.percentile(arr, 90))
    ratio = float(p90 / p10) if p10 > 0 else 0.0
    return {
        "median_ms": med,
        "p10_ms": p10,
        "p90_ms": p90,
        "p90_p10_ratio": ratio,
        "sample_count": len(samples_ms),
    }


# The paper benchmarks use 38-class PyTorch checkpoints even when the
# application defaults to the newer ONNX deployment.
_V2_INFERENCE = {
    "backend": "pytorch",
    "unified_classes_path": "ml/configs/labels/unified_classes.yaml",
    "ensemble_fusion": "arithmetic",
    "preprocess_mode": "squash",
    "ood_method": "energy",
}


def _resolve_local_checkpoints(
    runs_dir: Path,
    base_config_path: Path,
    override_ensemble: Optional[List[str]] = None,
    override_light: Optional[str] = None,
) -> Tuple[List[str], List[str], str]:
    """Resolves v2 checkpoints when all 3 exist locally, else falls back to base_config/v1."""
    if override_ensemble:
        ens = [str(Path(p)) for p in override_ensemble]
        light = [override_light] if override_light else [ens[0]]
        return ens, light, "custom"

    v2_map: Dict[str, Optional[Path]] = {}
    for arch in ("resnet50", "efficientnet_v2_s", "vit_b_16"):
        rd = _latest_v2_run_dir(runs_dir, arch)
        ckpt = (rd / "best.pth") if rd else None
        v2_map[arch] = ckpt if (ckpt is not None and ckpt.is_file()) else None

    if all(v2_map[a] is not None for a in ("resnet50", "efficientnet_v2_s", "vit_b_16")):
        ens = [_rel_repo_path(v2_map[a]) for a in ("resnet50", "efficientnet_v2_s", "vit_b_16")]  # type: ignore[arg-type]
        light_p = override_light or _rel_repo_path(v2_map["efficientnet_v2_s"])  # type: ignore[arg-type]
        return ens, [light_p], "Regime B v2"

    raw_cfg = load_raw_yaml_config(base_config_path)
    ens_cfg = [str(p) for p in raw_cfg.get("checkpoints", [])]
    light_cfg = [str(p) for p in raw_cfg.get("light_checkpoints", [])]
    if override_light:
        light_cfg = [override_light]
    elif not light_cfg and ens_cfg:
        light_cfg = [ens_cfg[0]]
    return ens_cfg, light_cfg, "Regime B v1 (fallback)"


def benchmark_pipeline_cpu_latency(
    base_config_path: Path,
    stage2_dir: Path,
    runs_dir: Path,
    threads: int = 4,
    warmup: int = 5,
    runs: int = 20,
    skip_model_bench: bool = False,
    override_checkpoints: Optional[List[str]] = None,
    override_light_checkpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """Benchmarks each AgriScan pipeline stage on local CPU."""
    torch.set_num_threads(max(1, threads))
    settings = load_settings(base_config_path, apply_env_overrides=False)
    settings = settings.model_copy(update=_V2_INFERENCE)
    sample_img = _make_sample_leaf_image()

    qg_cfg = settings.quality_gate.model_dump()
    pg_cfg = settings.plant_gate.model_dump()
    dummy_heatmap = np.full((224, 224), 0.5, dtype=np.float32)

    stages: List[Dict[str, Any]] = []

    def _add_stage(name: str, stats: Dict[str, Any], notes: str = "") -> None:
        stages.append({"stage": name, **stats, "notes": notes})

    with torch.inference_mode():
        _add_stage(
            "Quality Gate (Brightness/Blur)",
            _time_callable(lambda: check_image_quality(sample_img, qg_cfg), warmup=max(2, warmup), runs=max(10, runs)),
            "CPU NumPy/PIL",
        )
        _add_stage(
            "Plant Gate (HSV/ExG)",
            _time_callable(lambda: check_is_plant(sample_img, pg_cfg), warmup=max(2, warmup), runs=max(10, runs)),
            "CPU NumPy/PIL",
        )

    ens_ckpts, light_ckpts, ckpt_source = _resolve_local_checkpoints(
        runs_dir=runs_dir,
        base_config_path=base_config_path,
        override_ensemble=override_checkpoints,
        override_light=override_light_checkpoint,
    )
    ens_exist = bool(ens_ckpts) and all((Path(p) if Path(p).is_absolute() else _REPO_ROOT / p).is_file() for p in ens_ckpts)
    light_exist = bool(light_ckpts) and all((Path(p) if Path(p).is_absolute() else _REPO_ROOT / p).is_file() for p in light_ckpts)

    if not skip_model_bench and light_exist:
        abs_light = [str(Path(p) if Path(p).is_absolute() else _REPO_ROOT / p) for p in light_ckpts]
        pred_light_notta = PlantDiseasePredictor(
            config_path=base_config_path,
            checkpoint_paths=abs_light,
            device_str="cpu",
            tta=False,
            settings=settings,
        )
        pred_light_tta = PlantDiseasePredictor(
            config_path=base_config_path,
            checkpoint_paths=abs_light,
            device_str="cpu",
            tta=True,
            settings=settings,
        )
        with torch.inference_mode():
            _add_stage(
                "Predictor: Single (EfficientNetV2-S, TTA=False)",
                _time_callable(lambda: pred_light_notta.predict(sample_img, include_gradcam=False), warmup, runs),
                ckpt_source,
            )
            _add_stage(
                "Predictor: Single (EfficientNetV2-S, TTA=True)",
                _time_callable(lambda: pred_light_tta.predict(sample_img, include_gradcam=False), warmup, runs),
                f"{ckpt_source}, 2x flip",
            )
    else:
        lat_eff = _read_json(stage2_dir / "latency_b_effnet.json") or {}
        m_eff = lat_eff.get("models", {}).get("efficientnet_v2_s", {})
        if m_eff:
            _add_stage(
                "Predictor: Single (EfficientNetV2-S, TTA=False)",
                {
                    "median_ms": _safe_float(m_eff.get("median_ms")),
                    "p10_ms": _safe_float(m_eff.get("p10_ms")),
                    "p90_ms": _safe_float(m_eff.get("p90_ms")),
                    "p90_p10_ratio": _safe_float(m_eff.get("p90_p10_ratio")),
                    "sample_count": _safe_int(m_eff.get("sample_count")),
                },
                "Stage-2 cached JSON",
            )

    if not skip_model_bench and ens_exist:
        abs_ens = [str(Path(p) if Path(p).is_absolute() else _REPO_ROOT / p) for p in ens_ckpts]
        pred_ens_notta = PlantDiseasePredictor(
            config_path=base_config_path,
            checkpoint_paths=abs_ens,
            device_str="cpu",
            tta=False,
            settings=settings,
        )
        pred_ens_tta = PlantDiseasePredictor(
            config_path=base_config_path,
            checkpoint_paths=abs_ens,
            device_str="cpu",
            tta=True,
            settings=settings,
        )
        with torch.inference_mode():
            _add_stage(
                "Predictor: 3-Model Ensemble (TTA=False)",
                _time_callable(lambda: pred_ens_notta.predict(sample_img, include_gradcam=False), warmup, runs),
                ckpt_source,
            )
            _add_stage(
                "Predictor: 3-Model Ensemble (TTA=True)",
                _time_callable(lambda: pred_ens_tta.predict(sample_img, include_gradcam=False), warmup, runs),
                f"{ckpt_source}, 2x flip",
            )

        # Grad-CAM requires autograd (do NOT enter torch.inference_mode)
        gradcam_runs = max(3, min(runs, 10))
        gradcam_warmup = max(1, min(warmup, 3))
        _add_stage(
            "Grad-CAM (Primary Backbone)",
            _time_callable(lambda: pred_ens_notta.generate_gradcam_with_heatmap(sample_img), gradcam_warmup, gradcam_runs),
            f"arch={pred_ens_notta.architectures[0]}",
        )
    else:
        lat_ens = _read_json(stage2_dir / "latency_b_ensemble.json") or {}
        m_ens = lat_ens.get("models", {}).get("ensemble", {})
        if m_ens:
            _add_stage(
                "Predictor: 3-Model Ensemble (TTA=False)",
                {
                    "median_ms": _safe_float(m_ens.get("median_ms")),
                    "p10_ms": _safe_float(m_ens.get("p10_ms")),
                    "p90_ms": _safe_float(m_ens.get("p90_ms")),
                    "p90_p10_ratio": _safe_float(m_ens.get("p90_p10_ratio")),
                    "sample_count": _safe_int(m_ens.get("sample_count")),
                },
                "Stage-2 cached JSON",
            )

    _add_stage(
        "Severity Proxy (HSV/ExG + Grad-CAM)",
        _time_callable(
            lambda: estimate_severity(
                sample_img,
                predicted_class="Tomato___Early_blight",
                healthy=False,
                status="confident",
                gradcam_heatmap=dummy_heatmap,
            ),
            warmup=max(2, warmup),
            runs=max(10, runs),
        ),
        "Heuristic proxy",
    )
    _add_stage(
        "Advisory Engine (IPM Lookup)",
        _time_callable(
            lambda: get_advisory(
                predicted_class="Tomato___Early_blight",
                healthy=False,
                status="confident",
                severity_tier="moderate",
            ),
            warmup=max(2, warmup),
            runs=max(10, runs),
        ),
        "Warm YAML cache",
    )

    if not skip_model_bench and ens_exist:
        pipeline = DiagnosisPipeline(pred_ens_notta, settings=settings)
        _add_stage(
            "End-to-End Pipeline (Ensemble, no Grad-CAM)",
            _time_callable(lambda: pipeline.run(sample_img, include_gradcam=False), max(1, min(warmup, 3)), max(3, min(runs, 10))),
            "All 5 stages",
        )
        _add_stage(
            "End-to-End Pipeline (Ensemble + Grad-CAM)",
            _time_callable(lambda: pipeline.run(sample_img, include_gradcam=True), max(1, min(warmup, 2)), max(3, min(runs, 8))),
            "All 5 stages + CAM",
        )

    return {
        "environment": {
            "device": "cpu",
            "cpu_name": get_cpu_name(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "checkpoint_source": ckpt_source,
        },
        "stages": stages,
    }


# ---------------------------------------------------------------------------
# 300-DPI Figure Generators
# ---------------------------------------------------------------------------


def _reliability_bins(probs: np.ndarray, targets: np.ndarray, num_bins: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == targets)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    xs: List[float] = []
    ys: List[float] = []
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == num_bins - 1 else conf < hi)
        if np.sum(mask) > 0:
            xs.append(float(np.mean(conf[mask])))
            ys.append(float(np.mean(correct[mask])))
    return np.asarray(xs), np.asarray(ys)


def plot_reliability_v1_vs_v2(
    v1_records: Dict[str, Dict[str, Any]],
    v2_records: Dict[str, Dict[str, Any]],
    out_path: Path,
) -> Path:
    """Plots 300-DPI v1 vs. v2 reliability / calibration comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Left panel: Reliability diagram if probs arrays exist, else ECE before vs. after comparison
    plotted_curve = False
    series_specs = [
        (v1_records["ensemble"], "Regime B v1 Uncal", "#8c564b", "--", "uncal_probs"),
        (v1_records["ensemble"], "Regime B v1 Calibrated", "#1f77b4", "-", "cal_probs"),
        (v2_records["ensemble"], "Regime B v2 Uncal", "#ff7f0e", "--", "uncal_probs"),
        (v2_records["ensemble"], "Regime B v2 Calibrated", "#2ca02c", "-", "cal_probs"),
    ]
    for rec, lbl, color, ls, arr_key in series_specs:
        pa = rec.get("plot_arrays", {})
        probs = pa.get(arr_key)
        targets = pa.get("targets")
        if isinstance(probs, np.ndarray) and isinstance(targets, np.ndarray) and len(probs) == len(targets):
            xs, ys = _reliability_bins(probs, targets, num_bins=15)
            if len(xs) > 0:
                ece_key = "ece_after_test" if arr_key == "cal_probs" else "ece_before_test"
                ece_val = rec.get("calibration", {}).get(ece_key)
                lbl_full = f"{lbl} (ECE={ece_val:.3f})" if ece_val is not None else lbl
                ax_left.plot(xs, ys, marker="o", ms=4.5, lw=1.8, linestyle=ls, color=color, label=lbl_full)
                plotted_curve = True

    if plotted_curve:
        ax_left.plot([0, 1], [0, 1], "k:", lw=1.2, label="Perfect Calibration")
        ax_left.set_xlabel("Confidence (Max Softmax Probability)", fontsize=10)
        ax_left.set_ylabel("Empirical Accuracy (field_test)", fontsize=10)
        ax_left.set_title("Reliability Diagram on field_test", fontsize=11, fontweight="bold")
        ax_left.set_xlim(0.0, 1.0)
        ax_left.set_ylim(0.0, 1.02)
        ax_left.grid(True, linestyle=":", alpha=0.5)
        ax_left.legend(loc="upper left", fontsize=8.5, frameon=True)
    else:
        # Clean ECE & NLL bar fallback when raw .npy probabilities are absent
        groups = []
        ece_before = []
        ece_after = []
        for rec, tag in ((v1_records["ensemble"], "v1 Ensemble"), (v2_records["ensemble"], "v2 Ensemble"),
                         (v1_records["efficientnet_v2_s"], "v1 EffNet"), (v2_records["efficientnet_v2_s"], "v2 EffNet")):
            cb = rec.get("calibration", {})
            eb = cb.get("ece_before_test") or rec["sets"]["field_test"].get("ece")
            ea = cb.get("ece_after_test")
            if eb is not None or ea is not None:
                groups.append(tag)
                ece_before.append((eb or 0.0) * 100.0)
                ece_after.append((ea if ea is not None else (eb or 0.0)) * 100.0)
        if groups:
            x = np.arange(len(groups))
            w = 0.35
            ax_left.bar(x - w / 2, ece_before, width=w, color="#d62728", alpha=0.85, label="Before Temp Scaling")
            ax_left.bar(x + w / 2, ece_after, width=w, color="#1f77b4", alpha=0.9, label="After Temp Scaling")
            ax_left.set_xticks(x)
            ax_left.set_xticklabels(groups, fontsize=9)
            ax_left.set_ylabel("ECE (%) on field_test (lower is better)", fontsize=10)
            ax_left.set_title("Calibration Error (ECE): v1 vs. v2", fontsize=11, fontweight="bold")
            ax_left.grid(True, axis="y", linestyle=":", alpha=0.5)
            ax_left.legend(fontsize=8.5)
        else:
            ax_left.text(0.5, 0.5, "No calibration data available", ha="center", va="center")
            ax_left.set_axis_off()

    # Right panel: Risk-Coverage Curve comparison (v1 vs v2) or OOD AUROC bar fallback
    rc_plotted = False
    for rec, lbl, color in (
        (v1_records["ensemble"], "Regime B v1 Ensemble", "#1f77b4"),
        (v2_records["ensemble"], "Regime B v2 Ensemble", "#2ca02c"),
    ):
        rc = rec.get("calibration", {}).get("risk_coverage_curve", [])
        if isinstance(rc, list) and rc:
            covs = [r["actual_coverage"] * 100.0 for r in rc]
            accs = [r["accuracy"] * 100.0 for r in rc]
            ax_right.plot(covs, accs, marker="o", lw=2.0, color=color, label=lbl)
            if "accuracy_ci_95" in rc[0]:
                lo = [r["accuracy_ci_95"][0] * 100.0 for r in rc]
                hi = [r["accuracy_ci_95"][1] * 100.0 for r in rc]
                ax_right.fill_between(covs, lo, hi, color=color, alpha=0.15)
            rc_plotted = True

    if rc_plotted:
        ax_right.set_xlabel("Known field_test Coverage (%)", fontsize=10)
        ax_right.set_ylabel("Accepted Accuracy (%)", fontsize=10)
        ax_right.set_title("Selective Accuracy-Coverage (v1 vs. v2)", fontsize=11, fontweight="bold")
        ax_right.grid(True, linestyle=":", alpha=0.5)
        ax_right.legend(loc="lower left", fontsize=8.5, frameon=True)
    else:
        # Plot AUROC comparison if risk-coverage curve absent
        labels_r = []
        msp_vals = []
        en_vals = []
        for rec, tag in ((v1_records["ensemble"], "v1 Ensemble"), (v2_records["ensemble"], "v2 Ensemble")):
            msp = rec["ood"].get("msp_auroc")
            en = rec["ood"].get("energy_auroc")
            if msp is not None or en is not None:
                labels_r.append(tag)
                msp_vals.append((msp or 0.0) * 100.0)
                en_vals.append((en or 0.0) * 100.0)
        if labels_r:
            x = np.arange(len(labels_r))
            w = 0.35
            ax_right.bar(x - w / 2, msp_vals, width=w, color="#1f77b4", label="MSP AUROC (%)")
            ax_right.bar(x + w / 2, en_vals, width=w, color="#2ca02c", label="Energy OOD AUROC (%)")
            ax_right.set_xticks(x)
            ax_right.set_xticklabels(labels_r, fontsize=9)
            ax_right.set_ylim(0, 105)
            ax_right.set_title("Known vs. Unknown OOD AUROC", fontsize=11, fontweight="bold")
            ax_right.grid(True, axis="y", linestyle=":", alpha=0.5)
            ax_right.legend(fontsize=8.5)
        else:
            ax_right.text(0.5, 0.5, "No selective risk curve available", ha="center", va="center")
            ax_right.set_axis_off()

    fig.suptitle("Calibration & Selective Prediction: Regime B v1 vs. v2", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_lab_vs_field_generalization(
    stage1: Dict[str, Dict[str, Any]],
    v1_records: Dict[str, Dict[str, Any]],
    v2_records: Dict[str, Dict[str, Any]],
    out_path: Path,
) -> Path:
    """Plots 300-DPI Lab vs. Field generalization comparison across Stage-I, v1, and v2."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_lab, ax_field) = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)

    archs = list(BACKBONE_ORDER)
    x = np.arange(len(archs))
    width = 0.25

    def _vals(regime: str, split_key: str) -> Tuple[List[float], List[float], List[float]]:
        vals: List[float] = []
        lo_err: List[float] = []
        hi_err: List[float] = []
        for a in archs:
            if regime == "stage1":
                v = stage1.get(a, {}).get("lab_top1" if split_key == "lab" else "field_top1")
                vals.append((v or 0.0) * 100.0)
                lo_err.append(0.0)
                hi_err.append(0.0)
            else:
                recs = v1_records if regime == "v1" else v2_records
                s_name = "pv_clean_test" if split_key == "lab" else "field_test"
                entry = recs[a]["sets"].get(s_name, {})
                v = entry.get("top1_all")
                pct = (v or 0.0) * 100.0
                vals.append(pct)
                c_lo = entry.get("ci95_low")
                c_hi = entry.get("ci95_high")
                if v is not None and c_lo is not None and c_hi is not None:
                    lo_err.append(max(0.0, pct - c_lo * 100.0))
                    hi_err.append(max(0.0, c_hi * 100.0 - pct))
                else:
                    lo_err.append(0.0)
                    hi_err.append(0.0)
        return vals, lo_err, hi_err

    colors = {"stage1": "#9467bd", "v1": "#1f77b4", "v2": "#2ca02c"}
    labels = {
        "stage1": "Stage-I (PV-only)",
        "v1": "Regime B v1 (Mixed)",
        "v2": "Regime B v2 (EMA+CutMix+PhoneAug)",
    }

    for ax, split_key, title in (
        (ax_lab, "lab", "Lab Benchmark (PlantVillage / pv_clean_test)"),
        (ax_field, "field", "Field Generalization (PlantDoc / field_test)"),
    ):
        for offset, reg in ((-width, "stage1"), (0.0, "v1"), (width, "v2")):
            vals, lo, hi = _vals(reg, split_key)
            has_err = any(e > 0 for e in lo) or any(e > 0 for e in hi)
            yerr = [lo, hi] if has_err else None
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=colors[reg],
                alpha=0.9,
                label=labels[reg],
                yerr=yerr,
                capsize=3 if has_err else 0,
            )
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_height() + 1.2,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_ARCH[a] for a in archs], fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 112)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax_lab.set_ylabel("Top-1 Accuracy (%)", fontsize=10)
    ax_field.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.suptitle("Laboratory vs. Real-World Field Generalization Across Training Regimes", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_field_test_error_and_crop_breakdown(
    diagnostics: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Plots 300-DPI per-crop Macro-F1 and top confused pairs on field_test."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_crop, ax_pairs) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    per_crop = diagnostics.get("per_crop", [])
    metric_type = diagnostics.get("metric_type", "Macro-F1")
    source_lbl = diagnostics.get("source_label", "field_test")

    if per_crop:
        ordered = sorted(per_crop, key=lambda r: r["macro_f1"])
        crops = [f"{r['crop']} (n={r['support']})" for r in ordered]
        scores = [r["macro_f1"] * 100.0 for r in ordered]
        bar_cols = ["#d62728" if s < 60.0 else ("#ff7f0e" if s < 75.0 else "#2ca02c") for s in scores]
        y_pos = np.arange(len(crops))
        ax_crop.barh(y_pos, scores, color=bar_cols, alpha=0.9)
        ax_crop.set_yticks(y_pos)
        ax_crop.set_yticklabels(crops, fontsize=8.5)
        ax_crop.set_xlim(0, 108)
        ax_crop.set_xlabel(f"Per-Crop {metric_type} (%)", fontsize=10)
        ax_crop.set_title(f"Per-Crop {metric_type} on field_test", fontsize=10.5, fontweight="bold")
        ax_crop.grid(True, axis="x", linestyle=":", alpha=0.5)
        for y, val in zip(y_pos, scores):
            ax_crop.text(val + 1.0, y, f"{val:.1f}%", va="center", fontsize=7.8)
    else:
        ax_crop.text(0.5, 0.5, "No per-crop field_test data available", ha="center", va="center")
        ax_crop.set_axis_off()

    top_pairs = diagnostics.get("top_pairs", [])[:10]
    if top_pairs:
        ordered_p = list(reversed(top_pairs))
        pair_labels = [
            f"{p['true_class'].replace('___', ': ')}\n-> {p['pred_class'].replace('___', ': ')}"
            for p in ordered_p
        ]
        counts = [int(p.get("count", 0)) for p in ordered_p]
        y_p = np.arange(len(pair_labels))
        ax_pairs.barh(y_p, counts, color="#1f77b4", alpha=0.88)
        ax_pairs.set_yticks(y_p)
        ax_pairs.set_yticklabels(pair_labels, fontsize=7.5)
        ax_pairs.set_xlabel("Misclassification Count", fontsize=10)
        ax_pairs.set_title("Top Confused Class Pairs (field_test)", fontsize=10.5, fontweight="bold")
        ax_pairs.grid(True, axis="x", linestyle=":", alpha=0.5)
        max_c = max(counts) if counts else 1
        ax_pairs.set_xlim(0, max_c * 1.22 + 1)
        for y, p_item in zip(y_p, ordered_p):
            cnt = int(p_item.get("count", 0))
            share = _safe_float(p_item.get("share_pct"))
            txt = f"{cnt} ({share:.1f}%)" if share is not None else f"{cnt}"
            ax_pairs.text(cnt + max(0.2, max_c * 0.02), y, txt, va="center", fontsize=7.8)
    else:
        ax_pairs.text(0.5, 0.5, "No confusion pairs available", ha="center", va="center")
        ax_pairs.set_axis_off()

    fig.suptitle(f"Field Error Diagnostics & Crop Breakdown ({source_lbl})", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Markdown & LaTeX Report Renderers
# ---------------------------------------------------------------------------


def _table2_rows(
    v1_records: Dict[str, Dict[str, Any]],
    v2_records: Dict[str, Dict[str, Any]],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for recs in (v1_records, v2_records):
        for arch in BACKBONE_ORDER:
            rec = recs[arch]
            pv = rec["sets"]["pv_clean_test"]
            fv = rec["sets"]["field_val"]
            ft = rec["sets"]["field_test"]
            op = rec["sets"]["other_pool"]
            ood = rec["ood"]
            cal = rec["calibration"]

            ft_ece = cal.get("ece_after_test") if cal.get("ece_after_test") is not None else ft.get("ece")
            ft_brier = ft.get("brier_calibrated") if ft.get("brier_calibrated") is not None else ft.get("brier")
            rows.append({
                "model": rec["label"],
                "pv_acc": _fmt_pct(pv.get("top1_all")),
                "pv_f1": _fmt_num(pv.get("macro_f1"), 3),
                "fv_acc": _fmt_pct(fv.get("top1_all")),
                "fv_f1": _fmt_num(fv.get("macro_f1"), 3),
                "fv_ece": _fmt_num(fv.get("ece_calibrated") or fv.get("ece"), 3),
                "ft_acc": _fmt_pct(ft.get("top1_all")),
                "ft_f1": _fmt_num(ft.get("macro_f1"), 3),
                "ft_ece": _fmt_num(ft_ece, 3),
                "ft_brier": _fmt_num(ft_brier, 3),
                "op_conf90": _fmt_pct(op.get("share_confidence_ge_0.9")),
                "msp_auroc": _fmt_num(ood.get("msp_auroc"), 3),
                "energy_auroc": _fmt_num(ood.get("energy_auroc"), 3),
                "fpr95": _fmt_pct(ood.get("fpr95")),
            })
    return rows


def _ablation_table_rows(
    v2_ablations: Dict[str, Dict[str, Any]],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for key, default_label, _ in V2_ABLATION_SPECS:
        rec = v2_ablations.get(key) or _empty_model_record("Regime B v2 Ablation", key, default_label)
        pv = rec["sets"]["pv_clean_test"]
        fv = rec["sets"]["field_val"]
        ft = rec["sets"]["field_test"]
        op = rec["sets"]["other_pool"]
        ood = rec["ood"]
        cal = rec["calibration"]

        ft_ece_raw = ft.get("ece") if ft.get("ece") is not None else cal.get("ece_before_test")
        ft_brier = ft.get("brier_calibrated") if ft.get("brier_calibrated") is not None else ft.get("brier")
        rows.append({
            "key": key,
            "variant": rec["label"],
            "pv_acc": _fmt_pct(pv.get("top1_all")),
            "fv_acc": _fmt_pct(fv.get("top1_all")),
            "ft_acc": _fmt_pct(ft.get("top1_all")),
            "ft_f1": _fmt_num(ft.get("macro_f1"), 3),
            "ft_ece_raw": _fmt_num(ft_ece_raw, 3),
            "ft_ece_cal": _fmt_num(cal.get("ece_after_test"), 3),
            "temp": _fmt_num(cal.get("temperature"), 3),
            "ft_brier": _fmt_num(ft_brier, 3),
            "op_conf90": _fmt_pct(op.get("share_confidence_ge_0.9")),
            "msp_auroc": _fmt_num(ood.get("msp_auroc"), 3),
            "fpr95": _fmt_pct(ood.get("fpr95")),
        })
    return rows


def render_markdown_report(
    ingest_audit: Dict[str, Any],
    stage1: Dict[str, Dict[str, Any]],
    v1_records: Dict[str, Dict[str, Any]],
    v2_records: Dict[str, Dict[str, Any]],
    v2_ablations: Dict[str, Dict[str, Any]],
    latency_report: Dict[str, Any],
    diagnostics: Dict[str, Any],
    figure_paths: List[Path],
    config_smoke_report: Optional[Dict[str, Any]] = None,
) -> str:
    """Renders results/paper_pack/PAPER_NUMBERS.md."""
    lines: List[str] = [
        "# AgriScan Paper Pack Metrics",
        "",
        "Generated automatically by `scripts/build_paper_pack.py`.",
        "",
        "## Table 1: Zero-Leakage PlantWild v2 Ingestion Audit",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Images Scanned | {_fmt_int(_safe_int(ingest_audit.get('total_scanned')))} |",
        f"| Mapped to 38 Canonical Classes | {_fmt_int(_safe_int(ingest_audit.get('mapped')))} |",
        f"| Unmapped / Skipped | {_fmt_int(_safe_int(ingest_audit.get('skipped_unmapped')))} |",
        f"| Corrupt / Unreadable | {_fmt_int(_safe_int(ingest_audit.get('corrupt_or_unreadable')))} |",
        f"| Exact SHA-256 Duplicates Dropped | {_fmt_int(_safe_int(ingest_audit.get('dropped_exact')))} |",
        f"| pHash Eval-Leakage Blocked (d <= {ingest_audit.get('phash_threshold', 8)}) | {_fmt_int(_safe_int(ingest_audit.get('dropped_phash_eval_leakage')))} |",
        f"| pHash Train Duplicates Dropped | {_fmt_int(_safe_int(ingest_audit.get('dropped_phash_train_dup')))} |",
        f"| Net Added to `field_train` | {_fmt_int(_safe_int(ingest_audit.get('added_to_field_train')))} |",
        "",
        "## Table 2: Single-Backbone vs. Ensemble Benchmark (`pv_clean_test`, `field_val`, `field_test`, `other_pool`)",
        "",
        "| Model | `pv_clean` Acc | `pv_clean` F1 | `field_val` Acc | `field_val` F1 | `field_val` ECE | `field_test` Acc | `field_test` F1 | `field_test` ECE | `field_test` Brier | `other` >=0.9 | MSP AUROC | Energy AUROC | FPR@95 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in _table2_rows(v1_records, v2_records):
        lines.append(
            f"| {r['model']} | {r['pv_acc']} | {r['pv_f1']} | {r['fv_acc']} | {r['fv_f1']} | {r['fv_ece']} | "
            f"{r['ft_acc']} | {r['ft_f1']} | {r['ft_ece']} | {r['ft_brier']} | {r['op_conf90']} | "
            f"{r['msp_auroc']} | {r['energy_auroc']} | {r['fpr95']} |"
        )

    lines.extend([
        "",
        "### Stage-I Baseline Reference (Lab PV-only vs. Zero-Shot PlantDoc)",
        "",
        "| Backbone | Lab Top-1 | Lab Macro-F1 | PlantDoc Zero-Shot Top-1 | PlantDoc Zero-Shot Macro-F1 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for arch in BACKBONE_ORDER:
        s1 = stage1.get(arch, {})
        lines.append(
            f"| {DISPLAY_ARCH[arch]} | {_fmt_pct(s1.get('lab_top1'))} | {_fmt_num(s1.get('lab_macro_f1'), 3)} | "
            f"{_fmt_pct(s1.get('field_top1'))} | {_fmt_num(s1.get('field_macro_f1'), 3)} |"
        )

    lines.extend([
        "",
        "## Table 3: Regime-B v2 Ablations, Lightweight Model & TTA Comparison",
        "",
        "| Variant | `pv_clean` Acc | `field_val` Acc | `field_test` Acc | `field_test` F1 | Raw ECE | Cal. ECE | Temp ($T$) | Brier | `other` >=0.9 | MSP AUROC | FPR@95 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in _ablation_table_rows(v2_ablations):
        lines.append(
            f"| {r['variant']} | {r['pv_acc']} | {r['fv_acc']} | {r['ft_acc']} | {r['ft_f1']} | "
            f"{r['ft_ece_raw']} | {r['ft_ece_cal']} | {r['temp']} | {r['ft_brier']} | "
            f"{r['op_conf90']} | {r['msp_auroc']} | {r['fpr95']} |"
        )

    light_rec = v2_ablations.get("light_efficientnet_b0", {})
    light_cal = light_rec.get("calibration", {})
    if light_cal.get("temperature") is not None:
        ops = light_cal.get("operating_points", {})
        yj = ops.get("youden_j") or {}
        k90 = ops.get("keep_90_known") or {}
        lines.extend([
            "",
            "### Lightweight Calibration Summary (`b_v2_light`)",
            "",
            f"- **Temperature ($T$)**: `{_fmt_num(light_cal.get('temperature'), 4)}` | "
            f"**`field_test` ECE**: `{_fmt_num(light_cal.get('ece_before_test'), 4)} -> {_fmt_num(light_cal.get('ece_after_test'), 4)}` | "
            f"**`field_test` NLL**: `{_fmt_num(light_cal.get('nll_before_test'), 4)} -> {_fmt_num(light_cal.get('nll_after_test'), 4)}`",
            f"- **Operating Points (`field_test`)**: Youden-$J$ (`tau={_fmt_num(_safe_float(yj.get('threshold')), 4)}`): "
            f"acc `{_fmt_pct(_safe_float(yj.get('test_accepted_accuracy')))}` at `{_fmt_pct(_safe_float(yj.get('test_known_coverage')))}` coverage "
            f"(unknown rej `{_fmt_pct(_safe_float(yj.get('test_unknown_rejection')))}`) | "
            f"Keep-90% (`tau={_fmt_num(_safe_float(k90.get('threshold')), 4)}`): "
            f"acc `{_fmt_pct(_safe_float(k90.get('test_accepted_accuracy')))}` at `{_fmt_pct(_safe_float(k90.get('test_known_coverage')))}` coverage",
        ])

    env = latency_report.get("environment", {})
    lines.extend([
        "",
        "## Table 4: Per-Stage CPU Latency Breakdown",
        "",
        f"- **CPU**: {env.get('cpu_name', 'Unknown')} | **Threads**: {env.get('torch_num_threads', '--')} | "
        f"**PyTorch**: {env.get('torch_version', '--')} | **Checkpoints**: {env.get('checkpoint_source', '--')}",
        "",
        "| Pipeline Stage | Median (ms) | p10 (ms) | p90 (ms) | p90/p10 | N | Notes |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for st in latency_report.get("stages", []):
        lines.append(
            f"| {st['stage']} | {_fmt_num(_safe_float(st.get('median_ms')), 2)} | "
            f"{_fmt_num(_safe_float(st.get('p10_ms')), 2)} | {_fmt_num(_safe_float(st.get('p90_ms')), 2)} | "
            f"{_fmt_num(_safe_float(st.get('p90_p10_ratio')), 2)} | {_fmt_int(_safe_int(st.get('sample_count')))} | "
            f"{st.get('notes', '')} |"
        )

    lines.extend([
        "",
        f"## Field Error Diagnostics ({diagnostics.get('source_label', '--')})",
        "",
        f"- **Metric**: {diagnostics.get('metric_type', 'Macro-F1')} | **Samples**: {_fmt_int(_safe_int(diagnostics.get('total_samples')))} | **Errors**: {_fmt_int(_safe_int(diagnostics.get('total_errors')))}",
        "",
        "### Top Confused Pairs (`field_test`)",
        "",
        "| Rank | True Class | Predicted Class | Count | Error Share |",
        "| ---: | :--- | :--- | ---: | ---: |",
    ])
    for idx, pair in enumerate(diagnostics.get("top_pairs", [])[:10], start=1):
        share = _safe_float(pair.get("share_pct"))
        share_str = f"{share:.2f}%" if share is not None else "--"
        lines.append(
            f"| {idx} | `{pair.get('true_class', '')}` | `{pair.get('pred_class', '')}` | "
            f"{pair.get('count', 0)} | {share_str} |"
        )

    lines.extend(["", "## Generated 300-DPI Figures", ""])
    for fp in figure_paths:
        lines.append(f"- `{_rel_repo_path(fp)}`")

    if config_smoke_report is not None:
        lines.extend([
            "",
            "## Deployment Config & CPU Pipeline Smoke Check",
            "",
            f"- **Written Config**: `{config_smoke_report.get('config_path', '--')}`",
            f"- **v2 Checkpoints Found Locally**: `{config_smoke_report.get('v2_checkpoints_found', False)}`",
            f"- **Smoke Check Status**: `{config_smoke_report.get('smoke_status', '--')}` "
            f"(pred=`{config_smoke_report.get('predicted_class', '--')}`, "
            f"status=`{config_smoke_report.get('diagnosis_status', '--')}`, "
            f"total_ms=`{_fmt_num(_safe_float(config_smoke_report.get('total_ms')), 2)}`)",
        ])

    return "\n".join(lines) + "\n"


def render_latex_tables(
    ingest_audit: Dict[str, Any],
    v1_records: Dict[str, Dict[str, Any]],
    v2_records: Dict[str, Dict[str, Any]],
    v2_ablations: Dict[str, Dict[str, Any]],
    latency_report: Dict[str, Any],
) -> str:
    """Renders publication-ready LaTeX tables using booktabs into results/paper_pack/tables.tex."""
    t1_rows = [
        ("Total Images Scanned", _fmt_int(_safe_int(ingest_audit.get("total_scanned")))),
        ("Mapped to 38 Canonical Classes", _fmt_int(_safe_int(ingest_audit.get("mapped")))),
        ("Unmapped / Out-of-Scope Skipped", _fmt_int(_safe_int(ingest_audit.get("skipped_unmapped")))),
        ("Corrupt / Unreadable", _fmt_int(_safe_int(ingest_audit.get("corrupt_or_unreadable")))),
        ("Exact SHA-256 Duplicates Dropped", _fmt_int(_safe_int(ingest_audit.get("dropped_exact")))),
        (
            f"pHash Eval-Leakage Blocked ($d_H \\le {ingest_audit.get('phash_threshold', 8)}$)",
            _fmt_int(_safe_int(ingest_audit.get("dropped_phash_eval_leakage"))),
        ),
        ("pHash Train Duplicates Dropped", _fmt_int(_safe_int(ingest_audit.get("dropped_phash_train_dup")))),
        ("Net Images Appended to \\texttt{field\\_train}", _fmt_int(_safe_int(ingest_audit.get("added_to_field_train")))),
    ]

    tex: List[str] = [
        "% Auto-generated by scripts/build_paper_pack.py (requires \\usepackage{booktabs,graphicx})",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Zero-leakage PlantWild v2 ingestion and perceptual-hash deduplication audit.}",
        "\\label{tab:plantwild_audit}",
        "\\begin{tabular}{lr}",
        "\\toprule",
        "Audit Step & Count \\\\",
        "\\midrule",
    ]
    for label, val in t1_rows:
        tex.append(f"{label} & {val} \\\\")
    tex.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Single-backbone vs.\\ ensemble performance across \\texttt{pv\\_clean\\_test}, \\texttt{field\\_val}, \\texttt{field\\_test}, and \\texttt{other\\_pool} OOD rejection.}",
        "\\label{tab:main_benchmark}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{\\texttt{pv\\_clean\\_test}} & \\multicolumn{3}{c}{\\texttt{field\\_val}} & \\multicolumn{4}{c}{\\texttt{field\\_test}} & \\multicolumn{4}{c}{\\texttt{other\\_pool} (OOD)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-14}",
        "Model & Top-1 & F1 & Top-1 & F1 & ECE & Top-1 & F1 & ECE & Brier & $\\ge 0.9$ & MSP & Energy & FPR@95 \\\\",
        "\\midrule",
    ])
    t2_rows = _table2_rows(v1_records, v2_records)
    for idx, r in enumerate(t2_rows):
        if idx == len(BACKBONE_ORDER):
            tex.append("\\midrule")
        cells = [
            _tex_escape(r["model"]),
            _tex_escape(r["pv_acc"]),
            _tex_escape(r["pv_f1"]),
            _tex_escape(r["fv_acc"]),
            _tex_escape(r["fv_f1"]),
            _tex_escape(r["fv_ece"]),
            _tex_escape(r["ft_acc"]),
            _tex_escape(r["ft_f1"]),
            _tex_escape(r["ft_ece"]),
            _tex_escape(r["ft_brier"]),
            _tex_escape(r["op_conf90"]),
            _tex_escape(r["msp_auroc"]),
            _tex_escape(r["energy_auroc"]),
            _tex_escape(r["fpr95"]),
        ]
        tex.append(" & ".join(cells) + " \\\\")
    tex.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Regime-B v2 ablations, lightweight \\texttt{EfficientNet-B0} baseline (with post-hoc calibration), and 2$\\times$ horizontal-flip TTA comparison.}",
        "\\label{tab:v2_ablations}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrrrr}",
        "\\toprule",
        " & \\texttt{pv\\_clean} & \\texttt{field\\_val} & \\multicolumn{6}{c}{\\texttt{field\\_test}} & \\multicolumn{3}{c}{\\texttt{other\\_pool} (OOD)} \\\\",
        "\\cmidrule(lr){4-9}\\cmidrule(lr){10-12}",
        "Variant & Top-1 & Top-1 & Top-1 & F1 & Raw ECE & Cal.\\ ECE & $T$ & Brier & $\\ge 0.9$ & MSP & FPR@95 \\\\",
        "\\midrule",
    ])
    abl_rows = _ablation_table_rows(v2_ablations)
    for r in abl_rows:
        if r["key"] == "ensemble_notta":
            tex.append("\\midrule")
        cells = [
            _tex_escape(r["variant"]),
            _tex_escape(r["pv_acc"]),
            _tex_escape(r["fv_acc"]),
            _tex_escape(r["ft_acc"]),
            _tex_escape(r["ft_f1"]),
            _tex_escape(r["ft_ece_raw"]),
            _tex_escape(r["ft_ece_cal"]),
            _tex_escape(r["temp"]),
            _tex_escape(r["ft_brier"]),
            _tex_escape(r["op_conf90"]),
            _tex_escape(r["msp_auroc"]),
            _tex_escape(r["fpr95"]),
        ]
        tex.append(" & ".join(cells) + " \\\\")
    tex.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Per-stage CPU latency breakdown ({_tex_escape(str(latency_report.get('environment', {}).get('cpu_name', 'CPU')))}, threads={latency_report.get('environment', {}).get('torch_num_threads', 4)}).}}",
        "\\label{tab:cpu_latency}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Pipeline Stage & Median (ms) & p10 (ms) & p90 (ms) & p90/p10 \\\\",
        "\\midrule",
    ])
    for st in latency_report.get("stages", []):
        tex.append(
            f"{_tex_escape(st['stage'])} & "
            f"{_fmt_num(_safe_float(st.get('median_ms')), 2)} & "
            f"{_fmt_num(_safe_float(st.get('p10_ms')), 2)} & "
            f"{_fmt_num(_safe_float(st.get('p90_ms')), 2)} & "
            f"{_fmt_num(_safe_float(st.get('p90_p10_ratio')), 2)} \\\\"
        )
    tex.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    return "\n".join(tex)


# ---------------------------------------------------------------------------
# Config Update & DiagnosisPipeline CPU Smoke Check
# ---------------------------------------------------------------------------


def update_v2_config_and_smoke_check(
    base_config_path: Path,
    config_out_path: Path,
    runs_dir: Path,
    v2_records: Dict[str, Dict[str, Any]],
    override_checkpoints: Optional[List[str]] = None,
    override_light: Optional[str] = None,
) -> Dict[str, Any]:
    """Writes an updated v2 AppSettings YAML and runs a CPU smoke check on DiagnosisPipeline."""
    raw_cfg = load_raw_yaml_config(base_config_path)
    ens_ckpts, light_ckpts, ckpt_src = _resolve_local_checkpoints(
        runs_dir=runs_dir,
        base_config_path=base_config_path,
        override_ensemble=override_checkpoints,
        override_light=override_light,
    )
    v2_found = ckpt_src == "Regime B v2"

    raw_cfg.update(_V2_INFERENCE)
    raw_cfg["checkpoints"] = ens_ckpts
    raw_cfg["light_checkpoints"] = light_ckpts

    ens_cal = v2_records["ensemble"].get("calibration", {})
    eff_cal = v2_records["efficientnet_v2_s"].get("calibration", {})

    if ens_cal.get("weights"):
        weights = [float(w) for w in ens_cal["weights"]]
        if len(weights) == len(ens_ckpts):
            raw_cfg["weights"] = weights

    if ens_cal.get("temperature") is not None:
        raw_cfg["default_temperature"] = float(ens_cal["temperature"])
    ens_ops = ens_cal.get("operating_points", {})
    if isinstance(ens_ops, dict):
        yj = _safe_float((ens_ops.get("youden_j") or {}).get("threshold"))
        k90 = _safe_float((ens_ops.get("keep_90_known") or {}).get("threshold"))
        if yj is not None:
            raw_cfg["default_confident_threshold"] = yj
            raw_cfg["default_threshold"] = yj
        if k90 is not None:
            raw_cfg["default_uncertain_threshold"] = k90

    if eff_cal.get("temperature") is not None:
        raw_cfg["light_default_temperature"] = float(eff_cal["temperature"])
    eff_ops = eff_cal.get("operating_points", {})
    if isinstance(eff_ops, dict):
        yj_l = _safe_float((eff_ops.get("youden_j") or {}).get("threshold"))
        k90_l = _safe_float((eff_ops.get("keep_90_known") or {}).get("threshold"))
        if yj_l is not None:
            raw_cfg["light_default_confident_threshold"] = yj_l
        if k90_l is not None:
            raw_cfg["light_default_uncertain_threshold"] = k90_l

    # Point calibration paths to discovered v2 calibration files if present
    ens_cal_file = ens_cal.get("source_file")
    if ens_cal_file and Path(ens_cal_file).is_file():
        raw_cfg["calibration_path"] = _rel_repo_path(Path(ens_cal_file))
    eff_cal_file = eff_cal.get("source_file")
    if eff_cal_file and Path(eff_cal_file).is_file():
        raw_cfg["light_calibration_path"] = _rel_repo_path(Path(eff_cal_file))

    config_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw_cfg, f, sort_keys=False)

    settings = load_settings(config_out_path, apply_env_overrides=False)
    abs_ens = [str(Path(p) if Path(p).is_absolute() else _REPO_ROOT / p) for p in settings.active_checkpoints]
    if not all(Path(p).is_file() for p in abs_ens):
        return {
            "config_path": _rel_repo_path(config_out_path),
            "v2_checkpoints_found": v2_found,
            "smoke_status": "skipped_missing_checkpoints",
            "predicted_class": None,
            "diagnosis_status": None,
            "total_ms": None,
        }

    predictor = PlantDiseasePredictor(
        config_path=config_out_path,
        checkpoint_paths=abs_ens,
        device_str="cpu",
        settings=settings,
    )
    pipeline = DiagnosisPipeline(predictor, settings=settings)
    res = pipeline.run(_make_sample_leaf_image(), include_gradcam=True)
    payload = res.payload
    assert payload.get("is_plant") is True
    assert payload.get("status") in ("confident", "uncertain", "not_recognised")
    assert payload.get("severity") is not None
    assert payload.get("advisory") is not None
    assert str(payload.get("gradcam_image") or "").startswith("data:image/png;base64,")

    return {
        "config_path": _rel_repo_path(config_out_path),
        "v2_checkpoints_found": v2_found,
        "smoke_status": "passed",
        "predicted_class": payload.get("predicted_class"),
        "diagnosis_status": payload.get("status"),
        "total_ms": res.timings.total_ms,
    }


# ---------------------------------------------------------------------------
# Orchestrator & CLI
# ---------------------------------------------------------------------------


def build_paper_pack(
    stage1_dir: Path,
    stage2_dir: Path,
    stage3_dir: Path,
    runs_dir: Path,
    out_dir: Path,
    ingest_summary_path: Optional[Path] = None,
    threads: int = 4,
    latency_warmup: int = 5,
    latency_runs: int = 20,
    skip_latency_bench: bool = False,
    checkpoints: Optional[List[str]] = None,
    light_checkpoint: Optional[str] = None,
    update_config: bool = False,
    base_config_path: Path = _REPO_ROOT / "app" / "config.yaml",
    config_out_path: Path = _REPO_ROOT / "app" / "config.v2.yaml",
) -> Dict[str, Any]:
    """Runs the complete Paper Pack aggregation, benchmarking, plotting, and optional config check."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    ingest_audit = load_ingest_audit(ingest_summary_path, stage3_dir)
    stage1 = load_stage1_metrics(stage1_dir)
    v1_records = load_v1_regime_b(stage2_dir)
    v2_records = load_v2_regime_b(stage3_dir, runs_dir)
    v2_ablations = load_v2_ablations(stage3_dir, runs_dir, v2_records)

    latency_report = benchmark_pipeline_cpu_latency(
        base_config_path=base_config_path,
        stage2_dir=stage2_dir,
        runs_dir=runs_dir,
        threads=threads,
        warmup=latency_warmup,
        runs=latency_runs,
        skip_model_bench=skip_latency_bench,
        override_checkpoints=checkpoints,
        override_light_checkpoint=light_checkpoint,
    )

    diagnostics = extract_field_test_diagnostics(v2_records, v1_records, stage2_dir, stage3_dir)

    fig1 = plot_reliability_v1_vs_v2(v1_records, v2_records, figures_dir / "reliability_v1_vs_v2.png")
    fig2 = plot_lab_vs_field_generalization(stage1, v1_records, v2_records, figures_dir / "lab_vs_field_generalization.png")
    fig3 = plot_field_test_error_and_crop_breakdown(diagnostics, figures_dir / "field_test_error_and_crop_breakdown.png")
    figure_paths = [fig1, fig2, fig3]

    config_smoke_report: Optional[Dict[str, Any]] = None
    if update_config:
        config_smoke_report = update_v2_config_and_smoke_check(
            base_config_path=base_config_path,
            config_out_path=config_out_path,
            runs_dir=runs_dir,
            v2_records=v2_records,
            override_checkpoints=checkpoints,
            override_light=light_checkpoint,
        )

    md_text = render_markdown_report(
        ingest_audit=ingest_audit,
        stage1=stage1,
        v1_records=v1_records,
        v2_records=v2_records,
        v2_ablations=v2_ablations,
        latency_report=latency_report,
        diagnostics=diagnostics,
        figure_paths=figure_paths,
        config_smoke_report=config_smoke_report,
    )
    tex_text = render_latex_tables(
        ingest_audit=ingest_audit,
        v1_records=v1_records,
        v2_records=v2_records,
        v2_ablations=v2_ablations,
        latency_report=latency_report,
    )

    md_path = out_dir / "PAPER_NUMBERS.md"
    tex_path = out_dir / "tables.tex"
    lat_path = out_dir / "latency_cpu_breakdown.json"
    summary_path = out_dir / "paper_pack_summary.json"

    md_path.write_text(md_text, encoding="utf-8")
    tex_path.write_text(tex_text, encoding="utf-8")
    lat_path.write_text(json.dumps(latency_report, indent=2), encoding="utf-8")

    # Strip non-serializable numpy arrays before dumping summary JSON
    def _clean_records(recs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        cleaned: Dict[str, Any] = {}
        for k, v in recs.items():
            c_v = {kk: vv for kk, vv in v.items() if kk != "plot_arrays"}
            cleaned[k] = c_v
        return cleaned

    summary_payload = {
        "ingest_audit": ingest_audit,
        "stage1": stage1,
        "v1": _clean_records(v1_records),
        "v2": _clean_records(v2_records),
        "v2_ablations": _clean_records(v2_ablations),
        "latency": latency_report,
        "diagnostics": diagnostics,
        "figures": [str(p) for p in figure_paths],
        "config_smoke": config_smoke_report,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")

    logger.info("Paper pack written to %s", out_dir)
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build AgriScan paper tables, figures, CPU latency, and v2 config.")
    parser.add_argument("--stage1-dir", type=str, default="results/stage1")
    parser.add_argument("--stage2-dir", type=str, default="results/stage2")
    parser.add_argument("--stage3-dir", type=str, default="results/stage3")
    parser.add_argument("--runs-dir", type=str, default="runs")
    parser.add_argument("--out-dir", type=str, default="results/paper_pack")
    parser.add_argument("--ingest-summary", type=str, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--latency-warmup", type=int, default=5)
    parser.add_argument("--latency-runs", type=int, default=20)
    parser.add_argument("--skip-latency-bench", action="store_true")
    parser.add_argument("--checkpoints", nargs="+", default=None)
    parser.add_argument("--light-checkpoint", type=str, default=None)
    parser.add_argument("--update-config", action="store_true")
    parser.add_argument("--base-config", type=str, default="app/config.yaml")
    parser.add_argument("--config-out", type=str, default="app/config.v2.yaml")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    build_paper_pack(
        stage1_dir=Path(args.stage1_dir),
        stage2_dir=Path(args.stage2_dir),
        stage3_dir=Path(args.stage3_dir),
        runs_dir=Path(args.runs_dir),
        out_dir=Path(args.out_dir),
        ingest_summary_path=Path(args.ingest_summary) if args.ingest_summary else None,
        threads=args.threads,
        latency_warmup=args.latency_warmup,
        latency_runs=args.latency_runs,
        skip_latency_bench=args.skip_latency_bench,
        checkpoints=args.checkpoints,
        light_checkpoint=args.light_checkpoint,
        update_config=args.update_config,
        base_config_path=Path(args.base_config),
        config_out_path=Path(args.config_out),
    )


if __name__ == "__main__":
    main()
