#!/usr/bin/env python3
"""
Offline Stage-III OOD Detection, 2x-TTA, and Crop-Conditioning Ablation Suite.

Compares logit-space, ensemble-disagreement, and feature-space OOD detectors on
`field_test` (ID, N=1,574) vs. `other_pool` (near-OOD, N=10,970) using pre-extracted
`logits_*.npy` and `features_*.npy` artifacts with strict zero-leakage reference fitting
on `eval_train_ref` (`train`) and `field_val` only.

Also evaluates:
  - 2x Horizontal-Flip TTA (`eval/` vs. `eval_tta/`)
  - Crop-Conditioned Inference & Hierarchical Crop-Sum Guardrail (`field_test`)

Saves full JSON report to `results/stage3/ood_ablation_report.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.special import softmax
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.labels import parse_label  # noqa: E402
from ml.analysis.calibrate import (  # noqa: E402
    apply_temperature,
    combine_member_arrays,
    combine_member_probs,
    compute_ece,
    compute_energy_score,
    probs_to_logits,
    split_other_pool_by_group,
)
from ml.evaluate import _resolve_classifier_linear_layer  # noqa: E402
from ml.src.datasets import load_unified_class_to_idx  # noqa: E402
from ml.src.model_zoo import load_checkpoint_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_ood_ablation")

DEFAULT_RUN_DIRS: Tuple[str, ...] = (
    "runs/b_v2_resnet50/20261201_135846",
    "runs/b_v2_efficientnet_v2_s/20261201_131239",
    "runs/b_v2_vit_b_16/20261201_142739",
)
DEFAULT_MODEL_NAMES: Tuple[str, ...] = ("resnet50", "efficientnet_v2_s", "vit_b_16")
DEFAULT_SIMPLEX_WEIGHTS: Tuple[float, ...] = (
    0.23103831256354718,
    0.3035288108202008,
    0.46543287661625204,
)
DEFAULT_TEMPERATURE: float = 0.8220114681818518
DEFAULT_CONFIDENT_THRESHOLD: float = 0.7857890243832505
DEFAULT_UNCERTAIN_THRESHOLD: float = 0.43254680336411044
DEFAULT_REPORT_PATH: str = "results/stage3/ood_ablation_report.json"


# ---------------------------------------------------------------------------
# Core Scoring & Metric Primitives (tested directly on synthetic arrays)
# ---------------------------------------------------------------------------


def compute_calibrated_ensemble_probs(
    member_logits: Sequence[np.ndarray],
    weights: Sequence[float],
    temperature: float,
) -> np.ndarray:
    """Computes Stage-III calibrated ensemble probabilities matching calibrate.py & predictor.py."""
    member_probs = [softmax(np.asarray(z, dtype=np.float64), axis=1) for z in member_logits]
    mix_probs = combine_member_probs(member_probs, weights=list(weights))
    ens_logits = probs_to_logits(mix_probs)
    return apply_temperature(ens_logits, float(temperature))


def compute_msp_scores(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Maximum softmax probability at temperature `T` (higher = ID)."""
    t_val = max(1e-5, float(temperature))
    probs = softmax(np.asarray(logits, dtype=np.float64) / t_val, axis=1)
    return np.max(probs, axis=1)


def compute_max_logit_scores(logits: np.ndarray) -> np.ndarray:
    """Maximum raw logit per sample (higher = ID)."""
    return np.max(np.asarray(logits, dtype=np.float64), axis=1)


def compute_neg_entropy_scores(probs: np.ndarray) -> np.ndarray:
    """Negative predictive entropy sum(p * log(p)) (higher = lower entropy = ID)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return np.sum(p * np.log(p), axis=1)


def compute_neg_jsd_scores(
    member_probs: Sequence[np.ndarray],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Negative Jensen-Shannon Divergence across member probability distributions:
      -JSD = sum_m w_m * sum_c p_mc log(p_mc) - sum_c p_bar_c log(p_bar_c) <= 0.
    Higher (closer to 0) indicates lower inter-model disagreement (more ID).
    """
    m = len(member_probs)
    if m == 0:
        raise ValueError("member_probs must be non-empty.")
    if weights is None:
        w = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)

    p_mix = np.zeros_like(member_probs[0], dtype=np.float64)
    weighted_neg_ent = np.zeros(member_probs[0].shape[0], dtype=np.float64)
    for weight, p in zip(w, member_probs):
        p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
        p_mix += weight * p_c
        weighted_neg_ent += weight * np.sum(p_c * np.log(p_c), axis=1)

    p_mix = np.clip(p_mix, 1e-12, 1.0)
    mix_neg_ent = np.sum(p_mix * np.log(p_mix), axis=1)
    # JSD = H(p_mix) - sum_m w_m H(p_m) = (-mix_neg_ent) - (-weighted_neg_ent)
    # Therefore -JSD = mix_neg_ent - weighted_neg_ent <= 0
    return mix_neg_ent - weighted_neg_ent


def zscore_fit_transform(
    val_scores: np.ndarray,
    *eval_arrays: np.ndarray,
) -> Tuple[np.ndarray, ...]:
    """Fits mean/std strictly on `val_scores` and returns z-scored arrays."""
    v = np.asarray(val_scores, dtype=np.float64)
    mu = float(np.mean(v))
    sd = max(1e-8, float(np.std(v)))
    return tuple((np.asarray(arr, dtype=np.float64) - mu) / sd for arr in eval_arrays)


def compute_react_logits(
    features: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    clip_threshold: float,
) -> np.ndarray:
    """Applies upper activation clipping `min(h, c)` (ReAct) before the linear head."""
    clipped = np.minimum(np.asarray(features, dtype=np.float32), np.float32(clip_threshold))
    return (clipped @ weight.T + bias).astype(np.float64)


def compute_cosine_knn_scores(
    train_features: np.ndarray,
    eval_features: np.ndarray,
    k: int = 10,
    chunk_size: int = 1024,
) -> np.ndarray:
    """
    Sun et al. (ICML 2022) Deep Nearest Neighbors: k-th largest cosine similarity
    against L2-normalized reference training features (higher = ID).
    """
    tr = np.asarray(train_features, dtype=np.float32)
    ev = np.asarray(eval_features, dtype=np.float32)
    tr_norm = tr / np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-12)
    ev_norm = ev / np.maximum(np.linalg.norm(ev, axis=1, keepdims=True), 1e-12)

    k_eff = max(1, min(int(k), tr_norm.shape[0]))
    out = np.empty(ev_norm.shape[0], dtype=np.float64)
    tr_t = tr_norm.T

    for start in range(0, ev_norm.shape[0], chunk_size):
        end = min(ev_norm.shape[0], start + chunk_size)
        sims = ev_norm[start:end] @ tr_t
        # Partition to find the k_eff-th largest cosine similarity per row
        kth = np.partition(sims, sims.shape[1] - k_eff, axis=1)[:, sims.shape[1] - k_eff]
        out[start:end] = kth.astype(np.float64)
    return out


def fit_vim_parameters(
    train_features: np.ndarray,
    train_logits: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    principal_dim: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Fits ViM (Wang et al., CVPR 2022) origin offset, residual subspace, and alpha
    strictly on training features and logits.
    """
    tr_f = np.asarray(train_features, dtype=np.float64)
    tr_z = np.asarray(train_logits, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)

    dim = tr_f.shape[1]
    if principal_dim is None:
        principal_dim = min(1000, max(1, dim // 2))
    principal_dim = max(1, min(dim - 1, int(principal_dim)))

    u = -np.linalg.pinv(w) @ b
    centered = tr_f - u[None, :]
    cov = (centered.T @ centered) / max(1, centered.shape[0])
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh returns ascending eigenvalues; largest principal_dim are at the end
    order = np.argsort(eigvals)[::-1]
    eigvecs_desc = eigvecs[:, order]
    v_null = eigvecs_desc[:, principal_dim:]  # (D, D - principal_dim)

    res_norm_tr = np.linalg.norm(centered @ v_null, axis=1)
    max_logit_tr = np.max(tr_z, axis=1)
    alpha = float(np.sum(max_logit_tr) / max(1e-12, float(np.sum(res_norm_tr))))

    return {
        "u": u,
        "v_null": v_null,
        "alpha": alpha,
        "principal_dim": principal_dim,
    }


def compute_vim_scores(
    features: np.ndarray,
    logits: np.ndarray,
    vim_params: Mapping[str, Any],
) -> np.ndarray:
    """
    Computes ViM ID score = 1 - P(virtual_logit) in [0, 1] (higher = ID).
    """
    centered = np.asarray(features, dtype=np.float64) - vim_params["u"][None, :]
    res_norm = np.linalg.norm(centered @ vim_params["v_null"], axis=1)
    v_logit = float(vim_params["alpha"]) * res_norm
    z = np.asarray(logits, dtype=np.float64)
    aug_logits = np.concatenate([z, v_logit[:, None]], axis=1)
    aug_probs = softmax(aug_logits, axis=1)
    return (1.0 - aug_probs[:, -1]).astype(np.float64)


def fit_rmd_parameters(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    num_classes: int,
) -> Dict[str, Any]:
    """
    Fits Relative Mahalanobis Distance (Ren et al., 2021) class means, background mean,
    and Ledoit-Wolf shrinkage precision matrices strictly on training data.
    """
    tr_f = np.asarray(train_features, dtype=np.float64)
    y = np.asarray(train_labels, dtype=np.int64)
    dim = tr_f.shape[1]

    mu_0 = np.mean(tr_f, axis=0)
    centered_0 = tr_f - mu_0[None, :]
    lw_0 = LedoitWolf(assume_centered=True).fit(centered_0)
    prec_0 = np.linalg.pinv(lw_0.covariance_)

    class_means = np.zeros((num_classes, dim), dtype=np.float64)
    valid_mask = (y >= 0) & (y < num_classes)
    centered_cls_list: List[np.ndarray] = []
    present_classes: List[int] = []

    for c in range(num_classes):
        mask = valid_mask & (y == c)
        if np.any(mask):
            mu_c = np.mean(tr_f[mask], axis=0)
            class_means[c] = mu_c
            centered_cls_list.append(tr_f[mask] - mu_c[None, :])
            present_classes.append(c)
        else:
            class_means[c] = mu_0

    centered_cls = np.concatenate(centered_cls_list, axis=0) if centered_cls_list else centered_0
    lw_cls = LedoitWolf(assume_centered=True).fit(centered_cls)
    prec_cls = np.linalg.pinv(lw_cls.covariance_)

    return {
        "mu_0": mu_0,
        "prec_0": prec_0,
        "class_means": class_means,
        "prec_cls": prec_cls,
        "present_classes": present_classes,
    }


def compute_rmd_scores(
    features: np.ndarray,
    rmd_params: Mapping[str, Any],
    chunk_size: int = 1024,
) -> np.ndarray:
    """
    Computes -RMD(x) = MD_0(x) - min_c MD_c(x) (higher = closer to specific ID class = ID).
    """
    x = np.asarray(features, dtype=np.float64)
    mu_0 = rmd_params["mu_0"]
    prec_0 = rmd_params["prec_0"]
    class_means = rmd_params["class_means"][rmd_params["present_classes"]]
    prec_cls = rmd_params["prec_cls"]

    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        xb = x[start:end]

        d0 = xb - mu_0[None, :]
        md0 = np.sum((d0 @ prec_0) * d0, axis=1)

        # (B, C_present, D) -> compute MD_c cleanly without huge 3D intermediates
        # Using quadratic expansion: x^T P x - 2 x^T P mu_c + mu_c^T P mu_c
        xp = xb @ prec_cls  # (B, D)
        x_quad = np.sum(xp * xb, axis=1)[:, None]  # (B, 1)
        mu_quad = np.sum((class_means @ prec_cls) * class_means, axis=1)[None, :]  # (1, C)
        cross = xp @ class_means.T  # (B, C)
        md_all = np.maximum(0.0, x_quad - 2.0 * cross + mu_quad)
        md_min = np.min(md_all, axis=1)
        out[start:end] = md0 - md_min
    return out


def compute_ood_metrics(
    id_scores_known: np.ndarray,
    id_scores_unknown: np.ndarray,
    val_scores_known: Optional[np.ndarray] = None,
    val_scores_unknown: Optional[np.ndarray] = None,
    unknown_test_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes threshold-free AUROC, AUPR (OOD as positive), FPR@95% TPR, and Youden-J
    on `field_test` (known=1) vs `other_pool` (unknown=0), plus optional zero-leakage
    validation-tuned Youden-J when `(field_val, unknown_val, unknown_test)` are provided.
    """
    sk = np.asarray(id_scores_known, dtype=np.float64)
    su = np.asarray(id_scores_unknown, dtype=np.float64)
    if len(sk) == 0 or len(su) == 0:
        raise ValueError("Both known and unknown score arrays must be non-empty.")

    y_id = np.concatenate([np.ones(len(sk), dtype=np.int64), np.zeros(len(su), dtype=np.int64)])
    scores = np.concatenate([sk, su])

    auroc = float(roc_auc_score(y_id, scores))
    aupr_ood = float(average_precision_score(1 - y_id, -scores))

    fpr, tpr, thresholds = roc_curve(y_id, scores)
    idxs_95 = np.where(tpr >= 0.95)[0]
    fpr95 = float(fpr[idxs_95[0]]) if len(idxs_95) > 0 else float(fpr[-1])

    j_vals = tpr - fpr
    best_idx = int(np.argmax(j_vals))
    result: Dict[str, Any] = {
        "n_known": int(len(sk)),
        "n_unknown": int(len(su)),
        "auroc": auroc,
        "aupr_ood": aupr_ood,
        "fpr95": fpr95,
        "youden_j": {
            "j": float(j_vals[best_idx]),
            "threshold": float(thresholds[best_idx]),
            "known_tpr": float(tpr[best_idx]),
            "unknown_rejection": float(1.0 - fpr[best_idx]),
        },
    }

    if (
        val_scores_known is not None
        and val_scores_unknown is not None
        and unknown_test_scores is not None
    ):
        vk = np.asarray(val_scores_known, dtype=np.float64)
        vu = np.asarray(val_scores_unknown, dtype=np.float64)
        ut = np.asarray(unknown_test_scores, dtype=np.float64)
        y_val = np.concatenate([np.ones(len(vk), dtype=np.int64), np.zeros(len(vu), dtype=np.int64)])
        s_val = np.concatenate([vk, vu])
        v_fpr, v_tpr, v_th = roc_curve(y_val, s_val)
        v_best = int(np.argmax(v_tpr - v_fpr))
        th_val = float(v_th[v_best])

        test_tpr = float(np.mean(sk >= th_val))
        test_unk_rej = float(np.mean(ut < th_val))
        test_fpr = 1.0 - test_unk_rej
        result["val_tuned_youden_j"] = {
            "threshold": th_val,
            "val_j": float(v_tpr[v_best] - v_fpr[v_best]),
            "test_known_tpr": test_tpr,
            "test_unknown_rejection": test_unk_rej,
            "test_j": float(test_tpr - test_fpr),
            "n_unknown_val": int(len(vu)),
            "n_unknown_test": int(len(ut)),
        }

    return result


def evaluate_crop_conditioning_and_guardrail(
    calibrated_probs: np.ndarray,
    true_indices: np.ndarray,
    idx_to_class: Mapping[int, str],
    confident_threshold: float = DEFAULT_CONFIDENT_THRESHOLD,
    uncertain_threshold: float = DEFAULT_UNCERTAIN_THRESHOLD,
    crop_margin_threshold: float = 0.25,
) -> Dict[str, Any]:
    """
    Evaluates Auto-detect vs. Crop-conditioned accuracy and production hierarchical
    crop-sum ambiguity guardrail (`argmax_k P(Crop_k) != top1_crop` or `margin < 0.25`)
    matching `app/predictor.py`.
    """
    probs = np.asarray(calibrated_probs, dtype=np.float64)
    targets = np.asarray(true_indices, dtype=np.int64)
    n_samples, n_classes = probs.shape
    class_crops = [parse_label(idx_to_class[i])[0] for i in range(n_classes)]
    true_crops = [class_crops[int(t)] for t in targets]
    all_crops = sorted(set(class_crops))

    # (i) Auto-detect
    auto_preds = np.argmax(probs, axis=1)
    auto_confs = np.max(probs, axis=1)
    auto_top1 = float(np.mean(auto_preds == targets))
    present_labels = np.sort(np.unique(targets))
    auto_macro_f1 = float(
        f1_score(targets, auto_preds, labels=present_labels, average="macro", zero_division=0)
    )

    cross_crop_indices: List[int] = []
    same_crop_err_count = 0
    for i in range(n_samples):
        if int(auto_preds[i]) != int(targets[i]):
            if class_crops[int(auto_preds[i])] != true_crops[i]:
                cross_crop_indices.append(i)
            else:
                same_crop_err_count += 1

    # (ii) Crop-conditioned (mask logits/probs to true crop)
    # Since softmax(log(p) + mask) equals renormalizing p on the masked classes:
    cond_probs = np.zeros_like(probs)
    for crop_name in all_crops:
        c_mask = np.array([c == crop_name for c in class_crops], dtype=bool)
        row_mask = np.array([tc == crop_name for tc in true_crops], dtype=bool)
        if not np.any(row_mask):
            continue
        sub = probs[row_mask][:, c_mask]
        sums = np.sum(sub, axis=1, keepdims=True)
        # Safe uniform fallback if numerical underflow hits 0
        cond_probs[np.ix_(row_mask, c_mask)] = np.where(
            sums > 0.0, sub / np.maximum(sums, 1e-12), 1.0 / max(1, int(np.sum(c_mask)))
        )

    cond_preds = np.argmax(cond_probs, axis=1)
    cond_top1 = float(np.mean(cond_preds == targets))
    cond_macro_f1 = float(
        f1_score(targets, cond_preds, labels=present_labels, average="macro", zero_division=0)
    )
    cond_cross_crop_errors = sum(
        1 for i in range(n_samples) if class_crops[int(cond_preds[i])] != true_crops[i]
    )

    # (iii) Production hierarchical crop-sum ambiguity guardrail
    crop_to_col_indices: Dict[str, np.ndarray] = {
        crop_name: np.array([i for i, c in enumerate(class_crops) if c == crop_name], dtype=np.int64)
        for crop_name in all_crops
    }
    crop_sum_mat = np.column_stack(
        [np.sum(probs[:, crop_to_col_indices[c]], axis=1) for c in all_crops]
    )
    sorted_crop_sums = np.sort(crop_sum_mat, axis=1)
    top_sum_idx = np.argmax(crop_sum_mat, axis=1)
    crop_margins = sorted_crop_sums[:, -1] - sorted_crop_sums[:, -2]

    all_rule_flagged = 0
    prod_guardrail_flagged = 0
    cross_crop_rule_flagged = 0
    cross_crop_prod_flagged = 0
    cross_crop_not_recognised = 0
    cross_crop_uncertain = 0
    cross_crop_confident = 0
    cross_crop_recovered_by_true_crop = 0

    for i in range(n_samples):
        top1_crop = class_crops[int(auto_preds[i])]
        top_sum_crop = all_crops[int(top_sum_idx[i])]
        margin = float(crop_margins[i])
        conf = float(auto_confs[i])
        status_active = conf >= uncertain_threshold
        raw_ambig = (top_sum_crop != top1_crop) or (margin < crop_margin_threshold)
        prod_ambig = status_active and raw_ambig

        if raw_ambig:
            all_rule_flagged += 1
        if prod_ambig:
            prod_guardrail_flagged += 1

        if i in cross_crop_indices:
            if conf >= confident_threshold:
                cross_crop_confident += 1
            elif conf >= uncertain_threshold:
                cross_crop_uncertain += 1
            else:
                cross_crop_not_recognised += 1
            if raw_ambig:
                cross_crop_rule_flagged += 1
            if prod_ambig:
                cross_crop_prod_flagged += 1
            if int(cond_preds[i]) == int(targets[i]):
                cross_crop_recovered_by_true_crop += 1

    return {
        "n_samples": int(n_samples),
        "auto_detect": {
            "top1_accuracy": auto_top1,
            "macro_f1": auto_macro_f1,
            "total_errors": int(np.sum(auto_preds != targets)),
            "cross_crop_error_count": len(cross_crop_indices),
            "same_crop_error_count": same_crop_err_count,
        },
        "crop_conditioned": {
            "top1_accuracy": cond_top1,
            "macro_f1": cond_macro_f1,
            "top1_uplift": float(cond_top1 - auto_top1),
            "macro_f1_uplift": float(cond_macro_f1 - auto_macro_f1),
            "total_errors": int(np.sum(cond_preds != targets)),
            "cross_crop_error_count": cond_cross_crop_errors,
            "cross_crop_errors_recovered_to_correct_class": cross_crop_recovered_by_true_crop,
        },
        "guardrail_on_field_test": {
            "crop_margin_threshold": float(crop_margin_threshold),
            "uncertain_threshold": float(uncertain_threshold),
            "confident_threshold": float(confident_threshold),
            "all_samples_flagged_by_crop_sum_rule": all_rule_flagged,
            "all_samples_flagged_by_prod_guardrail": prod_guardrail_flagged,
            "cross_crop_errors_total": len(cross_crop_indices),
            "cross_crop_errors_flagged_by_crop_sum_rule": cross_crop_rule_flagged,
            "cross_crop_errors_flagged_by_prod_guardrail": cross_crop_prod_flagged,
            "cross_crop_errors_status_breakdown": {
                "confident": cross_crop_confident,
                "uncertain": cross_crop_uncertain,
                "not_recognised": cross_crop_not_recognised,
            },
        },
    }


# ---------------------------------------------------------------------------
# Artifact Loading & Full Ablation Pipeline
# ---------------------------------------------------------------------------


def _load_csv_meta(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p_norm = r.get("path", "").strip().replace("\\", "/")
            rows.append({
                "path": p_norm,
                "true_idx": int(r.get("true_idx", -1)),
                "group_id": r.get("group_id", "").strip() or p_norm,
            })
    return rows


def _load_split_artifacts(
    eval_dirs: Sequence[Path],
    set_name: str,
    load_features: bool = False,
) -> Dict[str, Any]:
    """Loads logits, probs, CSV metadata, and optional float32 features across ensemble members."""
    logits_list: List[np.ndarray] = []
    probs_list: List[np.ndarray] = []
    features_list: List[np.ndarray] = []
    canonical_paths: Optional[List[str]] = None
    canonical_meta: List[Dict[str, Any]] = []

    for ed in eval_dirs:
        meta = _load_csv_meta(ed / f"predictions_{set_name}.csv")
        paths = [m["path"] for m in meta]
        if canonical_paths is None:
            canonical_paths = paths
            canonical_meta = meta
        elif paths != canonical_paths:
            raise AssertionError(f"Path alignment mismatch in {ed} for '{set_name}'.")

        logits = np.load(ed / f"logits_{set_name}.npy")
        probs = np.load(ed / f"probs_{set_name}.npy")
        if len(logits) != len(meta) or len(probs) != len(meta):
            raise ValueError(f"Row count mismatch in {ed} for '{set_name}'.")
        logits_list.append(logits.astype(np.float64))
        probs_list.append(probs.astype(np.float64))

        if load_features:
            feats = np.load(ed / f"features_{set_name}.npy").astype(np.float32)
            if len(feats) != len(meta):
                raise ValueError(f"Feature row count mismatch in {ed} for '{set_name}'.")
            features_list.append(feats)

    return {
        "logits": logits_list,
        "probs": probs_list,
        "features": features_list,
        "meta": canonical_meta,
        "targets": np.array([m["true_idx"] for m in canonical_meta], dtype=np.int64),
    }


def _extract_linear_heads(run_dirs: Sequence[Path]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Loads final linear classifier `(W, b)` in float32 from each run's `best.pth`."""
    heads: List[Tuple[np.ndarray, np.ndarray]] = []
    for run_dir in run_dirs:
        ckpt_path = run_dir / "best.pth"
        model, _, arch, _, _ = load_checkpoint_model(ckpt_path, device="cpu")
        linear = _resolve_classifier_linear_layer(model)
        w = linear.weight.detach().cpu().numpy().astype(np.float32)
        b = (
            linear.bias.detach().cpu().numpy().astype(np.float32)
            if linear.bias is not None
            else np.zeros(w.shape[0], dtype=np.float32)
        )
        logger.info("Extracted linear head for %s: W=%s, b=%s", arch, w.shape, b.shape)
        heads.append((w, b))
    return heads


def run_ood_ablation(
    run_dirs: Sequence[Path],
    model_names: Sequence[str] = DEFAULT_MODEL_NAMES,
    weights: Sequence[float] = DEFAULT_SIMPLEX_WEIGHTS,
    temperature: float = DEFAULT_TEMPERATURE,
    confident_threshold: float = DEFAULT_CONFIDENT_THRESHOLD,
    uncertain_threshold: float = DEFAULT_UNCERTAIN_THRESHOLD,
    unified_yaml_path: Optional[Path] = None,
    seed: int = 42,
    out_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs the complete Stage-III OOD, TTA, and crop-conditioning ablation suite."""
    eval_dirs = [rd / "eval" for rd in run_dirs]
    train_ref_dirs = [rd / "eval_train_ref" for rd in run_dirs]
    tta_dirs = [rd / "eval_tta" for rd in run_dirs]

    logger.info("Loading eval/, eval_train_ref/, and eval_tta/ artifacts...")
    train_data = _load_split_artifacts(train_ref_dirs, "train", load_features=True)
    val_data = _load_split_artifacts(eval_dirs, "field_val", load_features=True)
    test_data = _load_split_artifacts(eval_dirs, "field_test", load_features=True)
    other_data = _load_split_artifacts(eval_dirs, "other_pool", load_features=True)
    tta_test_data = _load_split_artifacts(tta_dirs, "field_test", load_features=False)
    tta_other_data = _load_split_artifacts(tta_dirs, "other_pool", load_features=False)

    heads = _extract_linear_heads(run_dirs)
    class_to_idx = (
        load_unified_class_to_idx(str(unified_yaml_path))
        if unified_yaml_path is not None
        else load_unified_class_to_idx()
    )
    idx_to_class = {int(v): str(k) for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    # Zero-leakage unknown_val / unknown_test split matching calibrate.py
    idx_arr = np.arange(len(other_data["meta"]))[:, None]
    u_val_idx_2d, u_test_idx_2d, _, _ = split_other_pool_by_group(
        idx_arr, other_data["meta"], seed=seed
    )
    u_val_idx = u_val_idx_2d[:, 0]
    u_test_idx = u_test_idx_2d[:, 0]

    # Precompute calibrated ensemble & member probs
    val_ens_cal_probs = compute_calibrated_ensemble_probs(val_data["logits"], weights, temperature)
    test_ens_cal_probs = compute_calibrated_ensemble_probs(test_data["logits"], weights, temperature)
    other_ens_cal_probs = compute_calibrated_ensemble_probs(
        other_data["logits"], weights, temperature
    )

    val_member_cal_probs = [
        softmax(z / temperature, axis=1) for z in val_data["logits"]
    ]
    test_member_cal_probs = [
        softmax(z / temperature, axis=1) for z in test_data["logits"]
    ]
    other_member_cal_probs = [
        softmax(z / temperature, axis=1) for z in other_data["logits"]
    ]

    val_ens_wlogits = combine_member_arrays(val_data["logits"], weights=list(weights))
    test_ens_wlogits = combine_member_arrays(test_data["logits"], weights=list(weights))
    other_ens_wlogits = combine_member_arrays(other_data["logits"], weights=list(weights))

    # Helper to evaluate a dict of {model_or_ensemble: (val_scores, test_scores, other_scores)}
    scorers_results: List[Dict[str, Any]] = []

    def _record_scorer(
        scorer_id: str,
        display_name: str,
        category: str,
        val_ens: np.ndarray,
        test_ens: np.ndarray,
        other_ens: np.ndarray,
        per_model_scores: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> None:
        ens_metrics = compute_ood_metrics(
            id_scores_known=test_ens,
            id_scores_unknown=other_ens,
            val_scores_known=val_ens,
            val_scores_unknown=other_ens[u_val_idx],
            unknown_test_scores=other_ens[u_test_idx],
        )
        per_model_dict: Dict[str, Any] = {}
        if per_model_scores is not None:
            for m_name, (m_val, m_test, m_other) in zip(model_names, per_model_scores):
                per_model_dict[m_name] = compute_ood_metrics(
                    id_scores_known=m_test,
                    id_scores_unknown=m_other,
                    val_scores_known=m_val,
                    val_scores_unknown=m_other[u_val_idx],
                    unknown_test_scores=m_other[u_test_idx],
                )
        scorers_results.append({
            "id": scorer_id,
            "name": display_name,
            "category": category,
            "ensemble": ens_metrics,
            "per_model": per_model_dict,
        })

    # (a) Calibrated MSP
    msp_val_ens = np.max(val_ens_cal_probs, axis=1)
    msp_test_ens = np.max(test_ens_cal_probs, axis=1)
    msp_other_ens = np.max(other_ens_cal_probs, axis=1)
    _record_scorer(
        "calibrated_msp",
        "Calibrated MSP (baseline)",
        "zero_cost_logit_prob",
        msp_val_ens,
        msp_test_ens,
        msp_other_ens,
        per_model_scores=[
            (
                compute_msp_scores(vz, temperature=temperature),
                compute_msp_scores(tz, temperature=temperature),
                compute_msp_scores(oz, temperature=temperature),
            )
            for vz, tz, oz in zip(val_data["logits"], test_data["logits"], other_data["logits"])
        ],
    )

    # (b1) MaxLogit (weighted sum of per-model max logits)
    ml_val_models = [compute_max_logit_scores(z) for z in val_data["logits"]]
    ml_test_models = [compute_max_logit_scores(z) for z in test_data["logits"]]
    ml_other_models = [compute_max_logit_scores(z) for z in other_data["logits"]]
    _record_scorer(
        "maxlogit_weighted_sum",
        "MaxLogit (weighted sum)",
        "zero_cost_logit_prob",
        combine_member_arrays(ml_val_models, weights=list(weights)),
        combine_member_arrays(ml_test_models, weights=list(weights)),
        combine_member_arrays(ml_other_models, weights=list(weights)),
        per_model_scores=list(zip(ml_val_models, ml_test_models, ml_other_models)),
    )

    # (b2) MaxLogit (max of weighted logits)
    _record_scorer(
        "maxlogit_of_weighted_logits",
        "MaxLogit (max weighted)",
        "zero_cost_logit_prob",
        compute_max_logit_scores(val_ens_wlogits),
        compute_max_logit_scores(test_ens_wlogits),
        compute_max_logit_scores(other_ens_wlogits),
        per_model_scores=list(zip(ml_val_models, ml_test_models, ml_other_models)),
    )

    # (c) Energy (T * logsumexp(logits / T))
    energy_val_ens = -compute_energy_score(val_ens_wlogits, temperature=temperature)
    energy_test_ens = -compute_energy_score(test_ens_wlogits, temperature=temperature)
    energy_other_ens = -compute_energy_score(other_ens_wlogits, temperature=temperature)
    _record_scorer(
        "energy",
        "Energy (T*logsumexp)",
        "zero_cost_logit_prob",
        energy_val_ens,
        energy_test_ens,
        energy_other_ens,
        per_model_scores=[
            (
                -compute_energy_score(vz, temperature=temperature),
                -compute_energy_score(tz, temperature=temperature),
                -compute_energy_score(oz, temperature=temperature),
            )
            for vz, tz, oz in zip(val_data["logits"], test_data["logits"], other_data["logits"])
        ],
    )

    # (d) Negative Predictive Entropy
    _record_scorer(
        "neg_entropy",
        "Negative Entropy",
        "zero_cost_logit_prob",
        compute_neg_entropy_scores(val_ens_cal_probs),
        compute_neg_entropy_scores(test_ens_cal_probs),
        compute_neg_entropy_scores(other_ens_cal_probs),
        per_model_scores=[
            (
                compute_neg_entropy_scores(vp),
                compute_neg_entropy_scores(tp),
                compute_neg_entropy_scores(op),
            )
            for vp, tp, op in zip(val_member_cal_probs, test_member_cal_probs, other_member_cal_probs)
        ],
    )

    # (e) Ensemble Disagreement (-JSD)
    njsd_val = compute_neg_jsd_scores(val_member_cal_probs, weights=weights)
    njsd_test = compute_neg_jsd_scores(test_member_cal_probs, weights=weights)
    njsd_other = compute_neg_jsd_scores(other_member_cal_probs, weights=weights)
    _record_scorer(
        "neg_jsd",
        "Neg. Disagreement (-JSD)",
        "zero_cost_disagreement",
        njsd_val,
        njsd_test,
        njsd_other,
        per_model_scores=None,
    )

    # (f) Simple zero-cost fusions (z-scored strictly on field_val)
    msp_z_val, msp_z_test, msp_z_other = zscore_fit_transform(
        msp_val_ens, msp_val_ens, msp_test_ens, msp_other_ens
    )
    en_z_val, en_z_test, en_z_other = zscore_fit_transform(
        energy_val_ens, energy_val_ens, energy_test_ens, energy_other_ens
    )
    jsd_z_val, jsd_z_test, jsd_z_other = zscore_fit_transform(
        njsd_val, njsd_val, njsd_test, njsd_other
    )
    _record_scorer(
        "fusion_z_msp_neg_jsd",
        "Fusion: z(MSP) + z(-JSD)",
        "zero_cost_fusion",
        msp_z_val + jsd_z_val,
        msp_z_test + jsd_z_test,
        msp_z_other + jsd_z_other,
        per_model_scores=None,
    )
    _record_scorer(
        "fusion_z_energy_neg_jsd",
        "Fusion: z(Energy) + z(-JSD)",
        "zero_cost_fusion",
        en_z_val + jsd_z_val,
        en_z_test + jsd_z_test,
        en_z_other + jsd_z_other,
        per_model_scores=None,
    )

    # Feature-space sanity check: verify feature @ W.T + b closely matches logits_field_val.npy
    head_sanity: Dict[str, float] = {}
    for m_name, f_val, z_val, (w, b) in zip(
        model_names, val_data["features"], val_data["logits"], heads
    ):
        reconstructed = (f_val @ w.T + b).astype(np.float64)
        head_sanity[m_name] = float(np.max(np.abs(reconstructed - z_val)))
    logger.info("Feature->Logit reconstruction max abs diff on field_val (fp16): %s", head_sanity)

    # (g) ReAct + Energy (p90 and p95 fitted strictly on features_train.npy)
    for pct in (90, 95):
        react_val_logits_list: List[np.ndarray] = []
        react_test_logits_list: List[np.ndarray] = []
        react_other_logits_list: List[np.ndarray] = []
        react_per_model: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for tr_f, vf, tf, of, (w, b) in zip(
            train_data["features"],
            val_data["features"],
            test_data["features"],
            other_data["features"],
            heads,
        ):
            clip_c = float(np.percentile(tr_f, pct))
            rv = compute_react_logits(vf, w, b, clip_c)
            rt = compute_react_logits(tf, w, b, clip_c)
            ro = compute_react_logits(of, w, b, clip_c)
            react_val_logits_list.append(rv)
            react_test_logits_list.append(rt)
            react_other_logits_list.append(ro)
            react_per_model.append((
                -compute_energy_score(rv, temperature=temperature),
                -compute_energy_score(rt, temperature=temperature),
                -compute_energy_score(ro, temperature=temperature),
            ))
        rv_ens = -compute_energy_score(
            combine_member_arrays(react_val_logits_list, weights=list(weights)),
            temperature=temperature,
        )
        rt_ens = -compute_energy_score(
            combine_member_arrays(react_test_logits_list, weights=list(weights)),
            temperature=temperature,
        )
        ro_ens = -compute_energy_score(
            combine_member_arrays(react_other_logits_list, weights=list(weights)),
            temperature=temperature,
        )
        _record_scorer(
            f"react_p{pct}_energy",
            f"ReAct (p{pct}) + Energy",
            "feature_space",
            rv_ens,
            rt_ens,
            ro_ens,
            per_model_scores=react_per_model,
        )

    # (h) Cosine kNN (k=10, L2-normalized against features_train.npy, ensemble average)
    logger.info("Evaluating Cosine kNN (k=10) across 3 backbones...")
    knn_per_model: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for m_name, tr_f, vf, tf, of in zip(
        model_names,
        train_data["features"],
        val_data["features"],
        test_data["features"],
        other_data["features"],
    ):
        logger.info("  Cosine kNN on %s (train=%s)...", m_name, tr_f.shape)
        kv = compute_cosine_knn_scores(tr_f, vf, k=10)
        kt = compute_cosine_knn_scores(tr_f, tf, k=10)
        ko = compute_cosine_knn_scores(tr_f, of, k=10)
        knn_per_model.append((kv, kt, ko))
    _record_scorer(
        "cosine_knn_k10",
        "Cosine kNN (k=10)",
        "feature_space",
        np.mean([x[0] for x in knn_per_model], axis=0),
        np.mean([x[1] for x in knn_per_model], axis=0),
        np.mean([x[2] for x in knn_per_model], axis=0),
        per_model_scores=knn_per_model,
    )

    # (i) ViM (Virtual-logit Matching, fitted strictly on features_train.npy & logits_train.npy)
    logger.info("Evaluating ViM across 3 backbones...")
    vim_per_model: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for m_name, tr_f, tr_z, vf, vz, tf, tz, of, oz, (w, b) in zip(
        model_names,
        train_data["features"],
        train_data["logits"],
        val_data["features"],
        val_data["logits"],
        test_data["features"],
        test_data["logits"],
        other_data["features"],
        other_data["logits"],
        heads,
    ):
        vim_p = fit_vim_parameters(tr_f, tr_z, w, b)
        logger.info("  ViM %s: D_p=%d, alpha=%.4f", m_name, vim_p["principal_dim"], vim_p["alpha"])
        vv = compute_vim_scores(vf, vz, vim_p)
        vt = compute_vim_scores(tf, tz, vim_p)
        vo = compute_vim_scores(of, oz, vim_p)
        vim_per_model.append((vv, vt, vo))
    _record_scorer(
        "vim",
        "ViM (Virtual-logit)",
        "feature_space",
        combine_member_arrays([x[0] for x in vim_per_model], weights=list(weights)),
        combine_member_arrays([x[1] for x in vim_per_model], weights=list(weights)),
        combine_member_arrays([x[2] for x in vim_per_model], weights=list(weights)),
        per_model_scores=vim_per_model,
    )

    # (j) Relative Mahalanobis Distance (RMD) with Ledoit-Wolf shrinkage on features_train.npy
    logger.info("Evaluating Relative Mahalanobis Distance (RMD) across 3 backbones...")
    rmd_per_model: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    rmd_per_model_z: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for m_name, tr_f, vf, tf, of in zip(
        model_names,
        train_data["features"],
        val_data["features"],
        test_data["features"],
        other_data["features"],
    ):
        logger.info("  Fitting Ledoit-Wolf RMD on %s...", m_name)
        rmd_p = fit_rmd_parameters(tr_f, train_data["targets"], num_classes=num_classes)
        rv = compute_rmd_scores(vf, rmd_p)
        rt = compute_rmd_scores(tf, rmd_p)
        ro = compute_rmd_scores(of, rmd_p)
        rmd_per_model.append((rv, rt, ro))
        # Z-score per model on field_val before ensembling so heterogeneous feature dims align
        rv_z, rt_z, ro_z = zscore_fit_transform(rv, rv, rt, ro)
        rmd_per_model_z.append((rv_z, rt_z, ro_z))
    _record_scorer(
        "rmd",
        "Relative Mahalanobis (RMD)",
        "feature_space",
        combine_member_arrays([x[0] for x in rmd_per_model_z], weights=list(weights)),
        combine_member_arrays([x[1] for x in rmd_per_model_z], weights=list(weights)),
        combine_member_arrays([x[2] for x in rmd_per_model_z], weights=list(weights)),
        per_model_scores=rmd_per_model,
    )

    # -----------------------------------------------------------------------
    # Extra Ablation 1: 2x Horizontal-Flip TTA (eval/ vs. eval_tta/)
    # -----------------------------------------------------------------------
    def _eval_tta_variant(
        test_logits_list: Sequence[np.ndarray],
        other_logits_list: Sequence[np.ndarray],
        test_targets: np.ndarray,
    ) -> Dict[str, Any]:
        cal_probs = compute_calibrated_ensemble_probs(test_logits_list, weights, temperature)
        other_cal_probs = compute_calibrated_ensemble_probs(other_logits_list, weights, temperature)
        preds = np.argmax(cal_probs, axis=1)
        present = np.sort(np.unique(test_targets))
        correct_mask = (preds == test_targets)

        uncal_probs = combine_member_probs(
            [softmax(z, axis=1) for z in test_logits_list], weights=list(weights)
        )
        ece_before = compute_ece(np.max(uncal_probs, axis=1), correct_mask)
        ece_after = compute_ece(np.max(cal_probs, axis=1), correct_mask)

        msp_metrics = compute_ood_metrics(
            id_scores_known=np.max(cal_probs, axis=1),
            id_scores_unknown=np.max(other_cal_probs, axis=1),
        )
        test_wl = combine_member_arrays(list(test_logits_list), weights=list(weights))
        other_wl = combine_member_arrays(list(other_logits_list), weights=list(weights))
        energy_metrics = compute_ood_metrics(
            id_scores_known=-compute_energy_score(test_wl, temperature=temperature),
            id_scores_unknown=-compute_energy_score(other_wl, temperature=temperature),
        )
        return {
            "n_field_test": int(len(test_targets)),
            "n_other_pool": int(len(other_cal_probs)),
            "field_test_top1": float(np.mean(correct_mask)),
            "field_test_macro_f1": float(
                f1_score(test_targets, preds, labels=present, average="macro", zero_division=0)
            ),
            "field_test_ece_uncalibrated": float(ece_before),
            "field_test_ece_calibrated": float(ece_after),
            "msp_auroc": msp_metrics["auroc"],
            "msp_fpr95": msp_metrics["fpr95"],
            "energy_auroc": energy_metrics["auroc"],
            "energy_fpr95": energy_metrics["fpr95"],
        }

    tta_no = _eval_tta_variant(test_data["logits"], other_data["logits"], test_data["targets"])
    tta_yes = _eval_tta_variant(
        tta_test_data["logits"], tta_other_data["logits"], tta_test_data["targets"]
    )
    tta_ablation = {
        "no_tta": tta_no,
        "tta_2x": tta_yes,
        "delta_tta_minus_notta": {
            "field_test_top1": float(tta_yes["field_test_top1"] - tta_no["field_test_top1"]),
            "field_test_macro_f1": float(
                tta_yes["field_test_macro_f1"] - tta_no["field_test_macro_f1"]
            ),
            "field_test_ece_calibrated": float(
                tta_yes["field_test_ece_calibrated"] - tta_no["field_test_ece_calibrated"]
            ),
            "msp_auroc": float(tta_yes["msp_auroc"] - tta_no["msp_auroc"]),
            "msp_fpr95": float(tta_yes["msp_fpr95"] - tta_no["msp_fpr95"]),
            "energy_auroc": float(tta_yes["energy_auroc"] - tta_no["energy_auroc"]),
            "energy_fpr95": float(tta_yes["energy_fpr95"] - tta_no["energy_fpr95"]),
        },
    }

    # -----------------------------------------------------------------------
    # Extra Ablation 2: Crop-Conditioned Inference & Guardrail (field_test)
    # -----------------------------------------------------------------------
    crop_ablation = evaluate_crop_conditioning_and_guardrail(
        calibrated_probs=test_ens_cal_probs,
        true_indices=test_data["targets"],
        idx_to_class=idx_to_class,
        confident_threshold=confident_threshold,
        uncertain_threshold=uncertain_threshold,
        crop_margin_threshold=0.25,
    )

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "run_dirs": [str(p) for p in run_dirs],
            "model_names": list(model_names),
            "weights": list(weights),
            "temperature": float(temperature),
            "confident_threshold": float(confident_threshold),
            "uncertain_threshold": float(uncertain_threshold),
            "seed": int(seed),
            "n_train_ref": int(len(train_data["targets"])),
            "n_field_val": int(len(val_data["targets"])),
            "n_field_test": int(len(test_data["targets"])),
            "n_other_pool": int(len(other_data["targets"])),
            "n_unknown_val": int(len(u_val_idx)),
            "n_unknown_test": int(len(u_test_idx)),
        },
        "leakage_and_evaluation_protocol": (
            "All reference statistics (train class means, Ledoit-Wolf shrinkage covariances, "
            "ViM PCA principal subspace/alpha, ReAct activation clip percentiles, Cosine kNN bank, "
            "and z-score normalizers) are fitted strictly on eval_train_ref (train) and/or field_val. "
            "Threshold-free AUROC, AUPR (OOD as positive), FPR@95% TPR, and test max Youden-J are "
            "evaluated on field_test (known=1, N=1,574) vs. other_pool (unknown=0, N=10,970), where "
            "other_pool is used only at test time; val_tuned_youden_j additionally picks thresholds on "
            "(field_val, unknown_val) and evaluates on (field_test, unknown_test)."
        ),
        "feature_to_logit_reconstruction_max_abs_diff": head_sanity,
        "ood_scorers": scorers_results,
        "tta_ablation": tta_ablation,
        "crop_conditioning_ablation": crop_ablation,
    }

    if out_report_path is not None:
        out_p = Path(out_report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Saved OOD ablation report to %s", out_p)

    return report


def print_markdown_tables(report: Mapping[str, Any]) -> None:
    """Prints clean Markdown tables for OOD scorers, 2x-TTA, and crop-conditioning ablations."""
    cfg = report["config"]
    print("\n### 1. OOD Scorers on `field_test` (ID, N="
          f"{cfg['n_field_test']}) vs. `other_pool` (Near-OOD, N={cfg['n_other_pool']})\n")
    print(
        "| Detector | Category | Ens AUROC | Ens AUPR (OOD+) | Ens FPR@95 | "
        "Test Youden-J (Val-Tuned J) | ResNet50 AUROC | EffNetV2-S AUROC | ViT-B/16 AUROC |"
    )
    print(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    for row in report["ood_scorers"]:
        em = row["ensemble"]
        pm = row["per_model"]
        val_j = em.get("val_tuned_youden_j", {}).get("test_j")
        j_str = (
            f"{em['youden_j']['j']:.4f} ({val_j:.4f})"
            if val_j is not None
            else f"{em['youden_j']['j']:.4f}"
        )
        r_auc = f"{pm['resnet50']['auroc']:.4f}" if "resnet50" in pm else "n/a"
        e_auc = f"{pm['efficientnet_v2_s']['auroc']:.4f}" if "efficientnet_v2_s" in pm else "n/a"
        v_auc = f"{pm['vit_b_16']['auroc']:.4f}" if "vit_b_16" in pm else "n/a"
        print(
            f"| {row['name']} | {row['category']} | "
            f"{em['auroc']:.4f} | {em['aupr_ood']:.4f} | {em['fpr95'] * 100:.2f}% | "
            f"{j_str} | {r_auc} | {e_auc} | {v_auc} |"
        )
    print(f"\n> Note: {report['leakage_and_evaluation_protocol']}\n")

    tta = report["tta_ablation"]
    print("### 2. 2x Horizontal-Flip TTA Ablation (`eval/` vs. `eval_tta/`)\n")
    print(
        "| Variant | `field_test` Top-1 | Macro-F1 | ECE (Cal.) | "
        "MSP AUROC | MSP FPR@95 | Energy AUROC | Energy FPR@95 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, d in [("No TTA (eval/)", tta["no_tta"]), ("2x TTA (eval_tta/)", tta["tta_2x"])]:
        print(
            f"| {label} | {d['field_test_top1'] * 100:.2f}% | {d['field_test_macro_f1']:.4f} | "
            f"{d['field_test_ece_calibrated']:.4f} | {d['msp_auroc']:.4f} | {d['msp_fpr95'] * 100:.2f}% | "
            f"{d['energy_auroc']:.4f} | {d['energy_fpr95'] * 100:.2f}% |"
        )
    delta = tta["delta_tta_minus_notta"]
    print(
        f"| Delta (2x TTA - No TTA) | {delta['field_test_top1'] * 100:+.2f} pp | "
        f"{delta['field_test_macro_f1']:+.4f} | {delta['field_test_ece_calibrated']:+.4f} | "
        f"{delta['msp_auroc']:+.4f} | {delta['msp_fpr95'] * 100:+.2f} pp | "
        f"{delta['energy_auroc']:+.4f} | {delta['energy_fpr95'] * 100:+.2f} pp |\n"
    )

    crop = report["crop_conditioning_ablation"]
    ad = crop["auto_detect"]
    cc = crop["crop_conditioned"]
    gr = crop["guardrail_on_field_test"]
    print(f"### 3. Crop-Conditioned Inference & Guardrail (`field_test`, N={crop['n_samples']})\n")
    print("| Mode | Top-1 Accuracy | Macro-F1 | Total Errors | Cross-Crop Errors |")
    print("|---|---:|---:|---:|---:|")
    print(
        f"| Auto-detect | {ad['top1_accuracy'] * 100:.2f}% | {ad['macro_f1']:.4f} | "
        f"{ad['total_errors']} | {ad['cross_crop_error_count']} |"
    )
    print(
        f"| Crop-conditioned (true crop mask) | {cc['top1_accuracy'] * 100:.2f}% | "
        f"{cc['macro_f1']:.4f} | {cc['total_errors']} | {cc['cross_crop_error_count']} |"
    )
    print(
        f"| Uplift (Crop-conditioned - Auto) | {cc['top1_uplift'] * 100:+.2f} pp | "
        f"{cc['macro_f1_uplift']:+.4f} | {cc['total_errors'] - ad['total_errors']} | "
        f"{cc['cross_crop_error_count'] - ad['cross_crop_error_count']} |\n"
    )
    sb = gr["cross_crop_errors_status_breakdown"]
    print(
        f"- **Hierarchical Crop-Sum Guardrail (`field_test`)**: "
        f"`{gr['cross_crop_errors_flagged_by_crop_sum_rule']}/{gr['cross_crop_errors_total']}` "
        f"cross-crop errors trigger the crop-sum ambiguity rule "
        f"(`argmax P(Crop_k) != top1_crop` or margin `< {gr['crop_margin_threshold']}`); "
        f"`{gr['cross_crop_errors_flagged_by_prod_guardrail']}/{gr['cross_crop_errors_total']}` "
        f"trigger the active production guardrail (`status in {{confident, uncertain}}`, "
        f"cross-crop status split: confident=`{sb['confident']}`, "
        f"uncertain=`{sb['uncertain']}`, not_recognised=`{sb['not_recognised']}`). "
        f"`{cc['cross_crop_errors_recovered_to_correct_class']}/{gr['cross_crop_errors_total']}` "
        f"cross-crop errors recover to the exact ground-truth disease class under crop conditioning.\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage-III OOD detectors, 2x TTA, and crop-conditioning ablations offline."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        default=list(DEFAULT_RUN_DIRS),
        help="Run directories containing eval/, eval_train_ref/, eval_tta/, and best.pth.",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_REPORT_PATH,
        help="Output JSON report path (default: results/stage3/ood_ablation_report.json).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dirs = [
        (Path(p) if Path(p).is_absolute() else (_REPO_ROOT / p)).resolve()
        for p in args.runs
    ]
    out_raw = Path(args.out)
    out_path = out_raw if out_raw.is_absolute() else (_REPO_ROOT / out_raw)

    report = run_ood_ablation(
        run_dirs=run_dirs,
        seed=args.seed,
        out_report_path=out_path,
    )
    print_markdown_tables(report)


if __name__ == "__main__":
    main()
