#!/usr/bin/env python3
"""
Stage B3: Evaluate the v3 3-family geometric-mean ensemble on `field_test`
(reporting both full 102-class and legacy 38-class subset Top-1 / Macro-F1)
and re-calibrate the linear-mean Negative Entropy OOD gate on `other_pool`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.datasets import DEFAULT_SOURCE_ROOTS, ManifestDataset, load_unified_class_to_idx  # noqa: E402
from ml.src.models import build_model, get_normalization_stats  # noqa: E402

EPS = 1e-8


def _resolve_img_size(cfg: Dict[str, Any], default: int = 224) -> int:
    val = cfg.get("img_size") or cfg.get("dataset", {}).get("img_size") or cfg.get("model", {}).get("img_size")
    return int(val) if val is not None else default


def _build_transform(img_size: int, arch: str, preprocess: str = "crop") -> transforms.Compose:
    mean, std = get_normalization_stats(arch)
    ops: List[Any] = []
    if preprocess == "crop":
        ops.extend([transforms.Resize(int(img_size * 256 / 224)), transforms.CenterCrop(img_size)])
    else:
        ops.append(transforms.Resize((img_size, img_size)))
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=list(mean), std=list(std))])
    return transforms.Compose(ops)


def _load_run_model(run_dir: Path, device: torch.device) -> Tuple[torch.nn.Module, str, int, str, Dict[str, int]]:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    ckpt = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False)
    arch = str(ckpt.get("architecture") or cfg.get("model", {}).get("architecture", "")).lower().strip()
    img_size = _resolve_img_size(cfg, 224)
    preprocess = str(cfg.get("preprocess", "crop")).lower().strip()
    class_to_idx = ckpt.get("class_to_idx") or load_unified_class_to_idx(
        cfg.get("unified_classes", "ml/configs/labels/unified_classes_v3.yaml")
    )
    num_classes = len(class_to_idx)
    model_cfg = dict(cfg)
    model_cfg["model"] = dict(cfg.get("model", {}), architecture=arch, pretrained=False)
    model_cfg["dataset"] = dict(cfg.get("dataset", {}), img_size=img_size)
    model = build_model(model_cfg, num_classes=num_classes, pretrained=False)
    state = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, arch, img_size, preprocess, class_to_idx


@torch.no_grad()
def _infer_probs(
    model: torch.nn.Module,
    manifest: Path,
    split: str,
    class_to_idx: Dict[str, int],
    transform: transforms.Compose,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
    precision: str = "bf16",
    filter_unmapped: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = ManifestDataset(
        manifest_path=manifest,
        splits=[split],
        transform=transform,
        class_to_idx=class_to_idx,
        source_roots=DEFAULT_SOURCE_ROOTS,
        use_cache=True,
        filter_unmapped=filter_unmapped,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    use_amp = precision == "bf16" and device.type == "cuda"

    probs_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(images)
        probs = torch.softmax(logits.float(), dim=-1)
        probs_list.append(probs.cpu().numpy())
        targets_list.append(targets.numpy())

    if not probs_list:
        return np.empty((0, len(class_to_idx)), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.concatenate(probs_list, axis=0), np.concatenate(targets_list, axis=0)


def _compute_metrics(probs: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    top1 = float(np.mean(preds == targets))
    present = sorted(np.unique(targets).tolist())
    macro_f1 = float(f1_score(targets, preds, labels=present, average="macro", zero_division=0))
    return {"n": int(len(targets)), "top1": round(top1, 6), "macro_f1": round(macro_f1, 6), "classes_present": len(present)}


def _geometric_mean_probs(prob_list: List[np.ndarray], weights: List[float]) -> np.ndarray:
    log_sum = np.zeros_like(prob_list[0], dtype=np.float64)
    for p, w in zip(prob_list, weights):
        log_sum += w * np.log(np.clip(p.astype(np.float64), EPS, 1.0))
    log_sum -= np.max(log_sum, axis=1, keepdims=True)
    geo = np.exp(log_sum)
    geo /= np.sum(geo, axis=1, keepdims=True) + EPS
    return geo.astype(np.float32)


def _neg_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs.astype(np.float64), EPS, 1.0)
    return np.sum(p * np.log(p), axis=1)  # higher = more confident (ID)


def _calibrate_ood(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict[str, Any]:
    y_true = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, thresholds = roc_curve(y_true, y_score)

    # FPR @ 95% TPR (ID recall)
    idx_95 = int(np.searchsorted(tpr, 0.95, side="left"))
    idx_95 = min(idx_95, len(fpr) - 1)
    fpr_at_95tpr = float(fpr[idx_95])
    thr_at_95tpr = float(thresholds[idx_95])

    # Best Youden's J threshold
    j_idx = int(np.argmax(tpr - fpr))
    best_thr = float(thresholds[j_idx])

    cov_thresholds: Dict[str, Dict[str, float]] = {}
    for cov in (0.90, 0.95, 0.98):
        thr = float(np.quantile(id_scores, 1.0 - cov))
        id_keep = float(np.mean(id_scores >= thr))
        ood_rej = float(np.mean(ood_scores < thr))
        cov_thresholds[f"id_cov_{int(cov * 100)}"] = {
            "threshold": round(thr, 6),
            "id_coverage": round(id_keep, 6),
            "ood_rejection": round(ood_rej, 6),
        }

    return {
        "score": "linear_mean_negative_entropy",
        "id_n": int(len(id_scores)),
        "ood_n": int(len(ood_scores)),
        "auroc": round(auroc, 6),
        "fpr_at_95_id_tpr": round(fpr_at_95tpr, 6),
        "threshold_at_95_id_tpr": round(thr_at_95tpr, 6),
        "youden_j_threshold": round(best_thr, 6),
        "youden_j_id_tpr": round(float(tpr[j_idx]), 6),
        "youden_j_ood_rejection": round(float(1.0 - fpr[j_idx]), 6),
        "coverage_operating_points": cov_thresholds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v3 3-family ensemble and re-calibrate OOD gate.")
    parser.add_argument("--effnet-run", type=Path, required=True)
    parser.add_argument("--dinov2-run", type=Path, required=True)
    parser.add_argument("--bioclip-run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "manifest_v3.csv")
    parser.add_argument("--weights", type=str, default="0.333333,0.333333,0.333334")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "v3_ensemble_eval.json")
    parser.add_argument("--save-probs-dir", type=Path, default=None)
    args = parser.parse_args()

    raw_w = [float(x) for x in args.weights.split(",")]
    if len(raw_w) != 3 or sum(raw_w) <= 0:
        raise ValueError("--weights must contain 3 positive comma-separated floats.")
    weights = [w / sum(raw_w) for w in raw_w]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [("effnetv2_s", args.effnet_run), ("dinov2_vitb14", args.dinov2_run), ("bioclip2_vitl14", args.bioclip_run)]

    id_probs_list: List[np.ndarray] = []
    ood_probs_list: List[np.ndarray] = []
    targets_ref: Optional[np.ndarray] = None
    per_model: Dict[str, Any] = {}

    for name, run_dir in runs:
        print(f"[{name}] Loading {run_dir} on {device}...")
        model, arch, img_size, preprocess, c2i = _load_run_model(run_dir, device)
        tf = _build_transform(img_size, arch, preprocess)

        p_id, y_id = _infer_probs(
            model, args.manifest, "field_test", c2i, tf, device,
            batch_size=args.batch_size, num_workers=args.num_workers, precision=args.precision, filter_unmapped=True,
        )
        p_ood, _ = _infer_probs(
            model, args.manifest, "other_pool", c2i, tf, device,
            batch_size=args.batch_size, num_workers=args.num_workers, precision=args.precision, filter_unmapped=False,
        )
        if targets_ref is None:
            targets_ref = y_id
        else:
            assert np.array_equal(targets_ref, y_id), "Target ordering mismatch across models!"

        per_model[name] = {
            "run_dir": str(run_dir),
            "arch": arch,
            "img_size": img_size,
            "field_test_all": _compute_metrics(p_id, y_id),
        }
        id_probs_list.append(p_id)
        ood_probs_list.append(p_ood)
        print(f"  {name} field_test: {per_model[name]['field_test_all']}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert targets_ref is not None
    # Geometric-mean ensemble for classification
    geo_id = _geometric_mean_probs(id_probs_list, weights)
    ens_all = _compute_metrics(geo_id, targets_ref)

    # Legacy 38-class subset (indices 0..37)
    legacy_mask = targets_ref < 38
    y_leg = targets_ref[legacy_mask]
    geo_leg = geo_id[legacy_mask]
    ens_leg_102head = _compute_metrics(geo_leg, y_leg)
    geo_leg_restricted = geo_leg[:, :38]
    ens_leg_restricted = _compute_metrics(geo_leg_restricted, y_leg)

    # Linear-mean Negative Entropy OOD gate
    lin_id = sum(w * p for w, p in zip(weights, id_probs_list))
    lin_ood = sum(w * p for w, p in zip(weights, ood_probs_list))
    ood_report = _calibrate_ood(_neg_entropy(lin_id), _neg_entropy(lin_ood))

    if args.save_probs_dir is not None:
        args.save_probs_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.save_probs_dir / "v3_ensemble_probs.npz",
            targets=targets_ref,
            effnet_id=id_probs_list[0],
            dinov2_id=id_probs_list[1],
            bioclip_id=id_probs_list[2],
            geo_id=geo_id,
            lin_id=lin_id,
            lin_ood=lin_ood,
        )

    report = {
        "manifest": str(args.manifest),
        "weights": weights,
        "per_model": per_model,
        "ensemble_geometric_mean": {
            "field_test_all_102": ens_all,
            "field_test_legacy_38_subset_full_102_head": ens_leg_102head,
            "field_test_legacy_38_subset_restricted_38": ens_leg_restricted,
        },
        "ood_linear_mean_neg_entropy": ood_report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 76)
    print("STAGE B3: V3 3-FAMILY ENSEMBLE EVALUATION & OOD CALIBRATION")
    print("=" * 76)
    print(f"Full 102-class field_test:        Top-1={ens_all['top1']:.4%} | Macro-F1={ens_all['macro_f1']:.4f} (n={ens_all['n']})")
    print(f"Legacy 38-class (102-head):       Top-1={ens_leg_102head['top1']:.4%} | Macro-F1={ens_leg_102head['macro_f1']:.4f} (n={ens_leg_102head['n']})")
    print(f"Legacy 38-class (restricted 38):  Top-1={ens_leg_restricted['top1']:.4%} | Macro-F1={ens_leg_restricted['macro_f1']:.4f}")
    print(f"OOD Neg-Entropy AUROC:            {ood_report['auroc']:.4f} (ID n={ood_report['id_n']}, OOD n={ood_report['ood_n']})")
    print(f"  FPR @ 95% ID TPR:               {ood_report['fpr_at_95_id_tpr']:.4%} (thr={ood_report['threshold_at_95_id_tpr']:.4f})")
    print(f"  Saved report -> {args.out}")
    print("=" * 76)


if __name__ == "__main__":
    main()
