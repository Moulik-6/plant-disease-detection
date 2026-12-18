#!/usr/bin/env python3
"""
Build the compact (<15 MB) ViM + ReAct-Energy OOD sidecar (.npz) strictly from
local Stage-III training and field_val caches (zero unknown_test tuning).

Verifies file size (<15 MB) and AUROC sanity against results/revision_r6_micro.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.ood import (  # noqa: E402
    compute_react_logits,
    compute_vim_scores,
    load_vim_react_sidecar,
    score_vim_react_batch,
)
from ml.analysis.calibrate import (  # noqa: E402
    combine_member_arrays,
    compute_energy_score,
    split_other_pool_by_group,
)
from scripts.evaluate_ood_ablation import (  # noqa: E402
    DEFAULT_MODEL_NAMES,
    DEFAULT_RUN_DIRS,
    DEFAULT_SIMPLEX_WEIGHTS,
    DEFAULT_TEMPERATURE,
    _extract_linear_heads,
    _load_split_artifacts,
    fit_vim_parameters,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_vim_react_sidecar")

DEFAULT_SIDECAR_PATH = "results/stage3/vim_react_sidecar.npz"
DEFAULT_R6_PATH = "results/revision_r6_micro.json"
MAX_SIDECAR_MB = 15.0


def fit_vim_react_sidecar_from_arrays(
    model_names: Sequence[str],
    weights: Sequence[float],
    temperature: float,
    train_features: Sequence[np.ndarray],
    train_logits: Sequence[np.ndarray],
    val_features: Sequence[np.ndarray],
    val_logits: Sequence[np.ndarray],
    heads: Sequence[Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    id_keep_quantile: float = 0.10,
    principal_dim: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Fits ViM and ReAct-p95 parameters strictly on train arrays, z-score stats and
    ID-quantile threshold strictly on field_val arrays, and saves a float32 .npz sidecar.
    """
    w_arr = np.asarray(list(weights), dtype=np.float64)
    w_arr = w_arr / np.sum(w_arr)

    payload: Dict[str, np.ndarray] = {
        "model_names": np.asarray([str(m) for m in model_names], dtype="<U64"),
        "weights": w_arr,
        "temperature": np.asarray([float(temperature)], dtype=np.float64),
    }

    vim_val_members: List[np.ndarray] = []
    react_val_logits: List[np.ndarray] = []

    for idx, (m_name, tr_f, tr_z, vf, vz, (w, b)) in enumerate(
        zip(model_names, train_features, train_logits, val_features, val_logits, heads)
    ):
        vim_p = fit_vim_parameters(tr_f, tr_z, w, b, principal_dim=principal_dim)
        clip_c = float(np.percentile(tr_f, 95))
        logger.info(
            "Fitted %s: D=%d, D_p=%d, alpha=%.4f, react_p95=%.4f",
            m_name,
            tr_f.shape[1],
            vim_p["principal_dim"],
            vim_p["alpha"],
            clip_c,
        )

        # Store projection matrices in float32 to keep sidecar compact (<15 MB)
        u32 = np.asarray(vim_p["u"], dtype=np.float32)
        v_null32 = np.asarray(vim_p["v_null"], dtype=np.float32)
        w32 = np.asarray(w, dtype=np.float32)
        b32 = np.asarray(b, dtype=np.float32)

        payload[f"m{idx}_u"] = u32
        payload[f"m{idx}_v_null"] = v_null32
        payload[f"m{idx}_alpha"] = np.asarray([float(vim_p["alpha"])], dtype=np.float64)
        payload[f"m{idx}_head_w"] = w32
        payload[f"m{idx}_head_b"] = b32
        payload[f"m{idx}_react_clip"] = np.asarray([clip_c], dtype=np.float32)

        vim_val_members.append(
            compute_vim_scores(
                vf,
                vz,
                {"u": u32.astype(np.float64), "v_null": v_null32.astype(np.float64), "alpha": vim_p["alpha"]},
            )
        )
        react_val_logits.append(compute_react_logits(vf, w32, b32, clip_c))

    vim_val_ens = combine_member_arrays(vim_val_members, weights=w_arr.tolist())
    react_val_ens = -compute_energy_score(
        combine_member_arrays(react_val_logits, weights=w_arr.tolist()),
        temperature=float(temperature),
    )

    vim_mean = float(np.mean(vim_val_ens))
    vim_std = max(1e-8, float(np.std(vim_val_ens)))
    react_mean = float(np.mean(react_val_ens))
    react_std = max(1e-8, float(np.std(react_val_ens)))

    fused_val = ((vim_val_ens - vim_mean) / vim_std) + ((react_val_ens - react_mean) / react_std)
    fused_threshold = float(np.quantile(fused_val, float(id_keep_quantile)))

    payload["vim_val_mean"] = np.asarray([vim_mean], dtype=np.float64)
    payload["vim_val_std"] = np.asarray([vim_std], dtype=np.float64)
    payload["react_energy_val_mean"] = np.asarray([react_mean], dtype=np.float64)
    payload["react_energy_val_std"] = np.asarray([react_std], dtype=np.float64)
    payload["fused_threshold"] = np.asarray([fused_threshold], dtype=np.float64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), **payload)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info("Saved ViM+ReAct sidecar to %s (%.2f MB)", out_path, size_mb)

    return {
        "sidecar_path": str(out_path),
        "size_mb": round(size_mb, 3),
        "vim_val_mean": vim_mean,
        "vim_val_std": vim_std,
        "react_energy_val_mean": react_mean,
        "react_energy_val_std": react_std,
        "fused_threshold": fused_threshold,
        "id_keep_quantile": float(id_keep_quantile),
    }


def verify_sidecar_against_r6(
    sidecar_path: Path,
    run_dirs: Sequence[Path],
    r6_path: Path,
) -> Dict[str, Any]:
    """Read-only AUROC sanity check on field_test vs unknown_test against revision_r6_micro.json."""
    sidecar = load_vim_react_sidecar(sidecar_path)
    eval_dirs = [rd / "eval" for rd in run_dirs]
    test_data = _load_split_artifacts(eval_dirs, "field_test", load_features=True)
    other_data = _load_split_artifacts(eval_dirs, "other_pool", load_features=True)

    idx_arr = np.arange(len(other_data["meta"]), dtype=np.int64)[:, None]
    _, test_idx_arr, _, _ = split_other_pool_by_group(idx_arr, other_data["meta"], seed=42)
    unk_test_idx = test_idx_arr[:, 0]

    id_scores = score_vim_react_batch(test_data["features"], test_data["logits"], sidecar)
    unk_features = [f[unk_test_idx] for f in other_data["features"]]
    unk_logits = [z[unk_test_idx] for z in other_data["logits"]]
    unk_scores = score_vim_react_batch(unk_features, unk_logits, sidecar)

    y_true = np.concatenate([np.ones(len(id_scores["vim"])), np.zeros(len(unk_scores["vim"]))])
    vim_auroc = float(roc_auc_score(y_true, np.concatenate([id_scores["vim"], unk_scores["vim"]])))
    react_auroc = float(
        roc_auc_score(y_true, np.concatenate([id_scores["react_energy"], unk_scores["react_energy"]]))
    )
    fused_auroc = float(
        roc_auc_score(y_true, np.concatenate([id_scores["fused_score"], unk_scores["fused_score"]]))
    )

    r6 = json.loads(r6_path.read_text(encoding="utf-8"))
    t3 = r6.get("part4_table3_unknown_test_metrics", {})
    r6_vim = float(t3["vim"]["auroc"])
    r6_react = float(t3["react_p95_energy"]["auroc"])

    vim_diff = abs(vim_auroc - r6_vim)
    react_diff = abs(react_auroc - r6_react)
    if vim_diff > 5e-4 or react_diff > 5e-4:
        raise AssertionError(
            f"Sanity mismatch vs r6: vim={vim_auroc:.4f} (r6={r6_vim:.4f}), "
            f"react_p95={react_auroc:.4f} (r6={r6_react:.4f})"
        )

    id_pass_pct = 100.0 * float(np.mean(id_scores["fused_score"] >= sidecar["fused_threshold"]))
    unk_rej_pct = 100.0 * float(np.mean(unk_scores["fused_score"] < sidecar["fused_threshold"]))
    summary = {
        "n_field_test": len(id_scores["vim"]),
        "n_unknown_test": len(unk_scores["vim"]),
        "vim_auroc": round(vim_auroc, 4),
        "r6_vim_auroc": r6_vim,
        "react_p95_auroc": round(react_auroc, 4),
        "r6_react_p95_auroc": r6_react,
        "fused_vim_react_auroc": round(fused_auroc, 4),
        "field_val_keep90_id_cov_pct": round(id_pass_pct, 2),
        "field_val_keep90_unk_rej_pct": round(unk_rej_pct, 2),
    }
    logger.info("r6 Sanity Check PASSED: %s", json.dumps(summary))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit ViM + ReAct-Energy sidecar (.npz) strictly on local train + field_val caches."
    )
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        default=list(DEFAULT_RUN_DIRS),
        help="Stage-III run directories containing best.pth, eval_train_ref/, and eval/.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=DEFAULT_SIDECAR_PATH,
        help=f"Output .npz sidecar path (default: {DEFAULT_SIDECAR_PATH}).",
    )
    parser.add_argument(
        "--r6-json",
        type=str,
        default=DEFAULT_R6_PATH,
        help=f"Path to revision_r6_micro.json for AUROC sanity check (default: {DEFAULT_R6_PATH}).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip read-only r6 AUROC sanity verification.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dirs = [(_REPO_ROOT / p if not Path(p).is_absolute() else Path(p)).resolve() for p in args.run_dirs]
    out_path = (_REPO_ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)).resolve()

    train_data = _load_split_artifacts([rd / "eval_train_ref" for rd in run_dirs], "train", load_features=True)
    val_data = _load_split_artifacts([rd / "eval" for rd in run_dirs], "field_val", load_features=True)
    heads = _extract_linear_heads(run_dirs)

    meta = fit_vim_react_sidecar_from_arrays(
        model_names=DEFAULT_MODEL_NAMES,
        weights=DEFAULT_SIMPLEX_WEIGHTS,
        temperature=DEFAULT_TEMPERATURE,
        train_features=train_data["features"],
        train_logits=train_data["logits"],
        val_features=val_data["features"],
        val_logits=val_data["logits"],
        heads=heads,
        out_path=out_path,
    )
    if meta["size_mb"] >= MAX_SIDECAR_MB:
        raise AssertionError(f"Sidecar size {meta['size_mb']:.2f} MB >= {MAX_SIDECAR_MB} MB limit.")

    if not args.skip_verify:
        r6_path = (_REPO_ROOT / args.r6_json if not Path(args.r6_json).is_absolute() else Path(args.r6_json)).resolve()
        if r6_path.is_file():
            verify_sidecar_against_r6(out_path, run_dirs, r6_path)


if __name__ == "__main__":
    main()
