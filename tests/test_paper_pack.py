"""
Tests for scripts/build_paper_pack.py end-to-end against temporary mock JSONs,
synthetic probability arrays, and synthetic CPU checkpoints.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from scipy.special import softmax

from app.settings import load_settings
from ml.src.datasets import load_unified_class_to_idx
from ml.src.models import build_model
from scripts.build_paper_pack import (
    _latest_v2_run_dir,
    _resolve_eval_dir_path,
    build_paper_pack,
    compute_brier_score,
    compute_fpr_at_95,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_mock_eval_dir(
    eval_dir: Path,
    rng: np.random.Generator,
    class_names: list[str],
    class_to_idx: dict[str, int],
    acc_boost: float,
) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(class_to_idx)
    eval_classes = [class_to_idx[c] for c in class_names]
    sets_payload = {}

    for split_name, n in (
        ("pv_clean_test", 24),
        ("field_val", 24),
        ("field_test", 36),
        ("other_pool", 20),
    ):
        logits = rng.normal(0.0, 0.3, size=(n, num_classes))
        if split_name == "other_pool":
            probs = softmax(logits, axis=1).astype(np.float32)
            targets = np.full(n, -1, dtype=int)
        else:
            targets = np.array([eval_classes[i % len(eval_classes)] for i in range(n)], dtype=int)
            for i, t in enumerate(targets):
                if (i % 10) / 10.0 < acc_boost:
                    logits[i, t] += 4.0
                else:
                    wrong = eval_classes[(i + 1) % len(eval_classes)]
                    logits[i, wrong] += 3.5
            probs = softmax(logits, axis=1).astype(np.float32)

        np.save(eval_dir / f"probs_{split_name}.npy", probs)
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        idx_to_class = {v: k for k, v in class_to_idx.items()}

        with open(eval_dir / f"predictions_{split_name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "path",
                    "source",
                    "true_label",
                    "true_idx",
                    "pred_label",
                    "pred_idx",
                    "confidence",
                    "correct",
                    "group_id",
                ],
            )
            writer.writeheader()
            for i in range(n):
                t_idx = int(targets[i])
                p_idx = int(preds[i])
                writer.writerow({
                    "path": f"{split_name}/img_{i}.jpg",
                    "source": "plantdoc" if i % 2 == 0 else "plantwild",
                    "true_label": idx_to_class.get(t_idx, "other"),
                    "true_idx": t_idx,
                    "pred_label": idx_to_class.get(p_idx, ""),
                    "pred_idx": p_idx,
                    "confidence": f"{float(confs[i]):.4f}",
                    "correct": int(t_idx == p_idx) if t_idx >= 0 else 0,
                    "group_id": f"grp_{split_name}_{i // 2}",
                })

        if split_name == "other_pool":
            sets_payload[split_name] = {
                "num_samples": n,
                "share_confidence_ge_0.7": float(np.mean(confs >= 0.7)),
                "share_confidence_ge_0.9": float(np.mean(confs >= 0.9)),
                "mean_max_prob": float(np.mean(confs)),
            }
        else:
            sets_payload[split_name] = {
                "num_samples": n,
                "top1_all": float(np.mean(preds == targets)),
                "macro_f1": float(np.mean(preds == targets)) * 0.95,
                "ece": 0.04,
            }

    (eval_dir / "metrics.json").write_text(
        json.dumps({"architecture": eval_dir.parent.name, "sets": sets_payload}, indent=2),
        encoding="utf-8",
    )


def _setup_mock_stages(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(42)
    class_to_idx = load_unified_class_to_idx()
    sample_classes = [
        "Tomato___Early_blight",
        "Tomato___Septoria_leaf_spot",
        "Potato___Early_blight",
        "Apple___Apple_scab",
        "Corn_(maize)___Common_rust_",
    ]

    stage1 = tmp_path / "results" / "stage1"
    (stage1 / "plantdoc").mkdir(parents=True, exist_ok=True)
    (stage1 / "metrics.json").write_text(
        json.dumps({
            "models": {
                "resnet50": {"accuracy": 0.998, "macro_f1": 0.997},
                "efficientnet_v2": {"accuracy": 0.999, "macro_f1": 0.998},
                "vit": {"accuracy": 0.998, "macro_f1": 0.998},
                "ensemble": {"accuracy": 0.999, "macro_f1": 0.999},
            }
        }),
        encoding="utf-8",
    )
    (stage1 / "plantdoc" / "metrics.json").write_text(
        json.dumps({
            "models": {
                "resnet50": {"top1_accuracy_all_38": 0.166, "macro_f1_all_38": 0.176},
                "efficientnet_v2": {"top1_accuracy_all_38": 0.168, "macro_f1_all_38": 0.169},
                "vit": {"top1_accuracy_all_38": 0.177, "macro_f1_all_38": 0.171},
                "ensemble": {"top1_accuracy_all_38": 0.185, "macro_f1_all_38": 0.190},
            }
        }),
        encoding="utf-8",
    )

    stage2 = tmp_path / "results" / "stage2"
    (stage2 / "calibration").mkdir(parents=True, exist_ok=True)
    with open(stage2 / "summary_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run",
                "family",
                "pv_clean_top1",
                "field_test_top1",
                "ci95_low",
                "ci95_high",
                "macro_f1",
                "ece",
                "unknown_conf_ge_0.9",
            ],
        )
        writer.writeheader()
        for run, acc in (
            ("b_mixed_resnet50", 0.7186),
            ("b_mixed_efficientnet_v2_s", 0.7300),
            ("b_mixed_vit_b_16", 0.7097),
            ("b_mixed_ensemble_3", 0.7560),
        ):
            writer.writerow({
                "run": run,
                "family": "B",
                "pv_clean_top1": 0.995,
                "field_test_top1": acc,
                "ci95_low": acc - 0.02,
                "ci95_high": acc + 0.02,
                "macro_f1": acc - 0.005,
                "ece": 0.045,
                "unknown_conf_ge_0.9": 0.04,
            })

    (stage2 / "calibration" / "b_ensemble.json").write_text(
        json.dumps({
            "name": "b_ensemble",
            "temperature": 0.9078,
            "calibration": {
                "field_val": {"accuracy": 0.7258, "ece_before": 0.0359, "ece_after": 0.0377, "n_samples": 1477},
                "field_test": {"accuracy": 0.7560, "ece_before": 0.0487, "ece_after": 0.0269, "n_samples": 1574},
            },
            "operating_points": {
                "youden_j": {"threshold": 0.6782},
                "keep_90_known": {"threshold": 0.4290},
            },
            "auroc_known_vs_unknown": 0.7620,
            "risk_coverage_curve": [
                {"actual_coverage": 1.0, "accuracy": 0.756, "accuracy_ci_95": [0.73, 0.78]},
                {"actual_coverage": 0.7, "accuracy": 0.875, "accuracy_ci_95": [0.85, 0.90]},
            ],
        }),
        encoding="utf-8",
    )
    (stage2 / "latency_b_effnet.json").write_text(
        json.dumps({"models": {"efficientnet_v2_s": {"median_ms": 80.9, "p10_ms": 79.4, "p90_ms": 83.9, "p90_p10_ratio": 1.06, "sample_count": 200}}}),
        encoding="utf-8",
    )
    (stage2 / "latency_b_ensemble.json").write_text(
        json.dumps({"models": {"ensemble": {"median_ms": 311.9, "p10_ms": 307.4, "p90_ms": 319.0, "p90_p10_ratio": 1.04, "sample_count": 200}}}),
        encoding="utf-8",
    )

    stage3 = tmp_path / "results" / "stage3"
    (stage3 / "calibration").mkdir(parents=True, exist_ok=True)
    (stage3 / "plantwild_v2_ingest_summary.json").write_text(
        json.dumps({
            "phash_threshold": 8,
            "total_scanned": 11488,
            "mapped": 2548,
            "skipped_unmapped": 8940,
            "corrupt_or_unreadable": 0,
            "dropped_exact": 1,
            "dropped_phash_eval_leakage": 897,
            "dropped_phash_train_dup": 1650,
            "added_to_field_train": 0,
        }),
        encoding="utf-8",
    )

    runs_dir = tmp_path / "runs"
    eval_dirs = {}
    for arch, boost in (("resnet50", 0.75), ("efficientnet_v2_s", 0.80), ("vit_b_16", 0.78)):
        ed = runs_dir / f"b_v2_{arch}" / "20261201_140000" / "eval"
        _write_mock_eval_dir(ed, rng, sample_classes, class_to_idx, acc_boost=boost)
        eval_dirs[arch] = ed

    (stage3 / "calibration" / "b_v2_ensemble.json").write_text(
        json.dumps({
            "name": "b_v2_ensemble",
            "eval_dirs": [str(eval_dirs["resnet50"]), str(eval_dirs["efficientnet_v2_s"]), str(eval_dirs["vit_b_16"])],
            "temperature": 0.85,
            "weights": [0.25, 0.45, 0.30],
            "calibration": {
                "field_val": {"accuracy": 0.79, "ece_before": 0.041, "ece_after": 0.022, "n_samples": 24},
                "field_test": {"accuracy": 0.81, "ece_before": 0.039, "ece_after": 0.019, "n_samples": 36},
            },
            "operating_points": {
                "youden_j": {"threshold": 0.70},
                "keep_90_known": {"threshold": 0.45},
            },
            "auroc_known_vs_unknown": 0.84,
            "energy_auroc_known_vs_unknown": 0.86,
            "risk_coverage_curve": [
                {"actual_coverage": 1.0, "accuracy": 0.81, "accuracy_ci_95": [0.76, 0.86]},
                {"actual_coverage": 0.7, "accuracy": 0.91, "accuracy_ci_95": [0.87, 0.95]},
            ],
        }),
        encoding="utf-8",
    )
    (stage3 / "calibration" / "b_v2_effnet.json").write_text(
        json.dumps({
            "name": "b_v2_effnet",
            "eval_dirs": [str(eval_dirs["efficientnet_v2_s"])],
            "temperature": 0.95,
            "calibration": {
                "field_val": {"accuracy": 0.76, "ece_before": 0.050, "ece_after": 0.030, "n_samples": 24},
                "field_test": {"accuracy": 0.78, "ece_before": 0.048, "ece_after": 0.028, "n_samples": 36},
            },
            "operating_points": {
                "youden_j": {"threshold": 0.74},
                "keep_90_known": {"threshold": 0.48},
            },
            "auroc_known_vs_unknown": 0.79,
            "energy_auroc_known_vs_unknown": 0.81,
        }),
        encoding="utf-8",
    )

    return {
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
        "runs": runs_dir,
        "out": tmp_path / "results" / "paper_pack",
    }


def test_brier_and_fpr95_math():
    probs = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float64)
    targets = np.array([0, 1], dtype=int)
    assert compute_brier_score(probs, targets) == pytest.approx(0.05)

    known = np.array([0.9, 0.8, 0.7, 0.6])
    unknown = np.array([0.85, 0.4, 0.3, 0.2])
    fpr95 = compute_fpr_at_95(known, unknown)
    assert fpr95 == pytest.approx(0.25)


def test_build_paper_pack_end_to_end_with_mock_jsons(tmp_path):
    paths = _setup_mock_stages(tmp_path)
    summary = build_paper_pack(
        stage1_dir=paths["stage1"],
        stage2_dir=paths["stage2"],
        stage3_dir=paths["stage3"],
        runs_dir=paths["runs"],
        out_dir=paths["out"],
        latency_warmup=1,
        latency_runs=4,
        skip_latency_bench=True,
    )

    md_file = paths["out"] / "PAPER_NUMBERS.md"
    tex_file = paths["out"] / "tables.tex"
    lat_file = paths["out"] / "latency_cpu_breakdown.json"
    assert md_file.is_file()
    assert tex_file.is_file()
    assert lat_file.is_file()

    md_text = md_file.read_text(encoding="utf-8")
    tex_text = tex_file.read_text(encoding="utf-8")

    # Table 1 audit numbers
    assert "11,488" in md_text
    assert "897" in md_text
    assert "tab:plantwild_audit" in tex_text

    # Table 2 single vs ensemble + Brier/AUROC/FPR@95
    assert "3-Model Ensemble (v2)" in md_text
    assert "tab:main_benchmark" in tex_text
    assert summary["v2"]["ensemble"]["ood"]["msp_auroc"] == pytest.approx(0.84)
    assert summary["v2"]["ensemble"]["ood"]["energy_auroc"] == pytest.approx(0.86)
    assert summary["v2"]["ensemble"]["ood"]["fpr95"] is not None
    assert summary["v2"]["ensemble"]["sets"]["field_test"]["brier"] is not None

    # Table 3 CPU stages
    assert "Quality Gate (Brightness/Blur)" in md_text
    assert "Plant Gate (HSV/ExG)" in md_text
    assert "Severity Proxy" in md_text
    assert "Advisory Engine" in md_text
    assert "tab:cpu_latency" in tex_text

    # 300-DPI figures
    fig_names = [
        "reliability_v1_vs_v2.png",
        "lab_vs_field_generalization.png",
        "field_test_error_and_crop_breakdown.png",
    ]
    for fn in fig_names:
        fig_p = paths["out"] / "figures" / fn
        assert fig_p.is_file()
        assert fig_p.stat().st_size > 10_000
        with Image.open(fig_p) as im:
            dpi = im.info.get("dpi")
            assert dpi is not None
            assert round(dpi[0]) == 300


def test_build_paper_pack_update_config_and_pipeline_smoke_check(tmp_path):
    paths = _setup_mock_stages(tmp_path)
    class_to_idx = load_unified_class_to_idx()

    for arch in ("resnet50", "efficientnet_v2_s", "vit_b_16"):
        model = build_model({"model": {"architecture": arch}}, num_classes=38, pretrained=False)
        ckpt_p = paths["runs"] / f"b_v2_{arch}" / "20261201_140000" / "best.pth"
        torch.save(
            {
                "model_state": model.state_dict(),
                "state_dict": model.state_dict(),
                "architecture": arch,
                "class_to_idx": class_to_idx,
                "config": {"model": {"architecture": arch}},
            },
            ckpt_p,
        )

    cfg_out = tmp_path / "app" / "config.v2.yaml"
    summary = build_paper_pack(
        stage1_dir=paths["stage1"],
        stage2_dir=paths["stage2"],
        stage3_dir=paths["stage3"],
        runs_dir=paths["runs"],
        out_dir=paths["out"],
        latency_warmup=1,
        latency_runs=2,
        skip_latency_bench=False,
        update_config=True,
        base_config_path=REPO_ROOT / "app" / "config.yaml",
        config_out_path=cfg_out,
    )

    assert cfg_out.is_file()
    settings = load_settings(cfg_out, apply_env_overrides=False)
    assert settings.weights == pytest.approx([0.25, 0.45, 0.30])
    assert settings.default_temperature == pytest.approx(0.85)
    assert settings.default_confident_threshold == pytest.approx(0.70)
    assert settings.default_uncertain_threshold == pytest.approx(0.45)
    assert all("b_v2_" in p for p in settings.checkpoints)

    smoke = summary["config_smoke"]
    assert smoke is not None
    assert smoke["v2_checkpoints_found"] is True
    assert smoke["smoke_status"] == "passed"

    stage_names = [s["stage"] for s in summary["latency"]["stages"]]
    assert "Predictor: Single (EfficientNetV2-S, TTA=True)" in stage_names
    assert "Predictor: 3-Model Ensemble (TTA=True)" in stage_names
    assert "Grad-CAM (Primary Backbone)" in stage_names


def test_build_paper_pack_handles_missing_stage3_gracefully(tmp_path):
    out_dir = tmp_path / "paper_pack"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "build_paper_pack.py"),
        "--stage1-dir",
        str(tmp_path / "missing_s1"),
        "--stage2-dir",
        str(tmp_path / "missing_s2"),
        "--stage3-dir",
        str(tmp_path / "missing_s3"),
        "--runs-dir",
        str(tmp_path / "missing_runs"),
        "--out-dir",
        str(out_dir),
        "--skip-latency-bench",
        "--latency-warmup",
        "1",
        "--latency-runs",
        "2",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=30)
    assert res.returncode == 0, f"CLI failed:\n{res.stdout}\n{res.stderr}"
    assert (out_dir / "PAPER_NUMBERS.md").is_file()
    assert (out_dir / "tables.tex").is_file()
    assert (out_dir / "figures" / "reliability_v1_vs_v2.png").is_file()
    assert (out_dir / "figures" / "lab_vs_field_generalization.png").is_file()
    assert (out_dir / "figures" / "field_test_error_and_crop_breakdown.png").is_file()


def test_build_paper_pack_handles_null_energy_auroc_cleanly(tmp_path):
    paths = _setup_mock_stages(tmp_path)
    for cal_name in ("b_v2_ensemble.json", "b_v2_effnet.json"):
        cal_p = paths["stage3"] / "calibration" / cal_name
        data = json.loads(cal_p.read_text(encoding="utf-8"))
        data["energy_auroc_known_vs_unknown"] = None
        cal_p.write_text(json.dumps(data), encoding="utf-8")

    summary = build_paper_pack(
        stage1_dir=paths["stage1"],
        stage2_dir=paths["stage2"],
        stage3_dir=paths["stage3"],
        runs_dir=paths["runs"],
        out_dir=paths["out"],
        latency_warmup=1,
        latency_runs=2,
        skip_latency_bench=True,
    )
    assert summary["v2"]["ensemble"]["ood"].get("energy_auroc") is None
    md_text = (paths["out"] / "PAPER_NUMBERS.md").read_text(encoding="utf-8")
    tex_text = (paths["out"] / "tables.tex").read_text(encoding="utf-8")
    ens_row = [line for line in md_text.splitlines() if "3-Model Ensemble (v2)" in line][0]
    assert "| 0.840 | -- |" in ens_row
    assert "3-Model Ensemble (v2)" in tex_text


def test_v2_discovery_not_shadowed_by_ablations_or_tta_and_renders_ablations_table(tmp_path):
    """Regression test: ablations/light/TTA dirs must never shadow primary v2 runs or ensemble."""
    paths = _setup_mock_stages(tmp_path)
    rng = np.random.default_rng(99)
    class_to_idx = load_unified_class_to_idx()
    sample_classes = [
        "Tomato___Early_blight",
        "Tomato___Septoria_leaf_spot",
        "Potato___Early_blight",
        "Apple___Apple_scab",
        "Corn_(maize)___Common_rust_",
    ]

    def _override_metrics(
        eval_dir: Path,
        *,
        pv_acc: float,
        ft_acc: float,
        ft_f1: float,
        ft_ece: float,
        op90: float,
        arch_name: str | None = None,
        is_ensemble: bool = False,
        tta: bool | None = None,
    ) -> None:
        m_path = eval_dir / "metrics.json"
        payload = json.loads(m_path.read_text(encoding="utf-8"))
        if arch_name is not None:
            payload["architecture"] = arch_name
        if is_ensemble:
            payload.pop("architecture", None)
            payload["ensemble_targets"] = [
                "b_v2_resnet50/20261201_140000",
                "b_v2_efficientnet_v2_s/20261201_140000",
                "b_v2_vit_b_16/20261201_140000",
            ]
        if tta is not None:
            payload["tta"] = tta
        payload["sets"]["pv_clean_test"]["top1_all"] = pv_acc
        payload["sets"]["field_test"]["top1_all"] = ft_acc
        payload["sets"]["field_test"]["macro_f1"] = ft_f1
        payload["sets"]["field_test"]["ece"] = ft_ece
        payload["sets"]["other_pool"]["share_confidence_ge_0.9"] = op90
        m_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Set distinct primary EfficientNetV2-S metrics so any shadowing is immediately obvious
    primary_eff_ed = paths["runs"] / "b_v2_efficientnet_v2_s" / "20261201_140000" / "eval"
    _override_metrics(
        primary_eff_ed,
        pv_acc=0.9903,
        ft_acc=0.7554,
        ft_f1=0.7576,
        ft_ece=0.0565,
        op90=0.0363,
        arch_name="efficientnet_v2_s",
    )

    # Create ablation & light dirs that sort alphabetically before/after b_v2_efficientnet_v2_s
    ablation_specs = (
        ("b_v2_ablation_no_ema_cutmix_efficientnet_v2_s", "20261202_152331", "efficientnet_v2_s", 0.9933, 0.7217, 0.7209, 0.0421, 0.0640),
        ("b_v2_ablation_no_phone_efficientnet_v2_s", "20261202_143412", "efficientnet_v2_s", 0.9933, 0.7395, 0.7397, 0.0568, 0.0297),
        ("b_v2_light_efficientnet_b0", "20261202_161620", "efficientnet_b0", 0.9851, 0.7205, 0.7145, 0.0435, 0.0488),
    )
    for run_name, ts, arch_name, pv_a, ft_a, ft_f, ft_e, op90 in ablation_specs:
        ed = paths["runs"] / run_name / ts / "eval"
        _write_mock_eval_dir(ed, rng, sample_classes, class_to_idx, acc_boost=0.65)
        _override_metrics(
            ed,
            pv_acc=pv_a,
            ft_acc=ft_a,
            ft_f1=ft_f,
            ft_ece=ft_e,
            op90=op90,
            arch_name=arch_name,
        )
        # Dummy best.pth in ablation dir to ensure _latest_v2_run_dir doesn't pick it
        (paths["runs"] / run_name / ts / "best.pth").write_bytes(b"ablation")

    # Lightweight calibration JSON (must NOT leak into EfficientNetV2-S v2)
    (paths["stage3"] / "b_v2_light.json").write_text(
        json.dumps({
            "name": "b_v2_light",
            "eval_dirs": ["/home/ubuntu/plant-disease-detection/runs/b_v2_light_efficientnet_b0/20261202_161620/eval"],
            "temperature": 0.8934,
            "calibration": {
                "field_val": {"accuracy": 0.7014, "ece_before": 0.0458, "ece_after": 0.0546, "n_samples": 1477},
                "field_test": {"accuracy": 0.7205, "ece_before": 0.0435, "ece_after": 0.0305, "n_samples": 1574, "nll_before": 0.9643, "nll_after": 0.9428},
            },
            "operating_points": {
                "youden_j": {"threshold": 0.7095, "test_accepted_accuracy": 0.8774, "test_known_coverage": 0.6169, "test_unknown_rejection": 0.6859},
                "keep_90_known": {"threshold": 0.3770, "test_accepted_accuracy": 0.7629, "test_known_coverage": 0.9085},
            },
            "auroc_known_vs_unknown": 0.7040,
            "energy_auroc_known_vs_unknown": None,
        }),
        encoding="utf-8",
    )

    # Create both b_v2_ensemble and b_v2_ensemble_tta under results/stage3/
    ens_notta_ed = paths["stage3"] / "b_v2_ensemble" / "eval"
    _write_mock_eval_dir(ens_notta_ed, rng, sample_classes, class_to_idx, acc_boost=0.85)
    _override_metrics(
        ens_notta_ed,
        pv_acc=0.9911,
        ft_acc=0.7719,
        ft_f1=0.7690,
        ft_ece=0.0801,
        op90=0.0214,
        is_ensemble=True,
        tta=False,
    )

    ens_tta_ed = paths["stage3"] / "b_v2_ensemble_tta" / "eval"
    _write_mock_eval_dir(ens_tta_ed, rng, sample_classes, class_to_idx, acc_boost=0.82)
    _override_metrics(
        ens_tta_ed,
        pv_acc=0.9911,
        ft_acc=0.7694,
        ft_f1=0.7679,
        ft_ece=0.0788,
        op90=0.0197,
        is_ensemble=True,
        tta=True,
    )
    # Even if a TTA calibration JSON exists, it must never shadow b_v2_ensemble
    (paths["stage3"] / "b_v2_ensemble_tta.json").write_text(
        json.dumps({
            "name": "b_v2_ensemble_tta",
            "temperature": 0.9999,
            "calibration": {
                "field_test": {"accuracy": 0.7694, "ece_before": 0.0788, "ece_after": 0.0444, "n_samples": 1574},
            },
            "auroc_known_vs_unknown": 0.5555,
        }),
        encoding="utf-8",
    )

    # Direct _latest_v2_run_dir assertion
    resolved_eff = _latest_v2_run_dir(paths["runs"], "efficientnet_v2_s")
    assert resolved_eff is not None
    assert resolved_eff.parent.name == "b_v2_efficientnet_v2_s"

    summary = build_paper_pack(
        stage1_dir=paths["stage1"],
        stage2_dir=paths["stage2"],
        stage3_dir=paths["stage3"],
        runs_dir=paths["runs"],
        out_dir=paths["out"],
        latency_warmup=1,
        latency_runs=2,
        skip_latency_bench=True,
    )

    # Primary EfficientNetV2-S (v2) must come strictly from b_v2_efficientnet_v2_s
    v2_eff = summary["v2"]["efficientnet_v2_s"]
    assert v2_eff["sets"]["field_test"]["top1_all"] == pytest.approx(0.7554)
    assert v2_eff["sets"]["other_pool"]["share_confidence_ge_0.9"] == pytest.approx(0.0363)

    # Primary 3-Model Ensemble (v2) must come strictly from b_v2_ensemble (never b_v2_ensemble_tta)
    v2_ens = summary["v2"]["ensemble"]
    assert v2_ens["sets"]["field_test"]["top1_all"] == pytest.approx(0.7719)
    assert v2_ens["sets"]["other_pool"]["share_confidence_ge_0.9"] == pytest.approx(0.0214)
    assert v2_ens["calibration"]["temperature"] == pytest.approx(0.85)
    assert v2_ens["ood"]["msp_auroc"] == pytest.approx(0.84)

    # Dedicated ablations, lightweight, and TTA comparison table entries
    abl = summary["v2_ablations"]
    assert abl["full_efficientnet_v2_s"]["sets"]["field_test"]["top1_all"] == pytest.approx(0.7554)
    assert abl["ablation_no_phone"]["sets"]["field_test"]["top1_all"] == pytest.approx(0.7395)
    assert abl["ablation_no_ema_cutmix"]["sets"]["field_test"]["top1_all"] == pytest.approx(0.7217)
    assert abl["light_efficientnet_b0"]["sets"]["field_test"]["top1_all"] == pytest.approx(0.7205)
    assert abl["light_efficientnet_b0"]["calibration"]["temperature"] == pytest.approx(0.8934)
    assert abl["light_efficientnet_b0"]["calibration"]["ece_after_test"] == pytest.approx(0.0305)
    assert abl["light_efficientnet_b0"]["ood"]["msp_auroc"] == pytest.approx(0.7040)
    assert abl["ensemble_notta"]["sets"]["field_test"]["top1_all"] == pytest.approx(0.7719)
    assert abl["ensemble_notta"]["sets"]["other_pool"]["share_confidence_ge_0.9"] == pytest.approx(0.0214)
    assert abl["ensemble_tta"]["sets"]["field_test"]["top1_all"] == pytest.approx(0.7694)
    assert abl["ensemble_tta"]["sets"]["other_pool"]["share_confidence_ge_0.9"] == pytest.approx(0.0197)

    md_text = (paths["out"] / "PAPER_NUMBERS.md").read_text(encoding="utf-8")
    tex_text = (paths["out"] / "tables.tex").read_text(encoding="utf-8")

    # Verify Table 2 rows show primary non-shadowed numbers
    eff_v2_row = [line for line in md_text.splitlines() if line.startswith("| EfficientNetV2-S (v2) |")][0]
    assert "| 75.54% |" in eff_v2_row
    assert "72.17%" not in eff_v2_row

    ens_v2_row = [line for line in md_text.splitlines() if line.startswith("| 3-Model Ensemble (v2) |")][0]
    assert "| 77.19% |" in ens_v2_row
    assert "| 2.14% |" in ens_v2_row
    assert "76.94%" not in ens_v2_row

    # Verify dedicated ablations table in both Markdown and LaTeX
    assert "Regime-B v2 Ablations, Lightweight Model & TTA Comparison" in md_text
    assert "Lightweight Calibration Summary (`b_v2_light`)" in md_text
    assert "\\label{tab:v2_ablations}" in tex_text
    for expected_label in (
        "EfficientNetV2-S (v2, full)",
        "No Phone Augmentations",
        "No EMA & CutMix",
        "EfficientNet-B0 (v2 light)",
        "3-Model Ensemble (v2, TTA=False)",
        "3-Model Ensemble (v2, TTA=True)",
    ):
        assert expected_label in md_text
    assert "No EMA \\& CutMix" in tex_text
    assert "3-Model Ensemble (v2, TTA=False)" in tex_text
    assert "3-Model Ensemble (v2, TTA=True)" in tex_text


def test_resolve_eval_dir_path_handles_permission_error_fallback(tmp_path, monkeypatch):
    runs_dir = tmp_path / "runs"
    local_ed = runs_dir / "b_v2_resnet50" / "20261201_135846" / "eval"
    local_ed.mkdir(parents=True, exist_ok=True)
    remote_ed = "/home/ubuntu/plant-disease-detection/runs/b_v2_resnet50/20261201_135846/eval"

    orig_is_dir = Path.is_dir

    def _mock_is_dir(self: Path) -> bool:
        if str(self).startswith("/home/ubuntu") or self.as_posix().startswith("/home/ubuntu"):
            raise PermissionError(13, "Permission denied", str(self))
        return orig_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", _mock_is_dir)

    assert _resolve_eval_dir_path(remote_ed, runs_dir) == local_ed
    assert _resolve_eval_dir_path("/home/ubuntu/no_runs_here/eval", runs_dir) is None
