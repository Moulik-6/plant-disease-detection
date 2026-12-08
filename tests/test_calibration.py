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

from ml.analysis.calibrate import (
    apply_temperature,
    compute_energy_ood_auroc,
    compute_energy_ood_fpr95,
    compute_energy_score,
    compute_nll,
    fit_temperature,
    probs_to_logits,
    select_rejection_thresholds,
    split_other_pool_by_group,
)
from ml.evaluate import main as evaluate_main
from ml.src.models import build_model


def test_temperature_scaling_recovery():
    """
    (1) Verify that fit_temperature accurately recovers a known temperature T*
    from uncalibrated probabilities, lowers NLL, and preserves top-1 accuracy.
    """
    rng = np.random.default_rng(42)
    n, c = 2000, 10
    true_T = 1.6

    # Generate latent logits with predictive signal
    z = rng.normal(0, 1.8, size=(n, c))
    true_probs = softmax(z, axis=1)
    targets = np.array([rng.choice(c, p=p) for p in true_probs], dtype=int)

    # Overconfident uncalibrated logits
    uncal_logits = z * true_T
    uncal_probs = softmax(uncal_logits, axis=1)

    # Convert to logits and fit temperature
    logits = probs_to_logits(uncal_probs)
    recovered_T = fit_temperature(logits, targets)

    # Check recovery within tolerance
    assert abs(recovered_T - true_T) < 0.10, f"Expected T ~ {true_T}, got {recovered_T:.4f}"

    # Evaluate NLL and Accuracy
    cal_probs = apply_temperature(logits, recovered_T)
    nll_before = compute_nll(uncal_probs, targets)
    nll_after = compute_nll(cal_probs, targets)

    assert nll_after < nll_before, f"NLL should decrease: before={nll_before:.4f}, after={nll_after:.4f}"

    acc_before = float(np.mean(np.argmax(uncal_probs, axis=1) == targets))
    acc_after = float(np.mean(np.argmax(cal_probs, axis=1) == targets))
    assert np.isclose(acc_before, acc_after), "Temperature scaling must strictly preserve top-1 accuracy"


def test_threshold_selection_isolation():
    """
    (2) Verify that operating point thresholds are chosen solely from validation arrays,
    never touch test data, and satisfy their operational guarantees.
    """
    rng = np.random.default_rng(123)
    n_k, n_u, c = 300, 150, 5

    # Synthetic validation data: known has higher confidences and high accuracy on top confidences
    val_k_confs = rng.beta(5, 2, size=n_k)
    val_u_confs = rng.beta(2, 5, size=n_u)

    val_targets = rng.integers(0, c, size=n_k)
    # Higher confidence samples are mostly correct
    is_correct = (val_k_confs > 0.6) | (rng.random(size=n_k) < 0.3)
    val_preds = np.copy(val_targets)
    val_preds[~is_correct] = (val_targets[~is_correct] + 1) % c

    val_k_probs = np.zeros((n_k, c))
    for i in range(n_k):
        val_k_probs[i, val_preds[i]] = val_k_confs[i]
        rem = (1.0 - val_k_confs[i]) / (c - 1)
        for j in range(c):
            if j != val_preds[i]:
                val_k_probs[i, j] = rem

    val_u_probs = np.zeros((n_u, c))
    for i in range(n_u):
        pred_u = rng.integers(0, c)
        val_u_probs[i, pred_u] = val_u_confs[i]
        rem = (1.0 - val_u_confs[i]) / (c - 1)
        for j in range(c):
            if j != pred_u:
                val_u_probs[i, j] = rem

    # Select rejection thresholds using only validation data
    thresholds = select_rejection_thresholds(
        cal_val_known_probs=val_k_probs,
        val_known_targets=val_targets,
        cal_val_unknown_probs=val_u_probs,
    )

    tau_b = thresholds["keep_90_known"]["threshold"]
    tau_c = thresholds["acc_90_max_cov"]["threshold"]

    # (a) Check Youden J optimality on validation
    c_k = np.max(val_k_probs, axis=1)
    c_u = np.max(val_u_probs, axis=1)
    j_opt = thresholds["youden_j"]["val_metric_val"]
    for test_tau in np.linspace(0.0, 1.0, 101):
        tpr = np.mean(c_k >= test_tau)
        tnr = np.mean(c_u < test_tau)
        j_cand = tpr + tnr - 1.0
        assert j_cand <= j_opt + 1e-5, f"Candidate threshold {test_tau} achieved J={j_cand} > optimal J={j_opt}"

    # (b) Check keep >= 90% known on validation
    cov_b = np.mean(c_k >= tau_b)
    assert cov_b >= 0.90, f"Operating point (b) coverage must be >= 0.90, got {cov_b:.4f}"

    # (c) Check accuracy >= 90% at maximum coverage
    accepted_c = (c_k >= tau_c)
    if np.any(accepted_c):
        acc_c = np.mean((val_preds == val_targets)[accepted_c])
        if thresholds["acc_90_max_cov"]["val_metric_val"] >= 0.90:
            assert acc_c >= 0.90, f"Operating point (c) accuracy must be >= 0.90, got {acc_c:.4f}"


def test_other_pool_deterministic_split():
    """
    (3) Verify deterministic 50/50 group_id split of other_pool without cluster leakage.
    """
    n_samples = 400
    n_groups = 50
    probs = np.random.uniform(0.1, 0.9, size=(n_samples, 10))
    probs /= probs.sum(axis=1, keepdims=True)

    meta = []
    for i in range(n_samples):
        g = f"group_{i % n_groups}"
        meta.append({"path": f"img_{i}.jpg", "group_id": g, "true_idx": -1, "pred_idx": 0, "correct": 0})

    u_val_probs, u_test_probs, u_val_meta, u_test_meta = split_other_pool_by_group(probs, meta, seed=42)

    val_groups = {r["group_id"] for r in u_val_meta}
    test_groups = {r["group_id"] for r in u_test_meta}

    assert val_groups.isdisjoint(test_groups), "Groups must be mutually exclusive across val and test splits"
    assert len(val_groups) == n_groups // 2
    assert len(test_groups) == n_groups - (n_groups // 2)

    # Determinism
    v_p2, t_p2, v_m2, t_m2 = split_other_pool_by_group(probs, meta, seed=42)
    assert np.array_equal(u_val_probs, v_p2)
    assert np.array_equal(u_test_probs, t_p2)


def test_calibrate_cli_end_to_end(tmp_path):
    """
    (4) Verify end-to-end execution of ml/analysis/calibrate.py via CLI.
    """
    eval_dir = tmp_path / "run_demo" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "results_calibration"

    rng = np.random.default_rng(99)
    classes = 5

    for set_name, n in [("field_val", 120), ("field_test", 150), ("other_pool", 80)]:
        probs = rng.uniform(0.1, 1.0, size=(n, classes))
        probs /= probs.sum(axis=1, keepdims=True)
        np.save(eval_dir / f"probs_{set_name}.npy", probs)

        targets = rng.integers(0, classes, size=n) if set_name != "other_pool" else np.full(n, -1)
        preds = np.argmax(probs, axis=1)

        csv_file = eval_dir / f"predictions_{set_name}.csv"
        fieldnames = ["path", "source", "true_idx", "pred_idx", "correct", "group_id"]
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i in range(n):
                writer.writerow({
                    "path": f"data/{set_name}/img_{i:04d}.jpg",
                    "source": "plantdoc" if i % 2 == 0 else "plantwild",
                    "true_idx": targets[i],
                    "pred_idx": preds[i],
                    "correct": int(preds[i] == targets[i]) if set_name != "other_pool" else 0,
                    "group_id": f"grp_{set_name}_{i // 3}",
                })

    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "ml" / "analysis" / "calibrate.py"),
        "--eval-dir", str(eval_dir),
        "--name", "demo_run",
        "--out-dir", str(out_dir),
        "--seed", "42",
        "--n-boot", "100",
    ]

    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(repo_root), timeout=30)
    assert res.returncode == 0, f"calibrate.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    # Verify outputs
    json_path = out_dir / "demo_run.json"
    rel_png = out_dir / "demo_run_reliability.png"
    rc_png = out_dir / "demo_run_risk_coverage.png"

    assert json_path.exists(), "JSON output missing"
    assert rel_png.exists(), "Reliability diagram missing"
    assert rc_png.exists(), "Risk-coverage curve missing"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "temperature" in data
    assert data["temperature"] > 0
    assert "operating_points" in data
    assert "youden_j" in data["operating_points"]
    assert "keep_90_known" in data["operating_points"]
    assert "acc_90_max_cov" in data["operating_points"]
    assert "auroc_known_vs_unknown" in data
    assert "energy_auroc_known_vs_unknown" in data
    assert data["energy_auroc_known_vs_unknown"] is None
    assert "energy_fpr95" in data
    assert data["energy_fpr95"] is None
    assert "risk_coverage_curve" in data
    assert len(data["risk_coverage_curve"]) == 9


def test_compute_energy_score_matches_torch_logsumexp_and_ood_metrics():
    """Verify E(x) = -T * log sum exp(z / T) via torch.logsumexp and energy AUROC/FPR@95 math."""
    logits = np.array(
        [
            [5.0, 1.0, -1.0],
            [0.2, 0.1, 0.0],
            [120.0, 100.0, 80.0],
            [-80.0, -90.0, -100.0],
        ],
        dtype=np.float32,
    )
    for temp in (0.5, 1.0, 1.8):
        energy = compute_energy_score(logits, temperature=temp)
        expected = (-temp * torch.logsumexp(torch.as_tensor(logits, dtype=torch.float64) / temp, dim=1)).numpy()
        assert energy.shape == (4,)
        np.testing.assert_allclose(energy, expected, rtol=1e-12, atol=1e-12)

    empty_energy = compute_energy_score(np.zeros((0, 3), dtype=np.float32), temperature=1.0)
    assert empty_energy.shape == (0,)

    # Hand-computed OOD AUROC and FPR@95 on 4 known vs 4 unknown samples.
    # For single-dominant logits [M, -50, -50], -E(x) = T * log(exp(M/T) + 2*exp(-50/T)) ≈ M.
    known_logits = np.array(
        [
            [9.0, -50.0, -50.0],
            [8.0, -50.0, -50.0],
            [7.0, -50.0, -50.0],
            [6.0, -50.0, -50.0],
        ],
        dtype=np.float64,
    )
    unknown_logits = np.array(
        [
            [8.5, -50.0, -50.0],
            [4.0, -50.0, -50.0],
            [3.0, -50.0, -50.0],
            [2.0, -50.0, -50.0],
        ],
        dtype=np.float64,
    )
    # Scores: known=[9,8,7,6], unknown=[8.5,4,3,2] -> 13/16 pairs ordered => AUROC = 0.8125;
    # At TPR=1.0 (threshold 6.0), 1/4 unknowns exceed threshold => FPR@95 = 0.25.
    assert compute_energy_ood_auroc(known_logits, unknown_logits, temperature=1.0) == pytest.approx(0.8125)
    assert compute_energy_ood_fpr95(known_logits, unknown_logits, temperature=1.0) == pytest.approx(0.25)


def test_calibrate_energy_metrics_and_partial_logits_backward_compat(tmp_path):
    """Verify energy_auroc_known_vs_unknown & energy_fpr95 with logits and fallback when missing."""
    rng = np.random.default_rng(2026)
    classes = 5
    specs = [("field_val", 80), ("field_test", 100), ("other_pool", 80)]

    def _make_member_dir(member_dir: Path, include_logits_sets: set[str]) -> None:
        member_dir.mkdir(parents=True, exist_ok=True)
        for set_name, n in specs:
            if set_name == "other_pool":
                logits = rng.normal(0.0, 0.2, size=(n, classes))
                targets = np.full(n, -1, dtype=int)
            else:
                targets = rng.integers(0, classes, size=n)
                logits = rng.normal(0.0, 0.25, size=(n, classes))
                logits[np.arange(n), targets] = 5.5
            probs = softmax(logits, axis=1)
            np.save(member_dir / f"probs_{set_name}.npy", probs)
            if set_name in include_logits_sets:
                np.save(member_dir / f"logits_{set_name}.npy", logits)

            preds = np.argmax(probs, axis=1)
            with open(member_dir / f"predictions_{set_name}.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["path", "source", "true_idx", "pred_idx", "correct", "group_id"]
                )
                writer.writeheader()
                for i in range(n):
                    writer.writerow({
                        "path": f"img_{set_name}_{i}.jpg",
                        "source": "plantdoc",
                        "true_idx": int(targets[i]),
                        "pred_idx": int(preds[i]),
                        "correct": int(preds[i] == targets[i]) if set_name != "other_pool" else 0,
                        "group_id": f"grp_{set_name}_{i // 2}",
                    })

    repo_root = Path(__file__).resolve().parents[1]

    # 1. Ensemble with logits_<split>.npy present in both members
    m0 = tmp_path / "ens_with_logits" / "m0" / "eval"
    m1 = tmp_path / "ens_with_logits" / "m1" / "eval"
    all_sets = {"field_val", "field_test", "other_pool"}
    _make_member_dir(m0, all_sets)
    _make_member_dir(m1, all_sets)

    out_full = tmp_path / "out_full"
    res_full = subprocess.run(
        [
            sys.executable,
            str(repo_root / "ml" / "analysis" / "calibrate.py"),
            "--eval-dir",
            str(m0),
            str(m1),
            "--name",
            "ens_logits",
            "--out-dir",
            str(out_full),
            "--n-boot",
            "20",
            "--optimize-weights",
        ],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
        timeout=30,
    )
    assert res_full.returncode == 0, f"calibrate.py failed:\n{res_full.stdout}\n{res_full.stderr}"
    payload_full = json.loads((out_full / "ens_logits.json").read_text(encoding="utf-8"))
    assert payload_full["energy_auroc_known_vs_unknown"] is not None
    assert payload_full["energy_auroc_known_vs_unknown"] > 0.9
    assert payload_full["energy_fpr95"] is not None
    assert 0.0 <= payload_full["energy_fpr95"] < 0.2

    # 2. Backward compatibility: missing logits in one ensemble member falls back cleanly to None
    m1_no_logits = tmp_path / "ens_partial" / "m1" / "eval"
    _make_member_dir(m1_no_logits, set())
    out_partial = tmp_path / "out_partial"
    res_partial = subprocess.run(
        [
            sys.executable,
            str(repo_root / "ml" / "analysis" / "calibrate.py"),
            "--eval-dir",
            str(m0),
            str(m1_no_logits),
            "--name",
            "ens_partial",
            "--out-dir",
            str(out_partial),
            "--n-boot",
            "20",
        ],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
        timeout=30,
    )
    assert res_partial.returncode == 0, f"calibrate.py failed:\n{res_partial.stdout}\n{res_partial.stderr}"
    payload_partial = json.loads((out_partial / "ens_partial.json").read_text(encoding="utf-8"))
    assert payload_partial["energy_auroc_known_vs_unknown"] is None
    assert payload_partial["energy_fpr95"] is None
    assert payload_partial["auroc_known_vs_unknown"] > 0.0


def test_evaluate_saves_logits_for_single_runs_and_ensemble(tmp_path, monkeypatch):
    """Verify ml/evaluate.py writes logits_<split>.npy alongside probs_<split>.npy for runs & ensemble."""
    class_to_idx = {"c_0": 0, "c_1": 1, "c_2": 2}
    img_paths = []
    for idx in range(2):
        p = tmp_path / f"leaf_{idx}.png"
        Image.new("RGB", (32, 32), color=(30 + 80 * idx, 140, 40)).save(p)
        img_paths.append(p)

    manifest_path = tmp_path / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["path", "source", "unified_label", "split", "group_id", "confidence_level", "pv_dup"],
        )
        writer.writeheader()
        for idx, p in enumerate(img_paths):
            writer.writerow({
                "path": str(p),
                "source": "plantdoc",
                "unified_label": f"c_{idx}",
                "split": "field_test",
                "group_id": f"g_{idx}",
                "confidence_level": "high",
                "pv_dup": "0",
            })

    run_dirs = []
    for r_idx in range(2):
        run_dir = tmp_path / "runs" / f"run_{r_idx}" / "20261201_000000"
        run_dir.mkdir(parents=True, exist_ok=True)
        model = build_model({"model": {"architecture": "efficientnet_b0"}}, num_classes=3, pretrained=False)
        cfg = {"model": {"architecture": "efficientnet_b0"}, "img_size": 32, "preprocess": "squash"}
        (run_dir / "config.yaml").write_text(
            "model:\n  architecture: efficientnet_b0\nimg_size: 32\npreprocess: squash\nuse_cache: false\n",
            encoding="utf-8",
        )
        torch.save(
            {
                "state_dict": model.state_dict(),
                "architecture": "efficientnet_b0",
                "class_to_idx": class_to_idx,
                "config": cfg,
            },
            run_dir / "best.pth",
        )
        run_dirs.append(run_dir)

    out_dir = tmp_path / "ens_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ml/evaluate.py",
            "--run",
            str(run_dirs[0]),
            "--run",
            str(run_dirs[1]),
            "--ensemble",
            "--sets",
            "field_test",
            "--manifest",
            str(manifest_path),
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ],
    )
    evaluate_main()

    member_logits = []
    for run_dir in run_dirs:
        probs_p = run_dir / "eval" / "probs_field_test.npy"
        logits_p = run_dir / "eval" / "logits_field_test.npy"
        assert probs_p.is_file()
        assert logits_p.is_file()
        probs = np.load(probs_p)
        logits = np.load(logits_p)
        assert logits.shape == probs.shape == (2, 3)
        np.testing.assert_allclose(softmax(logits, axis=1), probs, atol=1e-5)
        member_logits.append(logits)

    ens_probs_p = out_dir / "eval" / "probs_field_test.npy"
    ens_logits_p = out_dir / "eval" / "logits_field_test.npy"
    assert ens_probs_p.is_file()
    assert ens_logits_p.is_file()
    ens_logits = np.load(ens_logits_p)
    assert ens_logits.shape == (2, 3)
    np.testing.assert_allclose(ens_logits, np.mean(member_logits, axis=0), atol=1e-6)
