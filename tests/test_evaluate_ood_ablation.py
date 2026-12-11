"""Fast synthetic unit tests for scripts/evaluate_ood_ablation.py math & metrics."""

import numpy as np
import pytest

from ml.analysis.calibrate import compute_energy_score
from scripts.evaluate_ood_ablation import (
    compute_calibrated_ensemble_probs,
    compute_cosine_knn_scores,
    compute_max_logit_scores,
    compute_msp_scores,
    compute_neg_entropy_scores,
    compute_neg_jsd_scores,
    compute_ood_metrics,
    compute_react_logits,
    compute_rmd_scores,
    compute_vim_scores,
    evaluate_crop_conditioning_and_guardrail,
    fit_rmd_parameters,
    fit_vim_parameters,
    zscore_fit_transform,
)


def test_logit_prob_and_disagreement_scorers() -> None:
    z1 = np.array([[5.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    z2 = np.array([[4.5, 1.0, 0.5], [1.0, 2.0, 0.5]], dtype=np.float64)
    weights = [0.4, 0.6]
    temp = 0.8

    cal_probs = compute_calibrated_ensemble_probs([z1, z2], weights=weights, temperature=temp)
    assert cal_probs.shape == (2, 3)
    np.testing.assert_allclose(np.sum(cal_probs, axis=1), 1.0, atol=1e-9)

    msp = compute_msp_scores(z1, temperature=temp)
    assert msp[0] > msp[1]

    ml = compute_max_logit_scores(z1)
    assert ml[0] == pytest.approx(5.0)
    assert ml[1] == pytest.approx(1.0)

    energy_id = -compute_energy_score(z1, temperature=temp)
    assert energy_id[0] > energy_id[1]

    neg_ent = compute_neg_entropy_scores(cal_probs)
    assert neg_ent[0] > neg_ent[1]

    # Row 0: both models peak on class 0; Row 1: model 1 uniform vs model 2 peaked on class 1
    p1 = np.array([[0.90, 0.05, 0.05], [0.34, 0.33, 0.33]], dtype=np.float64)
    p2 = np.array([[0.88, 0.06, 0.06], [0.05, 0.90, 0.05]], dtype=np.float64)
    njsd = compute_neg_jsd_scores([p1, p2], weights=weights)
    assert np.all(njsd <= 1e-12)
    assert njsd[0] > njsd[1]  # Lower disagreement for row 0

    # Identical distributions have JSD == 0
    njsd_zero = compute_neg_jsd_scores([p1, p1], weights=weights)
    np.testing.assert_allclose(njsd_zero, 0.0, atol=1e-12)


def test_zscore_fit_transform_uses_val_only() -> None:
    val = np.array([10.0, 12.0, 14.0])
    test_a = np.array([12.0, 14.0])
    z_val, z_test = zscore_fit_transform(val, val, test_a)
    assert np.mean(z_val) == pytest.approx(0.0, abs=1e-9)
    assert np.std(z_val) == pytest.approx(1.0, abs=1e-9)
    expected_std = np.std(val)
    np.testing.assert_allclose(z_test, (test_a - 12.0) / expected_std)


def test_feature_space_scorers_separate_id_from_ood() -> None:
    rng = np.random.default_rng(42)
    n_classes = 3
    dim = 16
    per_cls = 40

    # 3 well-separated ID clusters in subspace dims 0..5, small noise in residual dims 6..15
    centers = np.zeros((n_classes, dim), dtype=np.float32)
    centers[0, 0] = 6.0
    centers[1, 1] = 6.0
    centers[2, 2] = 6.0

    train_feats_list = []
    train_labels_list = []
    for c in range(n_classes):
        pts = centers[c] + rng.normal(0.0, 0.25, size=(per_cls, dim)).astype(np.float32)
        train_feats_list.append(pts)
        train_labels_list.append(np.full(per_cls, c, dtype=np.int64))
    train_feats = np.concatenate(train_feats_list, axis=0)
    train_labels = np.concatenate(train_labels_list, axis=0)

    w = centers.copy()
    b = np.zeros(n_classes, dtype=np.float32)
    train_logits = train_feats @ w.T + b

    id_feats = centers[0] + rng.normal(0.0, 0.25, size=(20, dim)).astype(np.float32)
    id_logits = id_feats @ w.T + b

    # OOD points shifted along orthogonal residual dims 8..15
    ood_feats = rng.normal(0.0, 0.25, size=(20, dim)).astype(np.float32)
    ood_feats[:, 8:] += 4.0
    ood_logits = ood_feats @ w.T + b

    # ReAct clips extreme activations cleanly
    clip_c = float(np.percentile(train_feats, 90))
    react_logits = compute_react_logits(id_feats, w, b, clip_c)
    assert react_logits.shape == (20, n_classes)

    # Cosine kNN (k=10): ID higher than OOD
    knn_id = compute_cosine_knn_scores(train_feats, id_feats, k=10)
    knn_ood = compute_cosine_knn_scores(train_feats, ood_feats, k=10)
    assert float(np.mean(knn_id)) > float(np.mean(knn_ood))

    # ViM: ID higher than OOD
    vim_p = fit_vim_parameters(train_feats, train_logits, w, b, principal_dim=6)
    vim_id = compute_vim_scores(id_feats, id_logits, vim_p)
    vim_ood = compute_vim_scores(ood_feats, ood_logits, vim_p)
    assert np.all((vim_id >= 0.0) & (vim_id <= 1.0))
    assert float(np.mean(vim_id)) > float(np.mean(vim_ood))

    # RMD: ID higher than OOD
    rmd_p = fit_rmd_parameters(train_feats, train_labels, num_classes=n_classes)
    rmd_id = compute_rmd_scores(id_feats, rmd_p)
    rmd_ood = compute_rmd_scores(ood_feats, rmd_p)
    assert float(np.mean(rmd_id)) > float(np.mean(rmd_ood))


def test_compute_ood_metrics_auroc_aupr_fpr95_and_youden_j() -> None:
    known = np.array([0.9, 0.85, 0.8, 0.7])
    unknown = np.array([0.1, 0.2, 0.3, 0.4])
    m = compute_ood_metrics(
        id_scores_known=known,
        id_scores_unknown=unknown,
        val_scores_known=known,
        val_scores_unknown=unknown,
        unknown_test_scores=unknown,
    )
    assert m["auroc"] == pytest.approx(1.0)
    assert m["aupr_ood"] == pytest.approx(1.0)
    assert m["fpr95"] == pytest.approx(0.0)
    assert m["youden_j"]["j"] == pytest.approx(1.0)
    assert m["val_tuned_youden_j"]["test_j"] == pytest.approx(1.0)


def test_crop_conditioning_and_guardrail_recovers_cross_crop_error() -> None:
    idx_to_class = {
        0: "Apple___Apple_scab",
        1: "Apple___healthy",
        2: "Tomato___Early_blight",
        3: "Tomato___Late_blight",
    }
    # Sample 0 (true=0 Apple_scab): Tomato_Early_blight gets 0.48, Apple_scab 0.28, Apple_healthy 0.24
    # -> Cross-crop error! Sum(Apple) = 0.52 > Sum(Tomato) = 0.48, so crop-sum disagrees AND margin=0.04 < 0.25!
    # Under crop-conditioning (Apple mask), argmax is 0 (Apple_scab) -> recovered!
    # Sample 1 (true=2 Tomato_Early_blight): confident & right (0.90)
    probs = np.array(
        [
            [0.28, 0.24, 0.48, 0.00],
            [0.02, 0.03, 0.90, 0.05],
        ],
        dtype=np.float64,
    )
    targets = np.array([0, 2], dtype=np.int64)

    res = evaluate_crop_conditioning_and_guardrail(
        calibrated_probs=probs,
        true_indices=targets,
        idx_to_class=idx_to_class,
        confident_threshold=0.7858,
        uncertain_threshold=0.4325,
        crop_margin_threshold=0.25,
    )
    assert res["auto_detect"]["top1_accuracy"] == pytest.approx(0.5)
    assert res["auto_detect"]["cross_crop_error_count"] == 1
    assert res["crop_conditioned"]["top1_accuracy"] == pytest.approx(1.0)
    assert res["crop_conditioned"]["cross_crop_error_count"] == 0
    assert res["crop_conditioned"]["cross_crop_errors_recovered_to_correct_class"] == 1
    assert res["guardrail_on_field_test"]["cross_crop_errors_flagged_by_crop_sum_rule"] == 1
    assert res["guardrail_on_field_test"]["cross_crop_errors_flagged_by_prod_guardrail"] == 1
