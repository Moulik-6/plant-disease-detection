"""
Fast CPU unit and CLI tests for Regime B v2 upgrades:
  - ModelEMA parameter updates, frozen shadow weights, and checkpoint round-trip
  - Light CutMix bounding box, batch splicing, and smoothed loss math
  - Phone-camera training augmentations without affecting validation/test transforms
  - Regime B v2 experiment config inheritance
  - Simplex-constrained ensemble weight optimization & Energy OOD AUROC
"""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from scipy.special import softmax

from app.settings import load_settings
from ml.analysis.calibrate import (
    combine_member_probs,
    compute_energy_ood_auroc,
    compute_energy_score,
    compute_nll,
    fit_ensemble_weights,
)
from ml.src.datasets import PhoneCameraAugmentation, build_phone_aug_transform
from ml.src.model_zoo import load_checkpoint_model
from ml.src.models import build_model
from ml.train import (
    ModelEMA,
    apply_cutmix_batch,
    build_transforms,
    compute_cutmix_loss,
    load_inherited_config,
    sample_cutmix_bbox,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_model_ema_update_and_checkpoint_roundtrip(tmp_path):
    """Verifies EMA updates decay correctly and best.pth / last.pth restore EMA weights."""
    model = build_model({"model": {"architecture": "resnet50"}}, num_classes=4, pretrained=False)
    ema = ModelEMA(model, decay=0.9)

    for p in ema.module.parameters():
        assert p.requires_grad is False
    assert not ema.module.training

    init_fc_w = ema.module.fc[1].weight.detach().clone()

    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([0, 2])
    loss = nn.CrossEntropyLoss()(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()

    ema.update(model)
    updated_w = model.fc[1].weight.detach()
    expected_ema_w = 0.9 * init_fc_w + 0.1 * updated_w
    assert torch.allclose(ema.module.fc[1].weight.detach(), expected_ema_w, atol=1e-6)

    # Save resume checkpoint (last.pth) and restore EMA into fresh instance
    last_path = tmp_path / "last.pth"
    torch.save({"model_state_dict": model.state_dict(), "ema_state_dict": ema.state_dict()}, last_path)
    ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
    fresh_ema = ModelEMA(model, decay=0.9)
    fresh_ema.load_state_dict(ckpt["ema_state_dict"])
    assert torch.allclose(fresh_ema.module.fc[1].weight, ema.module.fc[1].weight)

    # Save best.pth storing EMA weights and reload through model_zoo without inference changes
    best_path = tmp_path / "best.pth"
    ema_sd = ema.state_dict()
    torch.save(
        {
            "model_state_dict": ema_sd,
            "state_dict": ema_sd,
            "model_state": ema_sd,
            "architecture": "resnet50",
            "class_to_idx": {f"c_{i}": i for i in range(4)},
            "config": {"model": {"architecture": "resnet50"}},
        },
        best_path,
    )
    loaded_model, _, arch, _, _ = load_checkpoint_model(best_path, device="cpu")
    assert arch == "resnet50"
    assert torch.allclose(loaded_model.fc[1].weight, ema.module.fc[1].weight)


def test_cutmix_bbox_batch_and_smoothed_loss():
    """Verifies CutMix box bounds, tensor splicing, adjusted lambda, and label-smoothed loss."""
    x1, y1, x2, y2 = sample_cutmix_bbox(32, 32, lam=0.64)
    assert 0 <= x1 <= x2 <= 32
    assert 0 <= y1 <= y2 <= 32

    imgs = torch.zeros((4, 3, 16, 16))
    for i in range(4):
        imgs[i] = float(i + 1)
    targets = torch.tensor([0, 1, 2, 3])

    # Disabled / prob=0 leaves inputs completely untouched
    unchanged, ta, tb, lam0, applied0 = apply_cutmix_batch(imgs, targets, alpha=0.4, prob=0.0)
    assert applied0 is False
    assert lam0 == 1.0
    assert torch.equal(unchanged, imgs)
    assert torch.equal(ta, targets) and torch.equal(tb, targets)

    # Forced CutMix (prob=1.0)
    torch.manual_seed(7)
    np.random.seed(7)
    mixed, y_a, y_b, lam, applied = apply_cutmix_batch(imgs, targets, alpha=0.4, prob=1.0)
    assert applied is True
    assert 0.0 <= lam <= 1.0
    assert torch.equal(y_a, targets)
    assert not torch.equal(mixed, imgs) or math.isclose(lam, 1.0)

    # Exact weighted loss parity
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    logits = torch.randn(4, 5)
    loss = compute_cutmix_loss(criterion, logits, y_a, y_b, lam, was_applied=True)
    expected = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
    assert torch.allclose(loss, expected)


def test_phone_camera_augmentation_and_transform_wiring():
    """PhoneCameraAugmentation modifies train_transform only and leaves eval_transform intact."""
    assert build_phone_aug_transform({"enabled": False}) is None

    img = Image.new("RGB", (128, 128), color=(48, 132, 54))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, 96, 96], fill=(160, 120, 44))

    aug = PhoneCameraAugmentation(
        blur_prob=1.0,
        jpeg_prob=1.0,
        jpeg_quality_min=45,
        jpeg_quality_max=55,
        exposure_prob=1.0,
    )
    out = aug(img)
    assert isinstance(out, Image.Image)
    assert out.mode == "RGB"
    assert out.size == img.size
    assert not np.array_equal(np.asarray(out), np.asarray(img))

    # v1 preset has no PhoneCameraAugmentation; v2 inserts it into train_transform only
    cfg_v1 = load_inherited_config(REPO_ROOT / "ml" / "configs" / "experiment" / "b_mixed.yaml")
    train_v1, eval_v1 = build_transforms(cfg_v1)
    assert not any(isinstance(t, PhoneCameraAugmentation) for t in train_v1.transforms)
    assert not any(isinstance(t, PhoneCameraAugmentation) for t in eval_v1.transforms)

    cfg_v2 = load_inherited_config(
        REPO_ROOT / "ml" / "configs" / "experiment" / "b_v2_resnet50.yaml"
    )
    train_v2, eval_v2 = build_transforms(cfg_v2)
    assert any(isinstance(t, PhoneCameraAugmentation) for t in train_v2.transforms)
    assert not any(isinstance(t, PhoneCameraAugmentation) for t in eval_v2.transforms)


@pytest.mark.parametrize(
    "cfg_name,expected_arch,expected_lr",
    [
        ("b_v2_resnet50.yaml", "resnet50", 1e-4),
        ("b_v2_efficientnet_v2_s.yaml", "efficientnet_v2_s", 1e-4),
        ("b_v2_vit_b_16.yaml", "vit_b_16", 3e-5),
    ],
)
def test_regime_b_v2_configs_load_expected_settings(cfg_name, expected_arch, expected_lr):
    """Validates all three Regime B v2 YAML configs inherit Regime B splits and v2 options."""
    cfg_path = REPO_ROOT / "ml" / "configs" / "experiment" / cfg_name
    cfg = load_inherited_config(cfg_path)
    assert cfg["exp_name"] == "b_v2"
    assert cfg["model"]["architecture"] == expected_arch
    assert cfg["training"]["epochs"] == 40
    assert cfg["training"]["lr_scheduler"] == "cosine"
    assert math.isclose(float(cfg["training"]["learning_rate"]), expected_lr)
    assert cfg["sampling"]["field_fraction"] == pytest.approx(0.5)
    assert cfg["selection"]["metric"] == "field_val_macro_f1"
    assert cfg["ema"] == {"enabled": True, "decay": 0.999}
    assert cfg["cutmix"] == {"enabled": True, "alpha": 0.4, "prob": 0.3}
    assert cfg["phone_aug"]["enabled"] is True


def test_simplex_ensemble_weight_optimization_and_energy_ood(tmp_path):
    """Tests simplex ensemble NLL weight optimization, Energy OOD AUROC, and calibrate CLI."""
    rng = np.random.default_rng(123)
    n_val, n_test, c = 120, 80, 4
    val_targets = rng.integers(0, c, size=n_val)
    test_targets = rng.integers(0, c, size=n_test)

    def make_noisy_probs(targets: np.ndarray, noise: float) -> np.ndarray:
        probs = np.full((len(targets), c), noise / (c - 1), dtype=np.float64)
        for i, t in enumerate(targets):
            probs[i, t] = 1.0 - noise
        return probs

    # Member 1 is strongly accurate; members 0 and 2 are near-random
    val_m0 = np.full((n_val, c), 1.0 / c)
    val_m1 = make_noisy_probs(val_targets, noise=0.05)
    val_m2 = make_noisy_probs((val_targets + 1) % c, noise=0.3)

    weights = fit_ensemble_weights([val_m0, val_m1, val_m2], val_targets)
    assert len(weights) == 3
    assert all(w >= 0.0 for w in weights)
    assert math.isclose(sum(weights), 1.0, abs_tol=1e-6)
    assert weights[1] > 0.85

    uniform_nll = compute_nll(combine_member_probs([val_m0, val_m1, val_m2]), val_targets)
    opt_nll = compute_nll(combine_member_probs([val_m0, val_m1, val_m2], weights=weights), val_targets)
    assert opt_nll < uniform_nll

    # Energy score math & OOD separation on unnormalized logits
    known_logits = rng.normal(0.0, 0.2, size=(50, c))
    known_logits[np.arange(50), rng.integers(0, c, size=50)] = 6.0
    unknown_logits = rng.normal(0.0, 0.1, size=(50, c))
    energy_known = compute_energy_score(known_logits, temperature=1.0)
    energy_unknown = compute_energy_score(unknown_logits, temperature=1.0)
    assert np.mean(energy_known) < np.mean(energy_unknown)
    assert compute_energy_ood_auroc(known_logits, unknown_logits, temperature=1.0) == pytest.approx(
        1.0
    )

    # CLI end-to-end with --optimize-weights across two eval directories
    for idx, m_name in enumerate(["m0", "m1"]):
        ed = tmp_path / m_name / "eval"
        ed.mkdir(parents=True, exist_ok=True)
        for set_name, n, tgts in [
            ("field_val", n_val, val_targets),
            ("field_test", n_test, test_targets),
            ("other_pool", 60, np.full(60, -1)),
        ]:
            if set_name == "other_pool":
                p = softmax(rng.normal(0, 0.2, size=(n, c)), axis=1)
            else:
                p = (
                    make_noisy_probs(tgts, noise=0.06)
                    if idx == 1
                    else np.full((n, c), 1.0 / c)
                )
            np.save(ed / f"probs_{set_name}.npy", p)
            preds = np.argmax(p, axis=1)
            with open(ed / f"predictions_{set_name}.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["path", "source", "true_idx", "pred_idx", "correct", "group_id"]
                )
                writer.writeheader()
                for i in range(n):
                    writer.writerow({
                        "path": f"img_{set_name}_{i}.jpg",
                        "source": "plantdoc",
                        "true_idx": int(tgts[i]),
                        "pred_idx": int(preds[i]),
                        "correct": int(preds[i] == tgts[i]) if set_name != "other_pool" else 0,
                        "group_id": f"g_{set_name}_{i // 2}",
                    })

    out_dir = tmp_path / "calib_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "ml" / "analysis" / "calibrate.py"),
        "--eval-dir",
        str(tmp_path / "m0" / "eval"),
        str(tmp_path / "m1" / "eval"),
        "--name",
        "ens_v2",
        "--out-dir",
        str(out_dir),
        "--n-boot",
        "50",
        "--optimize-weights",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=30)
    assert res.returncode == 0, f"calibrate CLI failed:\n{res.stdout}\n{res.stderr}"

    saved = json.loads((out_dir / "ens_v2.json").read_text(encoding="utf-8"))
    assert "weights" in saved
    assert len(saved["weights"]) == 2
    assert saved["weights"][1] > saved["weights"][0]
    assert "energy_auroc_known_vs_unknown" in saved

    # Verify calibration weights validate cleanly against AppSettings
    cfg_check = load_settings(
        raw_config={
            "checkpoints": ["m0.pth", "m1.pth"],
            "weights": saved["weights"],
        },
        apply_env_overrides=False,
    )
    assert cfg_check.normalized_weights() == pytest.approx(saved["weights"])
