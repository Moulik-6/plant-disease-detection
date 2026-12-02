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
from ml.analysis.gradcam import get_target_layers_and_transform
from ml.evaluate import main as evaluate_main
from ml.evaluate import run_inference
from ml.src.datasets import ManifestDataset, PhoneCameraAugmentation, build_phone_aug_transform
from ml.src.model_zoo import load_checkpoint_model
from ml.src.models import build_model
from ml.train import (
    ModelEMA,
    apply_cutmix_batch,
    build_transforms,
    compute_cutmix_loss,
    load_inherited_config,
    resolve_channels_last,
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
    assert saved["energy_auroc_known_vs_unknown"] is None

    # Verify calibration weights validate cleanly against AppSettings
    cfg_check = load_settings(
        raw_config={
            "checkpoints": ["m0.pth", "m1.pth"],
            "weights": saved["weights"],
        },
        apply_env_overrides=False,
    )
    assert cfg_check.normalized_weights() == pytest.approx(saved["weights"])


def test_calibrate_energy_ood_with_raw_logits_and_missing_logits(tmp_path):
    """Verifies true raw logits_*.npy yield energy_auroc > 0.8 and missing logits yield null."""
    rng = np.random.default_rng(77)
    classes = 6
    specs = [("field_val", 80), ("field_test", 100), ("other_pool", 80)]

    def _write_eval_dir(eval_dir: Path, include_logits: bool) -> None:
        eval_dir.mkdir(parents=True, exist_ok=True)
        for set_name, n in specs:
            if set_name == "other_pool":
                # Near-uniform low-magnitude logits for unknown samples
                logits = rng.normal(0.0, 0.15, size=(n, classes))
                targets = np.full(n, -1, dtype=int)
            else:
                # Confident peaked logits for known samples
                targets = rng.integers(0, classes, size=n)
                logits = rng.normal(0.0, 0.25, size=(n, classes))
                logits[np.arange(n), targets] = 6.0
            probs = softmax(logits, axis=1)
            np.save(eval_dir / f"probs_{set_name}.npy", probs)
            if include_logits:
                np.save(eval_dir / f"logits_{set_name}.npy", logits)

            preds = np.argmax(probs, axis=1)
            with open(eval_dir / f"predictions_{set_name}.csv", "w", newline="", encoding="utf-8") as f:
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

    # (a) With raw logits_*.npy -> non-inverted -E(x) AUROC > 0.8
    ed_with_logits = tmp_path / "with_logits" / "eval"
    _write_eval_dir(ed_with_logits, include_logits=True)
    out_with = tmp_path / "out_with_logits"
    res_with = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ml" / "analysis" / "calibrate.py"),
            "--eval-dir",
            str(ed_with_logits),
            "--name",
            "raw_logits_run",
            "--out-dir",
            str(out_with),
            "--n-boot",
            "20",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    assert res_with.returncode == 0, f"calibrate.py failed:\n{res_with.stdout}\n{res_with.stderr}"
    saved_with = json.loads((out_with / "raw_logits_run.json").read_text(encoding="utf-8"))
    assert saved_with["energy_auroc_known_vs_unknown"] is not None
    assert saved_with["energy_auroc_known_vs_unknown"] > 0.8

    # (b) Without logits_*.npy -> cleanly yields null without crashing
    ed_no_logits = tmp_path / "no_logits" / "eval"
    _write_eval_dir(ed_no_logits, include_logits=False)
    out_without = tmp_path / "out_no_logits"
    res_without = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ml" / "analysis" / "calibrate.py"),
            "--eval-dir",
            str(ed_no_logits),
            "--name",
            "probs_only_run",
            "--out-dir",
            str(out_without),
            "--n-boot",
            "20",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    assert res_without.returncode == 0, (
        f"calibrate.py failed:\n{res_without.stdout}\n{res_without.stderr}"
    )
    saved_without = json.loads((out_without / "probs_only_run.json").read_text(encoding="utf-8"))
    assert saved_without["energy_auroc_known_vs_unknown"] is None


def test_ablation_and_lightweight_configs_load_expected_overrides():
    """Validates the 3 new v2 ablation/lightweight YAML configs inherit and override cleanly."""
    no_phone = load_inherited_config(
        REPO_ROOT / "ml" / "configs" / "experiment" / "b_v2_ablation_no_phone.yaml"
    )
    assert no_phone["exp_name"] == "b_v2_ablation_no_phone"
    assert no_phone["manifest_path"] == "data/manifest_v2.csv"
    assert no_phone["model"]["architecture"] == "efficientnet_v2_s"
    assert no_phone["training"]["epochs"] == 40
    assert no_phone["ema"] == {"enabled": True, "decay": 0.999}
    assert no_phone["cutmix"] == {"enabled": True, "alpha": 0.4, "prob": 0.3}
    assert no_phone["phone_aug"]["enabled"] is False
    train_np, eval_np = build_transforms(no_phone)
    assert not any(isinstance(t, PhoneCameraAugmentation) for t in train_np.transforms)
    assert not any(isinstance(t, PhoneCameraAugmentation) for t in eval_np.transforms)

    no_ema_cutmix = load_inherited_config(
        REPO_ROOT / "ml" / "configs" / "experiment" / "b_v2_ablation_no_ema_cutmix.yaml"
    )
    assert no_ema_cutmix["exp_name"] == "b_v2_ablation_no_ema_cutmix"
    assert no_ema_cutmix["manifest_path"] == "data/manifest_v2.csv"
    assert no_ema_cutmix["model"]["architecture"] == "efficientnet_v2_s"
    assert no_ema_cutmix["ema"]["enabled"] is False
    assert no_ema_cutmix["cutmix"]["enabled"] is False
    assert no_ema_cutmix["phone_aug"]["enabled"] is True

    light_cfg = load_inherited_config(
        REPO_ROOT / "ml" / "configs" / "experiment" / "b_v2_efficientnet_b0.yaml"
    )
    assert light_cfg["exp_name"] == "b_v2_light"
    assert light_cfg["manifest_path"] == "data/manifest_v2.csv"
    assert light_cfg["model"]["architecture"] == "efficientnet_b0"
    assert light_cfg["ema"] == {"enabled": True, "decay": 0.999}
    assert light_cfg["cutmix"] == {"enabled": True, "alpha": 0.4, "prob": 0.3}
    assert light_cfg["phone_aug"]["enabled"] is True


def test_efficientnet_b0_build_and_gradcam_target_layer():
    """Verifies efficientnet_b0 builds cleanly, skips channels_last, and supports Grad-CAM."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    cfg = {"model": {"architecture": "efficientnet_b0", "dropout": 0.2}}
    model = build_model(cfg, num_classes=38, pretrained=False).eval()
    assert resolve_channels_last("auto", "efficientnet_b0") is False

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 38)

    target_layers, reshape_transform = get_target_layers_and_transform(model, "efficientnet_b0")
    assert target_layers == [model.features[-1]]
    assert reshape_transform is None

    with GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_transform) as cam:
        heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(0)])
    assert heatmap.shape == (1, 224, 224)
    assert np.all(np.isfinite(heatmap))


def test_evaluate_tta_logit_averaging_and_cli_metadata(tmp_path, monkeypatch):
    """Verifies 2x horizontal-flip TTA math in run_inference and --tta CLI metadata output."""
    from torchvision import transforms

    class AsymmetricSpatialModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Left-half mean vs right-half mean produces asymmetric logits under horizontal flip
            w = x.shape[-1]
            left = x[..., : w // 2].mean(dim=(1, 2, 3))
            right = x[..., w // 2 :].mean(dim=(1, 2, 3))
            return torch.stack([left - right, right - left, 0.5 * left], dim=-1)

    class_to_idx = {"c_0": 0, "c_1": 1, "c_2": 2}
    img_path = tmp_path / "asymmetric.png"
    img = Image.new("RGB", (32, 32), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 15, 31], fill=(240, 20, 20))
    draw.rectangle([16, 0, 31, 31], fill=(10, 20, 200))
    img.save(img_path)

    manifest_path = tmp_path / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["path", "source", "unified_label", "split", "group_id", "confidence_level", "pv_dup"],
        )
        writer.writeheader()
        writer.writerow({
            "path": str(img_path),
            "source": "plantdoc",
            "unified_label": "c_0",
            "split": "field_test",
            "group_id": "g_0",
            "confidence_level": "high",
            "pv_dup": "0",
        })

    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    ds = ManifestDataset(
        manifest_path=manifest_path,
        splits=["field_test"],
        transform=tf,
        class_to_idx=class_to_idx,
        use_cache=False,
    )
    asym_model = AsymmetricSpatialModel().eval()
    tensor_x = ds[0][0].unsqueeze(0)
    with torch.no_grad():
        logits_orig = asym_model(tensor_x)
        logits_flip = asym_model(torch.flip(tensor_x, dims=[-1]))
        expected_notta = torch.softmax(logits_orig, dim=-1).numpy()
        expected_tta = torch.softmax(0.5 * (logits_orig + logits_flip), dim=-1).numpy()

    probs_notta = run_inference(asym_model, ds, torch.device("cpu"), use_cuda=False, tta=False)
    probs_tta = run_inference(asym_model, ds, torch.device("cpu"), use_cuda=False, tta=True)
    np.testing.assert_allclose(probs_notta, expected_notta, atol=1e-6)
    np.testing.assert_allclose(probs_tta, expected_tta, atol=1e-6)
    assert not np.allclose(probs_notta, probs_tta)

    # CLI end-to-end test: default (--no-tta) vs --tta with --ensemble --out
    run_dir = tmp_path / "runs" / "b_v2_light_efficientnet_b0" / "20261201_000000"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_model = build_model({"model": {"architecture": "efficientnet_b0"}}, num_classes=3, pretrained=False)
    ckpt_cfg = {"model": {"architecture": "efficientnet_b0"}, "img_size": 224, "preprocess": "squash"}
    (run_dir / "config.yaml").write_text(
        "model:\n  architecture: efficientnet_b0\nimg_size: 224\npreprocess: squash\nuse_cache: false\n",
        encoding="utf-8",
    )
    torch.save(
        {
            "state_dict": ckpt_model.state_dict(),
            "architecture": "efficientnet_b0",
            "class_to_idx": class_to_idx,
            "config": ckpt_cfg,
        },
        run_dir / "best.pth",
    )

    out_notta = tmp_path / "out_notta"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ml/evaluate.py",
            "--run",
            str(run_dir),
            "--sets",
            "field_test",
            "--manifest",
            str(manifest_path),
            "--device",
            "cpu",
            "--out",
            str(out_notta),
        ],
    )
    evaluate_main()
    assert json.loads((run_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))["tta"] is False
    assert json.loads((out_notta / "comparison_summary.json").read_text(encoding="utf-8"))["tta"] is False

    out_tta = tmp_path / "out_tta"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ml/evaluate.py",
            "--run",
            str(run_dir),
            "--ensemble",
            "--tta",
            "--sets",
            "field_test",
            "--manifest",
            str(manifest_path),
            "--device",
            "cpu",
            "--out",
            str(out_tta),
        ],
    )
    evaluate_main()
    assert json.loads((run_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))["tta"] is True
    assert json.loads((out_tta / "eval" / "metrics.json").read_text(encoding="utf-8"))["tta"] is True
    assert json.loads((out_tta / "comparison_summary.json").read_text(encoding="utf-8"))["tta"] is True
    assert (run_dir / "eval" / "logits_field_test.npy").is_file()
    assert (out_tta / "eval" / "logits_field_test.npy").is_file()
    saved_logits = np.load(run_dir / "eval" / "logits_field_test.npy")
    saved_probs = np.load(run_dir / "eval" / "probs_field_test.npy")
    assert saved_logits.shape == saved_probs.shape
    np.testing.assert_allclose(softmax(saved_logits, axis=1), saved_probs, atol=1e-5)
