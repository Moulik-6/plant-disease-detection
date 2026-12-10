"""Lightweight CPU smoke test for scripts/audit_production.py."""

import json
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw

from ml.src.datasets import load_unified_class_to_idx
from ml.src.models import build_model
from scripts.audit_production import print_concise_summary, run_full_audit

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_leaf_jpg(path: Path, lesion: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (256, 256), color=(135, 138, 130))
    draw = ImageDraw.Draw(img)
    draw.ellipse([48, 32, 208, 224], fill=(42, 138, 48))
    draw.line([(128, 40), (128, 216)], fill=(140, 175, 65), width=4)
    if lesion:
        draw.ellipse([90, 90, 145, 150], fill=(108, 72, 42))
    img.save(path, format="JPEG", quality=92)


def test_audit_production_smoke(tmp_path: Path) -> None:
    class_to_idx = load_unified_class_to_idx()
    num_classes = len(class_to_idx)

    ckpt_paths = []
    for arch in ("resnet50", "efficientnet_v2_s"):
        model = build_model(
            {"model": {"architecture": arch}}, num_classes=num_classes, pretrained=False
        ).eval()
        run_dir = tmp_path / f"b_v2_{arch}" / "20261201_000000"
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump({"img_size": 224, "preprocess": "squash", "model": {"architecture": arch}}, f)
        ckpt_p = run_dir / "best.pth"
        torch.save(
            {
                "model_state": model.state_dict(),
                "state_dict": model.state_dict(),
                "architecture": arch,
                "class_to_idx": class_to_idx,
                "config": {"dataset": {"img_size": 224}, "model": {"architecture": arch}},
            },
            ckpt_p,
        )
        ckpt_paths.append(ckpt_p)

    calib_p = tmp_path / "b_v2_ensemble.json"
    calib_p.write_text(
        json.dumps({
            "temperature": 0.8220,
            "operating_points": {
                "youden_j": {"threshold": 0.7858},
                "keep_90_known": {"threshold": 0.4325},
            },
            "weights": [0.4, 0.6],
        }),
        encoding="utf-8",
    )

    pv_dir = tmp_path / "plantvillage_color"
    for cls_name in (
        "Apple___healthy",
        "Corn_(maize)___Common_rust_",
        "Corn_(maize)___healthy",
        "Tomato___healthy",
    ):
        _make_leaf_jpg(pv_dir / cls_name / "img_01.jpg", lesion=("healthy" not in cls_name))

    ps1_p = tmp_path / "start_agriscan.ps1"
    ps1_p.write_text(
        f"$env:APP_CHECKPOINTS = '{','.join(str(p) for p in ckpt_paths)}'\n"
        f"$env:APP_CALIBRATION = '{calib_p}'\n"
        f"$env:APP_DEVICE = 'cpu'\n",
        encoding="utf-8",
    )

    out_p = tmp_path / "production_audit.json"
    report = run_full_audit(
        ckpt_paths=ckpt_paths,
        calib_path=calib_p,
        onnx_dir=tmp_path / "no_onnx",
        pv_dir=pv_dir,
        manifest_path=tmp_path / "missing_manifest.csv",
        pv_clean_csv_path=tmp_path / "missing_pv_clean.csv",
        start_script_path=ps1_p,
        unified_yaml_path=REPO_ROOT / "ml" / "configs" / "labels" / "unified_classes.yaml",
        out_path=out_p,
        batch_size=4,
        parity_class_limit=3,
        max_per_class=1,
        max_clean_crops=2,
        skip_onnx=True,
    )

    assert out_p.is_file()
    l1 = report["layer1_training_serving_parity"]
    assert l1["transform_parity"]["transforms_match"] is True
    assert l1["weights_and_config_parity"]["falls_back_to_uniform_one_third"] is False
    assert l1["weights_and_config_parity"]["predictor_resolved_weights_with_start_agriscan_env"] == [0.4, 0.6]
    parity_uncal = l1["parity_38_classes"]["comparisons"]["eval_uniform_uncal_vs_predictor_uniform_uncal"]
    assert parity_uncal["n_images"] == 3
    assert parity_uncal["max_abs_prob_diff"] < 1e-5
    assert parity_uncal["top1_flip_count"] == 0

    l2 = report["layer2_checkpoint_advisory_integrity"]
    assert l2["all_0_to_37_equal"] is True
    assert l2["unified_classes_yaml"]["exact_0_to_37_equal"] is True
    assert l2["app_advisory_ipm_cards"]["exact_0_to_37_equal"] is True

    l3 = report["layer3_full_38class_cross_crop_sweep"]
    sim = l3["simplex_ensemble"]
    assert sim["num_samples"] == 4
    assert len(sim["per_class_all_38"]) == 38
    assert len(sim["crop_confusion_14x14"]) == 14
    assert len(sim["crop_confusion_14x14"][0]) == 14
    assert sim["cross_crop_errors"] + sim["same_crop_disease_errors"] == sim["total_errors"]

    l4 = report["layer4_perturbation_and_gate_stress"]
    assert l4["perturbation_suite"]["num_clean_images"] == 2
    assert "grayscale_L" in l4["perturbation_suite"]["by_perturbation"]
    assert "rgba_transparent" in l4["perturbation_suite"]["by_perturbation"]
    assert l4["gate_stress_suite"]["total_cases"] >= 10
    print_concise_summary(report, out_p)
