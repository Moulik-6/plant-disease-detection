"""Unit tests for ml/evaluate.py --save-features and --max-samples-per-class."""

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch
from PIL import Image

from ml.evaluate import (
    _resolve_classifier_linear_layer,
    build_dataset_for_split,
    build_eval_transform,
    run_inference_with_logits_and_features,
)
from ml.evaluate import main as evaluate_main
from ml.src.models import build_model


def _make_manifest_and_images(
    tmp_path: Path,
    rows_spec: List[Tuple[str, str, str]],
    img_size: int = 224,
) -> Path:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_path / "manifest.csv"

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["path", "source", "unified_label", "split", "group_id", "confidence_level", "pv_dup"],
        )
        writer.writeheader()
        for idx, (source, split_name, label) in enumerate(rows_spec):
            p = img_dir / f"img_{idx}.png"
            arr = np.zeros((img_size, img_size, 3), dtype=np.uint8)
            arr[:, : img_size // 2, :] = (20 + (idx * 37) % 200, 180, 40)
            arr[:, img_size // 2 :, :] = (10, 40, 20 + (idx * 53) % 200)
            Image.fromarray(arr, mode="RGB").save(p)
            writer.writerow({
                "path": str(p),
                "source": source,
                "unified_label": label,
                "split": split_name,
                "group_id": f"grp_{idx}",
                "confidence_level": "high",
                "pv_dup": "0",
            })
    return manifest_path


def _save_run_checkpoint(
    run_dir: Path,
    arch: str,
    class_to_idx: Dict[str, int],
    dropout: float = 0.2,
) -> torch.nn.Module:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": {"architecture": arch, "dropout": dropout},
        "img_size": 224,
        "preprocess": "squash",
        "use_cache": False,
    }
    model = build_model(cfg, num_classes=len(class_to_idx), pretrained=False).eval()
    (run_dir / "config.yaml").write_text(
        f"model:\n  architecture: {arch}\n  dropout: {dropout}\n"
        "img_size: 224\npreprocess: squash\nuse_cache: false\n",
        encoding="utf-8",
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": arch,
            "class_to_idx": class_to_idx,
            "config": cfg,
        },
        run_dir / "best.pth",
    )
    return model


@pytest.mark.parametrize(
    ("arch", "dropout", "expected_dim"),
    [
        ("resnet50", 0.2, 2048),
        ("efficientnet_v2_s", 0.2, 1280),
        ("vit_b_16", 0.2, 768),
        ("vit_b_16", 0.0, 768),
    ],
)
def test_save_features_all_architectures_and_logit_parity(
    tmp_path: Path,
    monkeypatch,
    arch: str,
    dropout: float,
    expected_dim: int,
) -> None:
    class_to_idx = {"c_0": 0, "c_1": 1, "c_2": 2}
    manifest_path = _make_manifest_and_images(
        tmp_path,
        [
            ("plantdoc", "field_test", "c_0"),
            ("plantwild", "field_test", "c_1"),
            ("plantdoc", "field_test", "c_2"),
        ],
    )
    run_dir = tmp_path / "runs" / f"b_v2_{arch}" / "20261201_000000"
    _save_run_checkpoint(run_dir, arch=arch, class_to_idx=class_to_idx, dropout=dropout)

    # 1. Baseline without --save-features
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
            "--batch-size",
            "2",
        ],
    )
    evaluate_main()
    logits_no_feat = np.load(run_dir / "eval" / "logits_field_test.npy")
    assert not (run_dir / "eval" / "features_field_test.npy").exists()

    # 2. With --save-features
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
            "--batch-size",
            "2",
            "--save-features",
        ],
    )
    evaluate_main()
    logits_with_feat = np.load(run_dir / "eval" / "logits_field_test.npy")
    features = np.load(run_dir / "eval" / "features_field_test.npy")

    assert np.array_equal(logits_no_feat, logits_with_feat)
    assert features.dtype == np.float16
    assert features.shape == (3, expected_dim)
    assert features.shape[0] == logits_with_feat.shape[0]
    assert np.all(np.isfinite(features))


def test_save_features_tta_and_hook_cleanup(tmp_path: Path) -> None:
    class_to_idx = {"c_0": 0, "c_1": 1}
    manifest_path = _make_manifest_and_images(
        tmp_path,
        [("plantdoc", "field_test", "c_0"), ("plantdoc", "field_test", "c_1")],
    )
    cfg = {"model": {"architecture": "resnet50", "dropout": 0.2}, "img_size": 224, "preprocess": "squash"}
    model = build_model(cfg, num_classes=2, pretrained=False).eval()
    ds = build_dataset_for_split(
        set_name="field_test",
        manifest_path=manifest_path,
        transform=build_eval_transform(cfg),
        class_to_idx=class_to_idx,
        use_cache=False,
    )

    _, logits_no_feat, feat_none = run_inference_with_logits_and_features(
        model=model,
        dataset=ds,
        device=torch.device("cpu"),
        use_cuda=False,
        tta=True,
        save_features=False,
    )
    assert feat_none is None

    _, logits_tta, feat_tta = run_inference_with_logits_and_features(
        model=model,
        dataset=ds,
        device=torch.device("cpu"),
        use_cuda=False,
        tta=True,
        save_features=True,
    )
    assert np.array_equal(logits_no_feat, logits_tta)
    assert feat_tta is not None
    assert feat_tta.dtype == np.float16
    assert feat_tta.shape == (2, 2048)

    # Hook must be cleanly removed after inference
    head_layer = _resolve_classifier_linear_layer(model)
    assert len(head_layer._forward_pre_hooks) == 0

    # Verify TTA averages original + flipped penultimate features in float32 before float16 cast
    _, _, feat_orig = run_inference_with_logits_and_features(
        model=model,
        dataset=ds,
        device=torch.device("cpu"),
        use_cuda=False,
        tta=False,
        save_features=True,
    )
    assert feat_orig is not None
    assert not np.array_equal(feat_tta, feat_orig)


def test_max_samples_per_class_stratified_and_deterministic_on_train(tmp_path: Path, monkeypatch) -> None:
    class_to_idx = {"c_0": 0, "c_1": 1, "c_2": 2}
    rows_spec = [
        # 5 samples in c_0 (spanning pv_train & field_train)
        ("plantvillage", "pv_train", "c_0"),
        ("plantvillage", "pv_train", "c_0"),
        ("plantdoc", "field_train", "c_0"),
        ("plantwild", "field_train", "c_0"),
        ("plantvillage", "pv_train", "c_0"),
        # 4 samples in c_1
        ("plantvillage", "pv_train", "c_1"),
        ("plantdoc", "field_train", "c_1"),
        ("plantwild", "field_train", "c_1"),
        ("plantvillage", "pv_train", "c_1"),
        # 1 sample in c_2 (below cap of 2)
        ("plantvillage", "pv_train", "c_2"),
    ]
    manifest_path = _make_manifest_and_images(tmp_path, rows_spec)
    run_a = tmp_path / "runs" / "run_a" / "20261201_000000"
    run_b = tmp_path / "runs" / "run_b" / "20261201_000000"
    _save_run_checkpoint(run_a, arch="resnet50", class_to_idx=class_to_idx)
    _save_run_checkpoint(run_b, arch="resnet50", class_to_idx=class_to_idx)

    for r_dir in (run_a, run_b):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "ml/evaluate.py",
                "--run",
                str(r_dir),
                "--sets",
                "train",
                "--manifest",
                str(manifest_path),
                "--device",
                "cpu",
                "--max-samples-per-class",
                "2",
                "--save-features",
            ],
        )
        evaluate_main()

    with open(run_a / "eval" / "predictions_train.csv", "r", encoding="utf-8") as f:
        rows_a = list(csv.DictReader(f))
    with open(run_b / "eval" / "predictions_train.csv", "r", encoding="utf-8") as f:
        rows_b = list(csv.DictReader(f))

    # 2 + 2 + 1 = 5 samples total, identical deterministic order across runs
    assert len(rows_a) == 5
    assert [r["path"] for r in rows_a] == [r["path"] for r in rows_b]
    counts = {lbl: sum(1 for r in rows_a if r["true_label"] == lbl) for lbl in class_to_idx}
    assert counts == {"c_0": 2, "c_1": 2, "c_2": 1}

    feat_a = np.load(run_a / "eval" / "features_train.npy")
    logits_a = np.load(run_a / "eval" / "logits_train.npy")
    assert feat_a.dtype == np.float16
    assert feat_a.shape == (5, 2048)
    assert logits_a.shape == (5, 3)
