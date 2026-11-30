"""
Unit and CLI tests for PlantWild v2 deduplicated ingestion (`ml/data/ingest_plantwild_v2.py`)
and v2 manifest wiring in `ml/configs/experiment/b_v2_*.yaml`.
"""

import csv
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ml.data.ingest_plantwild_v2 import ingest_plantwild_v2
from ml.src.datasets import ManifestDataset
from ml.train import load_inherited_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_pattern_image(seed_mode: str, size=(128, 128)) -> Image.Image:
    """Generates distinct structured images so perceptual hashes reliably separate patterns."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if seed_mode == "eval_rings":
        r = np.sqrt((xx - w * 0.45) ** 2 + (yy - h * 0.45) ** 2)
        base = 128.0 + 110.0 * np.sin(r / 4.0)
        rgb = np.stack([base, 255.0 - base, (xx * 2.0) % 255], axis=-1)
    elif seed_mode == "train_grid":
        base = 128.0 + 110.0 * np.sin(xx / 3.0) * np.cos(yy / 3.0)
        rgb = np.stack([base, base * 0.7, (yy * 2.0) % 255], axis=-1)
    elif seed_mode == "novel_diagonal":
        base = 128.0 + 115.0 * np.sin((xx + 2.0 * yy) / 5.0)
        rgb = np.stack([(xx + yy) % 255, base, 255.0 - base], axis=-1)
    elif seed_mode == "novel_vertical":
        base = 128.0 + 115.0 * np.cos((3.0 * xx - yy) / 6.0)
        rgb = np.stack([255.0 - base, (yy * 3.0) % 255, base], axis=-1)
    else:
        raise ValueError(f"Unknown seed_mode: {seed_mode}")
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def test_ingest_plantwild_v2_dedup_mapping_and_zero_leakage(tmp_path):
    """
    Verifies label mapping, unmapped skipping, exact + pHash leakage rejection against
    eval/train splits, field_train-only assignment, and unmodified base manifest.
    """
    base_dir = tmp_path / "base_imgs"
    base_dir.mkdir(parents=True, exist_ok=True)

    eval_test_img = base_dir / "eval_test.png"
    eval_val_img = base_dir / "eval_val.png"
    train_img = base_dir / "train_existing.png"

    img_eval_test = _make_pattern_image("eval_rings")
    img_eval_val = _make_pattern_image("novel_vertical")
    img_train = _make_pattern_image("train_grid")

    img_eval_test.save(eval_test_img, format="PNG")
    img_eval_val.save(eval_val_img, format="PNG")
    img_train.save(train_img, format="PNG")

    base_manifest = tmp_path / "manifest.csv"
    fieldnames = [
        "path",
        "source",
        "orig_label",
        "unified_label",
        "confidence_level",
        "orig_split",
        "legacy_split",
        "group_id",
        "split",
        "pv_dup",
    ]
    base_rows = [
        {
            "path": str(eval_test_img),
            "source": "plantdoc",
            "orig_label": "Apple Scab Leaf",
            "unified_label": "Apple___Apple_scab",
            "confidence_level": "high",
            "orig_split": "test",
            "legacy_split": "",
            "group_id": "g_test_1",
            "split": "field_test",
            "pv_dup": "0",
        },
        {
            "path": str(eval_val_img),
            "source": "plantwild",
            "orig_label": "potato late blight",
            "unified_label": "Potato___Late_blight",
            "confidence_level": "high",
            "orig_split": "",
            "legacy_split": "",
            "group_id": "g_val_1",
            "split": "field_val",
            "pv_dup": "0",
        },
        {
            "path": str(train_img),
            "source": "plantwild",
            "orig_label": "tomato early blight",
            "unified_label": "Tomato___Early_blight",
            "confidence_level": "high",
            "orig_split": "",
            "legacy_split": "",
            "group_id": "g_train_1",
            "split": "field_train",
            "pv_dup": "0",
        },
    ]
    with open(base_manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(base_rows)

    base_bytes_before = base_manifest.read_bytes()

    # Build synthetic PlantWild v2 folder tree
    v2_root = tmp_path / "plantwild_v2"
    (v2_root / "images" / "apple scab").mkdir(parents=True)
    (v2_root / "images" / "Potato___Late_blight").mkdir(parents=True)
    (v2_root / "images" / "mango anthracnose").mkdir(parents=True)  # non-38 -> skipped

    # 1. Exact duplicate of field_test (identical file bytes) -> dropped_exact
    (v2_root / "images" / "apple scab" / "exact_leak.png").write_bytes(eval_test_img.read_bytes())

    # 2. Near-duplicate of field_val (JPEG re-compressed, diff SHA256, tiny pHash diff)
    near_eval = img_eval_val.copy()
    ImageDraw.Draw(near_eval).point((2, 2), fill=(255, 0, 0))
    near_eval.save(
        v2_root / "images" / "Potato___Late_blight" / "near_val_leak.jpg",
        format="JPEG",
        quality=85,
    )

    # 3. Near-duplicate of existing field_train (diff SHA256, tiny pHash diff) -> dropped_phash_train_dup
    near_train = img_train.copy()
    ImageDraw.Draw(near_train).point((1, 1), fill=(0, 255, 0))
    near_train.save(
        v2_root / "images" / "apple scab" / "near_train_dup.jpg",
        format="JPEG",
        quality=85,
    )

    # 4. Unique valid sample -> kept in field_train
    novel_img = _make_pattern_image("novel_diagonal")
    novel_img.save(v2_root / "images" / "apple scab" / "novel_leaf.png", format="PNG")

    # 5. Unmapped non-38 sample -> skipped cleanly
    novel_img.save(v2_root / "images" / "mango anthracnose" / "mango_01.png", format="PNG")

    out_manifest = tmp_path / "manifest_v2.csv"
    summary_json = tmp_path / "manifest_v2_summary.json"

    summary = ingest_plantwild_v2(
        plantwild_v2_dir=str(v2_root),
        base_manifest=str(base_manifest),
        output_manifest=str(out_manifest),
        summary_json=str(summary_json),
        phash_threshold=8,
        mapping_file=str(REPO_ROOT / "ml" / "configs" / "mappings" / "plantwild_map.yaml"),
        unified_classes_file=str(REPO_ROOT / "ml" / "configs" / "labels" / "unified_classes.yaml"),
        workers=2,
    )

    # Base manifest stays completely untouched
    assert base_manifest.read_bytes() == base_bytes_before

    # Verify summary counts
    assert summary["total_scanned"] == 5
    assert summary["mapped"] == 4
    assert summary["skipped_unmapped"] == 1
    assert summary["unmapped_folders"] == ["mango anthracnose"]
    assert summary["dropped_exact"] == 1
    assert summary["dropped_phash_eval_leakage"] == 1
    assert summary["dropped_phash_train_dup"] == 1
    assert summary["added_to_field_train"] == 1
    assert summary["per_class_added"] == {"Apple___Apple_scab": 1}
    assert summary["base_manifest_rows"] == 3
    assert summary["output_manifest_rows"] == 4

    assert summary_json.is_file()
    saved_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert saved_summary == summary

    # Inspect output manifest rows
    with open(out_manifest, "r", newline="", encoding="utf-8") as f:
        out_rows = list(csv.DictReader(f))
    assert len(out_rows) == 4

    v2_rows = [r for r in out_rows if r["source"] == "plantwild_v2"]
    assert len(v2_rows) == 1
    assert v2_rows[0]["split"] == "field_train"
    assert v2_rows[0]["unified_label"] == "Apple___Apple_scab"

    # Untouched eval splits contain zero plantwild_v2 leakage
    assert all(
        r["source"] != "plantwild_v2"
        for r in out_rows
        if r["split"] in {"field_test", "field_val"}
    )

    # ManifestDataset resolves both base and new plantwild_v2 samples cleanly
    ds_train = ManifestDataset(
        manifest_path=out_manifest,
        splits=["field_train"],
        use_cache=False,
    )
    assert len(ds_train) == 2
    assert set(ds_train.sources) == {"plantwild", "plantwild_v2"}


def test_ingest_plantwild_v2_help_cli_and_config_paths():
    """Verifies `--help` exits 0 and v2 configs point to data/manifest_v2.csv while v1 keeps manifest.csv."""
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "ml" / "data" / "ingest_plantwild_v2.py"), "--help"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    assert res.returncode == 0, f"--help failed: {res.stderr}"
    assert "--plantwild-v2-dir" in res.stdout
    assert "--phash-threshold" in res.stdout

    v1_cfg = load_inherited_config(REPO_ROOT / "ml" / "configs" / "experiment" / "b_mixed.yaml")
    assert v1_cfg["manifest_path"] == "data/manifest.csv"

    for cfg_name in (
        "b_v2_resnet50.yaml",
        "b_v2_efficientnet_v2_s.yaml",
        "b_v2_vit_b_16.yaml",
    ):
        v2_cfg = load_inherited_config(REPO_ROOT / "ml" / "configs" / "experiment" / cfg_name)
        assert v2_cfg["manifest_path"] == "data/manifest_v2.csv"


def test_ingest_plantwild_v2_logs_warning_and_counts_missing_existing_files(tmp_path, caplog):
    """Missing existing manifest images log warnings and increment summary counter without crashing."""
    base_manifest = tmp_path / "manifest.csv"
    fieldnames = [
        "path",
        "source",
        "orig_label",
        "unified_label",
        "confidence_level",
        "orig_split",
        "legacy_split",
        "group_id",
        "split",
        "pv_dup",
    ]
    with open(base_manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({
            "path": str(tmp_path / "does_not_exist_eval.png"),
            "source": "plantdoc",
            "orig_label": "Apple Scab Leaf",
            "unified_label": "Apple___Apple_scab",
            "confidence_level": "high",
            "orig_split": "test",
            "legacy_split": "",
            "group_id": "g_missing_1",
            "split": "field_test",
            "pv_dup": "0",
        })
        writer.writerow({
            "path": str(tmp_path / "does_not_exist_train.jpg"),
            "source": "plantwild",
            "orig_label": "tomato leaf",
            "unified_label": "Tomato___healthy",
            "confidence_level": "high",
            "orig_split": "",
            "legacy_split": "",
            "group_id": "g_missing_2",
            "split": "field_train",
            "pv_dup": "0",
        })

    v2_root = tmp_path / "plantwild_v2"
    (v2_root / "images" / "apple scab").mkdir(parents=True)
    _make_pattern_image("novel_diagonal").save(
        v2_root / "images" / "apple scab" / "valid_new.png", format="PNG"
    )

    out_manifest = tmp_path / "manifest_v2.csv"
    summary_json = tmp_path / "manifest_v2_summary.json"

    with caplog.at_level(logging.WARNING, logger="ingest_plantwild_v2"):
        caplog.clear()
        summary = ingest_plantwild_v2(
            plantwild_v2_dir=str(v2_root),
            base_manifest=str(base_manifest),
            output_manifest=str(out_manifest),
            summary_json=str(summary_json),
            phash_threshold=8,
            mapping_file=str(REPO_ROOT / "ml" / "configs" / "mappings" / "plantwild_map.yaml"),
            unified_classes_file=str(REPO_ROOT / "ml" / "configs" / "labels" / "unified_classes.yaml"),
            workers=1,
        )

    assert summary["existing_rows_missing_on_disk"] == 2
    assert summary["added_to_field_train"] == 1
    assert summary["output_manifest_rows"] == 3
    warning_msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("missing on disk" in msg.lower() for msg in warning_msgs)
