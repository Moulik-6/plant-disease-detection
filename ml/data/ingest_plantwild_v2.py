#!/usr/bin/env python3
"""
PlantWild v2 Deduplicated Ingestion Pipeline (Step 2B).

Scans an extracted PlantWild v2 directory, maps class folders to the 38 canonical
classes in `ml/configs/labels/unified_classes.yaml`, deduplicates candidates by
exact SHA256 and 64-bit pHash (hamming_distance <= threshold) against ALL splits
in `--base-manifest` (prioritizing strict zero-leakage against evaluation/validation
splits), and appends surviving images strictly to `split="field_train"` inside a
new versioned manifest (`--output-manifest`), never modifying `--base-manifest`.
"""

import argparse
import csv
import hashlib
import io
import json
import logging
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import imagehash
import numpy as np
from PIL import Image

# Ensure repository root is on sys.path for direct script execution
_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from ml.data.sources.plantwild import PlantWildAdapter  # noqa: E402
from ml.src.datasets import DEFAULT_SOURCE_ROOTS, load_unified_class_to_idx  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest_plantwild_v2")

VALID_IMAGE_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_MANIFEST_COLUMNS: List[str] = [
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
KNOWN_EVAL_SPLITS: Set[str] = {
    "field_test",
    "field_val",
    "pv_clean_test",
    "unknown_test",
    "pv_test",
    "pv_val",
    "pv_legacy_test",
    "other_pool",
    "test",
    "val",
}


def _compute_hashes_for_file(file_path: Path) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """Computes (sha256_hex, 64-bit bool phash) for one image file, returning (None, None) on failure."""
    try:
        raw_bytes = file_path.read_bytes()
        sha_hex = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB") if img.mode != "RGB" else img
            phash_bits = imagehash.phash(rgb_img, hash_size=8).hash.flatten().astype(bool)
        return sha_hex, phash_bits
    except Exception as exc:
        logger.warning("Skipping unreadable image '%s': %s", file_path, exc)
        return None, None


def _compute_hashes_batch(
    paths: List[Path], workers: int = 8
) -> List[Tuple[Optional[str], Optional[np.ndarray]]]:
    """Computes SHA256 and pHash across image paths with bounded thread parallelism."""
    if not paths:
        return []
    max_workers = max(1, min(workers, len(paths)))
    if max_workers == 1:
        return [_compute_hashes_for_file(p) for p in paths]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_compute_hashes_for_file, paths))


def _resolve_manifest_row_path(
    row: Dict[str, str],
    base_manifest_dir: Path,
    source_roots: Dict[str, Path],
) -> Optional[Path]:
    """Resolves a base manifest row's image path across cache, cwd, manifest dir, and source_roots."""
    cache_str = str(row.get("cache_path", "") or "").strip()
    if cache_str:
        cp = Path(cache_str)
        if cp.is_file():
            return cp.resolve()

    raw_path = str(row.get("path", "") or "").strip()
    if not raw_path:
        return None

    rel = Path(raw_path)
    candidates = [rel, base_manifest_dir / rel, base_manifest_dir.parent / rel]
    src = str(row.get("source", "") or "").lower().strip()
    if src in source_roots:
        candidates.append(source_roots[src] / rel)

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _is_eval_split(split_name: str) -> bool:
    """Returns True if the manifest split represents validation, test, or OOD evaluation data."""
    norm = split_name.strip().lower()
    if norm in KNOWN_EVAL_SPLITS:
        return True
    return not norm.endswith("_train")


def _min_hamming_distances(
    cand_pm1: np.ndarray,
    ref_pm1: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:
    """
    Computes exact minimum 64-bit Hamming distance from each candidate row in `cand_pm1`
    to any row in `ref_pm1` using {-1.0, +1.0} float32 dot products:
        hamming(u, v) = (64 - dot(u, v)) / 2
    """
    n_cand = len(cand_pm1)
    if n_cand == 0:
        return np.empty((0,), dtype=np.int32)
    if len(ref_pm1) == 0:
        return np.full((n_cand,), 65, dtype=np.int32)

    ref_t = ref_pm1.T
    min_dists = np.empty((n_cand,), dtype=np.int32)
    for start in range(0, n_cand, chunk_size):
        end = min(start + chunk_size, n_cand)
        dots = cand_pm1[start:end] @ ref_t
        max_dot = np.max(dots, axis=1)
        min_dists[start:end] = np.rint((64.0 - max_dot) * 0.5).astype(np.int32)
    return min_dists


def _discover_class_dirs(dataset_dir: Path) -> List[Tuple[str, Path]]:
    """
    Discovers (orig_split, class_dir) pairs inside PlantWild v2 root layouts:
      - <dir>/images/<class>/...
      - <dir>/plantwild/images/<class>/...
      - <dir>/{train,val,test}/<class>/...
      - <dir>/<class>/...
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(f"PlantWild v2 directory does not exist: {dataset_dir}")

    if (dataset_dir / "images").is_dir():
        scan_roots = [("", dataset_dir / "images")]
    elif (dataset_dir / "plantwild" / "images").is_dir():
        scan_roots = [("", dataset_dir / "plantwild" / "images")]
    else:
        split_subdirs = [
            (sp, dataset_dir / sp)
            for sp in ("train", "val", "test")
            if (dataset_dir / sp).is_dir()
        ]
        # Treat split subdirs as containers only if they themselves contain class subdirectories
        if split_subdirs and any(
            any(child.is_dir() for child in sp_path.iterdir())
            for _, sp_path in split_subdirs
        ):
            scan_roots = split_subdirs
        else:
            scan_roots = [("", dataset_dir)]

    discovered: List[Tuple[str, Path]] = []
    for orig_split, root in scan_roots:
        for item in sorted(root.iterdir()):
            if item.is_dir():
                discovered.append((orig_split, item))
    return discovered


def _resolve_canonical_label(
    folder_name: str,
    adapter: PlantWildAdapter,
    canonical_classes: Set[str],
    canonical_lower: Dict[str, str],
) -> Tuple[Optional[str], str]:
    """Maps a PlantWild v2 folder name to one of the 38 canonical labels or returns (None, '')."""
    mapped, confidence = adapter._match_category(folder_name)
    if mapped in canonical_classes:
        return mapped, confidence or "high"

    if folder_name in canonical_classes:
        return folder_name, "high"

    norm = folder_name.strip().lower()
    if norm in canonical_lower:
        return canonical_lower[norm], "high"

    return None, ""


def _format_manifest_path(img_path: Path, cwd: Path) -> str:
    """Formats image path as POSIX cwd-relative when inside CWD, else resolved POSIX path."""
    resolved = img_path.resolve()
    try:
        return resolved.relative_to(cwd.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def ingest_plantwild_v2(
    plantwild_v2_dir: str,
    base_manifest: str,
    output_manifest: str,
    summary_json: str,
    phash_threshold: int = 8,
    mapping_file: str = "ml/configs/mappings/plantwild_map.yaml",
    unified_classes_file: str = "ml/configs/labels/unified_classes.yaml",
    workers: int = 8,
) -> Dict[str, Any]:
    """
    Performs deduplicated PlantWild v2 ingestion into `field_train` and writes a
    new versioned manifest CSV + JSON audit summary without altering `--base-manifest`.
    """
    v2_root = Path(plantwild_v2_dir).resolve()
    base_path = Path(base_manifest).resolve()
    out_path = Path(output_manifest).resolve()
    summary_path = Path(summary_json).resolve()

    if not base_path.is_file():
        raise FileNotFoundError(f"Base manifest CSV not found: {base_path}")
    if base_path == out_path:
        raise ValueError("--output-manifest must be distinct from --base-manifest.")

    # 1. Load canonical 38 classes and PlantWild mapping rules
    class_to_idx = load_unified_class_to_idx(unified_classes_file)
    canonical_classes = set(class_to_idx.keys())
    canonical_lower = {c.lower(): c for c in canonical_classes}

    adapter = PlantWildAdapter(data_dir=str(v2_root), mapping_file=mapping_file)
    adapter.load_mapping()

    # 2. Load base manifest rows without mutating base file
    with open(base_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        base_fieldnames = list(reader.fieldnames or DEFAULT_MANIFEST_COLUMNS)
        base_rows: List[Dict[str, Any]] = [dict(row) for row in reader]

    source_roots = {k.lower(): Path(v).resolve() for k, v in DEFAULT_SOURCE_ROOTS.items()}
    base_resolved_paths: List[Optional[Path]] = [
        _resolve_manifest_row_path(row, base_path.parent, source_roots) for row in base_rows
    ]

    existing_targets: List[Path] = []
    existing_eval_flags: List[bool] = []
    existing_rows_missing_on_disk = 0
    for row, resolved in zip(base_rows, base_resolved_paths):
        if resolved is not None:
            existing_targets.append(resolved)
            existing_eval_flags.append(_is_eval_split(str(row.get("split", ""))))
        else:
            existing_rows_missing_on_disk += 1
            logger.warning(
                "Existing manifest image missing on disk during ingestion check: %s",
                row.get("path", ""),
            )

    logger.info(
        "Hashing %d existing manifest images (%d resolved on disk, %d missing) across all splits...",
        len(base_rows),
        len(existing_targets),
        existing_rows_missing_on_disk,
    )
    existing_hashes = _compute_hashes_batch(existing_targets, workers=workers)

    seen_exact_hashes: Set[str] = set()
    eval_phashes_list: List[np.ndarray] = []
    train_phashes_list: List[np.ndarray] = []

    for is_eval, (sha_hex, phash_bits) in zip(existing_eval_flags, existing_hashes):
        if sha_hex is not None:
            seen_exact_hashes.add(sha_hex)
        if phash_bits is not None:
            pm1 = phash_bits.astype(np.float32) * 2.0 - 1.0
            if is_eval:
                eval_phashes_list.append(pm1)
            else:
                train_phashes_list.append(pm1)

    eval_phashes = (
        np.stack(eval_phashes_list, axis=0)
        if eval_phashes_list
        else np.empty((0, 64), dtype=np.float32)
    )
    train_phashes = (
        np.stack(train_phashes_list, axis=0)
        if train_phashes_list
        else np.empty((0, 64), dtype=np.float32)
    )

    # 3. Scan PlantWild v2 candidate class folders
    class_dirs = _discover_class_dirs(v2_root)
    candidates: List[Dict[str, Any]] = []
    total_scanned = 0
    unmapped_folders: Set[str] = set()
    skipped_unmapped = 0

    for orig_split, class_dir in class_dirs:
        orig_label = class_dir.name
        unified_label, confidence = _resolve_canonical_label(
            orig_label, adapter, canonical_classes, canonical_lower
        )
        img_files = [
            p
            for p in sorted(class_dir.iterdir())
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
        ]
        total_scanned += len(img_files)

        if unified_label is None:
            if img_files:
                skipped_unmapped += len(img_files)
                unmapped_folders.add(orig_label)
                logger.info(
                    "Skipping unmapped/non-38 PlantWild v2 class '%s' (%d images).",
                    orig_label,
                    len(img_files),
                )
            continue

        for img_file in img_files:
            candidates.append({
                "file_path": img_file,
                "orig_label": orig_label,
                "unified_label": unified_label,
                "confidence_level": confidence,
                "orig_split": orig_split,
            })

    mapped_count = len(candidates)
    logger.info(
        "Scanned %d PlantWild v2 images: %d mapped to 38 canonical classes, %d skipped (unmapped).",
        total_scanned,
        mapped_count,
        skipped_unmapped,
    )

    # 4. Compute hashes & pHashes for mapped candidates
    cand_hashes = _compute_hashes_batch([c["file_path"] for c in candidates], workers=workers)

    valid_candidates: List[Dict[str, Any]] = []
    valid_pm1_list: List[np.ndarray] = []
    corrupt_or_unreadable = 0

    for cand, (sha_hex, phash_bits) in zip(candidates, cand_hashes):
        if sha_hex is None or phash_bits is None:
            corrupt_or_unreadable += 1
            continue
        cand["sha256"] = sha_hex
        cand["pm1"] = phash_bits.astype(np.float32) * 2.0 - 1.0
        valid_candidates.append(cand)
        valid_pm1_list.append(cand["pm1"])

    valid_pm1 = (
        np.stack(valid_pm1_list, axis=0)
        if valid_pm1_list
        else np.empty((0, 64), dtype=np.float32)
    )

    # Batch distance check against existing eval splits first (zero-leakage priority),
    # then against existing training splits.
    eval_min_dists = _min_hamming_distances(valid_pm1, eval_phashes)
    train_min_dists = _min_hamming_distances(valid_pm1, train_phashes)

    dropped_exact = 0
    dropped_phash_eval_leakage = 0
    dropped_phash_train_dup = 0
    per_class_added: Counter = Counter()
    accepted_v2_pm1: List[np.ndarray] = []
    new_rows: List[Dict[str, Any]] = []
    cwd = Path.cwd()

    for idx, cand in enumerate(valid_candidates):
        sha_hex = cand["sha256"]
        cand_pm1 = cand["pm1"]

        if sha_hex in seen_exact_hashes:
            dropped_exact += 1
            continue

        if int(eval_min_dists[idx]) <= phash_threshold:
            dropped_phash_eval_leakage += 1
            continue

        if int(train_min_dists[idx]) <= phash_threshold:
            dropped_phash_train_dup += 1
            continue

        if accepted_v2_pm1:
            intra_dots = np.asarray(accepted_v2_pm1, dtype=np.float32) @ cand_pm1
            min_intra_dist = int(round((64.0 - float(np.max(intra_dots))) * 0.5))
            if min_intra_dist <= phash_threshold:
                dropped_phash_train_dup += 1
                continue

        seen_exact_hashes.add(sha_hex)
        accepted_v2_pm1.append(cand_pm1)
        per_class_added[cand["unified_label"]] += 1

        new_rows.append({
            "path": _format_manifest_path(cand["file_path"], cwd=cwd),
            "source": "plantwild_v2",
            "orig_label": cand["orig_label"],
            "unified_label": cand["unified_label"],
            "confidence_level": cand["confidence_level"],
            "orig_split": cand["orig_split"],
            "legacy_split": "",
            "group_id": f"pw_v2_{sha_hex[:16]}",
            "split": "field_train",
            "pv_dup": 0,
        })

    # 5. Write versioned output manifest CSV
    fieldnames = list(base_fieldnames)
    for col in DEFAULT_MANIFEST_COLUMNS:
        if col not in fieldnames:
            fieldnames.append(col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in base_rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})
        for row in new_rows:
            assert row["split"] == "field_train"
            writer.writerow({col: row.get(col, "") for col in fieldnames})

    added_count = len(new_rows)
    summary: Dict[str, Any] = {
        "base_manifest": str(base_path),
        "output_manifest": str(out_path),
        "plantwild_v2_dir": str(v2_root),
        "phash_threshold": int(phash_threshold),
        "total_scanned": total_scanned,
        "mapped": mapped_count,
        "skipped_unmapped": skipped_unmapped,
        "unmapped_folders": sorted(unmapped_folders),
        "corrupt_or_unreadable": corrupt_or_unreadable,
        "existing_rows_missing_on_disk": existing_rows_missing_on_disk,
        "dropped_exact": dropped_exact,
        "dropped_phash_eval_leakage": dropped_phash_eval_leakage,
        "dropped_phash_train_dup": dropped_phash_train_dup,
        "added_to_field_train": added_count,
        "per_class_added": {k: per_class_added[k] for k in sorted(per_class_added)},
        "base_manifest_rows": len(base_rows),
        "output_manifest_rows": len(base_rows) + added_count,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "PlantWild v2 ingestion complete: scanned=%d, mapped=%d, dropped_exact=%d, "
        "dropped_phash_eval_leakage=%d, dropped_phash_train_dup=%d, added_to_field_train=%d",
        total_scanned,
        mapped_count,
        dropped_exact,
        dropped_phash_eval_leakage,
        dropped_phash_train_dup,
        added_count,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Ingests PlantWild v2 images into a versioned manifest CSV under split='field_train' "
            "after strict SHA256 and pHash deduplication across all base manifest splits."
        )
    )
    parser.add_argument(
        "--plantwild-v2-dir",
        type=str,
        default="data/plantwild_v2",
        help="Path to extracted PlantWild v2 dataset directory (default: data/plantwild_v2).",
    )
    parser.add_argument(
        "--base-manifest",
        type=str,
        default="data/manifest.csv",
        help="Existing locked v1 manifest CSV path (default: data/manifest.csv).",
    )
    parser.add_argument(
        "--output-manifest",
        type=str,
        default="data/manifest_v2.csv",
        help="Output versioned v2 manifest CSV path (default: data/manifest_v2.csv).",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default="data/manifest_v2_summary.json",
        help="Audit summary JSON path (default: data/manifest_v2_summary.json).",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=8,
        help="Maximum 64-bit pHash Hamming distance considered a duplicate (default: 8).",
    )
    parser.add_argument(
        "--mapping-file",
        type=str,
        default="ml/configs/mappings/plantwild_map.yaml",
        help="PlantWild category mapping YAML (default: ml/configs/mappings/plantwild_map.yaml).",
    )
    parser.add_argument(
        "--unified-classes",
        type=str,
        default="ml/configs/labels/unified_classes.yaml",
        help="Unified 38 classes YAML (default: ml/configs/labels/unified_classes.yaml).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel hashing threads (default: 8).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ingest_plantwild_v2(
        plantwild_v2_dir=args.plantwild_v2_dir,
        base_manifest=args.base_manifest,
        output_manifest=args.output_manifest,
        summary_json=args.summary_json,
        phash_threshold=args.phash_threshold,
        mapping_file=args.mapping_file,
        unified_classes_file=args.unified_classes,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
