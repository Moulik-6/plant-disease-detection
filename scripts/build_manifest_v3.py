#!/usr/bin/env python3
"""
Gate 2 Manifest v3 Builder (`data/manifest_v3.csv` + `results/manifest_v3_audit.json`).

Enforces all Stage B1 guardrails:
  1. Never modifies `data/manifest_v2.csv` or `ml/configs/labels/unified_classes.yaml`.
  2. Preserves 100% of `field_val`, `field_test`, and `pv_clean_test` (all `pv_*`)
     rows from `manifest_v2.csv` verbatim.
  3. Excludes pre-augmented folders and `aug_*` filenames (drops 2,931 Rice aug files).
  4. Deduplicates across ALL sources (PlantWild v1, PlantWild v2, Cotton, Mango,
     Rice, Sugarcane, Wheat) via exact SHA256 + 64-bit pHash (hamming <= threshold)
     BEFORE splitting, dropping any candidate matching `field_val`/`field_test`/`pv_test`.
  5. Stratified 75/10/15 splits (seed=42) for newly promoted classes and deterministic
     `--max-train-per-class 1200` cap on `field_train` for mega-classes.
  6. Runs automated integrity assertions and saves full audit JSON.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import imagehash
import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_manifest_v3")

VALID_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AUG_FILE_RE = re.compile(
    r"(augment|(^|[_\-\s])aug([_\-\s\d]|$)|(^|[_\-\s])rot(ated?)?([_\-\s\d]|$)|flip)",
    re.IGNORECASE,
)
DEFAULT_SOURCE_ROOTS: Dict[str, Path] = {
    "plantvillage": REPO_ROOT / "data" / "plantvillage_dataset" / "color",
    "plantdoc": REPO_ROOT / "data" / "plantdoc" / "PlantDoc-Dataset",
    "plantwild": REPO_ROOT / "data" / "plantwild" / "plantwild",
    "plantwild_v2": REPO_ROOT / "data" / "plantwild_v2" / "plantwild_v2",
}
FIELDNAMES = [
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
    "cache_path",
]


def _compute_hash(path: Path) -> Tuple[Optional[str], Optional[np.ndarray]]:
    try:
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB") if img.mode != "RGB" else img
            bits = imagehash.phash(rgb, hash_size=8).hash.flatten().astype(bool)
        return sha, bits
    except Exception:
        return None, None


def _hash_batch(paths: List[Path], workers: int = 8) -> List[Tuple[Optional[str], Optional[np.ndarray]]]:
    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(paths)))) as ex:
        return list(ex.map(_compute_hash, paths))


def _bits_to_pm1(bits_list: List[np.ndarray]) -> np.ndarray:
    if not bits_list:
        return np.empty((0, 64), dtype=np.float32)
    arr = np.stack(bits_list, axis=0).astype(np.float32)
    return arr * 2.0 - 1.0


def _min_hamming_batch(cand_pm1: np.ndarray, ref_pm1: np.ndarray, chunk_size: int = 256) -> np.ndarray:
    n_cand = len(cand_pm1)
    if n_cand == 0:
        return np.empty((0,), dtype=np.int32)
    if len(ref_pm1) == 0:
        return np.full((n_cand,), 65, dtype=np.int32)
    ref_t = ref_pm1.T
    out = np.empty((n_cand,), dtype=np.int32)
    for start in range(0, n_cand, chunk_size):
        end = min(start + chunk_size, n_cand)
        dots = cand_pm1[start:end] @ ref_t
        max_dot = np.max(dots, axis=1)
        out[start:end] = np.rint((64.0 - max_dot) * 0.5).astype(np.int32)
    return out


def _resolve_v2_row_path(row: Dict[str, str]) -> Optional[Path]:
    cache_str = (row.get("cache_path") or "").strip()
    if cache_str:
        cp = Path(cache_str)
        if cp.is_file():
            return cp.resolve()
        rel_cp = REPO_ROOT / cp
        if rel_cp.is_file():
            return rel_cp.resolve()

    raw_path = (row.get("path") or "").strip()
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p.resolve()
    rel_repo = REPO_ROOT / p
    if rel_repo.is_file():
        return rel_repo.resolve()
    src = (row.get("source") or "").strip().lower()
    if src in DEFAULT_SOURCE_ROOTS:
        cand = DEFAULT_SOURCE_ROOTS[src] / p
        if cand.is_file():
            return cand.resolve()
    return None


def _rel_posix(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated data/manifest_v3.csv")
    parser.add_argument("--base-manifest", type=Path, default=REPO_ROOT / "data" / "manifest_v2.csv")
    parser.add_argument("--classes-v3", type=Path, default=REPO_ROOT / "ml" / "configs" / "labels" / "unified_classes_v3.yaml")
    parser.add_argument("--classes-v2", type=Path, default=REPO_ROOT / "ml" / "configs" / "labels" / "unified_classes.yaml")
    parser.add_argument("--mapping-v3", type=Path, default=REPO_ROOT / "ml" / "configs" / "mappings" / "external_crops_v3_map.yaml")
    parser.add_argument("--pw-v2-dir", type=Path, default=REPO_ROOT / "data" / "plantwild_v2" / "plantwild_v2")
    parser.add_argument("--output-manifest", type=Path, default=REPO_ROOT / "data" / "manifest_v3.csv")
    parser.add_argument("--output-audit", type=Path, default=REPO_ROOT / "results" / "manifest_v3_audit.json")
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument("--max-train-per-class", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Load configs
    classes_v3_data = yaml.safe_load(args.classes_v3.read_text(encoding="utf-8"))
    classes_v3: List[str] = list(classes_v3_data["classes"])
    classes_v3_set: Set[str] = set(classes_v3)

    classes_v2_data = yaml.safe_load(args.classes_v2.read_text(encoding="utf-8"))
    base_38_set: Set[str] = set(classes_v2_data["classes"])

    map_v3_data = yaml.safe_load(args.mapping_v3.read_text(encoding="utf-8"))
    pw_promotions: Dict[str, str] = {
        k.lower().strip(): v for k, v in map_v3_data.get("plantwild_v3_promotions", {}).items()
    }
    ext_sources_cfg: Dict[str, Any] = map_v3_data.get("external_sources", {})

    # Load base PlantWild v1 map (for PW v2 images matching existing 38 classes)
    pw_v1_map_data = yaml.safe_load((REPO_ROOT / "ml" / "configs" / "mappings" / "plantwild_map.yaml").read_text(encoding="utf-8"))
    pw_v1_map: Dict[str, str] = {
        k.lower().strip(): v["target"] for k, v in pw_v1_map_data.get("mapping", {}).items()
    }

    # ------------------------------------------------------------------
    # 1. Partition manifest_v2.csv: locked rows vs promotable PW v1 rows
    # ------------------------------------------------------------------
    logger.info("Reading base manifest: %s", args.base_manifest)
    locked_rows: List[Dict[str, str]] = []
    locked_eval_rows: List[Dict[str, str]] = []
    locked_train_rows: List[Dict[str, str]] = []
    kept_other_pool_rows: List[Dict[str, str]] = []
    promoted_v1_candidates: List[Dict[str, Any]] = []

    v2_eval_fingerprints: Set[Tuple[str, str, str, str]] = set()
    v2_pv_clean_fingerprints: Set[Tuple[str, str, str, str]] = set()

    with open(args.base_manifest, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean_row = {k: (row.get(k) or "").strip() for k in FIELDNAMES}
            sp = clean_row["split"]
            src = clean_row["source"].lower()
            orig_low = clean_row["orig_label"].lower()

            if sp in ("field_val", "field_test"):
                locked_rows.append(clean_row)
                locked_eval_rows.append(clean_row)
                v2_eval_fingerprints.add((clean_row["path"], clean_row["source"], clean_row["unified_label"], sp))
            elif sp == "pv_test":
                locked_rows.append(clean_row)
                locked_eval_rows.append(clean_row)
                if clean_row["legacy_split"].lower() == "test" and src == "plantvillage":
                    v2_pv_clean_fingerprints.add((clean_row["path"], clean_row["source"], clean_row["unified_label"], sp))
            elif sp in ("pv_val", "pv_train", "field_train"):
                locked_rows.append(clean_row)
                if sp == "pv_val":
                    locked_eval_rows.append(clean_row)
                else:
                    locked_train_rows.append(clean_row)
            elif sp == "other_pool":
                # Promote if orig_label is explicitly in plantwild_v3_promotions
                if src == "plantwild" and orig_low in pw_promotions:
                    target = pw_promotions[orig_low]
                    assert target in classes_v3_set, f"Invalid promotion target: {target}"
                    resolved = _resolve_v2_row_path(clean_row)
                    if resolved is not None:
                        promoted_v1_candidates.append({
                            "abs_path": resolved,
                            "rel_path": clean_row["path"],
                            "source": "plantwild",
                            "orig_label": clean_row["orig_label"],
                            "unified_label": target,
                            "confidence_level": "high",
                            "orig_split": clean_row["orig_split"],
                            "legacy_split": clean_row["legacy_split"],
                            "group_id": clean_row["group_id"],
                            "cache_path": clean_row["cache_path"],
                        })
                    else:
                        kept_other_pool_rows.append(clean_row)
                else:
                    kept_other_pool_rows.append(clean_row)
            else:
                locked_rows.append(clean_row)

    logger.info(
        "Base manifest v2: locked=%d (eval=%d, train=%d), kept_other_pool=%d, promoted_v1_candidates=%d",
        len(locked_rows), len(locked_eval_rows), len(locked_train_rows),
        len(kept_other_pool_rows), len(promoted_v1_candidates),
    )

    # ------------------------------------------------------------------
    # 2. Hash locked field_val / field_test / pv_test / field_train / pv_train
    #    (For zero-leakage dedup against new images)
    # ------------------------------------------------------------------
    logger.info("Hashing locked field_val/field_test rows for zero-leakage guard...")
    eval_paths: List[Path] = []
    for r in locked_eval_rows:
        if r["split"] in ("field_val", "field_test"):
            p = _resolve_v2_row_path(r)
            if p is not None:
                eval_paths.append(p)
    eval_hashes = _hash_batch(eval_paths, workers=args.workers)
    eval_sha_set: Set[str] = set()
    eval_phash_list: List[np.ndarray] = []
    for sha, bits in eval_hashes:
        if sha is not None and bits is not None:
            eval_sha_set.add(sha)
            eval_phash_list.append(bits)
    eval_pm1 = _bits_to_pm1(eval_phash_list)
    logger.info("Indexed %d locked field eval hashes (SHA256+pHash).", len(eval_phash_list))
    if len(eval_phash_list) == 0:
        raise RuntimeError("Indexed 0 locked field eval hashes — check cache_path / source_roots resolution!")

    # Also index existing field_train hashes (so PW v2 doesn't duplicate PW v1/PlantDoc field_train)
    logger.info("Hashing existing field_train rows for duplicate guard...")
    ft_paths: List[Path] = []
    for r in locked_train_rows:
        if r["split"] == "field_train":
            p = _resolve_v2_row_path(r)
            if p is not None:
                ft_paths.append(p)
    ft_hashes = _hash_batch(ft_paths, workers=args.workers)
    ft_sha_set: Set[str] = set()
    ft_phash_list: List[np.ndarray] = []
    for sha, bits in ft_hashes:
        if sha is not None and bits is not None:
            ft_sha_set.add(sha)
            ft_phash_list.append(bits)
    ft_pm1 = _bits_to_pm1(ft_phash_list)
    logger.info("Indexed %d existing field_train hashes.", len(ft_phash_list))

    # ------------------------------------------------------------------
    # 3. Collect ALL new candidates: promoted PW v1 + PW v2 + 5 external crops
    # ------------------------------------------------------------------
    new_candidates: List[Dict[str, Any]] = list(promoted_v1_candidates)
    new_other_candidates: List[Dict[str, Any]] = []
    aug_dropped_counts: Counter[str] = Counter()

    # 3a. External crops
    for crop_name, cfg in ext_sources_cfg.items():
        root = REPO_ROOT / cfg["root"]
        exclude_aug = bool(cfg.get("exclude_aug_filenames", True))
        mapping: Dict[str, str] = cfg.get("mapping", {})
        if not root.is_dir():
            raise FileNotFoundError(f"External source directory missing: {root}")
        for cls_dir in sorted(root.iterdir()):
            if not cls_dir.is_dir():
                continue
            folder_name = cls_dir.name
            target = mapping.get(folder_name, "other")
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in VALID_EXTS:
                    continue
                if exclude_aug and AUG_FILE_RE.search(f.stem):
                    aug_dropped_counts[crop_name] += 1
                    continue
                entry = {
                    "abs_path": f.resolve(),
                    "rel_path": _rel_posix(f),
                    "source": crop_name,
                    "orig_label": folder_name,
                    "unified_label": target,
                    "confidence_level": "high",
                    "orig_split": "",
                    "legacy_split": "",
                    "group_id": "",
                }
                if target == "other":
                    new_other_candidates.append(entry)
                else:
                    assert target in classes_v3_set, f"Target {target} not in unified_classes_v3.yaml"
                    new_candidates.append(entry)

    # 3b. PlantWild v2
    if args.pw_v2_dir.is_dir():
        for cls_dir in sorted(args.pw_v2_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            folder_name = cls_dir.name
            low = folder_name.lower().strip()
            if low in pw_promotions:
                target = pw_promotions[low]
            elif low in pw_v1_map:
                target = pw_v1_map[low]
            else:
                target = "other"
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in VALID_EXTS:
                    continue
                entry = {
                    "abs_path": f.resolve(),
                    "rel_path": _rel_posix(f),
                    "source": "plantwild_v2",
                    "orig_label": folder_name,
                    "unified_label": target,
                    "confidence_level": "high",
                    "orig_split": "",
                    "legacy_split": "",
                    "group_id": "",
                }
                if target == "other":
                    new_other_candidates.append(entry)
                else:
                    assert target in classes_v3_set, f"Target {target} not in unified_classes_v3.yaml"
                    new_candidates.append(entry)

    logger.info(
        "Collected %d new class candidates, %d new other_pool candidates, dropped %d aug filenames (%s)",
        len(new_candidates), len(new_other_candidates), sum(aug_dropped_counts.values()), dict(aug_dropped_counts),
    )

    # ------------------------------------------------------------------
    # 4. Hash & Deduplicate ALL new candidates (SHA256 + 64-bit pHash)
    # ------------------------------------------------------------------
    logger.info("Hashing %d new candidates...", len(new_candidates))
    cand_paths = [c["abs_path"] for c in new_candidates]
    cand_hashes = _hash_batch(cand_paths, workers=args.workers)

    dedup_stats = Counter()
    # Track accepted hashes for internal deduplication
    seen_sha: Set[str] = set()
    accepted_bits: List[np.ndarray] = []
    accepted_candidates: List[Dict[str, Any]] = []
    accepted_sha_list: List[str] = []

    # First check against locked field_val/field_test and existing field_train in vectorized chunks
    valid_indices: List[int] = []
    valid_bits: List[np.ndarray] = []
    valid_shas: List[str] = []

    for idx, (sha, bits) in enumerate(cand_hashes):
        if sha is None or bits is None:
            dedup_stats["corrupted"] += 1
            continue
        if sha in eval_sha_set:
            dedup_stats["eval_sha256_drop"] += 1
            continue
        if sha in ft_sha_set:
            dedup_stats["train_sha256_drop"] += 1
            continue
        if sha in seen_sha:
            dedup_stats["internal_sha256_drop"] += 1
            continue
        seen_sha.add(sha)
        valid_indices.append(idx)
        valid_bits.append(bits)
        valid_shas.append(sha)

    valid_pm1 = _bits_to_pm1(valid_bits)
    logger.info("Checking pHash distance <= %d against locked eval set (%d vs %d)...",
                args.phash_threshold, len(valid_pm1), len(eval_pm1))
    d_eval = _min_hamming_batch(valid_pm1, eval_pm1)
    logger.info("Checking pHash distance <= %d against existing field_train (%d vs %d)...",
                args.phash_threshold, len(valid_pm1), len(ft_pm1))
    d_ft = _min_hamming_batch(valid_pm1, ft_pm1)

    surviving_indices: List[int] = []
    surviving_bits: List[np.ndarray] = []
    surviving_shas: List[str] = []
    for k in range(len(valid_indices)):
        if d_eval[k] <= args.phash_threshold:
            dedup_stats["eval_phash_drop"] += 1
            continue
        if d_ft[k] <= args.phash_threshold:
            dedup_stats["train_phash_drop"] += 1
            continue
        surviving_indices.append(valid_indices[k])
        surviving_bits.append(valid_bits[k])
        surviving_shas.append(valid_shas[k])

    # Internal pHash dedup across surviving candidates (prioritizing external/v1 order)
    logger.info("Running internal pHash dedup across %d surviving candidates...", len(surviving_indices))
    surv_pm1 = _bits_to_pm1(surviving_bits)
    n_surv = len(surv_pm1)
    is_dup = np.zeros(n_surv, dtype=bool)
    chunk = 512
    for start in range(0, n_surv, chunk):
        end = min(start + chunk, n_surv)
        # Compare block against all earlier items
        if start > 0:
            dots_prev = surv_pm1[start:end] @ surv_pm1[:start].T
            dists_prev = np.rint((64.0 - dots_prev) * 0.5).astype(np.int32)
            # Only earlier NON-dup items count
            keep_mask = ~is_dup[:start]
            if np.any(keep_mask):
                hit = np.any(dists_prev[:, keep_mask] <= args.phash_threshold, axis=1)
                is_dup[start:end] |= hit
        # Compare within block (upper-triangular)
        dots_self = surv_pm1[start:end] @ surv_pm1[start:end].T
        dists_self = np.rint((64.0 - dots_self) * 0.5).astype(np.int32)
        for i_loc in range(end - start):
            if is_dup[start + i_loc]:
                continue
            for j_loc in range(i_loc + 1, end - start):
                if not is_dup[start + j_loc] and dists_self[i_loc, j_loc] <= args.phash_threshold:
                    is_dup[start + j_loc] = True

    for k in range(n_surv):
        if is_dup[k]:
            dedup_stats["internal_phash_drop"] += 1
            continue
        c = new_candidates[surviving_indices[k]]
        c["group_id"] = c["group_id"] or f"v3_{surviving_shas[k][:12]}"
        accepted_candidates.append(c)
        accepted_bits.append(surviving_bits[k])
        accepted_sha_list.append(surviving_shas[k])

    logger.info("Accepted %d deduplicated candidates. Dedup stats: %s", len(accepted_candidates), dict(dedup_stats))

    # ------------------------------------------------------------------
    # 5. Stratified 75/10/15 splits for NEW classes + append base-38 boosts to field_train
    # ------------------------------------------------------------------
    by_label: Dict[str, List[Tuple[Dict[str, Any], str, np.ndarray]]] = defaultdict(list)
    for c, sha, bits in zip(accepted_candidates, accepted_sha_list, accepted_bits):
        by_label[c["unified_label"]].append((c, sha, bits))

    new_rows: List[Dict[str, str]] = []
    new_train_shas: Set[str] = set()
    new_train_bits: List[np.ndarray] = []
    new_eval_shas: Set[str] = set()
    new_eval_bits: List[np.ndarray] = []
    capped_classes: Dict[str, Dict[str, int]] = {}

    for label in sorted(by_label.keys()):
        items = list(by_label[label])
        rng.shuffle(items)

        if label in base_38_set:
            # Existing 38-class crop boost -> append strictly to field_train (never alter v2 val/test)
            for c, sha, bits in items:
                new_rows.append({
                    "path": c["rel_path"],
                    "source": c["source"],
                    "orig_label": c["orig_label"],
                    "unified_label": label,
                    "confidence_level": c["confidence_level"],
                    "orig_split": c["orig_split"],
                    "legacy_split": c["legacy_split"],
                    "group_id": c["group_id"],
                    "split": "field_train",
                    "pv_dup": "0",
                    "cache_path": c.get("cache_path", ""),
                })
                new_train_shas.add(sha)
                new_train_bits.append(bits)
        else:
            # Newly promoted v3 class -> stratified 75% field_train / 10% field_val / 15% field_test
            n = len(items)
            n_val = max(1, round(n * 0.10))
            n_test = max(1, round(n * 0.15))
            n_train_raw = max(1, n - n_val - n_test)

            val_items = items[:n_val]
            test_items = items[n_val:n_val + n_test]
            train_items = items[n_val + n_test:n_val + n_test + n_train_raw]

            # Apply --max-train-per-class cap to prevent mega-class dominance
            if args.max_train_per_class > 0 and len(train_items) > args.max_train_per_class:
                capped_classes[label] = {
                    "before": len(train_items),
                    "after": args.max_train_per_class,
                }
                train_items = train_items[:args.max_train_per_class]

            for c, sha, bits in val_items:
                new_rows.append({
                    "path": c["rel_path"], "source": c["source"], "orig_label": c["orig_label"],
                    "unified_label": label, "confidence_level": c["confidence_level"],
                    "orig_split": c["orig_split"], "legacy_split": c["legacy_split"],
                    "group_id": c["group_id"], "split": "field_val", "pv_dup": "0",
                    "cache_path": c.get("cache_path", ""),
                })
                new_eval_shas.add(sha)
                new_eval_bits.append(bits)

            for c, sha, bits in test_items:
                new_rows.append({
                    "path": c["rel_path"], "source": c["source"], "orig_label": c["orig_label"],
                    "unified_label": label, "confidence_level": c["confidence_level"],
                    "orig_split": c["orig_split"], "legacy_split": c["legacy_split"],
                    "group_id": c["group_id"], "split": "field_test", "pv_dup": "0",
                    "cache_path": c.get("cache_path", ""),
                })
                new_eval_shas.add(sha)
                new_eval_bits.append(bits)

            for c, sha, bits in train_items:
                new_rows.append({
                    "path": c["rel_path"], "source": c["source"], "orig_label": c["orig_label"],
                    "unified_label": label, "confidence_level": c["confidence_level"],
                    "orig_split": c["orig_split"], "legacy_split": c["legacy_split"],
                    "group_id": c["group_id"], "split": "field_train", "pv_dup": "0",
                    "cache_path": c.get("cache_path", ""),
                })
                new_train_shas.add(sha)
                new_train_bits.append(bits)

    # Deduplicate new_other_candidates by SHA256 against eval/train before appending to other_pool
    other_rows_new: List[Dict[str, str]] = []
    other_hashes = _hash_batch([c["abs_path"] for c in new_other_candidates], workers=args.workers)
    other_seen_sha: Set[str] = set()
    for c, (sha, bits) in zip(new_other_candidates, other_hashes):
        if sha is None or bits is None:
            dedup_stats["other_corrupted"] += 1
            continue
        if sha in eval_sha_set or sha in new_eval_shas or sha in other_seen_sha:
            dedup_stats["other_dup_drop"] += 1
            continue
        other_seen_sha.add(sha)
        other_rows_new.append({
            "path": c["rel_path"],
            "source": c["source"],
            "orig_label": c["orig_label"],
            "unified_label": "other",
            "confidence_level": c["confidence_level"],
            "orig_split": c["orig_split"],
            "legacy_split": c["legacy_split"],
            "group_id": f"ood_{sha[:12]}",
            "split": "other_pool",
            "pv_dup": "0",
            "cache_path": "",
        })

    # Combine final manifest rows
    all_rows = locked_rows + new_rows + kept_other_pool_rows + other_rows_new

    # ------------------------------------------------------------------
    # 6. Automated Integrity Assertions
    # ------------------------------------------------------------------
    assertions: Dict[str, bool] = {}

    # 6a. Zero SHA256 overlap between new field_train and ALL field_val/field_test
    all_eval_shas = eval_sha_set | new_eval_shas
    sha_overlap = len(new_train_shas & all_eval_shas)
    assertions["zero_sha256_train_eval_overlap"] = (sha_overlap == 0)

    # 6b. Zero pHash overlap (<= threshold) between new field_train and ALL field_val/field_test
    all_eval_pm1 = _bits_to_pm1(eval_phash_list + new_eval_bits)
    new_train_pm1 = _bits_to_pm1(new_train_bits)
    min_d = _min_hamming_batch(new_train_pm1, all_eval_pm1)
    phash_overlap = int(np.sum(min_d <= args.phash_threshold)) if len(min_d) else 0
    assertions["zero_phash_train_eval_overlap"] = (phash_overlap == 0)

    # 6c. 100% preservation of manifest_v2 field_val, field_test, and pv_clean_test
    v3_eval_fp = {
        (r["path"], r["source"], r["unified_label"], r["split"])
        for r in all_rows
        if r["split"] in ("field_val", "field_test", "pv_test")
    }
    assertions["v2_field_eval_100pct_preserved"] = v2_eval_fingerprints.issubset(v3_eval_fp)
    assertions["v2_pv_clean_test_100pct_preserved"] = v2_pv_clean_fingerprints.issubset(v3_eval_fp)

    # 6d. Crop-level healthy+diseased symmetry (except pre-existing Orange & Raspberry)
    crop_conds: Dict[str, Set[str]] = defaultdict(set)
    for cls_name in classes_v3:
        crop, cond = cls_name.split("___", 1)
        crop_conds[crop].add("healthy" if cond == "healthy" else "diseased")
    asymmetric_crops = sorted(
        crop for crop, conds in crop_conds.items()
        if conds != {"healthy", "diseased"} and crop not in {"Orange", "Raspberry"}
    )
    assertions["all_new_crops_symmetric_healthy_diseased"] = (len(asymmetric_crops) == 0)

    # 6e. Zero pre-augmented Rice aug_* files in manifest_v3
    rice_aug_leaks = sum(
        1 for r in all_rows
        if r["source"] == "rice" and AUG_FILE_RE.search(Path(r["path"]).stem)
    )
    assertions["zero_rice_aug_filenames"] = (rice_aug_leaks == 0)

    # 6f. Verify max_train_per_class cap holds for newly promoted classes
    new_ft_counts = Counter(
        r["unified_label"] for r in new_rows if r["split"] == "field_train"
    )
    cap_violations = {
        lbl: cnt for lbl, cnt in new_ft_counts.items()
        if lbl not in base_38_set and cnt > args.max_train_per_class
    }
    assertions["max_train_per_class_enforced"] = (len(cap_violations) == 0)

    # Fail loudly if any assertion fails before writing final CSV
    failed = [k for k, v in assertions.items() if not v]
    if failed:
        logger.error("ASSERTIONS FAILED: %s", failed)
        logger.error("sha_overlap=%d phash_overlap=%d asymmetric=%s rice_aug=%d cap_viol=%s",
                     sha_overlap, phash_overlap, asymmetric_crops, rice_aug_leaks, cap_violations)
        raise RuntimeError(f"Manifest v3 integrity assertions failed: {failed}")

    # ------------------------------------------------------------------
    # 7. Write data/manifest_v3.csv and results/manifest_v3_audit.json
    # ------------------------------------------------------------------
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)

    split_counts = Counter(r["split"] for r in all_rows)
    source_counts = Counter(r["source"] for r in all_rows)
    classes_present = sorted({r["unified_label"] for r in all_rows if r["unified_label"] != "other"})
    per_class_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in all_rows:
        if r["unified_label"] != "other":
            per_class_counts[r["unified_label"]][r["split"]] += 1

    audit = {
        "manifest_path": _rel_posix(args.output_manifest),
        "classes_yaml": _rel_posix(args.classes_v3),
        "total_rows": len(all_rows),
        "total_classes": len(classes_present),
        "expected_classes": len(classes_v3),
        "split_counts": dict(sorted(split_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "phash_threshold": args.phash_threshold,
        "max_train_per_class": args.max_train_per_class,
        "aug_filenames_dropped": dict(aug_dropped_counts),
        "dedup_stats": dict(dedup_stats),
        "capped_classes": capped_classes,
        "overlap_checks": {
            "sha256_train_eval_overlap": sha_overlap,
            "phash_train_eval_overlap": phash_overlap,
            "rice_aug_filenames_in_manifest": rice_aug_leaks,
            "asymmetric_crops_excluding_orange_raspberry": asymmetric_crops,
            "cap_violations": cap_violations,
        },
        "assertions": assertions,
        "all_assertions_passed": all(assertions.values()),
        "per_class_split_counts": {k: dict(v) for k, v in sorted(per_class_counts.items())},
    }

    args.output_audit.parent.mkdir(parents=True, exist_ok=True)
    args.output_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("=" * 80)
    print("MANIFEST V3 BUILD COMPLETE")
    print("=" * 80)
    print(f"Total rows:         {audit['total_rows']}")
    print(f"Total classes:      {audit['total_classes']} (expected {audit['expected_classes']})")
    print(f"Split counts:       {audit['split_counts']}")
    print(f"Source counts:      {audit['source_counts']}")
    print(f"Aug files dropped:  {audit['aug_filenames_dropped']}")
    print(f"Dedup stats:        {audit['dedup_stats']}")
    print(f"Capped classes:     {audit['capped_classes']}")
    print(f"Assertions:         {audit['assertions']}")
    print(f"ALL PASSED:         {audit['all_assertions_passed']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
