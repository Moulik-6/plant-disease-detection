#!/usr/bin/env python3
"""
Gate 1 Audit Script for External Crop Datasets + PlantWild v1/v2 Inventory.

Read-only: does NOT modify data/manifest_v2.csv, unified_classes.yaml, or any
dataset folders. Prints:
  1. Exact subfolder paths under data/external/{rice,wheat,cotton,mango,sugarcane}/
     (inspecting Cotton's `Original Dataset.zip` in-memory without extracting).
  2. Per-folder image count, corrupted/unreadable count, and median WxH resolution.
  3. Any folders/filenames flagged as pre-augmented (aug, augmented, rot, flip, split).
  4. Combined PlantWild v1 (from manifest_v2.csv) + PlantWild v2 folder counts.
  5. Proposed canonical label mapping (source folder -> Crop___Condition) showing
     Rice/Wheat merges, crop-level healthy+diseased symmetry, promoted >=150 classes,
     projected manifest_v3.csv class count, and held-out other_pool count.
"""

from __future__ import annotations

import csv
import io
import re
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_ROOT = REPO_ROOT / "data" / "external"
PW_V2_ROOT = REPO_ROOT / "data" / "plantwild_v2" / "plantwild_v2"
MANIFEST_V2 = REPO_ROOT / "data" / "manifest_v2.csv"
UNIFIED_CLASSES_YAML = REPO_ROOT / "ml" / "configs" / "labels" / "unified_classes.yaml"
PLANTWILD_MAP_YAML = REPO_ROOT / "ml" / "configs" / "mappings" / "plantwild_map.yaml"

VALID_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
AUG_DIR_RE = re.compile(r"(augment|(^|[^a-z])aug([^a-z]|$)|splitted|split)", re.IGNORECASE)
AUG_FILE_RE = re.compile(r"(augment|(^|[_\-\s])aug([_\-\s\d]|$)|(^|[_\-\s])rot(ated?)?([_\-\s\d]|$)|flip)", re.IGNORECASE)
PROMOTE_MIN_IMAGES = 150
EXCLUDED_OOD_CROPS: Set[str] = {"maple", "plum", "celery", "broccoli"}


def _inspect_image_bytes(raw: bytes) -> Tuple[bool, Optional[Tuple[int, int]]]:
    """Returns (is_ok, (width, height)) for raw image bytes."""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw)) as img:
            return True, img.size
    except Exception:
        return False, None


def _inspect_image_path(p: Path) -> Tuple[str, bool, Optional[Tuple[int, int]]]:
    """Returns (filename, is_ok, (width, height))."""
    try:
        with Image.open(p) as img:
            size = img.size
            img.verify()
        return p.name, True, size
    except Exception:
        return p.name, False, None


def _format_median_res(sizes: List[Tuple[int, int]]) -> str:
    if not sizes:
        return "-"
    widths = [s[0] for s in sizes]
    heights = [s[1] for s in sizes]
    return f"{int(statistics.median(widths))}x{int(statistics.median(heights))}"


def audit_directory_folder(folder: Path, workers: int = 8) -> Dict[str, Any]:
    """Audits one leaf image folder directly on disk."""
    files = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in VALID_EXTS]
    non_image = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() not in VALID_EXTS]
    aug_files = [p.name for p in files if AUG_FILE_RE.search(p.stem)]

    corrupted = 0
    sizes: List[Tuple[int, int]] = []
    if files:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(files)))) as ex:
            for _name, ok, sz in ex.map(_inspect_image_path, files):
                if ok and sz is not None:
                    sizes.append(sz)
                else:
                    corrupted += 1

    return {
        "rel_path": str(folder.relative_to(REPO_ROOT)).replace("\\", "/"),
        "count": len(files),
        "non_image_count": len(non_image),
        "corrupted": corrupted,
        "median_res": _format_median_res(sizes),
        "aug_filename_count": len(aug_files),
        "aug_sample": aug_files[:3],
        "clean_count": len(files) - len(aug_files),
        "dir_flagged": bool(AUG_DIR_RE.search(str(folder.relative_to(EXTERNAL_ROOT)))),
    }


def audit_zip_archive(zip_path: Path, display_prefix: str) -> List[Dict[str, Any]]:
    """Audits class folders inside a zip archive without extracting it."""
    by_dir: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member = info.filename.replace("\\", "/")
            ext = Path(member).suffix.lower()
            if ext not in VALID_EXTS:
                continue
            parent = str(Path(member).parent).replace("\\", "/")
            by_dir[parent].append((member, Path(member).name))

        results: List[Dict[str, Any]] = []
        for parent in sorted(by_dir.keys()):
            entries = by_dir[parent]
            aug_files = [name for _m, name in entries if AUG_FILE_RE.search(Path(name).stem)]
            corrupted = 0
            sizes: List[Tuple[int, int]] = []
            # Check all files for corruption & resolution
            for member, _name in entries:
                ok, sz = _inspect_image_bytes(zf.read(member))
                if ok and sz is not None:
                    sizes.append(sz)
                else:
                    corrupted += 1
            rel_label = f"{display_prefix}::{parent}"
            results.append({
                "rel_path": rel_label,
                "count": len(entries),
                "non_image_count": 0,
                "corrupted": corrupted,
                "median_res": _format_median_res(sizes),
                "aug_filename_count": len(aug_files),
                "aug_sample": aug_files[:3],
                "clean_count": len(entries) - len(aug_files),
                "dir_flagged": bool(AUG_DIR_RE.search(parent)),
            })
    return results


def find_leaf_image_dirs(root: Path) -> List[Path]:
    """Finds all directories containing at least one image file directly."""
    leaves: List[Path] = []
    for d in sorted(root.rglob("*")):
        if not d.is_dir():
            continue
        if any(f.is_file() and f.suffix.lower() in VALID_EXTS for f in d.iterdir()):
            leaves.append(d)
    return leaves


def load_manifest_v2_stats() -> Dict[str, Any]:
    """Summarizes data/manifest_v2.csv splits, sources, and PlantWild v1 orig_label counts."""
    split_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    pw_v1_by_label: Counter[str] = Counter()
    pw_v1_other_by_label: Counter[str] = Counter()
    existing_38_by_label: Counter[str] = Counter()
    other_pool_count = 0

    with open(MANIFEST_V2, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row.get("split", "").strip()
            src = row.get("source", "").strip().lower()
            orig = row.get("orig_label", "").strip()
            uni = row.get("unified_label", "").strip()
            split_counts[sp] += 1
            source_counts[src] += 1
            if sp == "other_pool":
                other_pool_count += 1
            if uni and uni != "other":
                existing_38_by_label[uni] += 1
            if src == "plantwild":
                norm_orig = orig.lower().strip()
                pw_v1_by_label[norm_orig] += 1
                if uni == "other" or sp == "other_pool":
                    pw_v1_other_by_label[norm_orig] += 1

    return {
        "split_counts": split_counts,
        "source_counts": source_counts,
        "pw_v1_by_label": pw_v1_by_label,
        "pw_v1_other_by_label": pw_v1_other_by_label,
        "existing_38_by_label": existing_38_by_label,
        "other_pool_count": other_pool_count,
    }


def load_pw_v2_counts() -> Dict[str, int]:
    """Counts image files per class folder inside data/plantwild_v2/plantwild_v2."""
    counts: Dict[str, int] = {}
    if not PW_V2_ROOT.is_dir():
        return counts
    for d in sorted(PW_V2_ROOT.iterdir()):
        if d.is_dir():
            n = sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS)
            counts[d.name.lower().strip()] = n
    return counts


def normalize_pw_crop_condition(label: str) -> Tuple[str, str]:
    """Splits a PlantWild label like 'wheat stripe rust' into ('Wheat', 'Stripe_rust')."""
    multi_word_crops = ["bell pepper"]
    low = label.lower().strip()
    for mc in multi_word_crops:
        if low.startswith(mc + " "):
            crop = mc
            cond = low[len(mc) + 1:].strip()
            break
    else:
        parts = low.split(None, 1)
        crop = parts[0]
        cond = parts[1] if len(parts) > 1 else "unknown"
    crop_fmt = crop.replace(" ", "_").capitalize()
    cond_fmt = cond.replace(" ", "_").replace("(", "").replace(")", "")
    return crop_fmt, cond_fmt


# Proposed mappings for the 5 external datasets (canonical Crop___Condition)
PROPOSED_EXTERNAL_MAP: Dict[str, Dict[str, str]] = {
    "rice": {
        "Healthy Rice Leaf": "Rice___healthy",
        "Bacterial Leaf Blight": "Rice___Bacterial_leaf_blight",
        "Brown Spot": "Rice___Brown_spot",
        "Leaf Blast": "Rice___Leaf_blast",
        "Leaf scald": "Rice___Leaf_scald",
        "Sheath Blight": "Rice___Sheath_blight",
    },
    "wheat": {
        "Healthy": "Wheat___healthy",
        "Brown rust": "Wheat___Leaf_rust",
        "Yellow rust": "Wheat___Stripe_rust",
        "Loose Smut": "Wheat___Loose_smut",
        "Septoria": "Wheat___Septoria_blotch",
    },
    "cotton": {
        "Bacterial Blight": "Cotton___Bacterial_blight",
        "Curl Virus": "Cotton___Curl_virus",
        "Healthy Leaf": "Cotton___healthy",
        "Herbicide Growth Damage": "Cotton___Herbicide_growth_damage",
        "Leaf Hopper Jassids": "Cotton___Leaf_hopper_jassids",
        "Leaf Redding": "Cotton___Leaf_redding",
        "Leaf Variegation": "Cotton___Leaf_variegation",
    },
    "mango": {
        "Healthy": "Mango___healthy",
        "Anthracnose": "Mango___Anthracnose",
        "Bacterial Canker": "Mango___Bacterial_canker",
        "Gall Midge": "Mango___Gall_midge",
        "Powdery Mildew": "Mango___Powdery_mildew",
        "Sooty Mould": "Mango___Sooty_mould",
    },
    "sugarcane": {
        "Healthy": "Sugarcane___healthy",
        "Mosaic": "Sugarcane___Mosaic",
        "RedRot": "Sugarcane___Red_rot",
        "Rust": "Sugarcane___Rust",
        "Yellow": "Sugarcane___Yellow_leaf",
    },
}

# PlantWild v1+v2 labels that merge into external Rice/Wheat canonical classes
PW_MERGE_MAP: Dict[str, str] = {
    "rice leaf": "Rice___healthy",
    "rice blast": "Rice___Leaf_blast",
    "rice sheath blight": "Rice___Sheath_blight",
    "wheat leaf": "Wheat___healthy",
    "wheat stripe rust": "Wheat___Stripe_rust",
    "wheat leaf rust": "Wheat___Leaf_rust",
    "wheat head scab": "Wheat___Head_scab",
    "wheat powdery mildew": "Wheat___Powdery_mildew",
    "wheat septoria blotch": "Wheat___Septoria_blotch",
    "wheat loose smut": "Wheat___Loose_smut",
    "wheat stem rust": "Wheat___Stem_rust",
    "wheat bacterial leaf streak (black chaff)": "Wheat___Bacterial_leaf_streak",
    "bell pepper bacterial spot": "Pepper,_bell___Bacterial_spot",
}


def main() -> None:
    print("=" * 96)
    print("GATE 1 AUDIT: EXTERNAL CROP DATASETS + PLANTWILD v1/v2 INVENTORY")
    print("=" * 96)

    # Load existing 38 classes and PlantWild v1 map
    with open(UNIFIED_CLASSES_YAML, "r", encoding="utf-8") as f:
        uc_data = yaml.safe_load(f)
    base_38: List[str] = list(uc_data["classes"])
    base_38_set: Set[str] = set(base_38)

    with open(PLANTWILD_MAP_YAML, "r", encoding="utf-8") as f:
        pw_map_data = yaml.safe_load(f)
    pw_v1_map: Dict[str, str] = {
        k.lower().strip(): v["target"] for k, v in pw_map_data.get("mapping", {}).items()
    }

    # ------------------------------------------------------------------
    # 1. Audit each external crop directory
    # ------------------------------------------------------------------
    ext_stats: Dict[str, List[Dict[str, Any]]] = {}
    crops = ["rice", "wheat", "cotton", "mango", "sugarcane"]

    print("\n[1] EXTERNAL CROP DIRECTORIES (EXACT PATHS, COUNTS, CORRUPTION, MEDIAN RES, AUG FLAGS)")
    print("-" * 96)
    for crop in crops:
        crop_dir = EXTERNAL_ROOT / crop
        print(f"\n### CROP: {crop.upper()} ({crop_dir.relative_to(REPO_ROOT)})")
        if not crop_dir.is_dir():
            print("  [MISSING] Directory not found.")
            ext_stats[crop] = []
            continue

        rows: List[Dict[str, Any]] = []

        # Special handling for archives inside cotton/
        if crop == "cotton":
            zips = sorted(crop_dir.rglob("*.zip"))
            for z in zips:
                rel_z = str(z.relative_to(REPO_ROOT)).replace("\\", "/")
                size_mb = z.stat().st_size / (1024 * 1024)
                if "original" in z.name.lower():
                    print(f"  [ARCHIVE - INSPECTED IN-MEMORY] {rel_z} ({size_mb:.1f} MB)")
                    rows.extend(audit_zip_archive(z, display_prefix=rel_z))
                else:
                    print(f"  [ARCHIVE - EXCLUDED] {rel_z} ({size_mb:.1f} MB)")

        leaf_dirs = find_leaf_image_dirs(crop_dir)
        for leaf in leaf_dirs:
            rows.append(audit_directory_folder(leaf))

        ext_stats[crop] = rows
        if not rows:
            print("  (No extracted image leaf directories found.)")
            continue

        print(f"  {'Subfolder Path':<72} {'Imgs':>5} {'Bad':>4} {'MedRes':>10} {'AugName':>7} {'Flag'}")
        print(f"  {'-' * 72} {'-' * 5} {'-' * 4} {'-' * 10} {'-' * 7} {'-' * 18}")
        for r in rows:
            flags = []
            if r["dir_flagged"]:
                flags.append("DIR_AUG/SPLIT")
            if r["aug_filename_count"] > 0:
                flags.append(f"FILE_AUG({r['aug_filename_count']})")
            flag_str = ",".join(flags) if flags else "CLEAN"
            print(
                f"  {r['rel_path']:<72} {r['count']:>5} {r['corrupted']:>4} "
                f"{r['median_res']:>10} {r['aug_filename_count']:>7} {flag_str}"
            )
            if r["aug_sample"]:
                print(f"      sample aug filenames: {r['aug_sample']}")

    # ------------------------------------------------------------------
    # 2. Load manifest_v2.csv & PlantWild v2 counts
    # ------------------------------------------------------------------
    m2 = load_manifest_v2_stats()
    pw_v2 = load_pw_v2_counts()
    all_pw_labels = sorted(set(m2["pw_v1_by_label"].keys()) | set(pw_v2.keys()))

    print("\n" + "=" * 96)
    print("[2] BASELINE manifest_v2.csv SUMMARY")
    print("-" * 96)
    print(f"  Splits:  {dict(m2['split_counts'])}")
    print(f"  Sources: {dict(m2['source_counts'])}")
    print(f"  Existing 38 canonical classes: {len(base_38)}")
    print(f"  Existing other_pool rows: {m2['other_pool_count']}")
    print(f"  PlantWild v1 unique orig_labels: {len(m2['pw_v1_by_label'])}")
    print(f"  PlantWild v2 unique folders:     {len(pw_v2)}")
    print(f"  PlantWild v1+v2 union labels:    {len(all_pw_labels)}")

    # ------------------------------------------------------------------
    # 3. Proposed External Mapping + Rice/Wheat Merges
    # ------------------------------------------------------------------
    print("\n" + "=" * 96)
    print("[3] PROPOSED EXTERNAL LABEL MAPPING (SOURCE FOLDER -> CANONICAL Crop___Condition)")
    print("-" * 96)
    ext_class_counts: Dict[str, int] = defaultdict(int)
    ext_clean_counts: Dict[str, int] = defaultdict(int)
    ext_sources_for_class: Dict[str, List[str]] = defaultdict(list)

    for crop in crops:
        cmap = PROPOSED_EXTERNAL_MAP.get(crop, {})
        for r in ext_stats.get(crop, []):
            # Skip explicitly excluded mango augmented/splitted directories
            if crop == "mango" and r["dir_flagged"]:
                continue
            leaf_name = r["rel_path"].split("::")[-1].split("/")[-1]
            target = cmap.get(leaf_name, f"UNMAPPED({leaf_name})")
            ext_class_counts[target] += r["count"]
            ext_clean_counts[target] += r["clean_count"]
            ext_sources_for_class[target].append(f"{crop}:{leaf_name}({r['count']},clean={r['clean_count']})")

    # Also compute PW v1+v2 contributions for Rice/Wheat/Bell Pepper merges
    pw_merge_counts: Counter[str] = Counter()
    pw_merge_detail: Dict[str, List[str]] = defaultdict(list)
    for lbl in all_pw_labels:
        n1 = m2["pw_v1_by_label"].get(lbl, 0)
        n2 = pw_v2.get(lbl, 0)
        tot = n1 + n2
        if lbl in PW_MERGE_MAP:
            tgt = PW_MERGE_MAP[lbl]
            pw_merge_counts[tgt] += tot
            pw_merge_detail[tgt].append(f"pw:{lbl}(v1={n1}+v2={n2})")

    all_ext_targets = sorted(set(ext_class_counts.keys()) | {t for t in pw_merge_counts.keys() if t.startswith(("Rice___", "Wheat___"))})
    print(f"  {'Canonical Label':<38} {'ExtRaw':>7} {'ExtClean':>8} {'PW v1+v2':>9} {'Note'}")
    print(f"  {'-' * 38} {'-' * 7} {'-' * 8} {'-' * 9} {'-' * 34}")
    for tgt in all_ext_targets:
        raw_n = ext_class_counts.get(tgt, 0)
        cln_n = ext_clean_counts.get(tgt, 0)
        pw_n = pw_merge_counts.get(tgt, 0)
        notes = []
        if pw_n > 0:
            notes.append("MERGE " + "+".join(pw_merge_detail[tgt]))
        if raw_n != cln_n:
            notes.append(f"RICE_AUG_MIXED({raw_n - cln_n} aug)")
        print(f"  {tgt:<38} {raw_n:>7} {cln_n:>8} {pw_n:>9} {' | '.join(notes)}")

    # ------------------------------------------------------------------
    # 4. Evaluate remaining PlantWild v1+v2 classes for promotion vs other_pool
    # ------------------------------------------------------------------
    print("\n" + "=" * 96)
    print("[4] PLANTWILD v1+v2 UNMAPPED/OTHER CLASSES: PROMOTION (>=150 + HEALTHY/DISEASED SYMMETRY) vs OTHER_POOL")
    print("-" * 96)
    # Build per-crop inventory of non-38, non-Rice/Wheat PlantWild labels
    pw_crop_labels: Dict[str, List[Tuple[str, int, int, int, str]]] = defaultdict(list)
    for lbl in all_pw_labels:
        if lbl in pw_v1_map:
            continue  # Already in base 38 classes
        if lbl in PW_MERGE_MAP:
            continue  # Handled in Rice/Wheat/Bell Pepper merges
        n1 = m2["pw_v1_by_label"].get(lbl, 0)
        n2 = pw_v2.get(lbl, 0)
        tot = n1 + n2
        crop_fmt, cond_fmt = normalize_pw_crop_condition(lbl)
        pw_crop_labels[crop_fmt].append((lbl, n1, n2, tot, cond_fmt))

    # Check which crops already have a healthy class in base_38
    base_38_healthy_crops = {
        c.split("___")[0].split("_(")[0].replace(",_bell", "").replace("Pepper", "Bell_pepper").lower()
        for c in base_38
        if c.endswith("___healthy")
    }
    base_38_all_crops = {
        c.split("___")[0].split("_(")[0].lower()
        for c in base_38
    }

    promoted_pw_classes: List[Tuple[str, int, str]] = []
    routed_other_labels: List[Tuple[str, int, int, str]] = []

    for crop_fmt in sorted(pw_crop_labels.keys()):
        items = pw_crop_labels[crop_fmt]
        has_pw_healthy = any(cond == "leaf" or "healthy" in cond for *_rest, cond in items)
        has_pw_diseased = any(cond != "leaf" and "healthy" not in cond for *_rest, cond in items)
        crop_low = crop_fmt.lower()
        has_base_healthy = (crop_low in base_38_healthy_crops) or (crop_low in base_38_all_crops and any(
            c.lower().startswith(crop_low) and c.endswith("___healthy") for c in base_38
        ))
        symmetrical = (has_pw_healthy or has_base_healthy) and has_pw_diseased

        for lbl, n1, n2, tot, cond_fmt in items:
            if tot >= PROMOTE_MIN_IMAGES and symmetrical:
                if cond_fmt == "leaf":
                    tgt = f"{crop_fmt}___healthy"
                else:
                    tgt = f"{crop_fmt}___{cond_fmt.capitalize()}"
                promoted_pw_classes.append((tgt, tot, f"{lbl} (v1={n1}+v2={n2})"))
            else:
                reason = []
                if tot < PROMOTE_MIN_IMAGES:
                    reason.append(f"<{PROMOTE_MIN_IMAGES}")
                if not symmetrical:
                    if not (has_pw_healthy or has_base_healthy):
                        reason.append("no_healthy")
                    if not has_pw_diseased:
                        reason.append("no_diseased")
                routed_other_labels.append((lbl, n1, n2, ",".join(reason)))

    print(f"\n  >> PROMOTED FROM PLANTWILD v1+v2 (NEW CLASSES >= {PROMOTE_MIN_IMAGES} + SYMMETRY): {len(promoted_pw_classes)}")
    for tgt, tot, src_info in sorted(promoted_pw_classes):
        print(f"     + {tgt:<45} total={tot:>4}  <- {src_info}")

    # Also check Rice/Wheat PW-only diseases not in external datasets
    pw_only_rw: List[Tuple[str, int]] = []
    for lbl, tgt in sorted(PW_MERGE_MAP.items()):
        if tgt in base_38_set:
            continue
        if tgt not in ext_class_counts:
            n1 = m2["pw_v1_by_label"].get(lbl, 0)
            n2 = pw_v2.get(lbl, 0)
            tot = n1 + n2
            status = "PROMOTE" if tot >= PROMOTE_MIN_IMAGES else f"OTHER_POOL (<{PROMOTE_MIN_IMAGES})"
            print(f"     * [RW-PW-ONLY] {tgt:<40} total={tot:>4} (v1={n1}+v2={n2}) -> {status}")
            if tot >= PROMOTE_MIN_IMAGES:
                pw_only_rw.append((tgt, tot))

    # Count total routed to other_pool (PW v1 existing + PW v2 unpromoted)
    projected_other_v1 = sum(n1 for _l, n1, _n2, _r in routed_other_labels)
    projected_other_v2 = sum(n2 for _l, _n1, n2, _r in routed_other_labels)
    for lbl, tgt in PW_MERGE_MAP.items():
        if tgt not in base_38_set and tgt not in ext_class_counts:
            n1 = m2["pw_v1_by_label"].get(lbl, 0)
            n2 = pw_v2.get(lbl, 0)
            if (n1 + n2) < PROMOTE_MIN_IMAGES:
                projected_other_v1 += n1
                projected_other_v2 += n2

    print(f"\n  >> ROUTED TO other_pool (UNPROMOTED / TINY / ASYMMETRIC): {len(routed_other_labels)} PlantWild labels")
    print(f"     Top 20 by combined v1+v2 count:")
    for lbl, n1, n2, reason in sorted(routed_other_labels, key=lambda x: -(x[1] + x[2]))[:20]:
        print(f"       - {lbl:<44} v1={n1:>4} v2={n2:>4} tot={n1+n2:>4}  [{reason}]")

    # ------------------------------------------------------------------
    # 5. Projected Final Summary
    # ------------------------------------------------------------------
    new_ext_classes = sorted(ext_class_counts.keys())
    new_pw_classes = sorted({t for t, _n, _s in promoted_pw_classes} | {t for t, _n in pw_only_rw})
    all_v3_classes = sorted(base_38_set | set(new_ext_classes) | set(new_pw_classes))

    print("\n" + "=" * 96)
    print("[5] PROJECTED manifest_v3.csv CLASS & OTHER_POOL SUMMARY")
    print("-" * 96)
    print(f"  Base 38 PlantVillage classes (preserved):         {len(base_38)}")
    print(f"  New external crop classes (Rice/Wheat/Cotton/Mango/Sugarcane): {len(new_ext_classes)}")
    print(f"  New promoted PlantWild v1+v2 classes (>={PROMOTE_MIN_IMAGES} + sym):  {len(new_pw_classes)}")
    print(f"  TOTAL PROJECTED v3 CLASSES:                       {len(all_v3_classes)}")
    print(f"  Projected other_pool rows (v1={projected_other_v1} + v2={projected_other_v2}): {projected_other_v1 + projected_other_v2}")
    print(f"  (Note: manifest_v2.csv currently has {m2['other_pool_count']} other_pool rows; delta from promotions/v2 additions.)")
    print("=" * 96)
    print("GATE 1 AUDIT COMPLETE. NO FILES MODIFIED. AWAITING APPROVAL FOR GATE 2.")


if __name__ == "__main__":
    main()
