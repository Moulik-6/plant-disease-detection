import collections
import csv
import pathlib

import yaml


def norm(s):
    return " ".join(s.strip().lower().replace("_", " ").replace("-", " ").split())

# 1. Load manifest_v2.csv
with open("data/manifest_v2.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

v1_pool = collections.Counter()
in_38 = set()
for r in rows:
    if r["split"] == "other_pool":
        v1_pool[norm(r["orig_label"])] += 1
    else:
        if r.get("source", "").lower() == "plantwild":
            in_38.add(norm(r["orig_label"]))
        if r.get("unified_label"):
            in_38.add(norm(r["unified_label"]))

# Also pull any explicit aliases from plantwild_map.yaml
map_path = pathlib.Path("ml/configs/mappings/plantwild_map.yaml")
if map_path.exists():
    mdata = yaml.safe_load(map_path.read_text(encoding="utf-8")) or {}
    if isinstance(mdata, dict):
        for k, v in mdata.items():
            if isinstance(v, str) and v.strip():
                in_38.add(norm(k))
            elif isinstance(v, dict):
                for kk in v.keys():
                    in_38.add(norm(kk))

# Known alias missed in v1 map
KNOWN_38_ALIASES = {"bell pepper bacterial spot"}
in_38.update(KNOWN_38_ALIASES)

# 2. Scan data/plantwild_v2/plantwild_v2
v2_root = pathlib.Path("data/plantwild_v2/plantwild_v2")
exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
v2_counts = collections.Counter()
v2_38 = collections.Counter()

for d in sorted(v2_root.iterdir()):
    if not d.is_dir():
        continue
    n = sum(1 for p in d.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if n == 0:
        continue
    k = norm(d.name)
    if k in in_38:
        v2_38[k] += n
    else:
        v2_counts[k] += n

# 3. Merge non-38 candidates
all_keys = sorted(set(v1_pool.keys()).union(v2_counts.keys()))
merged = []
for k in all_keys:
    n1 = v1_pool[k]
    n2 = v2_counts[k]
    tot = n1 + n2
    src = "v1+v2" if (n1 > 0 and n2 > 0) else ("v1_only" if n1 > 0 else "v2_only")
    is_healthy = k.endswith(" leaf")
    merged.append((tot, n1, n2, src, is_healthy, k))

merged.sort(key=lambda x: (-x[0], x[5]))

print(f"38-class v2 boost: {len(v2_38)} classes, {sum(v2_38.values())} raw images (incl. bell pepper bacterial spot)\n")

print("=== CUTOFF SUMMARY (Non-38 Candidates) ===")
for thr in (250, 200, 150, 120):
    keep = [m for m in merged if m[0] >= thr]
    ood  = [m for m in merged if m[0] < thr]
    n_h  = sum(1 for m in keep if m[4])
    print(f"  >= {thr:3d} imgs: promote {len(keep):2d} classes ({n_h:2d} healthy, {len(keep)-n_h:2d} disease, {sum(m[0] for m in keep):5d} raw imgs)  -> Total = {38+len(keep):3d} classes  |  Remaining OOD pool: {len(ood):2d} classes ({sum(m[0] for m in ood):4d} imgs)")

print(f"\n{'#':>3s}  {'Class Name':42s}  {'v1':>4s}  {'v2':>4s}  {'Total':>5s}  {'Source':7s}  {'Type'}")
print("-" * 82)
for i, (tot, n1, n2, src, is_h, k) in enumerate(merged, 1):
    kind = "healthy" if is_h else "disease"
    if tot >= 120:
        print(f"{i:3d}  {k:42s}  {n1:4d}  {n2:4d}  {tot:5d}  {src:7s}  {kind}")

tiny = [m for m in merged if m[0] < 120]
print(f"\n--- Below 120 images ({len(tiny)} classes, {sum(m[0] for m in tiny)} imgs -> stay in held-out OOD pool) ---")
print(", ".join(f"{m[5]} ({m[0]})" for m in tiny[:20]) + (" ..." if len(tiny) > 20 else ""))
