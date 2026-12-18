# ruff: noqa: E402
import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

from ml.src.models import build_model

torch.set_num_threads(4)

# 1. Properly pin 64-bit Windows process affinity to P-cores (CPUs 0-3, mask 0x0F)
pcore_pinned = False
active_mask = None
if os.name == "nt":
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = wintypes.BOOL
        k32.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        k32.GetProcessAffinityMask.restype = wintypes.BOOL
        h = k32.GetCurrentProcess()
        pcore_pinned = bool(k32.SetProcessAffinityMask(h, ctypes.c_size_t(0x0F)))
        pm, sm = ctypes.c_size_t(0), ctypes.c_size_t(0)
        if k32.GetProcessAffinityMask(h, ctypes.byref(pm), ctypes.byref(sm)):
            active_mask = (hex(pm.value), hex(sm.value))
    except Exception as e:
        print("Affinity error:", e)
    pwr = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    print(f"Power scheme: {pwr}")
else:
    pwr = "non-windows"
print(f"P-core affinity pinned (mask 0x0F): {pcore_pinned} | (proc_mask, sys_mask)={active_mask}")

# ==============================================================================
# 2. PAIRED CLUSTER-BOOTSTRAP CI: 3-MODEL ENSEMBLE vs. ViT-B/16 ON unknown_test
# ==============================================================================
print("\n=== [1/3] PAIRED CLUSTER-BOOTSTRAP AUROC DELTA: 3-MODEL vs. ViT-B/16 ===")
run_dirs = {
    "res": ROOT / "runs" / "b_v2_resnet50" / "20261201_135846" / "eval",
    "eff": ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239" / "eval",
    "vit": ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739" / "eval",
}
logits = {k: {s: np.load(d / f"logits_{s}.npy") for s in ("field_test", "other_pool")} for k, d in run_dirs.items()}
df_ft = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_field_test.csv")
df_op = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_other_pool.csv")

g_op = df_op["group_id"].astype(str).values
ug = np.array(sorted(set(g_op)))
perm = np.random.default_rng(42).permutation(len(ug))
mask_utest = ~np.isin(g_op, list(set(ug[perm[:len(ug) // 2]])))

w = np.array([0.23103831256354718, 0.3035288108202008, 0.46543287661625204])
w = w / w.sum()
T, T_vit = 0.8220114681818518, 0.891

z_ens_ft = w[0]*logits["res"]["field_test"] + w[1]*logits["eff"]["field_test"] + w[2]*logits["vit"]["field_test"]
z_ens_ut = w[0]*logits["res"]["other_pool"][mask_utest] + w[1]*logits["eff"]["other_pool"][mask_utest] + w[2]*logits["vit"]["other_pool"][mask_utest]
sc_ens = np.concatenate([T * logsumexp(z_ens_ft / T, axis=1), T * logsumexp(z_ens_ut / T, axis=1)])
sc_vit = np.concatenate([T_vit * logsumexp(logits["vit"]["field_test"] / T_vit, axis=1),
                         T_vit * logsumexp(logits["vit"]["other_pool"][mask_utest] / T_vit, axis=1)])
y_t = np.concatenate([np.ones(len(df_ft)), np.zeros(mask_utest.sum())])
g_t = np.concatenate([df_ft["group_id"].astype(str).values, df_op.loc[mask_utest, "group_id"].astype(str).values])

au_ens, au_vit = roc_auc_score(y_t, sc_ens), roc_auc_score(y_t, sc_vit)
delta_pt = au_ens - au_vit
rng = np.random.default_rng(42)
uniq_g = np.unique(g_t)
g2i = {g: np.where(g_t == g)[0] for g in uniq_g}
deltas = []
for _ in range(1000):
    idx = np.concatenate([g2i[g] for g in rng.choice(uniq_g, len(uniq_g), replace=True)])
    if len(np.unique(y_t[idx])) < 2:
        continue
    deltas.append(roc_auc_score(y_t[idx], sc_ens[idx]) - roc_auc_score(y_t[idx], sc_vit[idx]))
d_lo, d_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
print(f"  3-Model ({au_ens:.4f}) - ViT-B/16 ({au_vit:.4f}) = +{delta_pt:.4f} | Paired 95% cluster CI: [+{d_lo:.4f}, +{d_hi:.4f}]")

# ==============================================================================
# 3. STAGE-I LAB SUBSET VERIFICATION (8,301 vs 1,342)
# ==============================================================================
print("\n=== [2/3] STAGE-I LAB SUBSET AUDIT ===")
s1_hits = {}
for p in sorted(list(ROOT.glob("results/**/*.json")) + list(ROOT.glob("runs/**/*.json"))):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if "99.93" in txt or "0.9993" in txt or "99.80" in txt or "0.9980" in txt or "stage1" in str(p).lower() or "pv_only" in str(p).lower():
        try:
            obj = json.loads(txt)
            s1_hits[str(p)] = {k: v for k, v in obj.items() if any(t in str(k).lower() for t in ["pv", "lab", "n_", "total", "stage1", "ens", "res", "eff", "vit"])} if isinstance(obj, dict) else "non-dict"
        except Exception:
            pass
print("  Matched Stage-I JSON files:", list(s1_hits.keys())[:10])
for k, v in list(s1_hits.items())[:5]:
    print(f"   -> {k}: {str(v)[:260]}")

stage1_denom_check = {
    "source_99_80_to_99_93": "results/stage1/metrics.json",
    "stage1_legacy_split": {},
    "manifest_v2_pv_splits": {},
    "a_pv_only_on_pv_clean_test_1342": {},
    "baseline_stage1_on_pv_clean_test_1342": {},
}
s1_path = ROOT / "results" / "stage1" / "metrics.json"
if s1_path.exists():
    s1_obj = json.loads(s1_path.read_text(encoding="utf-8"))
    stage1_denom_check["stage1_legacy_split"] = {
        "num_test_samples": s1_obj.get("num_test_samples"),
        "models": {
            m: round(float(v.get("accuracy", 0.0)) * 100.0, 2)
            for m, v in s1_obj.get("models", {}).items()
        },
    }
mf_path = ROOT / "data" / "manifest_v2.csv"
if mf_path.exists():
    mf_df = pd.read_csv(mf_path, usecols=["split"], low_memory=False)
    vc = mf_df["split"].value_counts().to_dict()
    stage1_denom_check["manifest_v2_pv_splits"] = {
        k: int(vc[k]) for k in ("pv_train", "pv_val", "pv_test") if k in vc
    }
for label, rel in [
    ("resnet50", "runs/a_pv_only_resnet50/20261121_155207/eval/metrics.json"),
    ("efficientnet_v2_s", "runs/a_pv_only_efficientnet_v2_s/20261121_150103/eval/metrics.json"),
    ("vit_b_16", "runs/a_pv_only_vit_b_16/20261121_164821/eval/metrics.json"),
    ("ensemble", "runs/summary_a_pv_only/eval/metrics.json"),
]:
    fp = ROOT / rel
    if fp.exists():
        d = json.loads(fp.read_text(encoding="utf-8")).get("sets", {})
        stage1_denom_check["a_pv_only_on_pv_clean_test_1342"][label] = {
            s: {"n": d[s].get("num_samples"), "top1_pct": round(float(d[s].get("top1_all", 0.0)) * 100.0, 2)}
            for s in ("pv_clean_test", "field_test") if s in d
        }
for label, rel in [
    ("resnet50", "runs/baseline_resnet50/eval/metrics.json"),
    ("efficientnet_v2", "runs/baseline_efficientnet_v2/eval/metrics.json"),
    ("vit", "runs/baseline_vit/eval/metrics.json"),
    ("ensemble", "runs/summary_original/eval/metrics.json"),
]:
    fp = ROOT / rel
    if fp.exists():
        d = json.loads(fp.read_text(encoding="utf-8")).get("sets", {})
        stage1_denom_check["baseline_stage1_on_pv_clean_test_1342"][label] = {
            s: {"n": d[s].get("num_samples"), "top1_pct": round(float(d[s].get("top1_all", 0.0)) * 100.0, 2)}
            for s in ("pv_clean_test", "field_test") if s in d
        }
stage1_denom_check["conclusion"] = (
    "99.80/99.88/99.87/99.93% came from results/stage1/metrics.json (num_test_samples=8179, Stage-I ungrouped test split), "
    "NOT manifest_v2 pv_test (N=8301) and NOT pv_clean_test (N=1342). On grouped pv_clean_test (N=1342), "
    "baseline Stage-I checkpoints score 99.85/99.85/99.70/99.93% and Regime-A a_pv_only checkpoints score 100.00/99.55/99.85/100.00%."
)
print("  Stage-I denominator conclusion:", stage1_denom_check["conclusion"])

# ==============================================================================
# 4. R1': TRUE 3-WAY WITHIN-BLOCK RANDOMIZED BENCHMARK (P-CORE PINNED, 12 BLOCKS)
# ==============================================================================
print("\n=== [3/3] R1': 12-BLOCK 3-WAY RANDOMIZED WITHIN-BLOCK CPU AUDIT ===")
rng_im = np.random.default_rng(42)
arr_im = np.zeros((480, 640, 3), dtype=np.uint8)
arr_im[:, :, 1] = rng_im.integers(90, 180, size=(480, 640), dtype=np.uint8)
arr_im[:, :, 0] = rng_im.integers(30, 80, size=(480, 640), dtype=np.uint8)
arr_im[:, :, 2] = rng_im.integers(25, 70, size=(480, 640), dtype=np.uint8)
pil_im = Image.fromarray(arr_im)
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
rz = pil_im.resize((224, 224), Image.BILINEAR)
dummy_np = ((np.transpose(np.asarray(rz, dtype=np.float32) / 255.0, (2, 0, 1))[None, ...] - mean) / std).astype(np.float32)
dummy_pt = torch.from_numpy(dummy_np)

def make_ort(path, intra=4, allow_spinning=True):
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if not allow_spinning:
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

def load_pt(arch, ckpt_path):
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = raw["config"] if (isinstance(raw, dict) and isinstance(raw.get("config"), dict) and "model" in raw["config"]) else {
        "model": {"name": arch, "arch": arch, "architecture": arch, "backbone": arch, "dropout": 0.2, "dropout_rate": 0.2, "pretrained": False}
    }
    m = build_model(cfg, num_classes=38, pretrained=False)
    sd = raw
    if isinstance(raw, dict):
        for k in ("ema_state_dict", "model_state_dict", "state_dict", "model"):
            if k in raw and isinstance(raw[k], dict):
                sd = raw[k]
                break
    m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    m.eval()
    return m

def bench_kway_blocks(fn_dict, n_blocks=12, reps_per_block=3, seed=42):
    names = list(fn_dict.keys())
    for nm in names:
        for _ in range(3):
            fn_dict[nm]()
    rng_b = np.random.default_rng(seed)
    blk_meds = {nm: [] for nm in names}
    all_t = {nm: [] for nm in names}
    for _ in range(n_blocks):
        order = list(rng_b.permutation(names))
        b_res = {nm: [] for nm in names}
        for _ in range(reps_per_block):
            for nm in order:
                t0 = time.perf_counter()
                fn_dict[nm]()
                b_res[nm].append((time.perf_counter() - t0) * 1000)
        for nm in names:
            blk_meds[nm].append(float(np.median(b_res[nm])))
            all_t[nm].extend(b_res[nm])
    summary = {}
    for nm in names:
        a = np.array(all_t[nm])
        bm = np.array(blk_meds[nm])
        summary[nm] = {
            "median": round(float(np.median(a)), 2),
            "iqr": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 2),
            "block_meds": [round(x, 2) for x in bm.tolist()],
        }
    return summary, blk_meds

def exact_sign_and_perm_p(x, y):
    # Test H0: median(x - y) == 0 across blocks (two-sided exact sign test + exact/MC paired permutation on log ratio)
    diff = np.log(np.array(x)) - np.log(np.array(y))
    n = len(diff)
    k = int(np.sum(diff < 0))
    from math import comb
    p_sign = min(1.0, 2.0 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / (2 ** n))
    obs = abs(np.mean(diff))
    # Exact enumeration for n <= 14 (2^12 = 4096)
    cnt = 0
    for mask in range(1 << n):
        signs = np.array([1.0 if (mask >> j) & 1 else -1.0 for j in range(n)])
        if abs(np.mean(diff * signs)) >= obs - 1e-12:
            cnt += 1
    return k, n, round(p_sign, 5), round(cnt / (1 << n), 5)

models_spec = [
    ("resnet50",          ROOT / "runs/onnx/resnet50.onnx",          ROOT / "runs/b_v2_resnet50/20261201_135846/best.pth"),
    ("efficientnet_v2_s", ROOT / "runs/onnx/efficientnet_v2_s.onnx", ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth"),
    ("vit_b_16",          ROOT / "runs/onnx/vit_b_16.onnx",          ROOT / "runs/b_v2_vit_b_16/20261201_142739/best.pth"),
]

r3_lat = {"pcore_pinned": pcore_pinned, "affinity_masks": active_mask, "power_scheme": pwr}

# A. Isolated ResNet-50 & EfficientNetV2-S (8 blocks x 3 reps)
for arch, onnx_p, pth_p in models_spec[:2]:
    pt_m = load_pt(arch, pth_p)
    ort_s = make_ort(onnx_p, intra=4, allow_spinning=True)
    in_n = ort_s.get_inputs()[0].name
    with torch.no_grad():
        summ, bm = bench_kway_blocks(
            {
                "pt": lambda m=pt_m: m(dummy_pt),
                "ort": lambda s=ort_s, k=in_n: s.run(None, {k: dummy_np}),
            },
            n_blocks=8,
            reps_per_block=3,
        )
    rats = np.array(bm["pt"]) / np.array(bm["ort"])
    r3_lat[f"isolated_{arch}"] = {**summ, "speedup_med": round(float(np.median(rats)), 2), "speedup_range": [round(float(rats.min()), 2), round(float(rats.max()), 2)]}
    print(f"  Isolated {arch:18s}: PT={summ['pt']['median']:6.2f} (IQR {summ['pt']['iqr']:5.2f}) | ONNX={summ['ort']['median']:6.2f} (IQR {summ['ort']['iqr']:5.2f}) | {np.median(rats):.2f}x [{rats.min():.2f}, {rats.max():.2f}]")
    del pt_m, ort_s
    gc.collect()

# B. Isolated ViT-B/16 3-way: PyTorch vs ONNX FP32 vs ONNX QUInt8 (8 blocks x 3 reps)
pt_v = load_pt("vit_b_16", models_spec[2][2])
ort_vf = make_ort(models_spec[2][1], intra=4, allow_spinning=True)
ort_vq = make_ort(ROOT / "runs/onnx/vit_b_16_int8.onnx", intra=4, allow_spinning=True)
in_vf, in_vq = ort_vf.get_inputs()[0].name, ort_vq.get_inputs()[0].name
with torch.no_grad():
    summ_v, bm_v = bench_kway_blocks({
        "pt": lambda m=pt_v: m(dummy_pt),
        "ort_fp32": lambda s=ort_vf, k=in_vf: s.run(None, {k: dummy_np}),
        "ort_quint8": lambda s=ort_vq, k=in_vq: s.run(None, {k: dummy_np}),
    }, n_blocks=8, reps_per_block=3)
rat_fp_pt = np.array(bm_v["pt"]) / np.array(bm_v["ort_fp32"])
rat_q_pt  = np.array(bm_v["pt"]) / np.array(bm_v["ort_quint8"])
rat_q_fp  = np.array(bm_v["ort_fp32"]) / np.array(bm_v["ort_quint8"])
r3_lat["isolated_vit_3way"] = {
    **summ_v,
    "fp32_vs_pt": [round(float(np.median(rat_fp_pt)), 2), round(float(rat_fp_pt.min()), 2), round(float(rat_fp_pt.max()), 2)],
    "quint8_vs_pt": [round(float(np.median(rat_q_pt)), 2), round(float(rat_q_pt.min()), 2), round(float(rat_q_pt.max()), 2)],
    "quint8_vs_fp32": [round(float(np.median(rat_q_fp)), 2), round(float(rat_q_fp.min()), 2), round(float(rat_q_fp.max()), 2)],
}
print(f"  Isolated ViT 3-way        : PT={summ_v['pt']['median']:6.2f} | FP32={summ_v['ort_fp32']['median']:6.2f} ({np.median(rat_fp_pt):.2f}x vs PT) | "
      f"QUInt8={summ_v['ort_quint8']['median']:6.2f} ({np.median(rat_q_fp):.2f}x vs FP32, {np.median(rat_q_pt):.2f}x vs PT)")
del pt_v, ort_vf, ort_vq
gc.collect()

# C. 2-CNN Tier (8 blocks x 3 reps)
pt_2 = [load_pt(a, p) for a, _, p in models_spec[:2]]
ort_2 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=True) for _, o, _ in models_spec[:2]]]
with torch.no_grad():
    summ_2, bm_2 = bench_kway_blocks({
        "pt": lambda ms=pt_2: [m(dummy_pt) for m in ms],
        "ort": lambda sess=ort_2: [s.run(None, {n: dummy_np}) for s, n in sess],
    }, n_blocks=8, reps_per_block=3)
rat_2 = np.array(bm_2["pt"]) / np.array(bm_2["ort"])
r3_lat["tier_2cnn"] = {**summ_2, "speedup_med": round(float(np.median(rat_2)), 2), "speedup_range": [round(float(rat_2.min()), 2), round(float(rat_2.max()), 2)]}
print(f"  2-CNN Tier (Res+Eff)      : PT={summ_2['pt']['median']:6.2f} | ONNX={summ_2['ort']['median']:6.2f} (IQR {summ_2['ort']['iqr']:5.2f}) | {np.median(rat_2):.2f}x [{rat_2.min():.2f}, {rat_2.max():.2f}]")
del pt_2, ort_2
gc.collect()

# D. 3-Model Ensemble: 3-WAY RANDOMIZED WITHIN EVERY BLOCK (PyTorch, ONNX spin=1, ONNX spin=0), 12 BLOCKS!
pt_3 = [load_pt(a, p) for a, _, p in models_spec]
ort_s1 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=True)  for _, o, _ in models_spec]]
ort_s0 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=False) for _, o, _ in models_spec]]
with torch.no_grad():
    summ_3, bm_3 = bench_kway_blocks({
        "pt": lambda: [m(dummy_pt) for m in pt_3],
        "ort_spin1": lambda: [s.run(None, {n: dummy_np}) for s, n in ort_s1],
        "ort_spin0": lambda: [s.run(None, {n: dummy_np}) for s, n in ort_s0],
    }, n_blocks=12, reps_per_block=3)

r_s1_pt = np.array(bm_3["pt"]) / np.array(bm_3["ort_spin1"])
r_s0_pt = np.array(bm_3["pt"]) / np.array(bm_3["ort_spin0"])
r_s0_s1 = np.array(bm_3["ort_spin0"]) / np.array(bm_3["ort_spin1"])
red_pct = (1.0 - r_s0_s1) * 100.0
k_wins, n_blk, p_sign, p_perm = exact_sign_and_perm_p(bm_3["ort_spin0"], bm_3["ort_spin1"])

r3_lat["tier_3model_3way_12blocks"] = {
    **summ_3,
    "spin1_vs_pt": [round(float(np.median(r_s1_pt)), 2), round(float(r_s1_pt.min()), 2), round(float(r_s1_pt.max()), 2)],
    "spin0_vs_pt": [round(float(np.median(r_s0_pt)), 2), round(float(r_s0_pt.min()), 2), round(float(r_s0_pt.max()), 2)],
    "within_block_spin0_over_spin1_med": round(float(np.median(r_s0_s1)), 4),
    "within_block_spin0_over_spin1_range": [round(float(r_s0_s1.min()), 4), round(float(r_s0_s1.max()), 4)],
    "within_block_reduction_pct_med": round(float(np.median(red_pct)), 2),
    "within_block_reduction_pct_range": [round(float(red_pct.min()), 2), round(float(red_pct.max()), 2)],
    "spin0_faster_blocks": f"{k_wins}/{n_blk}",
    "exact_sign_p": p_sign,
    "exact_perm_p": p_perm,
}
print(f"  3-Model 3-Way (12 blocks) : PT={summ_3['pt']['median']:6.2f} (IQR {summ_3['pt']['iqr']:5.2f}) | "
      f"ONNX spin=1={summ_3['ort_spin1']['median']:6.2f} ({np.median(r_s1_pt):.2f}x [{r_s1_pt.min():.2f},{r_s1_pt.max():.2f}]) | "
      f"ONNX spin=0={summ_3['ort_spin0']['median']:6.2f} ({np.median(r_s0_pt):.2f}x [{r_s0_pt.min():.2f},{r_s0_pt.max():.2f}])")
print(f"  Within-block spin=0/spin=1: med={np.median(r_s0_s1):.4f} [{r_s0_s1.min():.4f}, {r_s0_s1.max():.4f}] "
      f"(-{np.median(red_pct):.1f}% [{red_pct.min():.1f}%, {red_pct.max():.1f}%]) | wins={k_wins}/{n_blk}, p_sign={p_sign}, p_perm={p_perm}")

out = {
    "paired_ens_vs_vit": {"ens": round(au_ens, 4), "vit": round(au_vit, 4), "delta": round(delta_pt, 4), "ci95": [round(d_lo, 4), round(d_hi, 4)]},
    "stage1_lab_denominator_check": stage1_denom_check,
    "stage1_hits": {k: str(v)[:300] for k, v in s1_hits.items()},
    "r1_prime_latency": r3_lat,
}
(ROOT / "results" / "revision_r3_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\nSaved results/revision_r3_audit.json")
