import ctypes, gc, json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import onnxruntime as ort
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.metrics import roc_auc_score

from ml.src.models import build_model
import scripts.evaluate_ood_ablation as eoa

ROOT = Path(__file__).resolve().parents[2]
torch.set_num_threads(4)

# Pin Windows process affinity to first 4 logical CPUs (P-cores 0..3 on i5-1240P)
pcore_pinned = False
if os.name == "nt":
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentProcess()
        res = kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(0x0F))  # mask 0b1111 -> CPUs 0,1,2,3
        pcore_pinned = bool(res)
    except Exception as e:
        print("Affinity warning:", e)
print(f"Windows P-core affinity pinned (CPUs 0-3, mask 0x0F): {pcore_pinned}")

# ==============================================================================
# 1. MINOR ITEMS: DUAL CONFIDENT/UNCERTAIN SPLIT, ADAPTIVE ECE, POST-MASK CAL, STAGE-I LAB
# ==============================================================================
print("\n=== [1/2] EXACT METRICS FOR ROUND 2 MINOR POINTS ===")
run_dirs = {
    "res": ROOT / "runs" / "b_v2_resnet50" / "20261201_135846" / "eval",
    "eff": ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239" / "eval",
    "vit": ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739" / "eval",
}
logits = {k: {s: np.load(d / f"logits_{s}.npy") for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}
probs  = {k: {s: np.load(d / f"probs_{s}.npy")  for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}

df_fv = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_field_val.csv")
df_ft = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_field_test.csv")
df_op = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_other_pool.csv")
y_fv, y_ft = df_fv["true_idx"].values, df_ft["true_idx"].values

g_op = df_op["group_id"].astype(str).values
ug = np.array(sorted(set(g_op)))
perm = np.random.default_rng(42).permutation(len(ug))
uval_g = set(ug[perm[:len(ug) // 2]])
mask_uval = np.isin(g_op, list(uval_g))
mask_utest = ~mask_uval

w = np.array([0.23103831256354718, 0.3035288108202008, 0.46543287661625204])
w = w / w.sum()
T = 0.8220114681818518

def cal_probs(split):
    pm = w[0]*probs["res"][split] + w[1]*probs["eff"][split] + w[2]*probs["vit"][split]
    return softmax(np.log(np.clip(pm, 1e-12, 1.0)) / T, axis=1)

def energy_score(split):
    zw = w[0]*logits["res"][split] + w[1]*logits["eff"][split] + w[2]*logits["vit"][split]
    return T * logsumexp(zw / T, axis=1)

p_fv, p_ft, p_op = cal_probs("field_val"), cal_probs("field_test"), cal_probs("other_pool")
e_fv, e_ft, e_op = energy_score("field_val"), energy_score("field_test"), energy_score("other_pool")

# A. Exact Dual Gate breakdown on unknown_test (confident vs uncertain vs not_recognized)
ut_msp = p_op[mask_utest].max(axis=1)
ut_en  = e_op[mask_utest]
ut_pass = (ut_msp >= 0.4325) & (ut_en >= 4.0256)
ut_conf = ut_pass & (ut_msp >= 0.7858)
ut_unc  = ut_pass & (ut_msp < 0.7858)
ut_rej  = ~ut_pass
print(f"Dual Gate on unknown_test (N={mask_utest.sum()}): "
      f"Rejected={ut_rej.mean()*100:.2f}% | Pass={ut_pass.mean()*100:.2f}% "
      f"(Confident={ut_conf.mean()*100:.2f}%, Uncertain={ut_unc.mean()*100:.2f}%)")

# B. Equal-mass (adaptive-bin) ECE & bias-corrected bootstrap CIs + post-mask recalibration
def adaptive_ece(y_bin, p_arr, n_bins=15):
    conf = p_arr.max(axis=1)
    order = np.argsort(conf)
    conf_s, y_s = conf[order], y_bin[order]
    splits = np.array_split(np.arange(len(conf_s)), n_bins)
    ece = 0.0
    for idx in splits:
        if len(idx):
            ece += (len(idx) / len(conf_s)) * abs(y_s[idx].mean() - conf_s[idx].mean())
    return float(ece)

def fixed_ece(y_bin, p_arr, n_bins=15):
    conf = p_arr.max(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (conf > bins[b]) & (conf <= bins[b+1]) if b > 0 else (conf >= bins[b]) & (conf <= bins[b+1])
        if m.any():
            ece += (m.sum() / len(conf)) * abs(y_bin[m].mean() - conf[m].mean())
    return float(ece)

def cluster_ece_ci(y_bin, p_arr, groups, fn, n_boot=1000, seed=42):
    pt = fn(y_bin, p_arr)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    g2i = {g: np.where(groups == g)[0] for g in uniq}
    boots = np.array([
        fn(y_bin[idx], p_arr[idx])
        for idx in (np.concatenate([g2i[g] for g in rng.choice(uniq, len(uniq), replace=True)]) for _ in range(n_boot))
    ])
    # Center bootstrap distribution around point estimate to remove positive finite-sample ECE bias
    centered = np.clip(2.0 * pt - boots, 0.0, 1.0)
    return round(pt, 4), [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)], [round(float(np.percentile(centered, 2.5)), 4), round(float(np.percentile(centered, 97.5)), 4)]

ft_correct = (np.argmax(p_ft, axis=1) == y_ft).astype(float)
ft_g = df_ft["group_id"].astype(str).values
f_pt, f_raw_ci, f_deb_ci = cluster_ece_ci(ft_correct, p_ft, ft_g, fixed_ece)
a_pt, a_raw_ci, a_deb_ci = cluster_ece_ci(ft_correct, p_ft, ft_g, adaptive_ece)
print(f"Auto 3-Model Fixed-15 ECE   : {f_pt:.4f} | raw CI={f_raw_ci} | bias-corrected CI={f_deb_ci}")
print(f"Auto 3-Model Adaptive-15 ECE: {a_pt:.4f} | raw CI={a_raw_ci} | bias-corrected CI={a_deb_ci}")

# Post-masking temperature recalibration on 8 multi-disease field crops (fit T_mask on field_val, test on field_test)
with open(ROOT / "ml" / "checkpoints" / "classes.json", "r", encoding="utf-8") as f:
    cls_obj = json.load(f)
classes = cls_obj if isinstance(cls_obj, list) else (cls_obj.get("classes") or [cls_obj[str(i)] for i in range(len(cls_obj))])
crop_of_class = [c.split("___")[0] for c in classes]

def apply_oracle_mask(p_arr, true_labels, t_post=1.0):
    crops = [lbl.split("___")[0] for lbl in true_labels]
    out = np.zeros_like(p_arr)
    for i, c in enumerate(crops):
        m = np.array([1.0 if crop_of_class[j] == c else 0.0 for j in range(38)])
        q = np.power(np.clip(p_arr[i] * m, 1e-12, 1.0), 1.0 / t_post)
        q = q * m
        out[i] = q / q.sum()
    return out

crop_ft = np.array([c.split("___")[0] for c in df_ft["true_label"]])
multi8 = {c for c in set(crop_ft) if df_ft.loc[crop_ft == c, "true_label"].nunique() > 1}
m8_ft = np.isin(crop_ft, list(multi8))
crop_fv = np.array([c.split("___")[0] for c in df_fv["true_label"]])
m8_fv = np.isin(crop_fv, list(multi8))

# Fit T_post on field_val 8-multi crops minimizing NLL
res_t = minimize_scalar(
    lambda tp: -np.mean(np.log(np.clip(apply_oracle_mask(p_fv[m8_fv], df_fv.loc[m8_fv, "true_label"], tp)[np.arange(m8_fv.sum()), y_fv[m8_fv]], 1e-12, 1.0))),
    bounds=(0.3, 3.0), method="bounded"
)
T_post = float(res_t.x)
p_orac_uncal = apply_oracle_mask(p_ft[m8_ft], df_ft.loc[m8_ft, "true_label"], t_post=1.0)
p_orac_recal = apply_oracle_mask(p_ft[m8_ft], df_ft.loc[m8_ft, "true_label"], t_post=T_post)
orac_corr = (np.argmax(p_orac_uncal, axis=1) == y_ft[m8_ft]).astype(float)

ou_pt, ou_raw, ou_deb = cluster_ece_ci(orac_corr, p_orac_uncal, ft_g[m8_ft], fixed_ece)
or_pt, or_raw, or_deb = cluster_ece_ci(orac_corr, p_orac_recal, ft_g[m8_ft], fixed_ece)
print(f"Oracle 8-Crop Unrecal ECE   : {ou_pt:.4f} | raw CI={ou_raw} | bias-corr CI={ou_deb}")
print(f"Oracle 8-Crop Recal (T={T_post:.3f}): {or_pt:.4f} | raw CI={or_raw} | bias-corr CI={or_deb}")

# C. Stage-I PV-only lab accuracy check on stratified pv_clean_test (1,342) vs full pv_test (8,301)
stage1_lab = {}
for p_json in sorted(ROOT.glob("runs/**/metrics.json"), key=lambda x: str(x)):
    s = str(p_json)
    if any(k in s for k in ["a_pv_only", "summary_a_pv_only", "baseline_"]):
        d = json.loads(p_json.read_text(encoding="utf-8"))
        for k, v in d.items():
            if "pv" in k.lower() and isinstance(v, dict):
                stage1_lab[f"{p_json.parent.parent.name}/{k}"] = v.get("top1_accuracy", v.get("accuracy"))
print("Stage-I Lab metrics found:", stage1_lab)

# ==============================================================================
# 2. R1: P-CORE PINNED, BLOCKED PAIRED LATENCY BENCHMARK (AC POWER)
# ==============================================================================
print("\n=== [2/2] R1: P-CORE PINNED BLOCKED PAIRED LATENCY AUDIT ===")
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
                sd = raw[k]; break
    m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    m.eval()
    return m

# Blocked paired benchmark: 6 blocks x 5 repeats = 30 paired trials; computes block-level medians & drift-normalized PT/ONNX ratios!
def bench_blocked_paired(pt_fn, ort_fn, n_blocks=6, reps_per_block=5):
    for _ in range(4):
        pt_fn(); ort_fn()
    t_pt_all, t_ort_all, blk_ratios = [], [], []
    for b in range(n_blocks):
        b_pt, b_ort = [], []
        # Alternate which runtime goes first per block
        order = ["pt", "ort"] if b % 2 == 0 else ["ort", "pt"]
        for _ in range(reps_per_block):
            for tag in order:
                if tag == "pt":
                    t0 = time.perf_counter(); pt_fn(); b_pt.append((time.perf_counter() - t0) * 1000)
                else:
                    t0 = time.perf_counter(); ort_fn(); b_ort.append((time.perf_counter() - t0) * 1000)
        t_pt_all.extend(b_pt)
        t_ort_all.extend(b_ort)
        blk_ratios.append(float(np.median(b_pt) / np.median(b_ort)))
    a_pt, a_ort, a_rat = np.array(t_pt_all), np.array(t_ort_all), np.array(blk_ratios)
    return {
        "pt_median": round(float(np.median(a_pt)), 2),
        "pt_iqr": round(float(np.percentile(a_pt, 75) - np.percentile(a_pt, 25)), 2),
        "ort_median": round(float(np.median(a_ort)), 2),
        "ort_iqr": round(float(np.percentile(a_ort, 75) - np.percentile(a_ort, 25)), 2),
        "block_speedup_median": round(float(np.median(a_rat)), 2),
        "block_speedup_range": [round(float(a_rat.min()), 2), round(float(a_rat.max()), 2)],
    }

models_spec = [
    ("resnet50",          ROOT / "runs/onnx/resnet50.onnx",          ROOT / "runs/b_v2_resnet50/20261201_135846/best.pth"),
    ("efficientnet_v2_s", ROOT / "runs/onnx/efficientnet_v2_s.onnx", ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth"),
    ("vit_b_16",          ROOT / "runs/onnx/vit_b_16.onnx",          ROOT / "runs/b_v2_vit_b_16/20261201_142739/best.pth"),
]

r1_out = {"pcore_pinned": pcore_pinned}
for arch, onnx_p, pth_p in models_spec:
    pt_m = load_pt(arch, pth_p)
    ort_s = make_ort(onnx_p, intra=4, allow_spinning=True)
    in_n = ort_s.get_inputs()[0].name
    with torch.no_grad():
        res = bench_blocked_paired(lambda: pt_m(dummy_pt), lambda: ort_s.run(None, {in_n: dummy_np}))
    r1_out[f"isolated_{arch}"] = res
    print(f"  Isolated {arch:18s}: PT={res['pt_median']:6.2f} ms (IQR {res['pt_iqr']:5.2f}) | "
          f"ONNX={res['ort_median']:6.2f} ms (IQR {res['ort_iqr']:5.2f}) | Block speedup={res['block_speedup_median']}x {res['block_speedup_range']}")
    del pt_m, ort_s; gc.collect()

# ViT-B/16 QUInt8 in the exact same P-core regime
vit_q_p = ROOT / "runs/onnx/vit_b_16_int8.onnx"
if vit_q_p.exists():
    pt_v = load_pt("vit_b_16", models_spec[2][2])
    ort_vq = make_ort(vit_q_p, intra=4, allow_spinning=True)
    in_vq = ort_vq.get_inputs()[0].name
    with torch.no_grad():
        res_vq = bench_blocked_paired(lambda: pt_v(dummy_pt), lambda: ort_vq.run(None, {in_vq: dummy_np}))
    r1_out["isolated_vit_quint8"] = res_vq
    print(f"  Isolated ViT QUInt8       : PT={res_vq['pt_median']:6.2f} ms | QUInt8={res_vq['ort_median']:6.2f} ms (IQR {res_vq['ort_iqr']:5.2f}) | Speedup={res_vq['block_speedup_median']}x")
    del pt_v, ort_vq; gc.collect()

# 2-CNN Tier
pt_2 = [load_pt(a, p) for a, _, p in models_spec[:2]]
ort_2 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=True) for _, o, _ in models_spec[:2]]]
with torch.no_grad():
    res_2 = bench_blocked_paired(lambda: [m(dummy_pt) for m in pt_2], lambda: [s.run(None, {n: dummy_np}) for s, n in ort_2])
r1_out["tier_2cnn"] = res_2
print(f"  2-CNN Tier (Res+Eff)      : PT={res_2['pt_median']:6.2f} ms | ONNX={res_2['ort_median']:6.2f} ms (IQR {res_2['ort_iqr']:5.2f}) | Speedup={res_2['block_speedup_median']}x {res_2['block_speedup_range']}")
del pt_2, ort_2; gc.collect()

# 3-Model Ensemble: spin=1 vs spin=0 (drift-normalized against paired PyTorch!)
pt_3 = [load_pt(a, p) for a, _, p in models_spec]
ort_3_s1 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=True) for _, o, _ in models_spec]]
with torch.no_grad():
    res_3_s1 = bench_blocked_paired(lambda: [m(dummy_pt) for m in pt_3], lambda: [s.run(None, {n: dummy_np}) for s, n in ort_3_s1])
r1_out["tier_3model_spin1"] = res_3_s1
print(f"  3-Model (spin=1)          : PT={res_3_s1['pt_median']:6.2f} ms | ONNX={res_3_s1['ort_median']:6.2f} ms (IQR {res_3_s1['ort_iqr']:5.2f}) | Speedup={res_3_s1['block_speedup_median']}x {res_3_s1['block_speedup_range']}")
del ort_3_s1; gc.collect()

ort_3_s0 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=False) for _, o, _ in models_spec]]
with torch.no_grad():
    res_3_s0 = bench_blocked_paired(lambda: [m(dummy_pt) for m in pt_3], lambda: [s.run(None, {n: dummy_np}) for s, n in ort_3_s0])
r1_out["tier_3model_spin0"] = res_3_s0
norm_gain = (1.0 - (res_3_s0["ort_median"] / res_3_s0["pt_median"]) / (res_3_s1["ort_median"] / res_3_s1["pt_median"])) * 100.0
r1_out["drift_normalized_spin0_gain_pct"] = round(float(norm_gain), 1)
print(f"  3-Model (spin=0)          : PT={res_3_s0['pt_median']:6.2f} ms | ONNX={res_3_s0['ort_median']:6.2f} ms (IQR {res_3_s0['ort_iqr']:5.2f}) | Speedup={res_3_s0['block_speedup_median']}x {res_3_s0['block_speedup_range']}")
print(f"  Drift-normalized spin=0 gain (ONNX/PT ratio reduction): {norm_gain:.1f}%")

out_all = {
    "dual_unknown_test": {"rej": round(ut_rej.mean()*100, 2), "pass": round(ut_pass.mean()*100, 2), "confident": round(ut_conf.mean()*100, 2), "uncertain": round(ut_unc.mean()*100, 2)},
    "ece": {"fixed_15": [f_pt, f_raw_ci, f_deb_ci], "adaptive_15": [a_pt, a_raw_ci, a_deb_ci], "oracle8_unrecal": [ou_pt, ou_raw, ou_deb], "oracle8_recal": [round(T_post, 4), or_pt, or_raw, or_deb]},
    "stage1_lab": stage1_lab,
    "r1_latency": r1_out,
}
(ROOT / "results" / "revision_r2_audit.json").write_text(json.dumps(out_all, indent=2), encoding="utf-8")
print("\nSaved results/revision_r2_audit.json")
