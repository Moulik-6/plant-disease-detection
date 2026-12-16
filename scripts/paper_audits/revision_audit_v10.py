import glob, json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, roc_curve
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

print("========== M2: MANIFEST V2 PROVENANCE & DEDUP REPORT ==========")
for pat in ["data/*manifest*report*", "data/*dedup*", "results/**/*manifest*", "results/**/*dedup*", "ml/**/*manifest*.py"]:
    for p in sorted(ROOT.glob(pat)):
        print("  Found:", p)
        if p.suffix in (".json", ".txt", ".md") and p.stat().st_size < 50000:
            print(p.read_text(encoding="utf-8", errors="ignore")[:2000])
        elif p.suffix == ".py":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for idx, line in enumerate(txt.splitlines(), 1):
                if any(k in line.lower() for k in ["pv_dup", "other_pool", "plantwild", "phash", "hamming", "11488", "2548", "8940"]):
                    if len(line.strip()) < 130:
                        print(f"    {p}:{idx}: {line.strip()}")

ood_json = json.loads((ROOT / "results/stage3/ood_ablation_report.json").read_text(encoding="utf-8"))
uc_cfg = yaml.safe_load((ROOT / "ml/configs/labels/unified_classes.yaml").read_text(encoding="utf-8"))
all_classes = uc_cfg.get("classes", uc_cfg.get("unified_classes", list(uc_cfg.values()))) if isinstance(uc_cfg, dict) else list(uc_cfg)
crops = [c.split("___")[0] for c in all_classes]
crop_class_counts = pd.Series(crops).value_counts().to_dict()

RUN_RES = ROOT / "runs/b_v2_resnet50/20261201_135846/eval"
RUN_EFF = ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/eval"
RUN_VIT = ROOT / "runs/b_v2_vit_b_16/20261201_142739/eval"
RUN_ENS = ROOT / "results/stage3/b_v2_ensemble/eval"

df_ft = pd.read_csv(RUN_ENS / "predictions_field_test.csv")
df_op = pd.read_csv(RUN_ENS / "predictions_other_pool.csv")
y_ft = df_ft["true_idx"].to_numpy(dtype=int)
grp_ft = df_ft["group_id"].astype(str).to_numpy()

p_res_ft = np.load(RUN_RES / "probs_field_test.npy")
p_eff_ft = np.load(RUN_EFF / "probs_field_test.npy")
p_vit_ft = np.load(RUN_VIT / "probs_field_test.npy")
z_res_ft = np.load(RUN_RES / "logits_field_test.npy")
z_eff_ft = np.load(RUN_EFF / "logits_field_test.npy")
z_vit_ft = np.load(RUN_VIT / "logits_field_test.npy")

p_res_op = np.load(RUN_RES / "probs_other_pool.npy")
p_eff_op = np.load(RUN_EFF / "probs_other_pool.npy")
p_vit_op = np.load(RUN_VIT / "probs_other_pool.npy")
z_res_op = np.load(RUN_RES / "logits_other_pool.npy")
z_eff_op = np.load(RUN_EFF / "logits_other_pool.npy")
z_vit_op = np.load(RUN_VIT / "logits_other_pool.npy")

w = ood_json.get("config", {}).get("weights", [0.23103831256354718, 0.3035288108202008, 0.46543287661625204])
T = float(ood_json.get("config", {}).get("temperature", 0.8220114681818518))

p_raw_ft = np.clip(w[0]*p_res_ft + w[1]*p_eff_ft + w[2]*p_vit_ft, 1e-12, 1.0)
p_cal_ft = softmax(np.log(p_raw_ft) / T, axis=1)
p_cal_op = softmax(np.log(np.clip(w[0]*p_res_op + w[1]*p_eff_op + w[2]*p_vit_op, 1e-12, 1.0)) / T, axis=1)

def cluster_boot_ci(fn, groups, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    g2idx = {g: np.where(groups == g)[0] for g in uniq}
    vals = [fn(np.concatenate([g2idx[g] for g in rng.choice(uniq, len(uniq), replace=True)])) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def calc_ece(probs, y, n_bins=15):
    conf = probs.max(1)
    acc = (probs.argmax(1) == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i+1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i+1])
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)

def calc_brier(probs, y):
    oh = np.zeros_like(probs)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))

print("\n========== m3 & m4: UNCALIBRATED ECE & BRIER VERIFICATION ==========")
print(f"  EffNetV2-S raw ECE: {calc_ece(p_eff_ft, y_ft):.4f}")
print(f"  ViT-B/16   raw ECE: {calc_ece(p_vit_ft, y_ft):.4f}")
print(f"  ResNet-50  raw ECE: {calc_ece(p_res_ft, y_ft):.4f}")
print(f"  Ens-3 raw ECE: {calc_ece(p_raw_ft, y_ft):.4f} | cal ECE: {calc_ece(p_cal_ft, y_ft):.4f}")
print(f"  Ens-3 raw Brier: {calc_brier(p_raw_ft, y_ft):.4f} | cal Brier: {calc_brier(p_cal_ft, y_ft):.4f}")

print("\n========== M1: CROP-CONDITIONED STRATIFICATION (MULTI-DISEASE vs SINGLE-CLASS) ==========")
pred_auto = p_cal_ft.argmax(axis=1)
pred_crop = np.zeros_like(pred_auto)
true_crops = np.array([crops[i] for i in y_ft])
pred_crops = np.array([crops[i] for i in pred_auto])
for i in range(len(y_ft)):
    valid = [j for j, cr in enumerate(crops) if cr == true_crops[i]]
    pred_crop[i] = valid[int(np.argmax(p_cal_ft[i, valid]))]

single_tax_crops = {cr for cr, cnt in crop_class_counts.items() if cnt == 1}
ft_crop_cls_counts = pd.Series(y_ft).groupby(true_crops).nunique().to_dict()
single_ft_crops = {cr for cr, cnt in ft_crop_cls_counts.items() if cnt == 1}

subsets = [
    ("All 14 crops", np.ones(len(y_ft), dtype=bool)),
    ("Multi-disease taxonomy (9 crops, >=2 cls in 38)", np.array([cr not in single_tax_crops for cr in true_crops])),
    ("Multi-disease in field_test (8 crops, >=2 cls in ft)", np.array([cr not in single_ft_crops for cr in true_crops])),
    ("Single-class taxonomy (5 crops)", np.array([cr in single_tax_crops for cr in true_crops])),
    ("Single-class in field_test (6 crops, incl. Peach)", np.array([cr in single_ft_crops for cr in true_crops])),
]

for name, mask in subsets:
    y_s, pa_s, pc_s, g_s = y_ft[mask], pred_auto[mask], pred_crop[mask], grp_ft[mask]
    tc_s, pcr_s = true_crops[mask], pred_crops[mask]
    ca, cb = (pc_s == y_s), (pa_s == y_s)
    xcrop = int((pcr_s != tc_s).sum())
    rec, lost = int((ca & ~cb).sum()), int((~ca & cb).sum())
    pval = float(binomtest(rec, rec + lost, 0.5).pvalue) if (rec + lost) > 0 else 1.0
    lo_a, hi_a = cluster_boot_ci(lambda idx: cb[idx].mean()*100.0, g_s)
    lo_c, hi_c = cluster_boot_ci(lambda idx: ca[idx].mean()*100.0, g_s)
    lo_d, hi_d = cluster_boot_ci(lambda idx: (ca[idx].mean() - cb[idx].mean())*100.0, g_s)
    pres = np.unique(y_s)
    f1_a = f1_score(y_s, pa_s, labels=pres, average="macro")
    f1_c = f1_score(y_s, pc_s, labels=pres, average="macro")
    print(f"  [{name}] N={mask.sum()}, cls={len(pres)}")
    print(f"    Auto Top-1: {cb.mean()*100:.2f}% [{lo_a:.2f}, {hi_a:.2f}] | Macro-F1={f1_a:.4f} | Err={int((~cb).sum())} (X-Crop={xcrop})")
    print(f"    Crop Top-1: {ca.mean()*100:.2f}% [{lo_c:.2f}, {hi_c:.2f}] | Macro-F1={f1_c:.4f} | Err={int((~ca).sum())}")
    print(f"    Delta: {(ca.mean()-cb.mean())*100:+.2f} pp [{lo_d:+.2f}, {hi_d:+.2f}], Recov={rec}/{xcrop} ({rec/max(1,xcrop)*100:.1f}%), McNemar p={pval:.4g}")

print("\n========== M3: 1,000-DRAW GROUP_ID CLUSTER BOOTSTRAP FOR OOD ON unknown_test ==========")
from ml.analysis.calibrate import split_other_pool_by_group
_, _, _, u_test_meta = split_other_pool_by_group(p_cal_op, df_op.to_dict("records"))
test_groups = set(str(r.get("group_id", "") or r.get("path", "")) for r in u_test_meta)
is_utest = df_op["group_id"].astype(str).isin(test_groups).to_numpy()
grp_ut = df_op.loc[is_utest, "group_id"].astype(str).to_numpy()
print(f"  ID: {len(grp_ft)} rows ({len(np.unique(grp_ft))} clusters) | unknown_test: {len(grp_ut)} rows ({len(np.unique(grp_ut))} clusters)")

z_w_ft = w[0]*z_res_ft + w[1]*z_eff_ft + w[2]*z_vit_ft
z_w_op = w[0]*z_res_op + w[1]*z_eff_op + w[2]*z_vit_op
eng_id, eng_ut = T * logsumexp(z_w_ft / T, axis=1), T * logsumexp(z_w_op[is_utest] / T, axis=1)
msp_id, msp_ut = p_cal_ft.max(1), p_cal_op[is_utest].max(1)

w2, T2 = [0.4797, 0.5203], 0.8557
e2_id = T2 * logsumexp((w2[0]*z_res_ft + w2[1]*z_eff_ft) / T2, axis=1)
e2_ut = T2 * logsumexp((w2[0]*z_res_op[is_utest] + w2[1]*z_eff_op[is_utest]) / T2, axis=1)

def ood_pair_cluster_boot(name, a_id, a_oo, b_id, b_oo, g_id, g_oo, n_boot=1000, seed=42):
    def calc(si, so):
        y = np.concatenate([np.ones(len(si)), np.zeros(len(so))])
        s = np.concatenate([si, so])
        au = roc_auc_score(y, s)
        fp, tp, _ = roc_curve(y, s)
        f95 = fp[min(np.searchsorted(tp, 0.95), len(fp) - 1)] * 100.0
        return au, f95
    au_a, f_a = calc(a_id, a_oo)
    au_b, f_b = calc(b_id, b_oo)
    rng = np.random.default_rng(seed)
    u_id = np.unique(g_id); g2id = {g: np.where(g_id == g)[0] for g in u_id}
    u_oo = np.unique(g_oo); g2oo = {g: np.where(g_oo == g)[0] for g in u_oo}
    d_au, d_f95 = [], []
    for _ in range(n_boot):
        ii = np.concatenate([g2id[g] for g in rng.choice(u_id, len(u_id), replace=True)])
        io = np.concatenate([g2oo[g] for g in rng.choice(u_oo, len(u_oo), replace=True)])
        aa, fa = calc(a_id[ii], a_oo[io])
        ab, fb = calc(b_id[ii], b_oo[io])
        d_au.append(aa - ab)
        d_f95.append(fa - fb)
    print(f"  {name}:")
    print(f"    Point A: AUROC={au_a:.4f}, FPR95={f_a:.2f}% | Point B: AUROC={au_b:.4f}, FPR95={f_b:.2f}%")
    print(f"    Obs dAUROC={au_a - au_b:+.4f} (1000-cluster 95% CI [{np.percentile(d_au,2.5):+.4f}, {np.percentile(d_au,97.5):+.4f}])")
    print(f"    Obs dFPR95={f_a - f_b:+.2f} pp (1000-cluster 95% CI [{np.percentile(d_f95,2.5):+.2f}, {np.percentile(d_f95,97.5):+.2f}])")

ood_pair_cluster_boot("Ens-3 Energy vs Ens-3 MSP (unknown_test)", eng_id, eng_ut, msp_id, msp_ut, grp_ft, grp_ut)
ood_pair_cluster_boot("Ens-3 Energy vs CNN-2 Energy (unknown_test)", eng_id, eng_ut, e2_id, e2_ut, grp_ft, grp_ut)

print("\n========== M6: PAIRED EXACT MCNEMAR TESTS ON ABLATIONS ==========")
def mcnemar_pair(name_a, pa, name_b, pb):
    ca, cb = (pa == y_ft), (pb == y_ft)
    b_cnt, c_cnt = int((ca & ~cb).sum()), int((~ca & cb).sum())
    pval = float(binomtest(b_cnt, b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0
    lo, hi = cluster_boot_ci(lambda idx: (ca[idx].mean() - cb[idx].mean())*100.0, grp_ft)
    print(f"  {name_a} vs {name_b}: delta={(ca.mean()-cb.mean())*100:+.2f} pp [{lo:+.2f}, {hi:+.2f}], A-only={b_cnt}, B-only={c_cnt}, McNemar p={pval:.4g}")

pred_eff = p_eff_ft.argmax(1)
for label, pat in [
    ("EffNetV2-S (No EMA/CutMix)", "runs/b_v2_ablation_no_ema_cutmix_efficientnet_v2_s/*/eval/probs_field_test.npy"),
    ("EffNetV2-S (No PhoneAug)",   "runs/b_v2_ablation_no_phone_efficientnet_v2_s/*/eval/probs_field_test.npy"),
    ("EfficientNet-B0 (Light)",    "runs/b_v2_light_efficientnet_b0/*/eval/probs_field_test.npy"),
]:
    matches = sorted(ROOT.glob(pat))
    if matches:
        p_ab = np.load(matches[-1])
        mcnemar_pair("EffNetV2-S (Full v2)", pred_eff, label, p_ab.argmax(1))
        mcnemar_pair("Ens-3 (Full v2)", pred_auto, label, p_ab.argmax(1))

print("\n========== M4: DIRECT MEASURED 2-CNN vs 3-MODEL ONNX SERVING LATENCY ==========")
onnx_files = sorted(ROOT.glob("runs/onnx/*.onnx")) + sorted(ROOT.glob("artifacts/**/*.onnx"))
print("  ONNX files found:", [str(x) for x in onnx_files])
try:
    import onnxruntime as ort
    res_onnx = next((x for x in onnx_files if "resnet50" in x.name.lower() and "int8" not in x.name.lower()), None)
    eff_onnx = next((x for x in onnx_files if "efficientnet_v2_s" in x.name.lower() and "int8" not in x.name.lower()), None)
    vit_onnx = next((x for x in onnx_files if "vit_b_16" in x.name.lower() and "int8" not in x.name.lower() and "quant" not in x.name.lower()), None)
    if res_onnx and eff_onnx:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        s_res = ort.InferenceSession(str(res_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        s_eff = ort.InferenceSession(str(eff_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        in_res, in_eff = s_res.get_inputs()[0].name, s_eff.get_inputs()[0].name
        dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)

        def run_2cnn(x):
            z1 = s_res.run(None, {in_res: x})[0]
            z2 = s_eff.run(None, {in_eff: x})[0]
            p1, p2 = softmax(z1, axis=1), softmax(z2, axis=1)
            z_w = 0.4797 * z1 + 0.5203 * z2
            _ = 0.8557 * logsumexp(z_w / 0.8557, axis=1)
            return softmax(np.log(np.clip(0.4797 * p1 + 0.5203 * p2, 1e-12, 1.0)) / 0.8557, axis=1)

        for _ in range(5):
            run_2cnn(dummy)
        t2 = []
        for _ in range(30):
            t0 = time.perf_counter()
            run_2cnn(dummy)
            t2.append((time.perf_counter() - t0) * 1000.0)
        print(f"  Measured 2-CNN ONNX serving (4 threads, 30 trials): median={np.median(t2):.2f} ms, p95={np.percentile(t2,95):.2f} ms, mean={np.mean(t2):.2f} ms")

        if vit_onnx:
            s_vit = ort.InferenceSession(str(vit_onnx), sess_options=so, providers=["CPUExecutionProvider"])
            in_vit = s_vit.get_inputs()[0].name
            def run_3ens(x):
                z1 = s_res.run(None, {in_res: x})[0]
                z2 = s_eff.run(None, {in_eff: x})[0]
                z3 = s_vit.run(None, {in_vit: x})[0]
                p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
                z_w = w[0]*z1 + w[1]*z2 + w[2]*z3
                _ = T * logsumexp(z_w / T, axis=1)
                return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0)) / T, axis=1)
            for _ in range(5):
                run_3ens(dummy)
            t3 = []
            for _ in range(30):
                t0 = time.perf_counter()
                run_3ens(dummy)
                t3.append((time.perf_counter() - t0) * 1000.0)
            print(f"  Measured 3-Model ONNX serving (same session, 30 trials): median={np.median(t3):.2f} ms, p95={np.percentile(t3,95):.2f} ms, ratio={np.median(t3)/np.median(t2):.2f}x")
except Exception as e:
    print("  ONNX timing error:", repr(e))
