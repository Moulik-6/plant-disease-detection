import json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.special import softmax, logsumexp
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
manifest = pd.read_csv(ROOT / "data" / "manifest_v2.csv", low_memory=False)
ens_dir = ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval"
df_ft = pd.read_csv(ens_dir / "predictions_field_test.csv")
df_fv = pd.read_csv(ens_dir / "predictions_field_val.csv")
df_op = pd.read_csv(ens_dir / "predictions_other_pool.csv")

with open(ROOT / "ml" / "checkpoints" / "classes.json", "r", encoding="utf-8") as f:
    cls_obj = json.load(f)
classes = cls_obj if isinstance(cls_obj, list) else (cls_obj.get("classes") or [cls_obj[str(i)] for i in range(len(cls_obj))])
crop_of_class = [c.split("___")[0] for c in classes]

# Load Regime B v2 logits & probs (eval + eval_tta)
run_dirs = {
    "res": ROOT / "runs" / "b_v2_resnet50" / "20261201_135846",
    "eff": ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239",
    "vit": ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739",
}
logits = {k: {s: np.load(d / "eval" / f"logits_{s}.npy") for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}
probs  = {k: {s: np.load(d / "eval" / f"probs_{s}.npy")  for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}
logits_tta = {k: {s: np.load(d / "eval_tta" / f"logits_{s}.npy") for s in ("field_test", "other_pool")} for k, d in run_dirs.items()}
probs_tta  = {k: {s: np.load(d / "eval_tta" / f"probs_{s}.npy")  for s in ("field_test", "other_pool")} for k, d in run_dirs.items()}

w = np.array([0.23103831256354718, 0.3035288108202008, 0.46543287661625204])
w = w / w.sum()
T = 0.8220114681818518
w2 = np.array([0.4797, 0.5203]); w2 = w2 / w2.sum()
T2 = 0.8557
T_ind = {"res": 0.904, "eff": 0.909, "vit": 0.891}

# Exact group-disjoint unknown_val (5,469) / unknown_test (5,501) split
g_op = df_op["group_id"].astype(str).values
ug = np.array(sorted(set(g_op)))
perm = np.random.default_rng(42).permutation(len(ug))
uval_g = set(ug[perm[:len(ug) // 2]])
mask_uval = np.isin(g_op, list(uval_g))
mask_utest = ~mask_uval
assert mask_uval.sum() == 5469 and mask_utest.sum() == 5501

def cal_simplex(p_dict, weights, temp, split_name):
    keys = ["res", "eff", "vit"] if len(weights) == 3 else ["res", "eff"]
    p_mix = sum(weights[i] * p_dict[keys[i]][split_name] for i in range(len(keys)))
    return softmax(np.log(np.clip(p_mix, 1e-12, 1.0)) / temp, axis=1)

p_raw_ft = w[0]*probs["res"]["field_test"] + w[1]*probs["eff"]["field_test"] + w[2]*probs["vit"]["field_test"]
p_cal_fv = cal_simplex(probs, w, T, "field_val")
p_cal_ft = cal_simplex(probs, w, T, "field_test")
p_cal_op = cal_simplex(probs, w, T, "other_pool")
p_cal_ft_2c = cal_simplex(probs, w2, T2, "field_test")
p_cal_ft_eff = softmax(logits["eff"]["field_test"] / T_ind["eff"], axis=1)
p_cal_ft_tta = cal_simplex(probs_tta, w, T, "field_test")
p_cal_op_tta = cal_simplex(probs_tta, w, T, "other_pool")

y_ft_idx = df_ft["true_idx"].values
pred_cal_idx = np.argmax(p_cal_ft, axis=1)
ft_correct = (pred_cal_idx == y_ft_idx)

def fpr95(y_true, sc):
    thr = np.quantile(sc[y_true == 1], 0.05)
    return float(np.mean(sc[y_true == 0] >= thr))

def youden_val_test(id_val, ood_val, id_tst, ood_tst):
    yv = np.concatenate([np.ones(len(id_val)), np.zeros(len(ood_val))])
    sv = np.concatenate([id_val, ood_val])
    qs = np.unique(np.quantile(sv, np.linspace(0.01, 0.99, 400)))
    best_j, best_t = -2.0, qs[0]
    for q in qs:
        tpr = np.mean(id_val >= q)
        tnr = np.mean(ood_val < q)
        if tpr + tnr - 1.0 > best_j:
            best_j, best_t = tpr + tnr - 1.0, q
    return float(np.mean(id_tst >= best_t) + np.mean(ood_tst < best_t) - 1.0)

def cluster_ci(y_true, sc, groups, fn, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    g2i = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([g2i[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if len(np.unique(y_true[idx])) < 2: continue
        vals.append(fn(y_true[idx], sc[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

# ==============================================================================
# 1. M1: EXACT MANIFEST GROUPING STATS
# ==============================================================================
print("=== [1/6] M1: MANIFEST GROUPING BREAKDOWN ===")
m1_stats = {}
for src_grp, sub in [
    ("plantvillage", manifest[manifest["source"] == "plantvillage"]),
    ("field_mapped", manifest[manifest["split"].isin(["field_train", "field_val", "field_test"])]),
    ("other_pool",   manifest[manifest["split"] == "other_pool"]),
    ("all",          manifest),
]:
    n_img = len(sub)
    n_grp = sub["group_id"].nunique()
    m1_stats[src_grp] = {"images": int(n_img), "clusters": int(n_grp), "merged_rows": int(n_img - n_grp)}
    print(f"  {src_grp:14s}: {n_img:6d} imgs -> {n_grp:6d} clusters ({n_img - n_grp:4d} merged)")

# ==============================================================================
# 2. M2: CHECK FOR FIELD IMAGES ON DISK & RUN STAGES 1-2 GATES IF PRESENT
# ==============================================================================
print("\n=== [2/6] M2: STAGES 1-2 PRE-INFERENCE GATE AUDIT ===")
import app.quality_gate as qg
import app.plant_gate as pg

path_to_cache = dict(zip(manifest["path"], manifest["cache_path"]))
sample_p = df_ft["path"].iloc[0]
sample_c = str(path_to_cache.get(sample_p, ""))

# Search likely roots for sample image
img_root_map = {}
search_roots = [ROOT, ROOT / "data", ROOT.parent, Path("C:/Major Project")]
for p_rel in [sample_c, sample_p]:
    if not p_rel or p_rel == "nan": continue
    for sr in search_roots:
        if (sr / p_rel).exists():
            img_root_map["found"] = sr
            break
    if img_root_map: break

# Also check if any folder named 'plantdoc' or 'plantwild' exists under ROOT.parent
if not img_root_map:
    for sr in [ROOT, ROOT / "data", ROOT.parent]:
        if sr.exists():
            for child in sr.rglob("plantdoc"):
                if child.is_dir():
                    print("  Found plantdoc folder at:", child)
                    img_root_map["plantdoc_dir"] = child
                    break
            for child in sr.rglob("plantwild"):
                if child.is_dir():
                    print("  Found plantwild folder at:", child)
                    img_root_map["plantwild_dir"] = child
                    break

m2_out = {"status": "field_images_not_found_locally"}
if img_root_map:
    def resolve_field_img(p_str):
        c_str = str(path_to_cache.get(p_str, ""))
        if "found" in img_root_map:
            for cand in [img_root_map["found"] / c_str, img_root_map["found"] / p_str]:
                if cand.is_file(): return cand
        if "plantdoc_dir" in img_root_map and (img_root_map["plantdoc_dir"] / p_str).is_file():
            return img_root_map["plantdoc_dir"] / p_str
        if "plantwild_dir" in img_root_map and (img_root_map["plantwild_dir"] / p_str).is_file():
            return img_root_map["plantwild_dir"] / p_str
        return None

    if resolve_field_img(sample_p) is not None:
        def run_gates(paths):
            out_r = []
            for ps in paths:
                fp = resolve_field_img(ps)
                if fp is None:
                    out_r.append((None, "missing"))
                    continue
                with Image.open(fp) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    qr = qg.check_image_quality(rgb)
                    if not qr.passed:
                        out_r.append((False, f"quality:{qr.reason}"))
                        continue
                    pr = pg.check_is_plant(rgb)
                    if not pr.is_plant:
                        out_r.append((False, f"plant:{pr.reason}"))
                        continue
                    out_r.append((True, "pass"))
            return out_r

        t0 = time.perf_counter()
        ft_g = run_gates(df_ft["path"].tolist())
        ut_g = run_gates(df_op.loc[mask_utest, "path"].tolist())
        ft_pass = np.array([r[0] is True for r in ft_g])
        ut_pass = np.array([r[0] is True for r in ut_g])
        z_ft = w[0]*logits["res"]["field_test"] + w[1]*logits["eff"]["field_test"] + w[2]*logits["vit"]["field_test"]
        z_op = w[0]*logits["res"]["other_pool"] + w[1]*logits["eff"]["other_pool"] + w[2]*logits["vit"]["other_pool"]
        en_ft = T * logsumexp(z_ft / T, axis=1)
        en_ut = T * logsumexp(z_op[mask_utest] / T, axis=1)
        ft_dual = (p_cal_ft.max(axis=1) >= 0.4325) & (en_ft >= 4.0256)
        ut_dual_rej = (p_cal_op[mask_utest].max(axis=1) < 0.4325) | (en_ut < 4.0256)
        m2_out = {
            "status": "completed",
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "field_test_pass": int(ft_pass.sum()), "field_test_total": int(len(ft_pass)),
            "field_test_false_reject_pct": round((~ft_pass).mean()*100, 2),
            "field_test_reasons": pd.Series([r[1] for r in ft_g]).value_counts().to_dict(),
            "field_test_gate_accepted_top1": round(ft_correct[ft_pass].mean()*100, 2),
            "field_test_e2e_top1": round((ft_correct & ft_pass).mean()*100, 2),
            "field_test_5stage_cov": round((ft_pass & ft_dual).mean()*100, 2),
            "field_test_5stage_acc": round(ft_correct[ft_pass & ft_dual].mean()*100, 2),
            "unknown_test_pass": int(ut_pass.sum()), "unknown_test_total": int(len(ut_pass)),
            "unknown_test_pre_reject_pct": round((~ut_pass).mean()*100, 2),
            "unknown_test_reasons": pd.Series([r[1] for r in ut_g]).value_counts().to_dict(),
            "unknown_test_5stage_rej": round(((~ut_pass) | ut_dual_rej).mean()*100, 2),
        }
        print("  M2 completed:", json.dumps(m2_out, indent=2))
    else:
        print("  Field image files not found on disk (only data/plantvillage_dataset exists locally).")
else:
    print("  Field image files not found on disk (only data/plantvillage_dataset exists locally).")

# ==============================================================================
# 3. M5 & CONSTRUCTIVE #2: ENERGY FUSION ABLATION & SINGLE-MODEL OOD
# ==============================================================================
print("\n=== [3/6] M5 & CONSTRUCTIVE #2: ENERGY FUSION ABLATION (VAL -> SINGLE TEST PASS) ===")
mu = {k: logits[k]["field_val"].mean(axis=0, keepdims=True) for k in ("res", "eff", "vit")}
sd = {k: logits[k]["field_val"].std(axis=0, keepdims=True) + 1e-8 for k in ("res", "eff", "vit")}

def energy_variants(split_name, idx=None):
    zr = logits["res"][split_name] if idx is None else logits["res"]["other_pool"][idx]
    ze = logits["eff"][split_name] if idx is None else logits["eff"]["other_pool"][idx]
    zv = logits["vit"][split_name] if idx is None else logits["vit"]["other_pool"][idx]
    z_wtd = w[0]*zr + w[1]*ze + w[2]*zv
    z_eq  = (zr + ze + zv) / 3.0
    z_tcal = w[0]*(zr/T_ind["res"]) + w[1]*(ze/T_ind["eff"]) + w[2]*(zv/T_ind["vit"])
    z_std = w[0]*(zr - mu["res"])/sd["res"] + w[1]*(ze - mu["eff"])/sd["eff"] + w[2]*(zv - mu["vit"])/sd["vit"]
    z_2c  = w2[0]*zr + w2[1]*ze
    return {
        "1_Weighted_Raw_Logits_w":     T * logsumexp(z_wtd / T, axis=1),
        "2_Equal_Weight_Raw_Logits":   T * logsumexp(z_eq / T, axis=1),
        "3_TempNorm_Weighted_Logits":  T * logsumexp(z_tcal / T, axis=1),
        "4_PerModel_Weighted_Energy":  (
            w[0]*T_ind["res"]*logsumexp(zr/T_ind["res"], axis=1)
            + w[1]*T_ind["eff"]*logsumexp(ze/T_ind["eff"], axis=1)
            + w[2]*T_ind["vit"]*logsumexp(zv/T_ind["vit"], axis=1)
        ),
        "5_ValZScore_Weighted_Logits": T * logsumexp(z_std / T, axis=1),
        "6_2CNN_Weighted_Energy":      T2 * logsumexp(z_2c / T2, axis=1),
        "7_EffNetV2S_Single_Energy":   T_ind["eff"] * logsumexp(ze / T_ind["eff"], axis=1),
        "8_EffNetV2S_Single_MSP":      softmax(ze / T_ind["eff"], axis=1).max(axis=1),
        "9_ResNet50_Single_Energy":    T_ind["res"] * logsumexp(zr / T_ind["res"], axis=1),
        "10_ViTB16_Single_Energy":     T_ind["vit"] * logsumexp(zv / T_ind["vit"], axis=1),
    }

v_id, v_ood = energy_variants("field_val"), energy_variants("other_pool", mask_uval)
y_v = np.concatenate([np.ones(len(df_fv)), np.zeros(mask_uval.sum())])
print("Validation (field_val vs unknown_val, N=5,469):")
m5_val = {}
for k in v_id:
    sc = np.concatenate([v_id[k], v_ood[k]])
    au, fp = roc_auc_score(y_v, sc), fpr95(y_v, sc)
    m5_val[k] = {"auroc": round(au, 4), "fpr95": round(fp*100, 2)}
    print(f"  {k:30s}: AUROC={au:.4f} | FPR@95={fp*100:.2f}%")

t_id, t_ood = energy_variants("field_test"), energy_variants("other_pool", mask_utest)
y_t = np.concatenate([np.ones(len(df_ft)), np.zeros(mask_utest.sum())])
g_t = np.concatenate([df_ft["group_id"].astype(str).values, df_op.loc[mask_utest, "group_id"].astype(str).values])
print("Held-Out Test (field_test vs unknown_test, N=5,501, single pass):")
m5_test = {}
for k in t_id:
    sc = np.concatenate([t_id[k], t_ood[k]])
    au, fp = roc_auc_score(y_t, sc), fpr95(y_t, sc)
    lo, hi = cluster_ci(y_t, sc, g_t, roc_auc_score)
    j_val = youden_val_test(v_id[k], v_ood[k], t_id[k], t_ood[k])
    m5_test[k] = {"auroc": round(au, 4), "ci": [round(lo, 4), round(hi, 4)], "fpr95": round(fp*100, 2), "youden_j": round(j_val, 3)}
    print(f"  {k:30s}: AUROC={au:.4f} [{lo:.4f}, {hi:.4f}] | FPR@95={fp*100:.2f}% | J={j_val:.3f}")

# ==============================================================================
# 4. M6 (PART A): ALL 8 ZERO-EXTRA-PASS SCORERS + 2x TTA ON STRICT unknown_test
# ==============================================================================
print("\n=== [4/6] M6 (PART A): STRICT unknown_test (N=5,501) LOGIT SCORERS & 2x TTA ===")
def neg_jsd(p_list, weights):
    p_bar = sum(weights[i] * p_list[i] for i in range(len(weights)))
    h_bar = -np.sum(p_bar * np.log(np.clip(p_bar, 1e-12, 1.0)), axis=1)
    h_sum = sum(weights[i] * (-np.sum(p_list[i] * np.log(np.clip(p_list[i], 1e-12, 1.0)), axis=1)) for i in range(len(weights)))
    return -(h_bar - h_sum)

def zero_pass_scores(split_name, idx=None):
    zr = logits["res"][split_name] if idx is None else logits["res"]["other_pool"][idx]
    ze = logits["eff"][split_name] if idx is None else logits["eff"]["other_pool"][idx]
    zv = logits["vit"][split_name] if idx is None else logits["vit"]["other_pool"][idx]
    pr = probs["res"][split_name]  if idx is None else probs["res"]["other_pool"][idx]
    pe = probs["eff"][split_name]  if idx is None else probs["eff"]["other_pool"][idx]
    pv = probs["vit"][split_name]  if idx is None else probs["vit"]["other_pool"][idx]
    pc = p_cal_fv if split_name == "field_val" else (p_cal_ft if split_name == "field_test" else p_cal_op[idx])

    zw = w[0]*zr + w[1]*ze + w[2]*zv
    msp = pc.max(axis=1)
    njsd = neg_jsd([pr, pe, pv], w)
    nent = np.sum(pc * np.log(np.clip(pc, 1e-12, 1.0)), axis=1)
    ml_sum = zw.max(axis=1)
    ml_wtd = w[0]*zr.max(axis=1) + w[1]*ze.max(axis=1) + w[2]*zv.max(axis=1)
    en = T * logsumexp(zw / T, axis=1)
    return {"MSP": msp, "NegJSD": njsd, "NegEntropy": nent, "MaxLogit_Sum": ml_sum, "MaxLogit_MaxWtd": ml_wtd, "Energy": en}

zpv_id, zpv_ood = zero_pass_scores("field_val"), zero_pass_scores("other_pool", mask_uval)
zpt_id, zpt_ood = zero_pass_scores("field_test"), zero_pass_scores("other_pool", mask_utest)

# Add z-score combos fitted strictly on field_val
for combo_name, k1, k2 in [("zMSP+zNegJSD", "MSP", "NegJSD"), ("zEnergy+zNegJSD", "Energy", "NegJSD")]:
    m1, s1 = zpv_id[k1].mean(), zpv_id[k1].std() + 1e-8
    m2, s2 = zpv_id[k2].mean(), zpv_id[k2].std() + 1e-8
    zpv_id[combo_name]  = (zpv_id[k1]-m1)/s1  + (zpv_id[k2]-m2)/s2
    zpv_ood[combo_name] = (zpv_ood[k1]-m1)/s1 + (zpv_ood[k2]-m2)/s2
    zpt_id[combo_name]  = (zpt_id[k1]-m1)/s1  + (zpt_id[k2]-m2)/s2
    zpt_ood[combo_name] = (zpt_ood[k1]-m1)/s1 + (zpt_ood[k2]-m2)/s2

m6_logit = {}
for name in ["MSP", "NegJSD", "zMSP+zNegJSD", "NegEntropy", "MaxLogit_Sum", "zEnergy+zNegJSD", "MaxLogit_MaxWtd", "Energy"]:
    sc = np.concatenate([zpt_id[name], zpt_ood[name]])
    au = roc_auc_score(y_t, sc)
    ap = average_precision_score(1 - y_t, -sc)
    fp = fpr95(y_t, sc)
    jv = youden_val_test(zpv_id[name], zpv_ood[name], zpt_id[name], zpt_ood[name])
    m6_logit[name] = {"auroc": round(au, 4), "aupr": round(ap, 4), "fpr95": round(fp*100, 2), "j": round(jv, 3)}
    print(f"  {name:18s}: AUROC={au:.4f} | AUPR={ap:.4f} | FPR@95={fp*100:.2f}% | J={jv:.3f}")

# 2x TTA strictly on unknown_test
zw_tta_ft = w[0]*logits_tta["res"]["field_test"] + w[1]*logits_tta["eff"]["field_test"] + w[2]*logits_tta["vit"]["field_test"]
zw_tta_ut = w[0]*logits_tta["res"]["other_pool"][mask_utest] + w[1]*logits_tta["eff"]["other_pool"][mask_utest] + w[2]*logits_tta["vit"]["other_pool"][mask_utest]
tta_msp_sc = np.concatenate([p_cal_ft_tta.max(axis=1), p_cal_op_tta[mask_utest].max(axis=1)])
tta_en_sc  = np.concatenate([T*logsumexp(zw_tta_ft/T, axis=1), T*logsumexp(zw_tta_ut/T, axis=1)])
m6_logit["TTA_2x_MSP"]    = {"auroc": round(roc_auc_score(y_t, tta_msp_sc), 4), "fpr95": round(fpr95(y_t, tta_msp_sc)*100, 2)}
m6_logit["TTA_2x_Energy"] = {"auroc": round(roc_auc_score(y_t, tta_en_sc), 4),  "fpr95": round(fpr95(y_t, tta_en_sc)*100, 2)}
print(f"  TTA 2x MSP        : AUROC={m6_logit['TTA_2x_MSP']['auroc']:.4f} | FPR@95={m6_logit['TTA_2x_MSP']['fpr95']:.2f}%")
print(f"  TTA 2x Energy     : AUROC={m6_logit['TTA_2x_Energy']['auroc']:.4f} | FPR@95={m6_logit['TTA_2x_Energy']['fpr95']:.2f}%")

# ==============================================================================
# 5. MINOR: ECE 95% CLUSTER-BOOTSTRAP CIs
# ==============================================================================
print("\n=== [5/6] ECE 95% CLUSTER-BOOTSTRAP CIs (field_test, 15 bins) ===")
def compute_ece(y_bin, p_arr, n_bins=15):
    conf = p_arr.max(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (conf > bins[b]) & (conf <= bins[b+1]) if b > 0 else (conf >= bins[b]) & (conf <= bins[b+1])
        if m.any():
            ece += (m.sum() / len(conf)) * abs(y_bin[m].mean() - conf[m].mean())
    return float(ece)

crop_arr = np.array([c.split("___")[0] for c in df_ft["true_label"]])
p_oracle = np.zeros_like(p_cal_ft)
for i in range(len(df_ft)):
    m = np.array([1.0 if crop_of_class[j] == crop_arr[i] else 0.0 for j in range(38)])
    q = p_cal_ft[i] * m
    p_oracle[i] = q / q.sum()
oracle_correct = (np.argmax(p_oracle, axis=1) == y_ft_idx)
multi8 = {c for c in set(crop_arr) if df_ft.loc[crop_arr == c, "true_label"].nunique() > 1}
m8 = np.isin(crop_arr, list(multi8))

ft_g = df_ft["group_id"].astype(str).values
ug_ft = np.unique(ft_g)
g2i_ft = {g: np.where(ft_g == g)[0] for g in ug_ft}
rng_e = np.random.default_rng(42)

ece_targets = {
    "Raw_3Model":        (ft_correct.astype(float), p_raw_ft, None),
    "Cal_3Model_Auto":   (ft_correct.astype(float), p_cal_ft, None),
    "Cal_2CNN_Auto":     ((np.argmax(p_cal_ft_2c, axis=1) == y_ft_idx).astype(float), p_cal_ft_2c, None),
    "Cal_EffNetV2S":     ((np.argmax(p_cal_ft_eff, axis=1) == y_ft_idx).astype(float), p_cal_ft_eff, None),
    "Cal_Oracle_8Multi": (oracle_correct.astype(float), p_oracle, m8),
}
ece_out = {}
boot_idx_list = [np.concatenate([g2i_ft[g] for g in rng_e.choice(ug_ft, len(ug_ft), replace=True)]) for _ in range(1000)]
for name, (yb, pa, mask_sub) in ece_targets.items():
    pt = compute_ece(yb if mask_sub is None else yb[mask_sub], pa if mask_sub is None else pa[mask_sub])
    bvals = []
    for idx in boot_idx_list:
        ix = idx if mask_sub is None else idx[mask_sub[idx]]
        if len(ix): bvals.append(compute_ece(yb[ix], pa[ix]))
    lo, hi = float(np.percentile(bvals, 2.5)), float(np.percentile(bvals, 97.5))
    ece_out[name] = [round(pt, 4), round(lo, 4), round(hi, 4)]
    print(f"  {name:20s}: ECE={pt:.4f} (95% CI [{lo:.4f}, {hi:.4f}])")

# ==============================================================================
# 6. CONSTRUCTIVE #3: ALL-14 PER-CROP & WORST-CLASS TABLE (CALIBRATED)
# ==============================================================================
print("\n=== [6/6] CONSTRUCTIVE #3: ALL-14 PER-CROP & WORST-10 CLASSES ===")
pred_cal_labels = np.array([classes[i] for i in pred_cal_idx])
pred_crop_arr = np.array([c.split("___")[0] for c in pred_cal_labels])

crop_rows = []
for crop in sorted(set(crop_arr)):
    mc = (crop_arr == crop)
    n_tax = sum(1 for cc in crop_of_class if cc == crop)
    n_ft = df_ft.loc[mc, "true_label"].nunique()
    acc_a = ft_correct[mc].mean() * 100
    acc_o = oracle_correct[mc].mean() * 100
    xcrop = int(((~ft_correct[mc]) & (pred_crop_arr[mc] != crop)).sum())
    crop_rows.append({"crop": crop, "n": int(mc.sum()), "tax_cls": n_tax, "ft_cls": int(n_ft),
                      "auto_top1": round(acc_a, 2), "xcrop_err": xcrop, "oracle_top1": round(acc_o, 2)})
    print(f"  {crop:14s} | N={mc.sum():3d} | Tax={n_tax} (FT={n_ft}) | Auto={acc_a:5.2f}% | X-Crop={xcrop:2d} | Oracle={acc_o:6.2f}%")

cls_rows = []
for cls_name in sorted(df_ft["true_label"].unique()):
    m_c = (df_ft["true_label"].values == cls_name)
    cls_rows.append({"class": cls_name, "n": int(m_c.sum()), "top1": round(ft_correct[m_c].mean()*100, 2), "err": int((~ft_correct[m_c]).sum())})
print("\nBottom-10 Field Classes:")
for r in sorted(cls_rows, key=lambda x: x["top1"])[:10]:
    print(f"  {r['class']:42s} | N={r['n']:2d} | Top-1={r['top1']:5.2f}% | Errors={r['err']:2d}")

# Print feature-scorer block from evaluate_ood_ablation.py so Part 2 matches it 100%
print("\n--- scripts/evaluate_ood_ablation.py feature-scorer lines ---")
eo_lines = (ROOT / "scripts" / "evaluate_ood_ablation.py").read_text(encoding="utf-8", errors="ignore").splitlines()
for i, l in enumerate(eo_lines, 1):
    if any(k in l for k in ["fit_vim_parameters", "fit_rmd_parameters", "compute_cosine_knn_scores", "compute_react_logits"]):
        if not l.startswith("def "):
            for j in range(max(0, i - 3), min(len(eo_lines), i + 6)):
                print(f"  L{j+1}: {eo_lines[j]}")
            print("  ---")

out = {
    "m1_manifest": m1_stats, "m2_gates": m2_out,
    "m5_val": m5_val, "m5_test": m5_test,
    "m6_logit_unknown_test": m6_logit,
    "ece_ci": ece_out, "per_crop": crop_rows, "all_classes": cls_rows,
}
(ROOT / "results" / "revision_v15_part1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\nSaved results/revision_v15_part1.json")
