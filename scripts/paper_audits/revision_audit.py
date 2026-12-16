import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, roc_curve
import yaml

ROOT = Path(__file__).resolve().parents[2]

print("========== M1: BASE CONFIG ==========")
for cand in [ROOT / "ml/configs/experiment/base.yaml", ROOT / "ml/configs/base.yaml"]:
    if cand.exists():
        print(f"--- {cand} ---")
        print(cand.read_text(encoding="utf-8"))

for p in sorted((ROOT / "ml").rglob("*.py")):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if "AdamW" in txt or "weight_decay" in txt:
        for idx, line in enumerate(txt.splitlines(), 1):
            if any(k in line for k in ["AdamW", "SGD", "weight_decay", "seed", "WeightedRandomSampler"]):
                if len(line.strip()) < 120:
                    print(f"  {p}:{idx}: {line.strip()}")

RUN_RES = ROOT / "runs/b_v2_resnet50/20261201_135846/eval"
RUN_EFF = ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/eval"
RUN_VIT = ROOT / "runs/b_v2_vit_b_16/20261201_142739/eval"
RUN_ENS = ROOT / "results/stage3/b_v2_ensemble/eval"

df_ft = pd.read_csv(RUN_ENS / "predictions_field_test.csv")
df_fv = pd.read_csv(RUN_ENS / "predictions_field_val.csv")
df_op = pd.read_csv(RUN_ENS / "predictions_other_pool.csv")
df_pv = pd.read_csv(RUN_ENS / "predictions_pv_clean_test.csv")
manifest = pd.read_csv(ROOT / "data/manifest_v2.csv", low_memory=False)

print("\n========== PREDICTION CSV COLUMNS ==========")
print("field_test cols:", list(df_ft.columns), "rows:", len(df_ft))
print("other_pool cols:", list(df_op.columns), "rows:", len(df_op))

all_classes = sorted(manifest[manifest["unified_label"] != "other"]["unified_label"].dropna().unique().tolist())
cls2idx = {c: i for i, c in enumerate(all_classes)}
crops = [c.split("___")[0] for c in all_classes]

def get_y_true(df):
    for col in ["true_idx", "y_true", "label_idx", "target"]:
        if col in df.columns and np.issubdtype(df[col].dtype, np.number):
            return df[col].to_numpy(dtype=int)
    for col in ["true_label", "unified_label", "label", "true_class"]:
        if col in df.columns:
            return np.array([cls2idx[x] for x in df[col]], dtype=int)
    raise KeyError(f"No true label col found in {df.columns}")

def get_groups(df, split_name):
    for col in ["group_id", "group"]:
        if col in df.columns:
            return df[col].astype(str).to_numpy()
    sub = manifest[manifest["split"] == split_name].reset_index(drop=True)
    if "path" in df.columns:
        m = dict(zip(sub["path"], sub["group_id"]))
        return np.array([str(m.get(p, i)) for i, p in enumerate(df["path"])])
    return np.arange(len(df)).astype(str)

def get_sources(df, split_name):
    if "source" in df.columns:
        return df["source"].astype(str).to_numpy()
    sub = manifest[manifest["split"] == split_name].reset_index(drop=True)
    if "path" in df.columns:
        m = dict(zip(sub["path"], sub["source"]))
        return np.array([str(m.get(p, "unknown")) for p in df["path"]])
    return np.array(["unknown"] * len(df))

y_ft = get_y_true(df_ft)
y_fv = get_y_true(df_fv)
y_pv = get_y_true(df_pv)
grp_ft = get_groups(df_ft, "field_test")
src_ft = get_sources(df_ft, "field_test")

p_res_ft = np.load(RUN_RES / "probs_field_test.npy")
p_eff_ft = np.load(RUN_EFF / "probs_field_test.npy")
p_vit_ft = np.load(RUN_VIT / "probs_field_test.npy")
p_ens_ft = np.load(RUN_ENS / "probs_field_test.npy")

z_res_ft = np.load(RUN_RES / "logits_field_test.npy")
z_eff_ft = np.load(RUN_EFF / "logits_field_test.npy")
z_vit_ft = np.load(RUN_VIT / "logits_field_test.npy")

p_res_fv = np.load(RUN_RES / "probs_field_val.npy")
p_eff_fv = np.load(RUN_EFF / "probs_field_val.npy")
p_vit_fv = np.load(RUN_VIT / "probs_field_val.npy")

z_res_op = np.load(RUN_RES / "logits_other_pool.npy")
z_eff_op = np.load(RUN_EFF / "logits_other_pool.npy")
z_vit_op = np.load(RUN_VIT / "logits_other_pool.npy")
p_ens_op = np.load(RUN_ENS / "probs_other_pool.npy")

p_res_pv = np.load(RUN_RES / "probs_pv_clean_test.npy")
p_eff_pv = np.load(RUN_EFF / "probs_pv_clean_test.npy")

def calc_ece(probs, y, n_bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if mask.any():
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)

def cluster_boot_ci(values_fn, groups, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    g2idx = {g: np.where(groups == g)[0] for g in uniq}
    stats = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g2idx[g] for g in sampled])
        stats.append(values_fn(idx))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)

def mcnemar_report(name_a, pred_a, name_b, pred_b, y, groups):
    ca = (pred_a == y)
    cb = (pred_b == y)
    b_cnt = int((ca & ~cb).sum())
    c_cnt = int((~ca & cb).sum())
    pval = float(binomtest(b_cnt, b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0
    diff = float((ca.mean() - cb.mean()) * 100.0)
    lo, hi = cluster_boot_ci(lambda idx: (ca[idx].mean() - cb[idx].mean()) * 100.0, groups)
    print(f"  {name_a} vs {name_b}: delta={diff:+.2f} pp (95% CI [{lo:+.2f}, {hi:+.2f}]), A-only={b_cnt}, B-only={c_cnt}, McNemar exact p={pval:.4g}")

pred_ens = p_ens_ft.argmax(axis=1)
pred_crop = np.zeros_like(pred_ens)
for i in range(len(y_ft)):
    true_crop = crops[y_ft[i]]
    valid = [j for j, cr in enumerate(crops) if cr == true_crop]
    pred_crop[i] = valid[int(np.argmax(p_ens_ft[i, valid]))]

print("\n========== M5: 2-MODEL CNN-ONLY ENSEMBLE (RESNET-50 + EFFNETV2-S) ==========")
def nll_2m(params):
    a, log_t = params
    w1 = 1.0 / (1.0 + np.exp(-a))
    w2 = 1.0 - w1
    T = np.exp(log_t)
    p_mix = np.clip(w1 * p_res_fv + w2 * p_eff_fv, 1e-12, 1.0)
    logits = np.log(p_mix) / T
    log_p = logits - logsumexp(logits, axis=1, keepdims=True)
    return -float(np.mean(log_p[np.arange(len(y_fv)), y_fv]))

res2 = minimize(nll_2m, [0.0, 0.0], method="Nelder-Mead")
w_res2 = float(1.0 / (1.0 + np.exp(-res2.x[0])))
w_eff2 = 1.0 - w_res2
T2 = float(np.exp(res2.x[1]))

p_cnn_ft = softmax(np.log(np.clip(w_res2 * p_res_ft + w_eff2 * p_eff_ft, 1e-12, 1.0)) / T2, axis=1)
p_cnn_pv = softmax(np.log(np.clip(w_res2 * p_res_pv + w_eff2 * p_eff_pv, 1e-12, 1.0)) / T2, axis=1)
pred_cnn = p_cnn_ft.argmax(axis=1)
lo_c, hi_c = cluster_boot_ci(lambda idx: (pred_cnn[idx] == y_ft[idx]).mean() * 100.0, grp_ft)
doc_mask = (src_ft == "plantdoc")
wild_mask = (src_ft == "plantwild")
print(f"  CNN-2 weights: ResNet={w_res2:.4f}, EffNetV2-S={w_eff2:.4f}, T={T2:.4f}")
print(f"  CNN-2 Lab Top-1: {(p_cnn_pv.argmax(1) == y_pv).mean()*100:.2f}%")
print(f"  CNN-2 Field Top-1: {(pred_cnn == y_ft).mean()*100:.2f}% (95% CI [{lo_c:.2f}, {hi_c:.2f}])")
print(f"  CNN-2 PlantDoc: {(pred_cnn[doc_mask] == y_ft[doc_mask]).mean()*100:.2f}% | PlantWild: {(pred_cnn[wild_mask] == y_ft[wild_mask]).mean()*100:.2f}%")
print(f"  CNN-2 Macro-F1 (33 field cls): {f1_score(y_ft, pred_cnn, labels=np.unique(y_ft), average='macro'):.4f}")
print(f"  CNN-2 ECE (cal): {calc_ece(p_cnn_ft, y_ft):.4f}")

print("\n========== M2: PAIRED MCNEMAR & CLUSTER-BOOTSTRAP 95% CIs ==========")
pred_res = p_res_ft.argmax(axis=1)
pred_eff = p_eff_ft.argmax(axis=1)
pred_vit = p_vit_ft.argmax(axis=1)

mcnemar_report("Ens-3 (v2)", pred_ens, "EffNetV2-S (v2)", pred_eff, y_ft, grp_ft)
mcnemar_report("Ens-3 (v2)", pred_ens, "ViT-B/16 (v2)", pred_vit, y_ft, grp_ft)
mcnemar_report("Ens-3 (v2)", pred_ens, "ResNet-50 (v2)", pred_res, y_ft, grp_ft)
mcnemar_report("Ens-3 (v2)", pred_ens, "CNN-2 (Res+Eff)", pred_cnn, y_ft, grp_ft)
mcnemar_report("Crop-Cond (v2)", pred_crop, "Auto-Detect (v2)", pred_ens, y_ft, grp_ft)

present_cls = np.unique(y_ft)
lo_cc, hi_cc = cluster_boot_ci(lambda idx: (pred_crop[idx] == y_ft[idx]).mean() * 100.0, grp_ft)
lo_doc, hi_doc = cluster_boot_ci(lambda idx: (pred_ens[doc_mask][idx] == y_ft[doc_mask][idx]).mean() * 100.0, grp_ft[doc_mask])
lo_wld, hi_wld = cluster_boot_ci(lambda idx: (pred_ens[wild_mask][idx] == y_ft[wild_mask][idx]).mean() * 100.0, grp_ft[wild_mask])
lo_f1a, hi_f1a = cluster_boot_ci(lambda idx: f1_score(y_ft[idx], pred_ens[idx], labels=present_cls, average="macro"), grp_ft)
lo_f1c, hi_f1c = cluster_boot_ci(lambda idx: f1_score(y_ft[idx], pred_crop[idx], labels=present_cls, average="macro"), grp_ft)
print(f"  Crop-Cond Top-1: {(pred_crop == y_ft).mean()*100:.2f}% (95% CI [{lo_cc:.2f}, {hi_cc:.2f}])")
print(f"  Ens-3 PlantDoc: {(pred_ens[doc_mask] == y_ft[doc_mask]).mean()*100:.2f}% (95% CI [{lo_doc:.2f}, {hi_doc:.2f}])")
print(f"  Ens-3 PlantWild: {(pred_ens[wild_mask] == y_ft[wild_mask]).mean()*100:.2f}% (95% CI [{lo_wld:.2f}, {hi_wld:.2f}])")
print(f"  Ens-3 Auto Macro-F1: {f1_score(y_ft, pred_ens, labels=present_cls, average='macro'):.4f} (95% CI [{lo_f1a:.4f}, {hi_f1a:.4f}])")
print(f"  Ens-3 Crop Macro-F1: {f1_score(y_ft, pred_crop, labels=present_cls, average='macro'):.4f} (95% CI [{lo_f1c:.4f}, {hi_f1c:.4f}])")

print("\n========== M4: STRICT HELD-OUT unknown_test (N=5,501) OOD CHECK ==========")
ood_json = json.loads((ROOT / "results/stage3/ood_ablation_report.json").read_text(encoding="utf-8"))
print("ood_ablation_report top keys:", list(ood_json.keys()))
if "metadata" in ood_json:
    print("ood_ablation_report metadata:", json.dumps(ood_json["metadata"], indent=2)[:800])

for spath in [ROOT / "ml/analysis/ood_ablation.py", ROOT / "ml/analysis/calibrate.py"]:
    if spath.exists():
        txt = spath.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(txt.splitlines(), 1):
            if any(k in line for k in ["unknown_val", "unknown_test", "split_other", "5469", "5501", "GroupShuffleSplit"]):
                print(f"  {spath}:{idx}: {line.strip()}")

for col in df_op.columns:
    if df_op[col].nunique() <= 5:
        print(f"  df_op['{col}'] values:", df_op[col].value_counts().to_dict())

def ood_metrics(id_scores, ood_scores):
    y_bin = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    sc = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y_bin, sc))
    aupr_ood = float(average_precision_score(1 - y_bin, -sc))
    fpr, tpr, _ = roc_curve(y_bin, sc)
    idx95 = np.searchsorted(tpr, 0.95)
    fpr95 = float(fpr[min(idx95, len(fpr) - 1)])
    return auroc, aupr_ood, fpr95

w3 = [0.2310, 0.3035, 0.4654]
T3 = 0.8220114681818518
z3_id = w3[0]*z_res_ft + w3[1]*z_eff_ft + w3[2]*z_vit_ft
z3_op = w3[0]*z_res_op + w3[1]*z_eff_op + w3[2]*z_vit_op
e3_id = T3 * logsumexp(z3_id / T3, axis=1)
e3_op = T3 * logsumexp(z3_op / T3, axis=1)
msp3_id = p_ens_ft.max(axis=1)
msp3_op = p_ens_op.max(axis=1)

z2_id = w_res2*z_res_ft + w_eff2*z_eff_ft
z2_op = w_res2*z_res_op + w_eff2*z_eff_op
e2_id = T2 * logsumexp(z2_id / T2, axis=1)
e2_op = T2 * logsumexp(z2_op / T2, axis=1)
print("  Ens-3 MSP (full other_pool):    AUROC=%.4f, AUPR=%.4f, FPR95=%.2f%%" % (ood_metrics(msp3_id, msp3_op)[0], ood_metrics(msp3_id, msp3_op)[1], ood_metrics(msp3_id, msp3_op)[2]*100))
print("  Ens-3 Energy (full other_pool): AUROC=%.4f, AUPR=%.4f, FPR95=%.2f%%" % (ood_metrics(e3_id, e3_op)[0], ood_metrics(e3_id, e3_op)[1], ood_metrics(e3_id, e3_op)[2]*100))
print("  CNN-2 Energy (full other_pool): AUROC=%.4f, AUPR=%.4f, FPR95=%.2f%%" % (ood_metrics(e2_id, e2_op)[0], ood_metrics(e2_id, e2_op)[1], ood_metrics(e2_id, e2_op)[2]*100))

rng = np.random.default_rng(42)
deltas = []
for _ in range(500):
    i_id = rng.integers(0, len(e3_id), len(e3_id))
    i_oo = rng.integers(0, len(e3_op), len(e3_op))
    y_b = np.concatenate([np.ones(len(i_id)), np.zeros(len(i_oo))])
    a_e = roc_auc_score(y_b, np.concatenate([e3_id[i_id], e3_op[i_oo]]))
    a_m = roc_auc_score(y_b, np.concatenate([msp3_id[i_id], msp3_op[i_oo]]))
    deltas.append(a_e - a_m)
print(f"  Paired bootstrap delta AUROC (Energy - MSP): mean={np.mean(deltas):+.4f}, 95% CI [{np.percentile(deltas, 2.5):+.4f}, {np.percentile(deltas, 97.5):+.4f}]")

print("\n========== M3: STAGE 1 & STAGE 2 GATES ON REAL field_test (N=1,574) ==========")
sys.path.insert(0, str(ROOT))
from PIL import Image
from app.quality_gate import check_image_quality
from app.plant_gate import check_is_plant

cfg = yaml.safe_load((ROOT / "app/config.v2.yaml").read_text(encoding="utf-8"))
ft_rows = manifest[manifest["split"] == "field_test"].reset_index(drop=True)

def resolve_img(row):
    for col in ["cache_path", "path"]:
        val = row.get(col)
        if pd.notna(val) and str(val).strip():
            p = Path(str(val))
            if p.exists():
                return p
            for base in [ROOT, ROOT / "data", ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/plantdoc", ROOT / "data/plantwild", ROOT / "data/plantwild_v2"]:
                cand = base / p
                if cand.exists():
                    return cand
    return None

found, q_fail, p_fail = 0, 0, 0
q_reasons, p_reasons = {}, {}
gate_pass_mask = np.zeros(len(ft_rows), dtype=bool)
for i, row in ft_rows.iterrows():
    ip = resolve_img(row)
    if ip is None:
        continue
    found += 1
    with Image.open(ip) as im:
        im_rgb = im.convert("RGB")
        q_res = check_image_quality(im_rgb, cfg)
        q_ok = q_res.get("ok", q_res.get("passed", True)) if isinstance(q_res, dict) else getattr(q_res, "passed", getattr(q_res, "ok", True))
        if not q_ok:
            q_fail += 1
            r = q_res.get("reason", str(q_res)) if isinstance(q_res, dict) else getattr(q_res, "reason", "quality_fail")
            q_reasons[str(r)] = q_reasons.get(str(r), 0) + 1
            continue
        p_res = check_is_plant(im_rgb, cfg)
        p_ok = p_res.get("ok", p_res.get("is_plant", p_res.get("passed", True))) if isinstance(p_res, dict) else getattr(p_res, "is_plant", getattr(p_res, "passed", True))
        if not p_ok:
            p_fail += 1
            r = p_res.get("reason", str(p_res)) if isinstance(p_res, dict) else getattr(p_res, "reason", "plant_fail")
            p_reasons[str(r)] = p_reasons.get(str(r), 0) + 1
            continue
        gate_pass_mask[i] = True

print(f"  field_test images located on disk: {found}/{len(ft_rows)}")
if found > 0:
    passed = int(gate_pass_mask.sum())
    print(f"  Quality Gate blocked: {q_fail}/{found} ({q_fail/found*100:.2f}%) | reasons: {q_reasons}")
    print(f"  Plant Gate blocked:   {p_fail}/{found} ({p_fail/found*100:.2f}%) | reasons: {p_reasons}")
    print(f"  Total passed both:    {passed}/{found} ({passed/found*100:.2f}%) | false-rejection rate: {(found-passed)/found*100:.2f}%")
    if found == len(df_ft) and "path" in df_ft.columns:
        p2pass = dict(zip(ft_rows["path"], gate_pass_mask))
        aligned_pass = np.array([p2pass.get(p, True) for p in df_ft["path"]])
        print(f"  Ensemble Top-1 on gate-PASSED ({aligned_pass.sum()}):  {(pred_ens[aligned_pass] == y_ft[aligned_pass]).mean()*100:.2f}%")
        if (~aligned_pass).any():
            print(f"  Ensemble Top-1 on gate-BLOCKED ({(~aligned_pass).sum()}): {(pred_ens[~aligned_pass] == y_ft[~aligned_pass]).mean()*100:.2f}%")
else:
    print("  Sample manifest path for field_test:", ft_rows["path"].iloc[0], "| cache_path:", ft_rows["cache_path"].iloc[0])
