import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax, logsumexp
import scripts.evaluate_ood_ablation as eoa

ROOT = Path(__file__).resolve().parents[2]
run_dirs = {
    "res": ROOT / "runs" / "b_v2_resnet50" / "20261201_135846" / "eval",
    "eff": ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239" / "eval",
    "vit": ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739" / "eval",
}
logits = {k: {s: np.load(d / f"logits_{s}.npy") for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}
probs  = {k: {s: np.load(d / f"probs_{s}.npy")  for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}

df_ft = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_field_test.csv")
df_op = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_other_pool.csv")
y_ft = df_ft["true_idx"].values

g_op = df_op["group_id"].astype(str).values
ug = np.array(sorted(set(g_op)))
perm = np.random.default_rng(42).permutation(len(ug))
uval_g = set(ug[perm[:len(ug) // 2]])
mask_uval = np.isin(g_op, list(uval_g))
mask_utest = ~mask_uval

w = np.array([0.23103831256354718, 0.3035288108202008, 0.46543287661625204])
w = w / w.sum()
T = 0.8220114681818518
T_ind = {"res": 0.904, "eff": 0.909, "vit": 0.891}
w2 = np.array([0.4797, 0.5203]); w2 = w2 / w2.sum()
T2 = 0.8557

def cal_probs(split):
    pm = w[0]*probs["res"][split] + w[1]*probs["eff"][split] + w[2]*probs["vit"][split]
    return softmax(np.log(np.clip(pm, 1e-12, 1.0)) / T, axis=1)

p_fv, p_ft, p_op = cal_probs("field_val"), cal_probs("field_test"), cal_probs("other_pool")
ft_correct = (np.argmax(p_ft, axis=1) == y_ft)

# 1. Table IV: MSP Validation-Matched (0.4747) accepted accuracy on field_test
msp_ft = p_ft.max(axis=1)
msp_ut = p_op[mask_utest].max(axis=1)
m_val_msp = (msp_ft >= 0.4747)
acc_val_msp = float(ft_correct[m_val_msp].mean() * 100.0)
cov_val_msp = float(m_val_msp.mean() * 100.0)
rej_val_msp = float((msp_ut < 0.4747).mean() * 100.0)
print(f"=== [1/2] TABLE IV: MSP Validation-Matched (>= 0.4747) ===")
print(f"  Cov={cov_val_msp:.2f}% ({m_val_msp.sum()}/{len(m_val_msp)}) | Acc={acc_val_msp:.2f}% | Unk.Rej={rej_val_msp:.2f}%")

# 2. M5 Logit-Fusion Ablation using exact Table III ROC-curve FPR@95 estimator
print("\n=== [2/2] M5 LOGIT-FUSION ABLATION (ALIGNED WITH TABLE III FPR@95) ===")
mu = {k: logits[k]["field_val"].mean(axis=0, keepdims=True) for k in ("res", "eff", "vit")}
sd = {k: logits[k]["field_val"].std(axis=0, keepdims=True) + 1e-8 for k in ("res", "eff", "vit")}

def variants(split):
    zr, ze, zv = logits["res"][split], logits["eff"][split], logits["vit"][split]
    z_wtd  = w[0]*zr + w[1]*ze + w[2]*zv
    z_eq   = (zr + ze + zv) / 3.0
    z_tcal = w[0]*(zr/T_ind["res"]) + w[1]*(ze/T_ind["eff"]) + w[2]*(zv/T_ind["vit"])
    z_std  = w[0]*(zr - mu["res"])/sd["res"] + w[1]*(ze - mu["eff"])/sd["eff"] + w[2]*(zv - mu["vit"])/sd["vit"]
    return {
        "Weighted_Raw_Logits_w":     T * logsumexp(z_wtd / T, axis=1),
        "TempNorm_Weighted_Logits":  T * logsumexp(z_tcal / T, axis=1),
        "Equal_Weight_Raw_Logits":   T * logsumexp(z_eq / T, axis=1),
        "PerModel_Weighted_Energy":  (
            w[0]*T_ind["res"]*logsumexp(zr/T_ind["res"], axis=1)
            + w[1]*T_ind["eff"]*logsumexp(ze/T_ind["eff"], axis=1)
            + w[2]*T_ind["vit"]*logsumexp(zv/T_ind["vit"], axis=1)
        ),
        "ValZScore_Weighted_Logits": T * logsumexp(z_std / T, axis=1),
        "2CNN_Weighted_Energy":      T2 * logsumexp((w2[0]*zr + w2[1]*ze) / T2, axis=1),
        "EffNetV2S_Single_Energy":   T_ind["eff"] * logsumexp(ze / T_ind["eff"], axis=1),
    }

v_all, t_all, o_all = variants("field_val"), variants("field_test"), variants("other_pool")
out_m5 = {}
for name in v_all:
    r_val = eoa.compute_ood_metrics(id_scores_known=v_all[name], id_scores_unknown=o_all[name][mask_uval])
    r_tst = eoa.compute_ood_metrics(
        id_scores_known=t_all[name], id_scores_unknown=o_all[name][mask_utest],
        val_scores_known=v_all[name], val_scores_unknown=o_all[name][mask_uval],
        unknown_test_scores=o_all[name][mask_utest],
    )
    au_k = next(k for k in r_tst if "auroc" in k.lower())
    fp_k = next(k for k in r_tst if "fpr" in k.lower() and "95" in k.lower())
    v_au, v_fp = float(r_val[au_k]), float(r_val[fp_k]) * (100.0 if float(r_val[fp_k]) <= 1.0 else 1.0)
    t_au, t_fp = float(r_tst[au_k]), float(r_tst[fp_k]) * (100.0 if float(r_tst[fp_k]) <= 1.0 else 1.0)
    t_j = float(r_tst["val_tuned_youden_j"]["test_j"])
    out_m5[name] = {"val_auroc": round(v_au, 4), "val_fpr95": round(v_fp, 2), "test_auroc": round(t_au, 4), "test_fpr95": round(t_fp, 2), "test_j": round(t_j, 3)}
    print(f"  {name:28s}: Val={v_au:.4f} ({v_fp:5.2f}%) | Test={t_au:.4f} ({t_fp:5.2f}%) | J={t_j:.3f}")

patch = {"table4_val_msp": {"cov": round(cov_val_msp, 2), "acc": round(acc_val_msp, 2), "unk_rej": round(rej_val_msp, 2)}, "m5_aligned": out_m5}
(ROOT / "results" / "revision_v18_patch.json").write_text(json.dumps(patch, indent=2), encoding="utf-8")
print("\nSaved results/revision_v18_patch.json")
