import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ood_json = json.loads((ROOT / "results/stage3/ood_ablation_report.json").read_text(encoding="utf-8"))
uc_cfg = yaml.safe_load((ROOT / "ml/configs/labels/unified_classes.yaml").read_text(encoding="utf-8"))
all_classes = uc_cfg.get("classes", uc_cfg.get("unified_classes", list(uc_cfg.values()))) if isinstance(uc_cfg, dict) else list(uc_cfg)
crops = [c.split("___")[0] for c in all_classes]

RUN_RES = ROOT / "runs/b_v2_resnet50/20261201_135846/eval"
RUN_EFF = ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/eval"
RUN_VIT = ROOT / "runs/b_v2_vit_b_16/20261201_142739/eval"
RUN_ENS = ROOT / "results/stage3/b_v2_ensemble/eval"

df_ft = pd.read_csv(RUN_ENS / "predictions_field_test.csv")
df_fv = pd.read_csv(RUN_ENS / "predictions_field_val.csv")
df_op = pd.read_csv(RUN_ENS / "predictions_other_pool.csv")
manifest = pd.read_csv(ROOT / "data/manifest_v2.csv", low_memory=False)

y_ft = df_ft["true_idx"].to_numpy(dtype=int)
y_fv = df_fv["true_idx"].to_numpy(dtype=int)
grp_ft = df_ft["group_id"].astype(str).to_numpy()

p_res_ft, p_eff_ft, p_vit_ft = np.load(RUN_RES / "probs_field_test.npy"), np.load(RUN_EFF / "probs_field_test.npy"), np.load(RUN_VIT / "probs_field_test.npy")
z_res_ft, z_eff_ft, z_vit_ft = np.load(RUN_RES / "logits_field_test.npy"), np.load(RUN_EFF / "logits_field_test.npy"), np.load(RUN_VIT / "logits_field_test.npy")
z_res_fv, z_eff_fv, z_vit_fv = np.load(RUN_RES / "logits_field_val.npy"), np.load(RUN_EFF / "logits_field_val.npy"), np.load(RUN_VIT / "logits_field_val.npy")

p_res_op, p_eff_op, p_vit_op = np.load(RUN_RES / "probs_other_pool.npy"), np.load(RUN_EFF / "probs_other_pool.npy"), np.load(RUN_VIT / "probs_other_pool.npy")
z_res_op, z_eff_op, z_vit_op = np.load(RUN_RES / "logits_other_pool.npy"), np.load(RUN_EFF / "logits_other_pool.npy"), np.load(RUN_VIT / "logits_other_pool.npy")

w = ood_json.get("config", {}).get("weights", [0.23103831256354718, 0.3035288108202008, 0.46543287661625204])
T = float(ood_json.get("config", {}).get("temperature", 0.8220114681818518))

p_cal_ft = softmax(np.log(np.clip(w[0]*p_res_ft + w[1]*p_eff_ft + w[2]*p_vit_ft, 1e-12, 1.0)) / T, axis=1)
p_cal_op = softmax(np.log(np.clip(w[0]*p_res_op + w[1]*p_eff_op + w[2]*p_vit_op, 1e-12, 1.0)) / T, axis=1)
p_cnn_ft = softmax(np.log(np.clip(0.4797*p_res_ft + 0.5203*p_eff_ft, 1e-12, 1.0)) / 0.8557, axis=1)

pred_ens, pred_cnn = p_cal_ft.argmax(1), p_cnn_ft.argmax(1)
pred_res, pred_eff, pred_vit = p_res_ft.argmax(1), p_eff_ft.argmax(1), p_vit_ft.argmax(1)

print("========== M2: CLUSTER-LEVEL PAIRED P-VALUES & 1-PER-CLUSTER SENSITIVITY ==========")
_, first_idx = np.unique(grp_ft, return_index=True)
first_idx = np.sort(first_idx)
print(f"Independent clusters in field_test: {len(first_idx)} / {len(y_ft)}")
print(f"  1-per-cluster Top-1: Ens-3={(pred_ens[first_idx]==y_ft[first_idx]).mean()*100:.2f}%, EffNet={(pred_eff[first_idx]==y_ft[first_idx]).mean()*100:.2f}%, ViT={(pred_vit[first_idx]==y_ft[first_idx]).mean()*100:.2f}%, ResNet={(pred_res[first_idx]==y_ft[first_idx]).mean()*100:.2f}%, CNN-2={(pred_cnn[first_idx]==y_ft[first_idx]).mean()*100:.2f}%")

def cluster_paired_test(name, pa, pb, n_boot=2000, seed=42):
    ca, cb = (pa == y_ft).astype(float), (pb == y_ft).astype(float)
    obs = (ca.mean() - cb.mean()) * 100.0
    rng = np.random.default_rng(seed)
    uniq = np.unique(grp_ft)
    g2i = {g: np.where(grp_ft == g)[0] for g in uniq}
    diffs = np.array([(ca[idx].mean() - cb[idx].mean()) * 100.0 for idx in (np.concatenate([g2i[g] for g in rng.choice(uniq, len(uniq), replace=True)]) for _ in range(n_boot))])
    p_boot = max(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()), 1.0 / n_boot)
    ca1, cb1 = (pa[first_idx] == y_ft[first_idx]), (pb[first_idx] == y_ft[first_idx])
    b1, c1 = int((ca1 & ~cb1).sum()), int((~ca1 & cb1).sum())
    p_mc1 = float(binomtest(b1, b1 + c1, 0.5).pvalue) if (b1 + c1) > 0 else 1.0
    print(f"  {name:34s}: obs={obs:+.2f}pp [{np.percentile(diffs,2.5):+.2f}, {np.percentile(diffs,97.5):+.2f}] | boot_p={p_boot:.4g} | 1-per-cluster McNemar p={p_mc1:.4g} (b={b1}, c={c1})")

cluster_paired_test("Ens-3 vs EffNetV2-S", pred_ens, pred_eff)
cluster_paired_test("Ens-3 vs ViT-B/16", pred_ens, pred_vit)
cluster_paired_test("Ens-3 vs ResNet-50", pred_ens, pred_res)
cluster_paired_test("Ens-3 vs CNN-2", pred_ens, pred_cnn)

for label, pat in [
    ("EffNetV2-S vs No EMA/CutMix", "runs/b_v2_ablation_no_ema_cutmix_efficientnet_v2_s/*/eval/probs_field_test.npy"),
    ("EffNetV2-S vs No PhoneAug",   "runs/b_v2_ablation_no_phone_efficientnet_v2_s/*/eval/probs_field_test.npy"),
    ("EffNetV2-S vs Light B0",      "runs/b_v2_light_efficientnet_b0/*/eval/probs_field_test.npy"),
]:
    m = sorted(ROOT.glob(pat))
    if m:
        cluster_paired_test(label, pred_eff, np.load(m[-1]).argmax(1))

print("\n========== M3: HIGH vs MEDIUM MAPPING CONFIDENCE ON field_test ==========")
conf_lvl = df_ft["confidence_level"].fillna("high").astype(str).to_numpy()
for lvl in ["high", "medium"]:
    msk = (conf_lvl == lvl)
    print(f"  confidence_level={lvl:6s}: N={msk.sum():4d} ({msk.mean()*100:.1f}%) | Ens-3 Top-1={(pred_ens[msk] == y_ft[msk]).mean()*100:.2f}%")

corn_gls = all_classes.index("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot")
corn_nlb = all_classes.index("Corn_(maize)___Northern_Leaf_Blight")
corn_pair = ((y_ft == corn_gls) & (pred_ens == corn_nlb)) | ((y_ft == corn_nlb) & (pred_ens == corn_gls))
print(f"  Corn GLS<->NLB total errors: {corn_pair.sum()} | medium-conf (PlantDoc Corn leaf blight): {(corn_pair & (conf_lvl == 'medium')).sum()}")

print("\n========== M4: STRATIFIED unknown_test OOD ==========")
from ml.analysis.calibrate import split_other_pool_by_group
_, _, _, u_test_meta = split_other_pool_by_group(p_cal_op, df_op.to_dict("records"))
test_groups = set(str(r.get("group_id", "") or r.get("path", "")) for r in u_test_meta)
is_utest = df_op["group_id"].astype(str).isin(test_groups).to_numpy()

p2orig = dict(zip(manifest[manifest["split"] == "other_pool"]["path"], manifest[manifest["split"] == "other_pool"]["orig_label"]))
op_orig = np.array([str(p2orig.get(p, "")) for p in df_op["path"]])
id_prefixes = ("apple ", "blueberry ", "cherry ", "corn ", "grape", "orange ", "citrus ", "peach ", "bell pepper ", "potato ", "raspberry ", "soybean ", "squash ", "strawberry ", "tomato ")
is_same_crop = np.array([lbl.startswith(id_prefixes) for lbl in op_orig])

z_w_ft = w[0]*z_res_ft + w[1]*z_eff_ft + w[2]*z_vit_ft
z_w_op = w[0]*z_res_op + w[1]*z_eff_op + w[2]*z_vit_op
eng_id, eng_op = T * logsumexp(z_w_ft / T, axis=1), T * logsumexp(z_w_op / T, axis=1)
msp_id, msp_op = p_cal_ft.max(1), p_cal_op.max(1)

tau_msp, tau_eng = 0.43254680336411044, 4.0256
for name, msk in [
    ("All unknown_test", is_utest),
    ("Non-target species (45 folders)", is_utest & ~is_same_crop),
    ("Same-crop unseen (11 folders)", is_utest & is_same_crop),
    ("Healthy squash leaf only", is_utest & (op_orig == "squash leaf")),
]:
    n_oo = int(msk.sum())
    y_b = np.concatenate([np.ones(len(eng_id)), np.zeros(n_oo)])
    au_e = roc_auc_score(y_b, np.concatenate([eng_id, eng_op[msk]]))
    au_m = roc_auc_score(y_b, np.concatenate([msp_id, msp_op[msk]]))
    fp_e, tp_e, _ = roc_curve(y_b, np.concatenate([eng_id, eng_op[msk]]))
    f95_e = fp_e[min(np.searchsorted(tp_e, 0.95), len(fp_e) - 1)] * 100.0
    rej_msp = (msp_op[msk] < tau_msp).mean() * 100.0
    rej_dual = ((msp_op[msk] < tau_msp) | (eng_op[msk] < tau_eng)).mean() * 100.0
    print(f"  {name:34s} (N={n_oo:4d}): MSP AUROC={au_m:.4f}, Energy AUROC={au_e:.4f}, FPR95={f95_e:.2f}% | Rej: MSP={rej_msp:.2f}%, Dual={rej_dual:.2f}%")

print("\n========== m4: UNIFORM CALIBRATED ECE FOR STANDALONE BACKBONES ==========")
def fit_temp_and_ece(name, z_val, y_val, z_test, y_test):
    def nll(log_t):
        t = np.exp(log_t[0])
        s = z_val / t
        lp = s - logsumexp(s, axis=1, keepdims=True)
        return -float(np.mean(lp[np.arange(len(y_val)), y_val]))
    t_opt = float(np.exp(minimize(nll, [0.0], method="Nelder-Mead").x[0]))
    def ece(p):
        conf, acc = p.max(1), (p.argmax(1) == y_test).astype(float)
        bins = np.linspace(0, 1, 16)
        tot = 0.0
        for i in range(15):
            m = (conf > bins[i]) & (conf <= bins[i+1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i+1])
            if m.any():
                tot += m.mean() * abs(acc[m].mean() - conf[m].mean())
        return float(tot)
    print(f"  {name:18s}: T={t_opt:.4f} | raw ECE={ece(softmax(z_test, axis=1)):.4f} -> cal ECE={ece(softmax(z_test / t_opt, axis=1)):.4f}")

fit_temp_and_ece("ResNet-50 (v2)", z_res_fv, y_fv, z_res_ft, y_ft)
fit_temp_and_ece("ViT-B/16 (v2)", z_vit_fv, y_fv, z_vit_ft, y_ft)
fit_temp_and_ece("EffNetV2-S (v2)", z_eff_fv, y_fv, z_eff_ft, y_ft)
