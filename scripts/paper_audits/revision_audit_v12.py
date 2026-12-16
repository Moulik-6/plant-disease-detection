import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

print("========== 1. GRAD-CAM PRIMARY BACKBONE & LAYER + config.v2.yaml ==========")
print("--- app/config.v2.yaml ---")
print((ROOT / "app/config.v2.yaml").read_text(encoding="utf-8"))

gc_py = ROOT / "ml/analysis/gradcam.py"
if gc_py.exists():
    print("--- ml/analysis/gradcam.py (target layer logic) ---")
    for i, l in enumerate(gc_py.read_text(encoding="utf-8", errors="ignore").splitlines()[:110], 1):
        print(f"  {i:3d}: {l}")

print("\n========== 2. OOD METRICS ON unknown_test (N=5,501) FOR FIG 4A ==========")
ood_json = json.loads((ROOT / "results/stage3/ood_ablation_report.json").read_text(encoding="utf-8"))
for item in ood_json["ood_scorers"]:
    print(" ", item)

RUN_RES = ROOT / "runs/b_v2_resnet50/20261201_135846"
RUN_EFF = ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239"
RUN_VIT = ROOT / "runs/b_v2_vit_b_16/20261201_142739"
RUN_ENS = ROOT / "results/stage3/b_v2_ensemble/eval"

df_ft = pd.read_csv(RUN_ENS / "predictions_field_test.csv")
df_op = pd.read_csv(RUN_ENS / "predictions_other_pool.csv")
y_ft = df_ft["true_idx"].to_numpy(dtype=int)

p_res_ft, p_eff_ft, p_vit_ft = np.load(RUN_RES/"eval/probs_field_test.npy"), np.load(RUN_EFF/"eval/probs_field_test.npy"), np.load(RUN_VIT/"eval/probs_field_test.npy")
z_res_ft, z_eff_ft, z_vit_ft = np.load(RUN_RES/"eval/logits_field_test.npy"), np.load(RUN_EFF/"eval/logits_field_test.npy"), np.load(RUN_VIT/"eval/logits_field_test.npy")
p_res_op, p_eff_op, p_vit_op = np.load(RUN_RES/"eval/probs_other_pool.npy"), np.load(RUN_EFF/"eval/probs_other_pool.npy"), np.load(RUN_VIT/"eval/probs_other_pool.npy")
z_res_op, z_eff_op, z_vit_op = np.load(RUN_RES/"eval/logits_other_pool.npy"), np.load(RUN_EFF/"eval/logits_other_pool.npy"), np.load(RUN_VIT/"eval/logits_other_pool.npy")

w = ood_json.get("config", {}).get("weights", [0.23103831256354718, 0.3035288108202008, 0.46543287661625204])
T = float(ood_json.get("config", {}).get("temperature", 0.8220114681818518))

p_cal_ft = softmax(np.log(np.clip(w[0]*p_res_ft + w[1]*p_eff_ft + w[2]*p_vit_ft, 1e-12, 1.0)) / T, axis=1)
p_cal_op = softmax(np.log(np.clip(w[0]*p_res_op + w[1]*p_eff_op + w[2]*p_vit_op, 1e-12, 1.0)) / T, axis=1)

from ml.analysis.calibrate import split_other_pool_by_group
_, _, _, u_test_meta = split_other_pool_by_group(p_cal_op, df_op.to_dict("records"))
test_groups = set(str(r.get("group_id", "") or r.get("path", "")) for r in u_test_meta)
is_utest = df_op["group_id"].astype(str).isin(test_groups).to_numpy()

def ood_pair_stats(id_s, oo_s):
    y = np.concatenate([np.ones(len(id_s)), np.zeros(len(oo_s))])
    s = np.concatenate([id_s, oo_s])
    au = roc_auc_score(y, s) * 100.0
    aupr = average_precision_score(1 - y, -s) * 100.0
    fp, tp, _ = roc_curve(y, s)
    f95 = fp[min(np.searchsorted(tp, 0.95), len(fp) - 1)] * 100.0
    return au, aupr, f95

z_w_ft = w[0]*z_res_ft + w[1]*z_eff_ft + w[2]*z_vit_ft
z_w_op = w[0]*z_res_op + w[1]*z_eff_op + w[2]*z_vit_op
print("  [unknown_test N=5,501 logit scorers]")
print("    Cal. MSP:  AUROC=%.2f%%, AUPR=%.2f%%, FPR95=%.2f%%" % ood_pair_stats(p_cal_ft.max(1), p_cal_op[is_utest].max(1)))
print("    MaxLogit:  AUROC=%.2f%%, AUPR=%.2f%%, FPR95=%.2f%%" % ood_pair_stats(z_w_ft.max(1), z_w_op[is_utest].max(1)))
print("    Energy:    AUROC=%.2f%%, AUPR=%.2f%%, FPR95=%.2f%%" % ood_pair_stats(T*logsumexp(z_w_ft/T, axis=1), T*logsumexp(z_w_op[is_utest]/T, axis=1)))

print("\n========== 3. WRONG-CROP GUARDRAIL P(Crop_k) < 0.25 EVALUATION ==========")
uc_cfg = yaml.safe_load((ROOT / "ml/configs/labels/unified_classes.yaml").read_text(encoding="utf-8"))
all_classes = uc_cfg.get("classes", uc_cfg.get("unified_classes", list(uc_cfg.values()))) if isinstance(uc_cfg, dict) else list(uc_cfg)
crops = [c.split("___")[0] for c in all_classes]
uniq_crops = sorted(set(crops))
true_crops = np.array([crops[i] for i in y_ft])

crop_mass_ft = np.column_stack([p_cal_ft[:, [j for j, cr in enumerate(crops) if cr == cn]].sum(axis=1) for cn in uniq_crops])
top_crop_idx = crop_mass_ft.argmax(axis=1)

false_alerts = sum(
    1 for i in range(len(y_ft))
    if top_crop_idx[i] != uniq_crops.index(true_crops[i]) and crop_mass_ft[i, uniq_crops.index(true_crops[i])] < 0.25
)
print(f"  Valid user crop (true crop selected, N={len(y_ft)}): false alerts = {false_alerts}/{len(y_ft)} ({false_alerts/len(y_ft)*100:.2f}%)")

wrong_total, wrong_caught = 0, 0
for i in range(len(y_ft)):
    tc_i = uniq_crops.index(true_crops[i])
    for wc_i in range(len(uniq_crops)):
        if wc_i == tc_i:
            continue
        wrong_total += 1
        if top_crop_idx[i] != wc_i and crop_mass_ft[i, wc_i] < 0.25:
            wrong_caught += 1
print(f"  Simulated wrong user crop (13 wrong crops x 1,574 = {wrong_total} trials): caught = {wrong_caught}/{wrong_total} ({wrong_caught/wrong_total*100:.2f}%)")

manifest = pd.read_csv(ROOT / "data/manifest_v2.csv", low_memory=False)
p2orig = dict(zip(manifest[manifest["split"] == "other_pool"]["path"], manifest[manifest["split"] == "other_pool"]["orig_label"]))
op_orig = np.array([str(p2orig.get(p, "")) for p in df_op["path"]])
sq_mask = is_utest & (op_orig == "squash leaf")
op_crop_mass = np.column_stack([p_cal_op[sq_mask][:, [j for j, cr in enumerate(crops) if cr == cn]].sum(axis=1) for cn in uniq_crops])
sq_idx = uniq_crops.index("Squash")
sq_caught = int(((op_crop_mass.argmax(axis=1) != sq_idx) & (op_crop_mass[:, sq_idx] < 0.25)).sum())
print(f"  Healthy squash leaf in unknown_test (N={sq_mask.sum()}) with user crop='Squash': flagged = {sq_caught}/{sq_mask.sum()} ({sq_caught/sq_mask.sum()*100:.2f}%)")

print("\n========== 4. RELIABILITY DIAGRAM BIN DATA FOR VECTOR FIG 3 ==========")
for p in sorted(ROOT.glob("results/**/*reliab*")) + sorted(ROOT.glob("results/**/*calib*")) + sorted(ROOT.glob("results/**/*paper_pack*")):
    print("  Found:", p)
    if p.suffix == ".json" and p.stat().st_size < 60000:
        print(p.read_text(encoding="utf-8")[:2500])

p_raw_ft = np.clip(w[0]*p_res_ft + w[1]*p_eff_ft + w[2]*p_vit_ft, 1e-12, 1.0)
def get_bins(probs, y, n_bins=15):
    conf = probs.max(1)
    acc = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i+1]) if i > 0 else (conf >= edges[i]) & (conf <= edges[i+1])
        out.append((round(0.5*(edges[i]+edges[i+1]), 4), int(m.sum()), round(float(conf[m].mean()), 4) if m.any() else None, round(float(acc[m].mean()), 4) if m.any() else None))
    return out
print("  v2_raw_bins:", get_bins(p_raw_ft, y_ft))
print("  v2_cal_bins:", get_bins(p_cal_ft, y_ft))
