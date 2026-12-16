import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ood_json = json.loads((ROOT / "results/stage3/ood_ablation_report.json").read_text(encoding="utf-8"))
RUN_RES = ROOT / "runs/b_v2_resnet50/20261201_135846/eval"
RUN_EFF = ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/eval"
RUN_VIT = ROOT / "runs/b_v2_vit_b_16/20261201_142739/eval"
RUN_ENS = ROOT / "results/stage3/b_v2_ensemble/eval"

df_ft = pd.read_csv(RUN_ENS / "predictions_field_test.csv")
df_op = pd.read_csv(RUN_ENS / "predictions_other_pool.csv")
y_ft = df_ft["true_idx"].to_numpy(dtype=int)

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

p_cal_ft = softmax(np.log(np.clip(w[0]*p_res_ft + w[1]*p_eff_ft + w[2]*p_vit_ft, 1e-12, 1.0)) / T, axis=1)
p_cal_op = softmax(np.log(np.clip(w[0]*p_res_op + w[1]*p_eff_op + w[2]*p_vit_op, 1e-12, 1.0)) / T, axis=1)
pred_auto = p_cal_ft.argmax(axis=1)

print("========== M4: STRICT HELD-OUT unknown_test (N=5,501) ==========")
from ml.analysis.calibrate import split_other_pool_by_group
_, _, _, u_test_meta = split_other_pool_by_group(p_cal_op, df_op.to_dict("records"))
test_groups = set(str(r.get("group_id", "") or r.get("path", "")) for r in u_test_meta)
is_utest = df_op["group_id"].astype(str).isin(test_groups).to_numpy()
print(f"Strict unknown_test rows: {is_utest.sum()} / {len(is_utest)}")

def eval_ood(name, id_sc, op_sc):
    def metrics(s_id, s_oo):
        y = np.concatenate([np.ones(len(s_id)), np.zeros(len(s_oo))])
        s = np.concatenate([s_id, s_oo])
        auroc = roc_auc_score(y, s)
        aupr = average_precision_score(1 - y, -s)
        fpr, tpr, _ = roc_curve(y, s)
        fpr95 = fpr[min(np.searchsorted(tpr, 0.95), len(fpr) - 1)]
        return auroc, aupr, fpr95 * 100.0
    a_all, p_all, f_all = metrics(id_sc, op_sc)
    a_tst, p_tst, f_tst = metrics(id_sc, op_sc[is_utest])
    print(f"  {name:22s} | full(10970): AUROC={a_all:.4f} AUPR={p_all:.4f} FPR95={f_all:.2f}% | utest(5501): AUROC={a_tst:.4f} AUPR={p_tst:.4f} FPR95={f_tst:.2f}%")

z_w_ft = w[0]*z_res_ft + w[1]*z_eff_ft + w[2]*z_vit_ft
z_w_op = w[0]*z_res_op + w[1]*z_eff_op + w[2]*z_vit_op

msp_id, msp_op = p_cal_ft.max(1), p_cal_op.max(1)
eng_id, eng_op = T * logsumexp(z_w_ft / T, axis=1), T * logsumexp(z_w_op / T, axis=1)
ml_id, ml_op = z_w_ft.max(1), z_w_op.max(1)
ent_id = (p_cal_ft * np.log(np.clip(p_cal_ft, 1e-12, 1.0))).sum(1)
ent_op = (p_cal_op * np.log(np.clip(p_cal_op, 1e-12, 1.0))).sum(1)

eval_ood("Calibrated MSP", msp_id, msp_op)
eval_ood("Negative Entropy", ent_id, ent_op)
eval_ood("MaxLogit (Max Wtd.)", ml_id, ml_op)
eval_ood("Energy (Prod.)", eng_id, eng_op)

w2, T2 = [0.4797, 0.5203], 0.8557
z2_id = w2[0]*z_res_ft + w2[1]*z_eff_ft
z2_op = w2[0]*z_res_op + w2[1]*z_eff_op
eval_ood("CNN-2 Energy", T2 * logsumexp(z2_id / T2, axis=1), T2 * logsumexp(z2_op / T2, axis=1))

rng = np.random.default_rng(42)
eng_ut, msp_ut = eng_op[is_utest], msp_op[is_utest]
d_auroc, d_fpr95 = [], []
for _ in range(500):
    i_id = rng.integers(0, len(eng_id), len(eng_id))
    i_oo = rng.integers(0, len(eng_ut), len(eng_ut))
    yb = np.concatenate([np.ones(len(i_id)), np.zeros(len(i_oo))])
    se = np.concatenate([eng_id[i_id], eng_ut[i_oo]])
    sm = np.concatenate([msp_id[i_id], msp_ut[i_oo]])
    d_auroc.append(roc_auc_score(yb, se) - roc_auc_score(yb, sm))
    fe, te, _ = roc_curve(yb, se)
    fm, tm, _ = roc_curve(yb, sm)
    d_fpr95.append((fe[min(np.searchsorted(te, 0.95), len(fe)-1)] - fm[min(np.searchsorted(tm, 0.95), len(fm)-1)]) * 100.0)
print(f"  unknown_test Energy - MSP: dAUROC={np.mean(d_auroc):+.4f} [{np.percentile(d_auroc,2.5):+.4f}, {np.percentile(d_auroc,97.5):+.4f}], dFPR95={np.mean(d_fpr95):+.2f} pp [{np.percentile(d_fpr95,2.5):+.2f}, {np.percentile(d_fpr95,97.5):+.2f}]")

print("\n========== M3: STAGE 1 & STAGE 2 GATES ON REAL field_test & unknown_test ==========")
from PIL import Image
from app.quality_gate import check_image_quality
from app.plant_gate import check_is_plant

cfg = yaml.safe_load((ROOT / "app/config.v2.yaml").read_text(encoding="utf-8"))
base_cfg = yaml.safe_load((ROOT / "ml/configs/experiment/base.yaml").read_text(encoding="utf-8"))
sources_map = base_cfg["sources"]
manifest = pd.read_csv(ROOT / "data/manifest_v2.csv", low_memory=False)

def resolve_img(row):
    cp = row.get("cache_path")
    if pd.notna(cp) and str(cp).strip():
        p = ROOT / str(cp)
        if p.exists():
            return p
    src = str(row.get("source", ""))
    rel = str(row.get("path", ""))
    if src in sources_map:
        p = ROOT / sources_map[src] / rel
        if p.exists():
            return p
    for cand in [ROOT / rel, ROOT / "data" / rel]:
        if cand.exists():
            return cand
    return None

def audit_gates(df_split, name, check_acc=False):
    found, q_blk, p_blk = 0, 0, 0
    q_r, p_r = {}, {}
    pass_flags = []
    for _, row in df_split.iterrows():
        ip = resolve_img(row)
        if ip is None:
            pass_flags.append(None)
            continue
        found += 1
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
            qr = check_image_quality(rgb, cfg)
            q_ok = qr.get("ok", qr.get("passed", True)) if isinstance(qr, dict) else getattr(qr, "passed", getattr(qr, "ok", True))
            if not q_ok:
                q_blk += 1
                rsn = qr.get("reason", str(qr)) if isinstance(qr, dict) else getattr(qr, "reason", "q_fail")
                q_r[str(rsn)] = q_r.get(str(rsn), 0) + 1
                pass_flags.append(False)
                continue
            pr = check_is_plant(rgb, cfg)
            p_ok = pr.get("ok", pr.get("is_plant", pr.get("passed", True))) if isinstance(pr, dict) else getattr(pr, "is_plant", getattr(pr, "passed", True))
            if not p_ok:
                p_blk += 1
                rsn = pr.get("reason", str(pr)) if isinstance(pr, dict) else getattr(pr, "reason", "p_fail")
                p_r[str(rsn)] = p_r.get(str(rsn), 0) + 1
                pass_flags.append(False)
                continue
            pass_flags.append(True)
    if found == 0:
        print(f"  {name}: 0/{len(df_split)} found on disk (sources={sources_map})")
        return
    passed = sum(1 for x in pass_flags if x is True)
    print(f"  {name}: located={found}/{len(df_split)} | Q-blocked={q_blk} ({q_blk/found*100:.2f}%, {q_r}) | P-blocked={p_blk} ({p_blk/found*100:.2f}%, {p_r}) | Passed={passed}/{found} ({passed/found*100:.2f}%, blocked={(found-passed)/found*100:.2f}%)")
    if check_acc and found == len(df_ft):
        p2f = dict(zip(df_split["path"], pass_flags))
        ap = np.array([bool(p2f.get(p, True)) for p in df_ft["path"]])
        print(f"    -> Ens-3 Top-1 on gate-PASSED ({ap.sum()}): {(pred_auto[ap] == y_ft[ap]).mean()*100:.2f}%")
        if (~ap).any():
            print(f"    -> Ens-3 Top-1 on gate-BLOCKED ({(~ap).sum()}): {(pred_auto[~ap] == y_ft[~ap]).mean()*100:.2f}%")

ft_rows = manifest[manifest["split"] == "field_test"].reset_index(drop=True)
audit_gates(ft_rows, "field_test (N=1,574)", check_acc=True)

op_rows = manifest[manifest["split"] == "other_pool"].reset_index(drop=True)
ut_rows = op_rows[op_rows["group_id"].astype(str).isin(test_groups)].reset_index(drop=True)
audit_gates(ut_rows, "unknown_test (N=5,501)", check_acc=False)
