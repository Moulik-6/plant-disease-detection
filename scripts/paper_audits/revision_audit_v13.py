import json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score, roc_curve
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ood_json = json.loads((ROOT / "results/stage3/ood_ablation_report.json").read_text(encoding="utf-8"))
uc_cfg = yaml.safe_load((ROOT / "ml/configs/labels/unified_classes.yaml").read_text(encoding="utf-8"))
all_classes = uc_cfg.get("classes", uc_cfg.get("unified_classes", list(uc_cfg.values()))) if isinstance(uc_cfg, dict) else list(uc_cfg)
crops = [c.split("___")[0] for c in all_classes]
uniq_crops = sorted(set(crops))

RUN_RES = ROOT / "runs/b_v2_resnet50/20261201_135846/eval"
RUN_EFF = ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/eval"
RUN_VIT = ROOT / "runs/b_v2_vit_b_16/20261201_142739/eval"
RUN_ENS = ROOT / "results/stage3/b_v2_ensemble/eval"

df_ft = pd.read_csv(RUN_ENS / "predictions_field_test.csv")
df_fv = pd.read_csv(RUN_ENS / "predictions_field_val.csv")
df_op = pd.read_csv(RUN_ENS / "predictions_other_pool.csv")
y_ft = df_ft["true_idx"].to_numpy(dtype=int)
y_fv = df_fv["true_idx"].to_numpy(dtype=int)

p_res_ft, p_eff_ft, p_vit_ft = np.load(RUN_RES/"probs_field_test.npy"), np.load(RUN_EFF/"probs_field_test.npy"), np.load(RUN_VIT/"probs_field_test.npy")
z_res_ft, z_eff_ft, z_vit_ft = np.load(RUN_RES/"logits_field_test.npy"), np.load(RUN_EFF/"logits_field_test.npy"), np.load(RUN_VIT/"logits_field_test.npy")
p_res_fv, p_eff_fv, p_vit_fv = np.load(RUN_RES/"probs_field_val.npy"), np.load(RUN_EFF/"probs_field_val.npy"), np.load(RUN_VIT/"probs_field_val.npy")
z_res_fv, z_eff_fv, z_vit_fv = np.load(RUN_RES/"logits_field_val.npy"), np.load(RUN_EFF/"logits_field_val.npy"), np.load(RUN_VIT/"logits_field_val.npy")
p_res_op, p_eff_op, p_vit_op = np.load(RUN_RES/"probs_other_pool.npy"), np.load(RUN_EFF/"probs_other_pool.npy"), np.load(RUN_VIT/"probs_other_pool.npy")
z_res_op, z_eff_op, z_vit_op = np.load(RUN_RES/"logits_other_pool.npy"), np.load(RUN_EFF/"logits_other_pool.npy"), np.load(RUN_VIT/"logits_other_pool.npy")

w = ood_json.get("config", {}).get("weights", [0.23103831256354718, 0.3035288108202008, 0.46543287661625204])
T = float(ood_json.get("config", {}).get("temperature", 0.8220114681818518))

p_cal_ft = softmax(np.log(np.clip(w[0]*p_res_ft + w[1]*p_eff_ft + w[2]*p_vit_ft, 1e-12, 1.0)) / T, axis=1)
p_cal_fv = softmax(np.log(np.clip(w[0]*p_res_fv + w[1]*p_eff_fv + w[2]*p_vit_fv, 1e-12, 1.0)) / T, axis=1)
p_cal_op = softmax(np.log(np.clip(w[0]*p_res_op + w[1]*p_eff_op + w[2]*p_vit_op, 1e-12, 1.0)) / T, axis=1)

z_w_ft = w[0]*z_res_ft + w[1]*z_eff_ft + w[2]*z_vit_ft
z_w_fv = w[0]*z_res_fv + w[1]*z_eff_fv + w[2]*z_vit_fv
z_w_op = w[0]*z_res_op + w[1]*z_eff_op + w[2]*z_vit_op

pred_auto = p_cal_ft.argmax(1)
pred_crop = np.zeros_like(pred_auto)
true_crops_ft = np.array([crops[i] for i in y_ft])
for i in range(len(y_ft)):
    valid = [j for j, cr in enumerate(crops) if cr == true_crops_ft[i]]
    pred_crop[i] = valid[int(np.argmax(p_cal_ft[i, valid]))]

print("========== M1: MATCHED-COVERAGE COMPARISON ON field_test ==========")
msp_ft = p_cal_ft.max(1)
eng_ft = T * logsumexp(z_w_ft / T, axis=1)
dual_keep = (msp_ft >= 0.43254680336411044) & (eng_ft >= 4.0256)
k_keep = int(dual_keep.sum())
top_msp_idx = np.argsort(-msp_ft)[:k_keep]
print(f"  Dual keep count: {k_keep}/{len(y_ft)} ({dual_keep.mean()*100:.2f}% cov)")
print(f"  At matched 87.36% cov -> MSP-only Acc={(pred_auto[top_msp_idx]==y_ft[top_msp_idx]).mean()*100:.2f}%, Dual (MSP+Energy) Acc={(pred_auto[dual_keep]==y_ft[dual_keep]).mean()*100:.2f}%, Dual+Crop-Cond Acc={(pred_crop[dual_keep]==y_ft[dual_keep]).mean()*100:.2f}%")
print(f"  At 100% cov           -> Auto={(pred_auto==y_ft).mean()*100:.2f}%, Crop-All={(pred_crop==y_ft).mean()*100:.2f}%")

print("\n========== M2: REALISTIC WRONG-CROP RATE (5% & 10%) ON field_test ==========")
ft_crop_cls_counts = pd.Series(y_ft).groupby(true_crops_ft).nunique().to_dict()
multi8_mask = np.array([ft_crop_cls_counts[cr] >= 2 for cr in true_crops_ft])
crop_mass_ft = np.column_stack([p_cal_ft[:, [j for j, cr in enumerate(crops) if cr == cn]].sum(axis=1) for cn in uniq_crops])
top_crop_ft = crop_mass_ft.argmax(axis=1)

for cohort_name, cmask in [("All 14 crops (N=1,574)", np.ones(len(y_ft), dtype=bool)), ("8 multi-disease field crops (N=1,274)", multi8_mask)]:
    idxs = np.where(cmask)[0]
    acc_auto = (pred_auto[idxs] == y_ft[idxs]).mean()
    acc_oracle = (pred_crop[idxs] == y_ft[idxs]).mean()
    fb_correct_on_wrong = []
    for i in idxs:
        tc_i = uniq_crops.index(true_crops_ft[i])
        auto_ok = float(pred_auto[i] == y_ft[i])
        hits = []
        for wc_i in range(len(uniq_crops)):
            if wc_i == tc_i: continue
            caught = (top_crop_ft[i] != wc_i) and (crop_mass_ft[i, wc_i] < 0.25)
            hits.append(auto_ok if caught else 0.0)
        fb_correct_on_wrong.append(np.mean(hits))
    acc_wrong_with_fb = float(np.mean(fb_correct_on_wrong))
    print(f"  [{cohort_name}] Auto={acc_auto*100:.2f}%, Oracle-Crop={acc_oracle*100:.2f}%, Wrong-Crop w/ Auto-Fallback={acc_wrong_with_fb*100:.2f}%")
    for err_r in [0.05, 0.10]:
        no_fb = (1.0 - err_r) * acc_oracle
        with_fb = (1.0 - err_r) * acc_oracle + err_r * acc_wrong_with_fb
        print(f"    Wrong-crop rate {int(err_r*100):2d}% -> Hard mask (no fallback): {no_fb*100:.2f}% | With guardrail auto-fallback: {with_fb*100:.2f}%")

print("\n========== M3: VALIDATION AUDIT (field_val GUARDRAIL & unknown_val vs unknown_test OOD) ==========")
true_crops_fv = np.array([crops[i] for i in y_fv])
crop_mass_fv = np.column_stack([p_cal_fv[:, [j for j, cr in enumerate(crops) if cr == cn]].sum(axis=1) for cn in uniq_crops])
top_crop_fv = crop_mass_fv.argmax(axis=1)
fa_fv = sum(1 for i in range(len(y_fv)) if top_crop_fv[i] != uniq_crops.index(true_crops_fv[i]) and crop_mass_fv[i, uniq_crops.index(true_crops_fv[i])] < 0.25)
wt_fv, wc_fv = 0, 0
for i in range(len(y_fv)):
    tc_i = uniq_crops.index(true_crops_fv[i])
    for wc_i in range(len(uniq_crops)):
        if wc_i == tc_i: continue
        wt_fv += 1
        if top_crop_fv[i] != wc_i and crop_mass_fv[i, wc_i] < 0.25:
            wc_fv += 1
print(f"  field_val (N={len(y_fv)}) guardrail @ 0.25: valid-crop false alerts = {fa_fv}/{len(y_fv)} ({fa_fv/len(y_fv)*100:.2f}%) | wrong-crop caught = {wc_fv}/{wt_fv} ({wc_fv/wt_fv*100:.2f}%)")

from ml.analysis.calibrate import split_other_pool_by_group
_, _, u_val_meta, u_test_meta = split_other_pool_by_group(p_cal_op, df_op.to_dict("records"))
val_groups = set(str(r.get("group_id", "") or r.get("path", "")) for r in u_val_meta)
test_groups = set(str(r.get("group_id", "") or r.get("path", "")) for r in u_test_meta)
is_uval = df_op["group_id"].astype(str).isin(val_groups).to_numpy()
is_utest = df_op["group_id"].astype(str).isin(test_groups).to_numpy()

def ood_stats(id_s, oo_s):
    y = np.concatenate([np.ones(len(id_s)), np.zeros(len(oo_s))])
    s = np.concatenate([id_s, oo_s])
    au = roc_auc_score(y, s)
    fp, tp, _ = roc_curve(y, s)
    f95 = fp[min(np.searchsorted(tp, 0.95), len(fp) - 1)] * 100.0
    return au, f95

def neg_jsd(p1, p2, p3):
    pm = np.clip((p1 + p2 + p3) / 3.0, 1e-12, 1.0)
    kl = lambda p: (np.clip(p, 1e-12, 1.0) * np.log(np.clip(p, 1e-12, 1.0) / pm)).sum(axis=1)
    return -(kl(p1) + kl(p2) + kl(p3)) / 3.0

scorers = [
    ("Calibrated MSP", p_cal_fv.max(1), p_cal_ft.max(1), p_cal_op.max(1)),
    ("Neg. Disagr. (-JSD)", neg_jsd(p_res_fv, p_eff_fv, p_vit_fv), neg_jsd(p_res_ft, p_eff_ft, p_vit_ft), neg_jsd(p_res_op, p_eff_op, p_vit_op)),
    ("Negative Entropy", (p_cal_fv*np.log(np.clip(p_cal_fv,1e-12,1))).sum(1), (p_cal_ft*np.log(np.clip(p_cal_ft,1e-12,1))).sum(1), (p_cal_op*np.log(np.clip(p_cal_op,1e-12,1))).sum(1)),
    ("MaxLogit (Wtd. Sum)", w[0]*z_res_fv.max(1)+w[1]*z_eff_fv.max(1)+w[2]*z_vit_fv.max(1), w[0]*z_res_ft.max(1)+w[1]*z_eff_ft.max(1)+w[2]*z_vit_ft.max(1), w[0]*z_res_op.max(1)+w[1]*z_eff_op.max(1)+w[2]*z_vit_op.max(1)),
    ("MaxLogit (Max Wtd.)", z_w_fv.max(1), z_w_ft.max(1), z_w_op.max(1)),
    ("Energy (Prod.)", T*logsumexp(z_w_fv/T, axis=1), T*logsumexp(z_w_ft/T, axis=1), T*logsumexp(z_w_op/T, axis=1)),
]
print("  Zero-cost scorer validation (field_val vs unknown_val) -> test (field_test vs unknown_test):")
for name, s_fv, s_ft, s_op in scorers:
    au_v, f_v = ood_stats(s_fv, s_op[is_uval])
    au_t, f_t = ood_stats(s_ft, s_op[is_utest])
    print(f"    {name:22s} | VAL: AUROC={au_v:.4f} FPR95={f_v:.2f}% | TEST(5501): AUROC={au_t:.4f} FPR95={f_t:.2f}%")

print("\n========== M4: PAIRWISE BACKBONE ERROR CORRELATION & DISAGREEMENT ==========")
for split_lbl, p1, p2, p3, y in [
    ("field_val", p_res_fv, p_eff_fv, p_vit_fv, y_fv),
    ("field_test", p_res_ft, p_eff_ft, p_vit_ft, y_ft),
]:
    e1, e2, e3 = (p1.argmax(1) != y).astype(float), (p2.argmax(1) != y).astype(float), (p3.argmax(1) != y).astype(float)
    print(f"  {split_lbl:10s}: ErrCorr(Res,Eff)={np.corrcoef(e1,e2)[0,1]:.3f} (disagr {(p1.argmax(1)!=p2.argmax(1)).mean()*100:.1f}%) | ErrCorr(Res,ViT)={np.corrcoef(e1,e3)[0,1]:.3f} (disagr {(p1.argmax(1)!=p3.argmax(1)).mean()*100:.1f}%) | ErrCorr(Eff,ViT)={np.corrcoef(e2,e3)[0,1]:.3f} (disagr {(p2.argmax(1)!=p3.argmax(1)).mean()*100:.1f}%)")

print("\n========== MINOR: CORN ERROR COUNT (28 vs 29) & MEDIUM CONFIDENCE CONFOUND ==========")
corn_gls = all_classes.index("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot")
corn_nlb = all_classes.index("Corn_(maize)___Northern_Leaf_Blight")
g2n = int(((y_ft == corn_gls) & (pred_auto == corn_nlb)).sum())
n2g = int(((y_ft == corn_nlb) & (pred_auto == corn_gls)).sum())
print(f"  From calibrated p_cal_ft: GLS->NLB={g2n}, NLB->GLS={n2g}, total={g2n+n2g}")
g2n_csv = int(((df_ft["true_idx"] == corn_gls) & (df_ft["pred_idx"] == corn_nlb)).sum())
n2g_csv = int(((df_ft["true_idx"] == corn_nlb) & (df_ft["pred_idx"] == corn_gls)).sum())
print(f"  From predictions_field_test.csv: GLS->NLB={g2n_csv}, NLB->GLS={n2g_csv}, total={g2n_csv+n2g_csv}")
tom_sep = all_classes.index("Tomato___Septoria_leaf_spot")
tom_bac = all_classes.index("Tomato___Bacterial_spot")
s2b = int(((y_ft == tom_sep) & (pred_auto == tom_bac)).sum())
b2s = int(((y_ft == tom_bac) & (pred_auto == tom_sep)).sum())
print(f"  Tomato Septoria<->Bacterial spot: Sep->Bac={s2b}, Bac->Sep={b2s}, total={s2b+b2s}")

df_ft_chk = df_ft.copy()
df_ft_chk["cal_ok"] = (pred_auto == y_ft)
df_ft_chk["conf_lvl"] = df_ft_chk["confidence_level"].fillna("high")
print("\n  Accuracy by source x confidence_level:")
print(df_ft_chk.groupby(["source", "conf_lvl"]).agg(n=("cal_ok", "count"), acc=("cal_ok", lambda x: round(x.mean()*100, 2))))
print("\n  Accuracy on medium-confidence classes:")
print(df_ft_chk[df_ft_chk["conf_lvl"] == "medium"].groupby(["source", "true_label"]).agg(n=("cal_ok", "count"), acc=("cal_ok", lambda x: round(x.mean()*100, 2))))

print("\n========== M8: UNIFIED SINGLE-SESSION CPU LATENCY + CLEAN QUINT8 ==========")
try:
    import torch
    import onnxruntime as ort
    from PIL import Image
    from app.quality_gate import check_image_quality
    from app.plant_gate import check_is_plant
    from ml.analysis.gradcam import get_target_layers_and_transform, load_model_and_classes
    from pytorch_grad_cam import GradCAM

    cfg = yaml.safe_load((ROOT / "app/config.v2.yaml").read_text(encoding="utf-8"))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    s_res = ort.InferenceSession("runs/onnx/resnet50.onnx", sess_options=so, providers=["CPUExecutionProvider"])
    s_eff = ort.InferenceSession("runs/onnx/efficientnet_v2_s.onnx", sess_options=so, providers=["CPUExecutionProvider"])
    s_vit = ort.InferenceSession("runs/onnx/vit_b_16.onnx", sess_options=so, providers=["CPUExecutionProvider"])
    s_vit_q = ort.InferenceSession("runs/onnx/vit_b_16_int8.onnx", sess_options=so, providers=["CPUExecutionProvider"])

    in_r, in_e, in_v, in_vq = s_res.get_inputs()[0].name, s_eff.get_inputs()[0].name, s_vit.get_inputs()[0].name, s_vit_q.get_inputs()[0].name

    rng_im = np.random.default_rng(42)
    arr_im = np.zeros((480, 640, 3), dtype=np.uint8)
    arr_im[:, :, 1] = rng_im.integers(90, 180, size=(480, 640), dtype=np.uint8)
    arr_im[:, :, 0] = rng_im.integers(30, 80, size=(480, 640), dtype=np.uint8)
    arr_im[:, :, 2] = rng_im.integers(25, 70, size=(480, 640), dtype=np.uint8)
    pil_im = Image.fromarray(arr_im)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def prep_tensor(im):
        rz = im.resize((224, 224), Image.BILINEAR)
        x = np.asarray(rz, dtype=np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]
        return (x - mean) / std

    dummy = prep_tensor(pil_im)

    def bench(fn, name, n_warm=5, n_run=30):
        for _ in range(n_warm): fn()
        ts = []
        for _ in range(n_run):
            t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000.0)
        print(f"  {name:42s}: median={np.median(ts):6.2f} ms (p95={np.percentile(ts,95):6.2f} ms)")
        return float(np.median(ts))

    t_gate = bench(lambda: (check_image_quality(pil_im, cfg), check_is_plant(pil_im, cfg)), "Stages 1-2: Quality + Plant Gates")
    t_prep = bench(lambda: prep_tensor(pil_im), "Preprocess (640x480 -> 224x224 norm)")
    t_res  = bench(lambda: s_res.run(None, {in_r: dummy}), "ONNX FP32 ResNet-50")
    t_eff  = bench(lambda: s_eff.run(None, {in_e: dummy}), "ONNX FP32 EfficientNetV2-S")
    t_vit  = bench(lambda: s_vit.run(None, {in_v: dummy}), "ONNX FP32 ViT-B/16")
    t_vitq = bench(lambda: s_vit_q.run(None, {in_vq: dummy}), "ONNX QUInt8 ViT-B/16 (clean single-sess)")

    def run_2cnn():
        z1 = s_res.run(None, {in_r: dummy})[0]; z2 = s_eff.run(None, {in_e: dummy})[0]
        p1, p2 = softmax(z1, axis=1), softmax(z2, axis=1)
        _ = 0.8557 * logsumexp((0.4797*z1 + 0.5203*z2)/0.8557, axis=1)
        return softmax(np.log(np.clip(0.4797*p1 + 0.5203*p2, 1e-12, 1.0))/0.8557, axis=1)

    def run_3fp32():
        z1 = s_res.run(None, {in_r: dummy})[0]; z2 = s_eff.run(None, {in_e: dummy})[0]; z3 = s_vit.run(None, {in_v: dummy})[0]
        p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
        _ = T * logsumexp((w[0]*z1 + w[1]*z2 + w[2]*z3)/T, axis=1)
        return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0))/T, axis=1)

    def run_3q8():
        z1 = s_res.run(None, {in_r: dummy})[0]; z2 = s_eff.run(None, {in_e: dummy})[0]; z3 = s_vit_q.run(None, {in_vq: dummy})[0]
        p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
        _ = T * logsumexp((w[0]*z1 + w[1]*z2 + w[2]*z3)/T, axis=1)
        return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0))/T, axis=1)

    t_2cnn = bench(run_2cnn, "2-CNN ONNX Serving (Res+Eff+Fusion)")
    t_3fp  = bench(run_3fp32, "3-Model FP32 ONNX Serving (All 3+Fusion)")
    t_3q8  = bench(run_3q8, "3-Model Hybrid QUInt8 ONNX (clean sess)")

    def run_e2e_nocam():
        check_image_quality(pil_im, cfg); check_is_plant(pil_im, cfg)
        x = prep_tensor(pil_im)
        z1 = s_res.run(None, {in_r: x})[0]; z2 = s_eff.run(None, {in_e: x})[0]; z3 = s_vit.run(None, {in_v: x})[0]
        p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
        _ = T * logsumexp((w[0]*z1 + w[1]*z2 + w[2]*z3)/T, axis=1)
        return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0))/T, axis=1)

    t_e2e = bench(run_e2e_nocam, "End-to-End ONNX (Gates+Prep+3-Model)")

    torch.set_num_threads(4)
    res_model, _, _ = load_model_and_classes("ml/configs/experiment/b_v2_resnet50.yaml", "runs/b_v2_resnet50/20261201_135846/best.pth", torch.device("cpu"))
    res_model.eval()
    t_layers, r_tf = get_target_layers_and_transform(res_model, "resnet50")
    cam_obj = GradCAM(model=res_model, target_layers=t_layers, reshape_transform=r_tf)
    t_in = torch.from_numpy(dummy)

    t_cam = bench(lambda: cam_obj(input_tensor=t_in), "Grad-CAM Stage (ResNet-50 layer4[-1])", n_warm=3, n_run=15)
    t_e2e_cam = bench(lambda: (run_e2e_nocam(), cam_obj(input_tensor=t_in)), "End-to-End ONNX + Grad-CAM (Measured)", n_warm=3, n_run=15)
    print(f"  Additive check: E2E_noCAM ({t_e2e:.2f}) + GradCAM ({t_cam:.2f}) = {t_e2e+t_cam:.2f} ms vs Measured E2E+CAM ({t_e2e_cam:.2f} ms)")
    print(f"  QUInt8 clean single-session ViT speedup: {t_vit/t_vitq:.2f}x | Hybrid 3-Model speedup: {t_3fp/t_3q8:.2f}x")
    print(f"  3-Model FP32 / 2-CNN ratio: {t_3fp/t_2cnn:.2f}x")
except Exception as e:
    print("  Unified latency benchmark error:", repr(e))
