import gc, json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, roc_curve
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ood_json = json.loads((ROOT / "results/stage3/ood_ablation_report.json").read_text(encoding="utf-8"))
uc_cfg = yaml.safe_load((ROOT / "ml/configs/labels/unified_classes.yaml").read_text(encoding="utf-8"))
all_classes = uc_cfg.get("classes", uc_cfg.get("unified_classes", list(uc_cfg.values()))) if isinstance(uc_cfg, dict) else list(uc_cfg)

RUN_RES = ROOT / "runs/b_v2_resnet50/20261201_135846/eval"
RUN_EFF = ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/eval"
RUN_VIT = ROOT / "runs/b_v2_vit_b_16/20261201_142739/eval"
RUN_ENS = ROOT / "results/stage3/b_v2_ensemble/eval"

df_ft = pd.read_csv(RUN_ENS / "predictions_field_test.csv")
df_fv = pd.read_csv(RUN_ENS / "predictions_field_val.csv")
df_op = pd.read_csv(RUN_ENS / "predictions_other_pool.csv")
y_ft = df_ft["true_idx"].to_numpy(dtype=int)
y_fv = df_fv["true_idx"].to_numpy(dtype=int)
grp_ft = df_ft["group_id"].astype(str).to_numpy()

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

from ml.analysis.calibrate import split_other_pool_by_group
_, _, u_val_meta, u_test_meta = split_other_pool_by_group(p_cal_op, df_op.to_dict("records"))
test_groups = set(str(r.get("group_id", "") or r.get("path", "")) for r in u_test_meta)
is_utest = df_op["group_id"].astype(str).isin(test_groups).to_numpy()
grp_ut = df_op.loc[is_utest, "group_id"].astype(str).to_numpy()

print("========== MAJOR 1: COVERAGE-MATCHED UNKNOWN REJECTION (MSP-ONLY vs DUAL @ 87.36%) ==========")
msp_ft, msp_fv, msp_ut = p_cal_ft.max(1), p_cal_fv.max(1), p_cal_op[is_utest].max(1)
eng_ft, eng_fv, eng_ut = T * logsumexp(z_w_ft / T, axis=1), T * logsumexp(z_w_fv / T, axis=1), T * logsumexp(z_w_op[is_utest] / T, axis=1)

tau_msp_90, tau_eng_90 = 0.43254680336411044, 4.0256
dual_keep_ft = (msp_ft >= tau_msp_90) & (eng_ft >= tau_eng_90)
dual_keep_fv = (msp_fv >= tau_msp_90) & (eng_fv >= tau_eng_90)
dual_rej_ut = (msp_ut < tau_msp_90) | (eng_ut < tau_eng_90)
cov_ft_dual = dual_keep_ft.mean()
cov_fv_dual = dual_keep_fv.mean()

tau_msp_exact_ft = float(np.quantile(msp_ft, 1.0 - cov_ft_dual))
msp_keep_exact_ft = (msp_ft >= tau_msp_exact_ft)
msp_rej_exact_ut = (msp_ut < tau_msp_exact_ft)

tau_msp_val_matched = float(np.quantile(msp_fv, 1.0 - cov_fv_dual))
msp_keep_val_ft = (msp_ft >= tau_msp_val_matched)
msp_rej_val_ut = (msp_ut < tau_msp_val_matched)

tau_eng_exact_ft = float(np.quantile(eng_ft, 1.0 - cov_ft_dual))
eng_rej_exact_ut = (eng_ut < tau_eng_exact_ft)

pred_auto = p_cal_ft.argmax(1)
print(f"  Dual (MSP>=0.4325 & E>=4.0256): field_val cov={cov_fv_dual*100:.2f}%, field_test cov={cov_ft_dual*100:.2f}%, Acc={(pred_auto[dual_keep_ft]==y_ft[dual_keep_ft]).mean()*100:.2f}%, unk_rej={dual_rej_ut.mean()*100:.2f}%")
print(f"  MSP-only (val-matched cov, tau={tau_msp_val_matched:.4f}): field_test cov={msp_keep_val_ft.mean()*100:.2f}%, Acc={(pred_auto[msp_keep_val_ft]==y_ft[msp_keep_val_ft]).mean()*100:.2f}%, unk_rej={msp_rej_val_ut.mean()*100:.2f}%")
print(f"  MSP-only (exact 87.36% test cov, tau={tau_msp_exact_ft:.4f}): field_test cov={msp_keep_exact_ft.mean()*100:.2f}%, Acc={(pred_auto[msp_keep_exact_ft]==y_ft[msp_keep_exact_ft]).mean()*100:.2f}%, unk_rej={msp_rej_exact_ut.mean()*100:.2f}%")
print(f"  Energy-only (exact 87.36% test cov, tau={tau_eng_exact_ft:.4f}): field_test cov={(eng_ft>=tau_eng_exact_ft).mean()*100:.2f}%, Acc={(pred_auto[eng_ft>=tau_eng_exact_ft]==y_ft[eng_ft>=tau_eng_exact_ft]).mean()*100:.2f}%, unk_rej={eng_rej_exact_ut.mean()*100:.2f}%")

rng = np.random.default_rng(42)
u_ut = np.unique(grp_ut); g2u = {g: np.where(grp_ut == g)[0] for g in u_ut}
d_rej = []
for _ in range(1000):
    idx = np.concatenate([g2u[g] for g in rng.choice(u_ut, len(u_ut), replace=True)])
    d_rej.append((dual_rej_ut[idx].mean() - msp_rej_exact_ut[idx].mean()) * 100.0)
obs_d_rej = (dual_rej_ut.mean() - msp_rej_exact_ut.mean()) * 100.0
print(f"  Paired Dual - MSP-only unk_rej @ matched 87.36% cov: obs={obs_d_rej:+.2f} pp (1000-cluster 95% CI [{np.percentile(d_rej,2.5):+.2f}, {np.percentile(d_rej,97.5):+.2f}])")

print("\n========== MINOR: TOMATO SEPTORIA <-> BACTERIAL SPOT (CSV vs CALIBRATED) ==========")
tom_sep = all_classes.index("Tomato___Septoria_leaf_spot")
tom_bac = all_classes.index("Tomato___Bacterial_spot")
s2b_cal = int(((y_ft == tom_sep) & (pred_auto == tom_bac)).sum())
b2s_cal = int(((y_ft == tom_bac) & (pred_auto == tom_sep)).sum())
s2b_csv = int(((df_ft["true_idx"] == tom_sep) & (df_ft["pred_idx"] == tom_bac)).sum())
b2s_csv = int(((df_ft["true_idx"] == tom_bac) & (df_ft["pred_idx"] == tom_sep)).sum())
print(f"  Calibrated p_cal_ft: Sep->Bac={s2b_cal}, Bac->Sep={b2s_cal}, total={s2b_cal+b2s_cal}")
print(f"  Saved CSV pred_idx:  Sep->Bac={s2b_csv}, Bac->Sep={b2s_csv}, total={s2b_csv+b2s_csv}")
print(f"  Diff between p_cal_ft.argmax(1) and df_ft['pred_idx']: {(pred_auto != df_ft['pred_idx'].to_numpy()).sum()} images")

print("\n========== MINOR: 10,000-DRAW CLUSTER BOOTSTRAP RAW P-VALUES & MONOTONIC HOLM ==========")
p_cnn_ft = softmax(np.log(np.clip(0.4797*p_res_ft + 0.5203*p_eff_ft, 1e-12, 1.0)) / 0.8557, axis=1)
_, first_idx = np.unique(grp_ft, return_index=True)
first_idx = np.sort(first_idx)

def boot10k(pairs, fam_name):
    uniq = np.unique(grp_ft)
    g_ids_int = pd.Categorical(grp_ft, categories=uniq).codes
    n_u = len(uniq)
    rows = []
    for name, pa, pb in pairs:
        ca = (pa == y_ft).astype(np.float64)
        cb = (pb == y_ft).astype(np.float64)
        da = np.bincount(g_ids_int, weights=ca - cb, minlength=n_u)
        sz = np.bincount(g_ids_int, minlength=n_u).astype(np.float64)
        obs = (ca.mean() - cb.mean()) * 100.0
        rng_l = np.random.default_rng(42)
        diffs = []
        for _ in range(10):
            draws = rng_l.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=1000)
            diffs.append(((draws @ da) / (draws @ sz)) * 100.0)
        diffs = np.concatenate(diffs)
        p_raw = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        ca1, cb1 = (pa[first_idx] == y_ft[first_idx]), (pb[first_idx] == y_ft[first_idx])
        b1, c1 = int((ca1 & ~cb1).sum()), int((~ca1 & cb1).sum())
        p_mc1 = float(binomtest(b1, b1 + c1, 0.5).pvalue) if (b1 + c1) > 0 else 1.0
        rows.append((name, obs, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), p_raw, p_mc1))
    def holm_monotonic(pvals):
        m = len(pvals)
        order = np.argsort(pvals)
        adj = np.zeros(m)
        running_max = 0.0
        for rank, idx in enumerate(order):
            running_max = max(running_max, min(1.0, pvals[idx] * (m - rank)))
            adj[idx] = running_max
        return adj
    h_boot = holm_monotonic([r[4] for r in rows])
    h_mc1 = holm_monotonic([r[5] for r in rows])
    print(f"  [{fam_name} ({len(rows)} tests, 10,000 cluster draws)]")
    for i, (name, obs, lo, hi, pr, pm) in enumerate(rows):
        pr_str = f"{pr:.4f}" if pr >= 0.0001 else "<0.0001"
        hb_str = f"{h_boot[i]:.4f}" if h_boot[i] >= 0.0004 else "<0.001"
        print(f"    {name:30s}: obs={obs:+.2f}pp [{lo:+.2f}, {hi:+.2f}] | raw p_boot={pr_str} (Holm={hb_str}) | 1-per-cluster p={pm:.4g} (Holm={h_mc1[i]:.4g})")

boot10k([
    ("Ens-3 vs EffNetV2-S", pred_auto, p_eff_ft.argmax(1)),
    ("Ens-3 vs ViT-B/16",   pred_auto, p_vit_ft.argmax(1)),
    ("Ens-3 vs ResNet-50",  pred_auto, p_res_ft.argmax(1)),
    ("Ens-3 vs CNN-2",      pred_auto, p_cnn_ft.argmax(1)),
], "Family 1: Primary Ensemble")

abl_pairs = []
for lbl, pat in [
    ("EffNetV2-S vs No EMA/CutMix", "runs/b_v2_ablation_no_ema_cutmix_efficientnet_v2_s/*/eval/probs_field_test.npy"),
    ("EffNetV2-S vs No PhoneAug",   "runs/b_v2_ablation_no_phone_efficientnet_v2_s/*/eval/probs_field_test.npy"),
    ("EffNetV2-S vs Light B0",      "runs/b_v2_light_efficientnet_b0/*/eval/probs_field_test.npy"),
]:
    m = sorted(ROOT.glob(pat))
    if m:
        abl_pairs.append((lbl, p_eff_ft.argmax(1), np.load(m[-1]).argmax(1)))
boot10k(abl_pairs, "Family 2: EffNetV2-S Ablations")

print("\n========== MAJOR 2: APPLES-TO-APPLES ISOLATED PYTORCH vs ONNX SERVING BENCHMARK ==========")
try:
    import torch
    import onnxruntime as ort
    from PIL import Image
    from app.quality_gate import check_image_quality
    from app.plant_gate import check_is_plant
    from ml.src.models import build_model
    from ml.analysis.gradcam import get_target_layers_and_transform
    from pytorch_grad_cam import GradCAM

    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT / "app/config.v2.yaml").read_text(encoding="utf-8"))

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

    dummy_np = prep_tensor(pil_im)
    dummy_pt = torch.from_numpy(dummy_np)

    def make_ort(path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])

    def load_pt(arch, ckpt_path):
        m = build_model(arch, num_classes=38, pretrained=False, dropout=0.2)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("ema_state_dict", ck.get("model_state_dict", ck))
        m.load_state_dict(sd, strict=False)
        m.eval()
        return m

    def bench(fn, name, n_warm=5, n_run=30):
        for _ in range(n_warm): fn()
        ts = []
        for _ in range(n_run):
            t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000.0)
        med, p95 = float(np.median(ts)), float(np.percentile(ts, 95))
        print(f"  {name:42s}: median={med:6.2f} ms (p95={p95:6.2f} ms)")
        return med

    t_gate = bench(lambda: (check_image_quality(pil_im, cfg), check_is_plant(pil_im, cfg)), "Stages 1-2: Quality + Plant Gates")
    t_prep = bench(lambda: prep_tensor(pil_im), "Preprocess (640x480 -> 224x224 norm)")

    res_ckpt = "runs/b_v2_resnet50/20261201_135846/best.pth"
    eff_ckpt = "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth"
    vit_ckpt = "runs/b_v2_vit_b_16/20261201_142739/best.pth"

    single_res = {}
    for label, arch, ckpt, onnx_p in [
        ("ResNet-50", "resnet50", res_ckpt, "runs/onnx/resnet50.onnx"),
        ("EfficientNetV2-S", "efficientnet_v2_s", eff_ckpt, "runs/onnx/efficientnet_v2_s.onnx"),
        ("ViT-B/16", "vit_b_16", vit_ckpt, "runs/onnx/vit_b_16.onnx"),
    ]:
        m_pt = load_pt(arch, ckpt)
        with torch.inference_mode():
            tp = bench(lambda: m_pt(dummy_pt), f"PyTorch FP32 {label} (isolated)")
        del m_pt; gc.collect()
        s_ox = make_ort(onnx_p); in_n = s_ox.get_inputs()[0].name
        to = bench(lambda: s_ox.run(None, {in_n: dummy_np}), f"ONNX FP32    {label} (isolated)")
        del s_ox; gc.collect()
        single_res[label] = (tp, to)
        print(f"    -> {label} speedup: {tp/to:.2f}x")

    s_vq = make_ort("runs/onnx/vit_b_16_int8.onnx"); in_vq = s_vq.get_inputs()[0].name
    t_vq = bench(lambda: s_vq.run(None, {in_vq: dummy_np}), "ONNX QUInt8  ViT-B/16 (isolated)")
    del s_vq; gc.collect()
    print(f"    -> ViT QUInt8 vs FP32 ONNX speedup: {single_res['ViT-B/16'][1]/t_vq:.2f}x")

    m_r, m_e = load_pt("resnet50", res_ckpt), load_pt("efficientnet_v2_s", eff_ckpt)
    with torch.inference_mode():
        t_2cnn_pt = bench(lambda: (m_r(dummy_pt), m_e(dummy_pt)), "PyTorch FP32 2-CNN Tier (isolated)")
    del m_r, m_e; gc.collect()

    s_r, s_e = make_ort("runs/onnx/resnet50.onnx"), make_ort("runs/onnx/efficientnet_v2_s.onnx")
    ir, ie = s_r.get_inputs()[0].name, s_e.get_inputs()[0].name
    def fn_2cnn_ox():
        z1 = s_r.run(None, {ir: dummy_np})[0]; z2 = s_e.run(None, {ie: dummy_np})[0]
        p1, p2 = softmax(z1, axis=1), softmax(z2, axis=1)
        _ = 0.8557 * logsumexp((0.4797*z1 + 0.5203*z2)/0.8557, axis=1)
        return softmax(np.log(np.clip(0.4797*p1 + 0.5203*p2, 1e-12, 1.0))/0.8557, axis=1)
    t_2cnn_ox = bench(fn_2cnn_ox, "ONNX FP32    2-CNN Tier (isolated)")
    print(f"    -> 2-CNN speedup: {t_2cnn_pt/t_2cnn_ox:.2f}x")

    s_v = make_ort("runs/onnx/vit_b_16.onnx"); iv = s_v.get_inputs()[0].name
    def fn_3ens_ox():
        z1 = s_r.run(None, {ir: dummy_np})[0]; z2 = s_e.run(None, {ie: dummy_np})[0]; z3 = s_v.run(None, {iv: dummy_np})[0]
        p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
        _ = T * logsumexp((w[0]*z1 + w[1]*z2 + w[2]*z3)/T, axis=1)
        return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0))/T, axis=1)
    t_3ens_ox = bench(fn_3ens_ox, "ONNX FP32    3-Model Ensemble (3-sess)")

    def fn_e2e_ox():
        check_image_quality(pil_im, cfg); check_is_plant(pil_im, cfg)
        x = prep_tensor(pil_im)
        z1 = s_r.run(None, {ir: x})[0]; z2 = s_e.run(None, {ie: x})[0]; z3 = s_v.run(None, {iv: x})[0]
        p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
        _ = T * logsumexp((w[0]*z1 + w[1]*z2 + w[2]*z3)/T, axis=1)
        return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0))/T, axis=1)
    t_e2e_ox = bench(fn_e2e_ox, "End-to-End ONNX (Gates+Prep+3-Model)")
    del s_v; gc.collect()

    s_vq = make_ort("runs/onnx/vit_b_16_int8.onnx"); ivq = s_vq.get_inputs()[0].name
    def fn_3hyb_ox():
        z1 = s_r.run(None, {ir: dummy_np})[0]; z2 = s_e.run(None, {ie: dummy_np})[0]; z3 = s_vq.run(None, {ivq: dummy_np})[0]
        p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
        _ = T * logsumexp((w[0]*z1 + w[1]*z2 + w[2]*z3)/T, axis=1)
        return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0))/T, axis=1)
    t_3hyb_ox = bench(fn_3hyb_ox, "ONNX Hybrid  3-Model QUInt8 (3-sess)")
    del s_r, s_e, s_vq; gc.collect()

    m_r, m_e, m_v = load_pt("resnet50", res_ckpt), load_pt("efficientnet_v2_s", eff_ckpt), load_pt("vit_b_16", vit_ckpt)
    with torch.inference_mode():
        t_3ens_pt = bench(lambda: (m_r(dummy_pt), m_e(dummy_pt), m_v(dummy_pt)), "PyTorch FP32 3-Model Ensemble (3-mod)")
    del m_e, m_v; gc.collect()

    t_layers, r_tf = get_target_layers_and_transform(m_r, "resnet50")
    cam_obj = GradCAM(model=m_r, target_layers=t_layers, reshape_transform=r_tf)
    t_cam = bench(lambda: cam_obj(input_tensor=dummy_pt), "Grad-CAM Stage (ResNet-50 layer4[-1])", n_warm=3, n_run=15)

    print(f"\n  SUMMARY RATIOS (SAME SESSION):")
    print(f"    3-Model PyTorch ({t_3ens_pt:.2f}) / ONNX ({t_3ens_ox:.2f}) = {t_3ens_pt/t_3ens_ox:.2f}x")
    print(f"    3-Model ONNX ({t_3ens_ox:.2f}) / 2-CNN ONNX ({t_2cnn_ox:.2f}) = {t_3ens_ox/t_2cnn_ox:.2f}x")
    print(f"    3-Model FP32 ({t_3ens_ox:.2f}) / Hybrid QUInt8 ({t_3hyb_ox:.2f}) = {t_3ens_ox/t_3hyb_ox:.2f}x")
    print(f"    E2E Additive (Gates {t_gate:.2f} + Prep {t_prep:.2f} + 3M {t_3ens_ox:.2f} = {t_gate+t_prep+t_3ens_ox:.2f}) vs Measured E2E ({t_e2e_ox:.2f} ms)")
    print(f"    E2E + Optional Grad-CAM additive = {t_e2e_ox + t_cam:.2f} ms")
except Exception as e:
    import traceback; traceback.print_exc()
