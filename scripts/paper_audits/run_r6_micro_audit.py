# ruff: noqa: E402
import argparse
import ctypes
import gc
import json
import math
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

import scripts.evaluate_ood_ablation as eoa
from ml.analysis.gradcam import load_model_and_classes
from ml.evaluate import build_eval_transform
from ml.src.models import build_model

torch.set_num_threads(4)


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_byte),
        ("BatteryFlag", ctypes.c_byte),
        ("BatteryLifePercent", ctypes.c_byte),
        ("SystemStatusFlag", ctypes.c_byte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def get_power_status() -> dict:
    if os.name != "nt":
        return {"ac_line_status": None, "battery_pct": None, "battery_saver": None}
    sps = _SYSTEM_POWER_STATUS()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps))
    return {
        "ac_line_status": int(sps.ACLineStatus),
        "battery_pct": int(sps.BatteryLifePercent),
        "battery_saver": int(sps.SystemStatusFlag),
    }


def pin_pcores():
    pcore_pinned = False
    active_mask = None
    pwr = "non-windows"
    if os.name == "nt":
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
            k32.SetProcessAffinityMask.restype = wintypes.BOOL
            k32.GetProcessAffinityMask.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            k32.GetProcessAffinityMask.restype = wintypes.BOOL
            h = k32.GetCurrentProcess()
            pcore_pinned = bool(k32.SetProcessAffinityMask(h, ctypes.c_size_t(0x0F)))
            pm, sm = ctypes.c_size_t(0), ctypes.c_size_t(0)
            if k32.GetProcessAffinityMask(h, ctypes.byref(pm), ctypes.byref(sm)):
                active_mask = [hex(pm.value), hex(sm.value)]
        except Exception as e:
            print("Affinity error:", e)
        pwr = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    print(f"Power scheme: {pwr}")
    print(f"P-core affinity pinned (mask 0x0F): {pcore_pinned} | (proc_mask, sys_mask)={active_mask}")
    return pcore_pinned, active_mask, pwr


def make_ort(path: Path, intra: int = 4, allow_spinning: bool = False) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_pt(arch: str, ckpt_path: Path) -> torch.nn.Module:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = (
        raw["config"]
        if (isinstance(raw, dict) and isinstance(raw.get("config"), dict) and "model" in raw["config"])
        else {
            "model": {
                "name": arch,
                "arch": arch,
                "architecture": arch,
                "backbone": arch,
                "dropout": 0.2,
                "dropout_rate": 0.2,
                "pretrained": False,
            }
        }
    )
    m = build_model(cfg, num_classes=38, pretrained=False)
    sd = raw
    if isinstance(raw, dict):
        for k in ("ema_state_dict", "model_state_dict", "state_dict", "model"):
            if k in raw and isinstance(raw[k], dict):
                sd = raw[k]
                break
    m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    m.eval()
    return m


def bench_seq(fn, warmup: int = 5, runs: int = 30):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(ts, dtype=np.float64)
    return {
        "median": round(float(np.median(a)), 2),
        "iqr": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 2),
        "p10": round(float(np.percentile(a, 10)), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "mean": round(float(np.mean(a)), 2),
        "n_runs": int(runs),
    }


def assert_no_nans(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nans(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nans(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"NaN/Inf detected at {path}: {obj}")


def summarize_vec(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n_folders": int(len(a)),
        "mean": round(float(np.mean(a)), 4),
        "sd": round(float(np.std(a, ddof=1)), 4) if len(a) > 1 else 0.0,
        "median": round(float(np.median(a)), 4),
        "iqr": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 4),
        "min": round(float(np.min(a)), 4),
        "max": round(float(np.max(a)), 4),
    }


def fpr95_roc(y_true: np.ndarray, sc: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, sc)
    idxs = np.where(tpr >= 0.95)[0]
    return float(fpr[idxs[0]]) if len(idxs) > 0 else float(fpr[-1])


def eval_unknown_test_scorer(
    sv_id: np.ndarray,
    sv_oo_all: np.ndarray,
    st_id: np.ndarray,
    st_oo_all: np.ndarray,
    mask_uval: np.ndarray,
    mask_utest: np.ndarray,
) -> dict:
    su_val = sv_oo_all[mask_uval]
    su_tst = st_oo_all[mask_utest]
    y_t = np.concatenate([np.ones(len(st_id), dtype=np.int64), np.zeros(len(su_tst), dtype=np.int64)])
    sc_t = np.concatenate([st_id, su_tst])
    au = float(roc_auc_score(y_t, sc_t))
    ap = float(average_precision_score(1 - y_t, -sc_t))
    fp = fpr95_roc(y_t, sc_t)

    y_v = np.concatenate([np.ones(len(sv_id), dtype=np.int64), np.zeros(len(su_val), dtype=np.int64)])
    s_v = np.concatenate([sv_id, su_val])
    vf, vt, vth = roc_curve(y_v, s_v)
    th = float(vth[int(np.argmax(vt - vf))])
    test_tpr = float(np.mean(st_id >= th))
    test_unk_rej = float(np.mean(su_tst < th))
    test_j = float(test_tpr - (1.0 - test_unk_rej))
    return {
        "n_known": int(len(st_id)),
        "n_unknown": int(len(su_tst)),
        "auroc": round(au, 4),
        "aupr_ood": round(ap, 4),
        "fpr95_pct": round(fp * 100.0, 2),
        "val_tuned_youden_j": {
            "threshold": round(th, 6),
            "test_known_tpr_pct": round(test_tpr * 100.0, 2),
            "test_unknown_rejection_pct": round(test_unk_rej * 100.0, 2),
            "test_j": round(test_j, 4),
        },
    }


def compute_part5_alignment() -> dict:
    run_dirs = {
        "res": ROOT / "runs" / "b_v2_resnet50" / "20261201_135846" / "eval",
        "eff": ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239" / "eval",
        "vit": ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739" / "eval",
    }
    logits = {k: {s: np.load(d / f"logits_{s}.npy").astype(np.float64) for s in ("field_test", "other_pool")} for k, d in run_dirs.items()}
    probs = {k: {s: np.load(d / f"probs_{s}.npy").astype(np.float64) for s in ("field_test", "other_pool")} for k, d in run_dirs.items()}
    df_op = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_other_pool.csv")
    g_op = df_op["group_id"].astype(str).to_numpy()
    ug = np.array(sorted(set(g_op)))
    perm = np.random.default_rng(42).permutation(len(ug))
    mask_utest = ~np.isin(g_op, list(set(ug[perm[: len(ug) // 2]])))
    grp_ut = g_op[mask_utest]

    w3 = np.array([0.23103831256354718, 0.3035288108202008, 0.46543287661625204], dtype=np.float64)
    w3 /= w3.sum()
    T3 = 0.8220114681818518

    def get_scores(split_name: str):
        p_mix = w3[0] * probs["res"][split_name] + w3[1] * probs["eff"][split_name] + w3[2] * probs["vit"][split_name]
        msp = softmax(np.log(np.clip(p_mix, 1e-12, 1.0)) / T3, axis=1).max(axis=1)
        z_raw = w3[0] * logits["res"][split_name] + w3[1] * logits["eff"][split_name] + w3[2] * logits["vit"][split_name]
        eng = T3 * logsumexp(z_raw / T3, axis=1)
        return msp, eng

    msp_ft, _ = get_scores("field_test")
    msp_op, eng_op = get_scores("other_pool")
    msp_ut, eng_ut = msp_op[mask_utest], eng_op[mask_utest]

    k_ft = 1375
    msp_sorted = np.sort(msp_ft)[::-1]
    tm_mid = 0.5 * float(msp_sorted[k_ft - 1] + msp_sorted[k_ft])
    dual_rej = (msp_ut < 0.43254680336411044) | (eng_ut < 4.025562238026182)
    msp_rej = msp_ut < tm_mid

    rng = np.random.default_rng(42)
    u_ut = np.unique(grp_ut)
    g2u = {g: np.where(grp_ut == g)[0] for g in u_ut}
    d_rej = [
        (dual_rej[ix].mean() - msp_rej[ix].mean()) * 100.0
        for ix in (np.concatenate([g2u[g] for g in rng.choice(u_ut, len(u_ut), replace=True)]) for _ in range(1000))
    ]

    r5_obj = json.loads((ROOT / "results" / "revision_r5_micro.json").read_text(encoding="utf-8"))
    f80 = [x for x in r5_obj["part1a_coverage_frontier"]["test_matched_coverage_frontier"] if x["target_cov_pct"] == 80.0][0]
    am, rm = f80["msp"]["id_acc_pct"], f80["msp"]["unk_rej_pct"]
    ae, re_ = f80["energy_only"]["id_acc_pct"], f80["energy_only"]["unk_rej_pct"]
    ad, rd = f80["dual_val_quantile_curve"]["id_acc_pct"], f80["dual_val_quantile_curve"]["unk_rej_pct"]
    t_acc = (am - ad) / (am - ae)
    chord_rej_at_ad = rm + t_acc * (re_ - rm)
    t_rej = (rd - rm) / (re_ - rm)
    chord_acc_at_rd = am - t_rej * (am - ae)

    return {
        "dual_vs_test_matched_msp_8736": {
            "tau_msp_midpoint": round(tm_mid, 4),
            "dual_unk_rej_pct": round(float(dual_rej.mean() * 100.0), 2),
            "msp_unk_rej_pct": round(float(msp_rej.mean() * 100.0), 2),
            "delta_unk_rej_pp": round(float((dual_rej.mean() - msp_rej.mean()) * 100.0), 2),
            "delta_ci95": [round(float(np.percentile(d_rej, 2.5)), 2), round(float(np.percentile(d_rej, 97.5)), 2)],
        },
        "frontier_80pct_chord_check": {
            "dual_id_acc_pct": ad,
            "dual_unk_rej_pct": rd,
            "chord_unk_rej_at_dual_acc_pct": round(float(chord_rej_at_ad), 2),
            "dual_above_chord_unk_rej_pp": round(float(rd - chord_rej_at_ad), 2),
            "chord_id_acc_at_dual_rej_pct": round(float(chord_acc_at_rd), 2),
            "dual_above_chord_id_acc_pp": round(float(ad - chord_acc_at_rd), 2),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="R6 micro-audit script.")
    parser.add_argument("--update-part5-only", action="store_true", help="Only update Part 5 inside existing results/revision_r6_micro.json.")
    args = parser.parse_args()
    out_path = ROOT / "results" / "revision_r6_micro.json"
    if args.update_part5_only and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing["part5_table5_alignment_and_chord"] = compute_part5_alignment()
        assert_no_nans(existing)
        out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print("Updated part5_table5_alignment_and_chord in", out_path)
        return
    pwr_status = get_power_status()
    print(f"System Power Status: {pwr_status}")
    if os.name == "nt" and pwr_status["ac_line_status"] != 1:
        raise RuntimeError(f"Expected ACLineStatus=1 (AC power), got {pwr_status}")

    pcore_pinned, active_mask, pwr = pin_pcores()

    # ==========================================================================
    # PART 1: SEQUENTIAL PART-A LATENCY ON AC POWER (THERMAL-SAFE ORDER)
    # ==========================================================================
    print("\n=== [PART 1] PART-A CLEAN SEQUENTIAL LATENCY ON AC POWER ===")
    rng_im = np.random.default_rng(42)
    arr_im = np.zeros((480, 640, 3), dtype=np.uint8)
    arr_im[:, :, 1] = rng_im.integers(90, 180, size=(480, 640), dtype=np.uint8)
    arr_im[:, :, 0] = rng_im.integers(30, 80, size=(480, 640), dtype=np.uint8)
    arr_im[:, :, 2] = rng_im.integers(25, 70, size=(480, 640), dtype=np.uint8)
    pil_im = Image.fromarray(arr_im)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    rz = pil_im.resize((224, 224), Image.BILINEAR)
    x = np.transpose(np.asarray(rz, dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
    dummy_np = ((x - mean) / std).astype(np.float32)
    dummy_pt = torch.from_numpy(dummy_np)

    models_spec = [
        ("resnet50", ROOT / "runs/onnx/resnet50.onnx", ROOT / "runs/b_v2_resnet50/20261201_135846/best.pth"),
        ("efficientnet_v2_s", ROOT / "runs/onnx/efficientnet_v2_s.onnx", ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth"),
        ("vit_b_16", ROOT / "runs/onnx/vit_b_16.onnx", ROOT / "runs/b_v2_vit_b_16/20261201_142739/best.pth"),
    ]
    COOLDOWN_SEC = 6.0

    r4_obj = json.loads((ROOT / "results" / "revision_r4_audit.json").read_text(encoding="utf-8"))
    r4_p1a = r4_obj["part1_cpu_latency"]["part1a_clean_sequential"]

    # (a) 2-Model Eff+ViT Tier FIRST while CPU is cool (PyTorch FP32 & ONNX FP32 allow_spinning=0)
    time.sleep(COOLDOWN_SEC)
    pt_ev = [load_pt(a, p) for a, _, p in models_spec[1:]]
    with torch.inference_mode():
        stat_ev_pt = bench_seq(lambda ms=pt_ev: [m(dummy_pt) for m in ms], warmup=5, runs=30)
    del pt_ev
    gc.collect()

    time.sleep(COOLDOWN_SEC)
    ort_ev = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=False) for _, o, _ in models_spec[1:]]]
    stat_ev_ort = bench_seq(lambda sess=ort_ev: [s.run(None, {n: dummy_np}) for s, n in sess], warmup=5, runs=30)
    del ort_ev
    gc.collect()

    sum_ev_pt = round(r4_p1a["isolated_efficientnet_v2_s"]["pt"]["median"] + r4_p1a["isolated_vit_b_16"]["pt"]["median"], 2)
    sum_ev_ort = round(r4_p1a["isolated_efficientnet_v2_s"]["ort_spin0"]["median"] + r4_p1a["isolated_vit_b_16"]["ort_spin0"]["median"], 2)
    r4_pt3_med = r4_p1a["tier_3model"]["pt"]["median"]
    r4_ort3_s0_med = r4_p1a["tier_3model"]["ort_spin0"]["median"]

    tier_ev_res = {
        "pt": stat_ev_pt,
        "ort_spin0": stat_ev_ort,
        "speedup_ratio_of_medians": round(stat_ev_pt["median"] / stat_ev_ort["median"], 2),
        "r4_pt_sum_members_ms": sum_ev_pt,
        "r4_ort_sum_members_ms": sum_ev_ort,
        "pt_diff_vs_sum_pct": round((stat_ev_pt["median"] - sum_ev_pt) / sum_ev_pt * 100.0, 2),
        "ort_diff_vs_sum_pct": round((stat_ev_ort["median"] - sum_ev_ort) / sum_ev_ort * 100.0, 2),
        "onnx_disk_mb": round(77.01 + 327.63, 2),
        "delta_ms_vs_r4_3model_spin0": round(r4_ort3_s0_med - stat_ev_ort["median"], 2),
    }
    print(
        f"  (a) 2-Model Eff+ViT Tier   : PT={stat_ev_pt['median']:6.2f} (IQR {stat_ev_pt['iqr']:5.2f}) | "
        f"ONNX(spin=0)={stat_ev_ort['median']:6.2f} (IQR {stat_ev_ort['iqr']:5.2f}) | "
        f"ratio={tier_ev_res['speedup_ratio_of_medians']:.2f}x | sum_ort={sum_ev_ort:.2f} ({tier_ev_res['ort_diff_vs_sum_pct']:+.2f}%)"
    )

    # (b) 3-Model ONNX spin=0 sanity check (confirm ~371 ms matching R4)
    time.sleep(COOLDOWN_SEC)
    ort3_s0 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=False) for _, o, _ in models_spec]]
    stat_3m_s0_chk = bench_seq(lambda sess=ort3_s0: [s.run(None, {n: dummy_np}) for s, n in sess], warmup=5, runs=30)
    del ort3_s0
    gc.collect()
    s0_chk_res = {
        "ort_spin0_sanity": stat_3m_s0_chk,
        "r4_ort_spin0_ref_median": r4_ort3_s0_med,
        "diff_ms_vs_r4": round(stat_3m_s0_chk["median"] - r4_ort3_s0_med, 2),
        "diff_pct_vs_r4": round((stat_3m_s0_chk["median"] - r4_ort3_s0_med) / r4_ort3_s0_med * 100.0, 2),
    }
    print(
        f"  (b) 3-Model ONNX (spin=0)  : {stat_3m_s0_chk['median']:6.2f} ms (IQR {stat_3m_s0_chk['iqr']:5.2f}) | "
        f"vs R4 ({r4_ort3_s0_med:.2f})={s0_chk_res['diff_pct_vs_r4']:+.2f}%"
    )

    # (c) 3-Model Sequential ONNX FP32 (allow_spinning=1) LAST so spin-burn doesn't heat up (a)/(b)
    time.sleep(COOLDOWN_SEC)
    ort3_s1 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=True) for _, o, _ in models_spec]]
    stat_3m_s1 = bench_seq(lambda sess=ort3_s1: [s.run(None, {n: dummy_np}) for s, n in sess], warmup=5, runs=30)
    del ort3_s1
    gc.collect()

    tier3_spin1_res = {
        "ort_spin1": stat_3m_s1,
        "r4_pt_ref_median": r4_pt3_med,
        "r4_ort_spin0_ref_median": r4_ort3_s0_med,
        "sanity_ort_spin0_median": stat_3m_s0_chk["median"],
        "speedup_vs_r4_pt_ratio_of_medians": round(r4_pt3_med / stat_3m_s1["median"], 2),
        "ratio_vs_r4_spin0": round(stat_3m_s1["median"] / r4_ort3_s0_med, 4),
        "diff_pct_vs_r4_spin0": round((stat_3m_s1["median"] - r4_ort3_s0_med) / r4_ort3_s0_med * 100.0, 2),
        "ratio_vs_same_session_spin0": round(stat_3m_s1["median"] / stat_3m_s0_chk["median"], 4),
    }
    print(
        f"  (c) 3-Model ONNX (spin=1)  : {stat_3m_s1['median']:6.2f} ms (IQR {stat_3m_s1['iqr']:5.2f}) | "
        f"vs R4 PT ({r4_pt3_med:.2f})={tier3_spin1_res['speedup_vs_r4_pt_ratio_of_medians']:.2f}x | "
        f"vs R4 spin=0 ({r4_ort3_s0_med:.2f})={tier3_spin1_res['diff_pct_vs_r4_spin0']:+.2f}%"
    )

    # ==========================================================================
    # PART 2: 56-FOLDER MACRO-AVERAGED OOD AUROC (ENERGY & MSP)
    # ==========================================================================
    print("\n=== [PART 2] 56-FOLDER MACRO-AVERAGED OOD AUROC ===")
    r5_obj = json.loads((ROOT / "results" / "revision_r5_micro.json").read_text(encoding="utf-8"))
    run_dirs = {
        "res": ROOT / "runs" / "b_v2_resnet50" / "20261201_135846" / "eval",
        "eff": ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239" / "eval",
        "vit": ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739" / "eval",
    }
    logits = {k: {s: np.load(d / f"logits_{s}.npy").astype(np.float64) for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}
    probs = {k: {s: np.load(d / f"probs_{s}.npy").astype(np.float64) for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}

    df_ft = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_field_test.csv")
    df_op = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_other_pool.csv")
    manifest = pd.read_csv(ROOT / "data" / "manifest_v2.csv", low_memory=False)
    p2orig = dict(zip(manifest[manifest["split"] == "other_pool"]["path"], manifest[manifest["split"] == "other_pool"]["orig_label"]))
    op_folders = np.array([str(p2orig.get(p, p.split("/")[1])) for p in df_op["path"]])

    g_op = df_op["group_id"].astype(str).to_numpy()
    ug_op = np.array(sorted(set(g_op)))
    perm_op = np.random.default_rng(42).permutation(len(ug_op))
    uval_groups = set(ug_op[perm_op[: len(ug_op) // 2]])
    mask_uval = np.isin(g_op, list(uval_groups))
    mask_utest = ~mask_uval
    assert int(mask_uval.sum()) == 5469 and int(mask_utest.sum()) == 5501

    w3 = np.array([0.23103831256354718, 0.3035288108202008, 0.46543287661625204], dtype=np.float64)
    w3 /= w3.sum()
    T3 = 0.8220114681818518

    def get_msp_eng(split_name: str):
        p_mix = w3[0] * probs["res"][split_name] + w3[1] * probs["eff"][split_name] + w3[2] * probs["vit"][split_name]
        p_cal = softmax(np.log(np.clip(p_mix, 1e-12, 1.0)) / T3, axis=1)
        z_raw = w3[0] * logits["res"][split_name] + w3[1] * logits["eff"][split_name] + w3[2] * logits["vit"][split_name]
        eng = T3 * logsumexp(z_raw / T3, axis=1)
        return p_cal.max(axis=1), eng

    msp_fv, eng_fv = get_msp_eng("field_val")
    msp_ft, eng_ft = get_msp_eng("field_test")
    msp_op, eng_op = get_msp_eng("other_pool")
    msp_ut, eng_ut = msp_op[mask_utest], eng_op[mask_utest]
    is_pw_ft = (df_ft["source"].astype(str) == "plantwild").to_numpy()
    assert int(is_pw_ft.sum()) == 1212

    id_prefixes = (
        "apple ", "blueberry ", "cherry ", "corn ", "grape", "orange ", "citrus ",
        "peach ", "bell pepper ", "potato ", "raspberry ", "soybean ", "squash ", "strawberry ", "tomato ",
    )
    folders_ut = op_folders[mask_utest]
    uniq_folders = sorted(set(folders_ut))
    assert len(uniq_folders) == 56

    r5_by_folder = {x["folder"]: x for x in r5_obj["part1b_per_folder_unknown_test"]["all_56_folders_sorted_auroc"]}
    per_folder_rows = []
    max_r5_diff = 0.0
    for fld in uniq_folders:
        m_f = folders_ut == fld
        n_f = int(m_f.sum())
        same_crop = bool(fld.startswith(id_prefixes))

        y_all = np.concatenate([np.ones(len(eng_ft), dtype=np.int64), np.zeros(n_f, dtype=np.int64)])
        y_pw = np.concatenate([np.ones(int(is_pw_ft.sum()), dtype=np.int64), np.zeros(n_f, dtype=np.int64)])

        e_all = float(roc_auc_score(y_all, np.concatenate([eng_ft, eng_ut[m_f]])))
        e_pw = float(roc_auc_score(y_pw, np.concatenate([eng_ft[is_pw_ft], eng_ut[m_f]])))
        m_all = float(roc_auc_score(y_all, np.concatenate([msp_ft, msp_ut[m_f]])))
        m_pw = float(roc_auc_score(y_pw, np.concatenate([msp_ft[is_pw_ft], msp_ut[m_f]])))

        max_r5_diff = max(
            max_r5_diff,
            abs(e_all - r5_by_folder[fld]["energy_auroc_vs_all_id"]),
            abs(e_pw - r5_by_folder[fld]["energy_auroc_vs_pw_id"]),
        )
        per_folder_rows.append({
            "folder": fld,
            "n": n_f,
            "same_crop_host": same_crop,
            "energy_auroc_vs_all_id": e_all,
            "energy_auroc_vs_pw_id": e_pw,
            "msp_auroc_vs_all_id": m_all,
            "msp_auroc_vs_pw_id": m_pw,
        })
    assert max_r5_diff < 1e-4, f"R5 mismatch: {max_r5_diff}"

    near_rows = [r for r in per_folder_rows if r["same_crop_host"]]
    far_rows = [r for r in per_folder_rows if not r["same_crop_host"]]
    assert len(near_rows) == 11 and len(far_rows) == 45

    folder_macro_out = {
        "max_diff_vs_r5_json": round(max_r5_diff, 6),
        "all_56_folders": {
            "energy_vs_all_id": summarize_vec([r["energy_auroc_vs_all_id"] for r in per_folder_rows]),
            "energy_vs_pw_id": summarize_vec([r["energy_auroc_vs_pw_id"] for r in per_folder_rows]),
            "msp_vs_all_id": summarize_vec([r["msp_auroc_vs_all_id"] for r in per_folder_rows]),
            "msp_vs_pw_id": summarize_vec([r["msp_auroc_vs_pw_id"] for r in per_folder_rows]),
        },
        "far_ood_45_nontarget_folders": {
            "energy_vs_all_id": summarize_vec([r["energy_auroc_vs_all_id"] for r in far_rows]),
            "energy_vs_pw_id": summarize_vec([r["energy_auroc_vs_pw_id"] for r in far_rows]),
            "msp_vs_all_id": summarize_vec([r["msp_auroc_vs_all_id"] for r in far_rows]),
            "msp_vs_pw_id": summarize_vec([r["msp_auroc_vs_pw_id"] for r in far_rows]),
        },
        "near_ood_11_same_crop_folders": {
            "energy_vs_all_id": summarize_vec([r["energy_auroc_vs_all_id"] for r in near_rows]),
            "energy_vs_pw_id": summarize_vec([r["energy_auroc_vs_pw_id"] for r in near_rows]),
            "msp_vs_all_id": summarize_vec([r["msp_auroc_vs_all_id"] for r in near_rows]),
            "msp_vs_pw_id": summarize_vec([r["msp_auroc_vs_pw_id"] for r in near_rows]),
        },
        "from_r5_rounded_energy_means": {
            "all_56_vs_all_id": round(float(np.mean([x["energy_auroc_vs_all_id"] for x in r5_by_folder.values()])), 4),
            "far_45_vs_all_id": round(float(np.mean([x["energy_auroc_vs_all_id"] for x in r5_by_folder.values() if not x["same_crop_host"]])), 4),
            "near_11_vs_all_id": round(float(np.mean([x["energy_auroc_vs_all_id"] for x in r5_by_folder.values() if x["same_crop_host"]])), 4),
            "all_56_vs_pw_id": round(float(np.mean([x["energy_auroc_vs_pw_id"] for x in r5_by_folder.values()])), 4),
            "far_45_vs_pw_id": round(float(np.mean([x["energy_auroc_vs_pw_id"] for x in r5_by_folder.values() if not x["same_crop_host"]])), 4),
            "near_11_vs_pw_id": round(float(np.mean([x["energy_auroc_vs_pw_id"] for x in r5_by_folder.values() if x["same_crop_host"]])), 4),
        },
    }
    print(
        f"  56-folder macro Energy AUROC: vs_all_id={folder_macro_out['all_56_folders']['energy_vs_all_id']['mean']:.4f} "
        f"(45 far={folder_macro_out['far_ood_45_nontarget_folders']['energy_vs_all_id']['mean']:.4f}, "
        f"11 near={folder_macro_out['near_ood_11_same_crop_folders']['energy_vs_all_id']['mean']:.4f}) | "
        f"vs_pw_id={folder_macro_out['all_56_folders']['energy_vs_pw_id']['mean']:.4f}"
    )

    # ==========================================================================
    # PART 3: EXACT TWO-SIDED McNEMAR p-VALUE ON pv_clean_test (N=1,342)
    # ==========================================================================
    print("\n=== [PART 3] EXACT McNEMAR ON pv_clean_test (N=1,342): Stage-I vs Regime B v2 ===")
    s1_metrics = json.loads((ROOT / "runs" / "summary_original" / "eval" / "metrics.json").read_text(encoding="utf-8"))["sets"]["pv_clean_test"]
    assert s1_metrics["num_samples"] == 1342
    assert round(float(s1_metrics["top1_all"]) * 1342) == 1341
    non_perfect_cls = {c: v for c, v in s1_metrics["per_class"].items() if v["recall"] < 1.0}
    assert list(non_perfect_cls.keys()) == ["Corn_(maize)___Northern_Leaf_Blight"]
    assert non_perfect_cls["Corn_(maize)___Northern_Leaf_Blight"]["support"] == 20
    assert abs(non_perfect_cls["Corn_(maize)___Northern_Leaf_Blight"]["recall"] - 0.95) < 1e-12

    df_pv = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_pv_clean_test.csv")
    assert len(df_pv) == 1342
    bv2_err_idx = df_pv.index[df_pv["correct"] == 0].tolist()
    assert len(bv2_err_idx) == 12

    p_res_pv = np.load(ROOT / "runs" / "b_v2_resnet50" / "20261201_135846" / "eval" / "probs_pv_clean_test.npy")
    p_eff_pv = np.load(ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239" / "eval" / "probs_pv_clean_test.npy")
    p_vit_pv = np.load(ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739" / "eval" / "probs_pv_clean_test.npy")
    p_sim_pv = w3[0] * p_res_pv + w3[1] * p_eff_pv + w3[2] * p_vit_pv
    sim_err_idx = np.where(p_sim_pv.argmax(axis=1) != df_pv["true_idx"].to_numpy())[0].tolist()

    nlb_idx = df_pv.index[df_pv["true_label"] == "Corn_(maize)___Northern_Leaf_Blight"].tolist()
    assert len(nlb_idx) == 20
    check_idx = sorted(set(nlb_idx) | set(bv2_err_idx) | set(sim_err_idx))

    s1_ckpts = [
        ROOT / "ml" / "checkpoints" / "resnet50" / "best_model.pth",
        ROOT / "ml" / "checkpoints" / "efficientnet_v2" / "best_model.pth",
        ROOT / "ml" / "checkpoints" / "vit" / "best_model.pth",
    ]
    s1_probs_list = []
    i2c_ref = None
    for cp in s1_ckpts:
        m, cfg, _, _, i2c = load_model_and_classes(str(ROOT / "ml" / "legacy" / "config.yaml"), str(cp), torch.device("cpu"))
        if i2c_ref is None:
            i2c_ref = i2c
        tf = build_eval_transform(cfg)
        xs = []
        for idx in check_idx:
            img_p = ROOT / "data" / "plantvillage_dataset" / "color" / df_pv.loc[idx, "path"]
            with Image.open(img_p) as im:
                xs.append(tf(im.convert("RGB")))
        batch = torch.stack(xs)
        with torch.inference_mode():
            s1_probs_list.append(F.softmax(m(batch), dim=-1).numpy())
        del m
        gc.collect()

    s1_ens_sub = sum(s1_probs_list) / 3.0
    s1_wrong_in_sub = []
    for pos, idx in enumerate(check_idx):
        pred_i = int(s1_ens_sub[pos].argmax())
        pred_lbl = i2c_ref[pred_i]
        true_lbl = str(df_pv.loc[idx, "true_label"])
        if pred_lbl != true_lbl:
            s1_wrong_in_sub.append({
                "pv_clean_test_index": int(idx),
                "path": str(df_pv.loc[idx, "path"]),
                "true_label": true_lbl,
                "stage1_pred_label": pred_lbl,
                "stage1_confidence": round(float(s1_ens_sub[pos, pred_i]), 6),
                "bv2_csv_correct": int(df_pv.loc[idx, "correct"]),
            })

    assert len(s1_wrong_in_sub) == 1
    assert abs(s1_wrong_in_sub[0]["stage1_confidence"] - float(s1_metrics["mean_confidence_wrong"])) < 1e-4
    s1_err_set = {s1_wrong_in_sub[0]["pv_clean_test_index"]}
    bv2_err_set = set(bv2_err_idx)

    n_total = 1342
    both_wrong = len(s1_err_set & bv2_err_set)
    b_s1_wrong_bv2_right = len(s1_err_set - bv2_err_set)
    c_s1_right_bv2_wrong = len(bv2_err_set - s1_err_set)
    both_correct = n_total - (both_wrong + b_s1_wrong_bv2_right + c_s1_right_bv2_wrong)
    p_mcnemar = float(binomtest(b_s1_wrong_bv2_right, b_s1_wrong_bv2_right + c_s1_right_bv2_wrong, 0.5).pvalue)

    sim_err_set = set(sim_err_idx)
    sim_both_wrong = len(s1_err_set & sim_err_set)
    sim_b = len(s1_err_set - sim_err_set)
    sim_c = len(sim_err_set - s1_err_set)
    sim_p = float(binomtest(sim_b, sim_b + sim_c, 0.5).pvalue)

    mcnemar_out = {
        "n_samples": n_total,
        "stage1_correct": 1341,
        "stage1_errors": 1,
        "bv2_eval_correct": 1330,
        "bv2_eval_errors": 12,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "b_stage1_wrong_bv2_right": b_s1_wrong_bv2_right,
        "c_stage1_right_bv2_wrong": c_s1_right_bv2_wrong,
        "exact_two_sided_mcnemar_p": round(p_mcnemar, 6),
        "exact_two_sided_mcnemar_p_raw": p_mcnemar,
        "stage1_single_error_verified": s1_wrong_in_sub[0],
        "simplex_weighted_sensitivity": {
            "bv2_simplex_correct": n_total - len(sim_err_set),
            "bv2_simplex_errors": len(sim_err_set),
            "both_wrong": sim_both_wrong,
            "b_stage1_wrong_bv2_right": sim_b,
            "c_stage1_right_bv2_wrong": sim_c,
            "exact_two_sided_mcnemar_p": round(sim_p, 6),
        },
    }
    print(
        f"  Stage-I (1,341/1,342) vs B v2 (1,330/1,342): "
        f"both_correct={both_correct}, both_wrong={both_wrong}, b={b_s1_wrong_bv2_right}, c={c_s1_right_bv2_wrong}, "
        f"exact p={p_mcnemar:.6f}"
    )

    # ==========================================================================
    # PART 4: TABLE III unknown_test (N=5,501) FEATURE-SPACE & 2x TTA METRICS
    # ==========================================================================
    print("\n=== [PART 4] TABLE III unknown_test (N=5,501) FEATURE-SPACE & 2x TTA METRICS ===")
    feat_run_dirs = [
        ROOT / "runs" / "b_v2_resnet50" / "20261201_135846",
        ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239",
        ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739",
    ]
    w_list = w3.tolist()
    tr_d = eoa._load_split_artifacts([r / "eval_train_ref" for r in feat_run_dirs], "train", load_features=True)
    fv_d = eoa._load_split_artifacts([r / "eval" for r in feat_run_dirs], "field_val", load_features=True)
    ft_d = eoa._load_split_artifacts([r / "eval" for r in feat_run_dirs], "field_test", load_features=True)
    op_d = eoa._load_split_artifacts([r / "eval" for r in feat_run_dirs], "other_pool", load_features=True)
    heads = eoa._extract_linear_heads(feat_run_dirs)

    table3_out = {}
    # ReAct p90 & p95 + Energy
    for pct in (90, 95):
        rv_l, rt_l, ro_l = [], [], []
        for trf, vf, tf, of, (hw, hb) in zip(tr_d["features"], fv_d["features"], ft_d["features"], op_d["features"], heads):
            c = float(np.percentile(trf, pct))
            rv_l.append(eoa.compute_react_logits(vf, hw, hb, c))
            rt_l.append(eoa.compute_react_logits(tf, hw, hb, c))
            ro_l.append(eoa.compute_react_logits(of, hw, hb, c))
        rv_e = -eoa.compute_energy_score(eoa.combine_member_arrays(rv_l, weights=w_list), temperature=T3)
        rt_e = -eoa.compute_energy_score(eoa.combine_member_arrays(rt_l, weights=w_list), temperature=T3)
        ro_e = -eoa.compute_energy_score(eoa.combine_member_arrays(ro_l, weights=w_list), temperature=T3)
        table3_out[f"react_p{pct}_energy"] = eval_unknown_test_scorer(rv_e, ro_e, rt_e, ro_e, mask_uval, mask_utest)

    # Cosine k-NN (k=10)
    knn_m = [
        (
            eoa.compute_cosine_knn_scores(trf, vf, k=10),
            eoa.compute_cosine_knn_scores(trf, tf, k=10),
            eoa.compute_cosine_knn_scores(trf, of, k=10),
        )
        for trf, vf, tf, of in zip(tr_d["features"], fv_d["features"], ft_d["features"], op_d["features"])
    ]
    table3_out["cosine_knn_k10"] = eval_unknown_test_scorer(
        np.mean([x[0] for x in knn_m], axis=0),
        np.mean([x[2] for x in knn_m], axis=0),
        np.mean([x[1] for x in knn_m], axis=0),
        np.mean([x[2] for x in knn_m], axis=0),
        mask_uval,
        mask_utest,
    )

    # ViM
    vim_m = []
    for trf, trz, vf, vz, tf, tz, of, oz, (hw, hb) in zip(
        tr_d["features"],
        tr_d["logits"],
        fv_d["features"],
        fv_d["logits"],
        ft_d["features"],
        ft_d["logits"],
        op_d["features"],
        op_d["logits"],
        heads,
    ):
        vp = eoa.fit_vim_parameters(trf, trz, hw, hb)
        vim_m.append((eoa.compute_vim_scores(vf, vz, vp), eoa.compute_vim_scores(tf, tz, vp), eoa.compute_vim_scores(of, oz, vp)))
    table3_out["vim"] = eval_unknown_test_scorer(
        eoa.combine_member_arrays([x[0] for x in vim_m], weights=w_list),
        eoa.combine_member_arrays([x[2] for x in vim_m], weights=w_list),
        eoa.combine_member_arrays([x[1] for x in vim_m], weights=w_list),
        eoa.combine_member_arrays([x[2] for x in vim_m], weights=w_list),
        mask_uval,
        mask_utest,
    )

    # RMD
    rmd_z = []
    for trf, vf, tf, of in zip(tr_d["features"], fv_d["features"], ft_d["features"], op_d["features"]):
        rp = eoa.fit_rmd_parameters(trf, tr_d["targets"], num_classes=38)
        rv = eoa.compute_rmd_scores(vf, rp)
        rt = eoa.compute_rmd_scores(tf, rp)
        ro = eoa.compute_rmd_scores(of, rp)
        rmd_z.append(eoa.zscore_fit_transform(rv, rv, rt, ro))
    table3_out["rmd"] = eval_unknown_test_scorer(
        eoa.combine_member_arrays([x[0] for x in rmd_z], weights=w_list),
        eoa.combine_member_arrays([x[2] for x in rmd_z], weights=w_list),
        eoa.combine_member_arrays([x[1] for x in rmd_z], weights=w_list),
        eoa.combine_member_arrays([x[2] for x in rmd_z], weights=w_list),
        mask_uval,
        mask_utest,
    )

    # 2x TTA MSP & Energy on unknown_test (with roc_curve FPR@95 and val-locked Youden J)
    tta_ft = eoa._load_split_artifacts([r / "eval_tta" for r in feat_run_dirs], "field_test", load_features=False)
    tta_op = eoa._load_split_artifacts([r / "eval_tta" for r in feat_run_dirs], "other_pool", load_features=False)
    # Use eval_tta logits/probs on field_test & other_pool; val threshold from eval field_val/unknown_val (no TTA val saved)
    pm_tta_ft = sum(w3[i] * tta_ft["probs"][i] for i in range(3))
    pm_tta_op = sum(w3[i] * tta_op["probs"][i] for i in range(3))
    msp_tta_ft = softmax(np.log(np.clip(pm_tta_ft, 1e-12, 1.0)) / T3, axis=1).max(axis=1)
    msp_tta_op = softmax(np.log(np.clip(pm_tta_op, 1e-12, 1.0)) / T3, axis=1).max(axis=1)
    z_tta_ft = sum(w3[i] * tta_ft["logits"][i] for i in range(3))
    z_tta_op = sum(w3[i] * tta_op["logits"][i] for i in range(3))
    eng_tta_ft = T3 * logsumexp(z_tta_ft / T3, axis=1)
    eng_tta_op = T3 * logsumexp(z_tta_op / T3, axis=1)

    table3_out["tta_2x_msp"] = eval_unknown_test_scorer(msp_fv, msp_op, msp_tta_ft, msp_tta_op, mask_uval, mask_utest)
    table3_out["tta_2x_energy"] = eval_unknown_test_scorer(eng_fv, eng_op, eng_tta_ft, eng_tta_op, mask_uval, mask_utest)

    for k, v in table3_out.items():
        print(
            f"  {k:16s}: AUROC={v['auroc']:.4f} | AUPR={v['aupr_ood']:.4f} | "
            f"FPR95={v['fpr95_pct']:.2f}% | J={v['val_tuned_youden_j']['test_j']:.4f}"
        )

    out = {
        "protocol": "R6 micro-audit on P-core-pinned AC-power CPU (0x0F, intra_op=4, inter_op=1, 6s cooldown, warmup=5, N=30) + 56-folder OOD macro-AUROC + pv_clean_test McNemar + Table III unknown_test feature/TTA metrics",
        "power_status": pwr_status,
        "pcore_pinned": pcore_pinned,
        "affinity_masks": active_mask,
        "power_scheme": pwr,
        "part1_part_a_sequential_additions": {
            "tier_eff_vit": tier_ev_res,
            "tier_3model_ort_spin0_sanity": s0_chk_res,
            "tier_3model_ort_spin1": tier3_spin1_res,
        },
        "part2_56folder_macro_ood_auroc": folder_macro_out,
        "part3_pv_clean_test_mcnemar": mcnemar_out,
        "part4_table3_unknown_test_metrics": table3_out,
        "part5_table5_alignment_and_chord": compute_part5_alignment(),
    }
    assert_no_nans(out)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} cleanly with 0 NaNs.")


if __name__ == "__main__":
    main()
