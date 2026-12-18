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
from PIL import Image
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from app.plant_gate import check_is_plant
from app.quality_gate import check_image_quality
from ml.analysis.calibrate import fit_ensemble_weights, fit_temperature
from ml.src.models import build_model

torch.set_num_threads(4)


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


def bench_kway_blocks(fn_dict, n_blocks: int = 6, reps_per_block: int = 3, seed: int = 42):
    names = list(fn_dict.keys())
    for nm in names:
        for _ in range(3):
            fn_dict[nm]()
    rng_b = np.random.default_rng(seed)
    blk_meds = {nm: [] for nm in names}
    all_t = {nm: [] for nm in names}
    for _ in range(n_blocks):
        order = list(rng_b.permutation(names))
        b_res = {nm: [] for nm in names}
        for _ in range(reps_per_block):
            for nm in order:
                t0 = time.perf_counter()
                fn_dict[nm]()
                b_res[nm].append((time.perf_counter() - t0) * 1000.0)
        for nm in names:
            blk_meds[nm].append(float(np.median(b_res[nm])))
            all_t[nm].extend(b_res[nm])
    summary = {}
    for nm in names:
        a = np.asarray(all_t[nm], dtype=np.float64)
        bm = np.asarray(blk_meds[nm], dtype=np.float64)
        summary[nm] = {
            "median": round(float(np.median(a)), 2),
            "iqr": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 2),
            "block_meds": [round(float(x), 2) for x in bm.tolist()],
        }
    return summary, blk_meds


def compute_fixed_ece(y_bin: np.ndarray, p_arr: np.ndarray, n_bins: int = 15) -> float:
    conf = p_arr.max(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for b in range(n_bins):
        m = (conf > bins[b]) & (conf <= bins[b + 1]) if b > 0 else (conf >= bins[b]) & (conf <= bins[b + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_bin[m])) - float(np.mean(conf[m])))
    return float(ece)


def fit_temperature_nll(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    def nll(log_t):
        t = float(np.exp(log_t[0]))
        s = logits_val / t
        lp = s - logsumexp(s, axis=1, keepdims=True)
        return -float(np.mean(lp[np.arange(len(y_val)), y_val]))

    res = minimize(nll, [0.0], method="Nelder-Mead")
    return float(np.exp(res.x[0]))


def fit_simplex_temp_from_probs(probs_list, y_val: np.ndarray):
    w = np.asarray(fit_ensemble_weights(probs_list, y_val), dtype=np.float64)
    w = w / w.sum()
    p_mix = sum(w[i] * probs_list[i] for i in range(len(w)))
    log_p = np.log(np.clip(p_mix, 1e-12, 1.0))
    T = fit_temperature_nll(log_p, y_val)
    return w, T


def fpr95_roc(y_true: np.ndarray, sc: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, sc)
    idxs = np.where(tpr >= 0.95)[0]
    return float(fpr[idxs[0]]) if len(idxs) > 0 else float(fpr[-1])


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


def main():
    parser = argparse.ArgumentParser(description="Round 4 paper audit script.")
    parser.add_argument(
        "--reuse-part1",
        action="store_true",
        help="Reuse existing part1_cpu_latency from results/revision_r4_audit.json without re-benchmarking.",
    )
    args = parser.parse_args()
    out_path = ROOT / "results" / "revision_r4_audit.json"

    if args.reuse_part1 and out_path.exists():
        part1_out = json.loads(out_path.read_text(encoding="utf-8"))["part1_cpu_latency"]
        print("Reusing part1_cpu_latency from results/revision_r4_audit.json")
    else:
        pcore_pinned, active_mask, pwr = pin_pcores()

        # ==========================================================================
        # PART 1: CLEAN SEQUENTIAL CPU BENCHMARK + THREAD-SPLIT CONTENTION CHECK
        # ==========================================================================
        print("\n=== [PART 1A] CLEAN SEQUENTIAL PER-MODEL & PER-TIER CPU BENCHMARK (spin=0, cooldown=6s) ===")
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
            return ((x - mean) / std).astype(np.float32)

        dummy_np = prep_tensor(pil_im)
        dummy_pt = torch.from_numpy(dummy_np)

        gates_stat = bench_seq(lambda: (check_image_quality(pil_im), check_is_plant(pil_im)), warmup=5, runs=30)
        prep_stat = bench_seq(lambda: prep_tensor(pil_im), warmup=5, runs=30)
        print(f"  Gates (160x160) : med={gates_stat['median']:6.2f} ms (IQR {gates_stat['iqr']:4.2f})")
        print(f"  Preprocess (224): med={prep_stat['median']:6.2f} ms (IQR {prep_stat['iqr']:4.2f})")

        models_spec = [
            ("resnet50", ROOT / "runs/onnx/resnet50.onnx", ROOT / "runs/b_v2_resnet50/20261201_135846/best.pth"),
            ("efficientnet_v2_s", ROOT / "runs/onnx/efficientnet_v2_s.onnx", ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth"),
            ("vit_b_16", ROOT / "runs/onnx/vit_b_16.onnx", ROOT / "runs/b_v2_vit_b_16/20261201_142739/best.pth"),
        ]
        COOLDOWN_SEC = 6.0

        seq_results = {}
        for arch, onnx_p, pth_p in models_spec:
            time.sleep(COOLDOWN_SEC)
            m_pt = load_pt(arch, pth_p)
            with torch.inference_mode():
                pt_stat = bench_seq(lambda m=m_pt: m(dummy_pt), warmup=5, runs=30)
            del m_pt
            gc.collect()

            time.sleep(COOLDOWN_SEC)
            s_ort = make_ort(onnx_p, intra=4, allow_spinning=False)
            in_n = s_ort.get_inputs()[0].name
            ort_stat = bench_seq(lambda s=s_ort, k=in_n: s.run(None, {k: dummy_np}), warmup=5, runs=30)
            del s_ort
            gc.collect()

            ratio_med = round(pt_stat["median"] / ort_stat["median"], 2)
            seq_results[f"isolated_{arch}"] = {
                "pt": pt_stat,
                "ort_spin0": ort_stat,
                "speedup_ratio_of_medians": ratio_med,
            }
            print(
                f"  Isolated {arch:18s}: PT={pt_stat['median']:6.2f} (IQR {pt_stat['iqr']:5.2f}) | "
                f"ONNX(spin=0)={ort_stat['median']:6.2f} (IQR {ort_stat['iqr']:5.2f}) | ratio_of_medians={ratio_med:.2f}x"
            )

        # ViT-B/16 QUInt8 (clean sequential, spin=0)
        time.sleep(COOLDOWN_SEC)
        s_vq = make_ort(ROOT / "runs/onnx/vit_b_16_int8.onnx", intra=4, allow_spinning=False)
        in_vq = s_vq.get_inputs()[0].name
        vq_stat = bench_seq(lambda s=s_vq, k=in_vq: s.run(None, {k: dummy_np}), warmup=5, runs=30)
        del s_vq
        gc.collect()
        vit_pt_med = seq_results["isolated_vit_b_16"]["pt"]["median"]
        vit_fp_med = seq_results["isolated_vit_b_16"]["ort_spin0"]["median"]
        seq_results["isolated_vit_quint8"] = {
            "ort_spin0": vq_stat,
            "speedup_vs_fp32_ratio_of_medians": round(vit_fp_med / vq_stat["median"], 2),
            "speedup_vs_pt_ratio_of_medians": round(vit_pt_med / vq_stat["median"], 2),
        }
        print(
            f"  Isolated ViT QUInt8 (s=0) : ONNX={vq_stat['median']:6.2f} (IQR {vq_stat['iqr']:5.2f}) | "
            f"vs FP32={seq_results['isolated_vit_quint8']['speedup_vs_fp32_ratio_of_medians']:.2f}x | "
            f"vs PT={seq_results['isolated_vit_quint8']['speedup_vs_pt_ratio_of_medians']:.2f}x"
        )

        # 2-CNN Tier (ResNet-50 + EfficientNetV2-S sequential forward pass)
        time.sleep(COOLDOWN_SEC)
        pt_2 = [load_pt(a, p) for a, _, p in models_spec[:2]]
        with torch.inference_mode():
            pt2_stat = bench_seq(lambda ms=pt_2: [m(dummy_pt) for m in ms], warmup=5, runs=30)
        del pt_2
        gc.collect()

        time.sleep(COOLDOWN_SEC)
        ort_2 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=False) for _, o, _ in models_spec[:2]]]
        ort2_stat = bench_seq(lambda sess=ort_2: [s.run(None, {n: dummy_np}) for s, n in sess], warmup=5, runs=30)
        del ort_2
        gc.collect()

        ratio_2cnn = round(pt2_stat["median"] / ort2_stat["median"], 2)
        seq_results["tier_2cnn"] = {
            "pt": pt2_stat,
            "ort_spin0": ort2_stat,
            "speedup_ratio_of_medians": ratio_2cnn,
        }
        print(
            f"  2-CNN Tier (Res+Eff)      : PT={pt2_stat['median']:6.2f} (IQR {pt2_stat['iqr']:5.2f}) | "
            f"ONNX(spin=0)={ort2_stat['median']:6.2f} (IQR {ort2_stat['iqr']:5.2f}) | ratio_of_medians={ratio_2cnn:.2f}x"
        )

        # 3-Model Tier (ResNet-50 + EfficientNetV2-S + ViT-B/16 sequential forward pass)
        time.sleep(COOLDOWN_SEC)
        pt_3 = [load_pt(a, p) for a, _, p in models_spec]
        with torch.inference_mode():
            pt3_stat = bench_seq(lambda ms=pt_3: [m(dummy_pt) for m in ms], warmup=5, runs=30)
        del pt_3
        gc.collect()

        time.sleep(COOLDOWN_SEC)
        ort_3 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=False) for _, o, _ in models_spec]]
        ort3_stat = bench_seq(lambda sess=ort_3: [s.run(None, {n: dummy_np}) for s, n in sess], warmup=5, runs=30)
        del ort_3
        gc.collect()

        ratio_3m = round(pt3_stat["median"] / ort3_stat["median"], 2)
        seq_results["tier_3model"] = {
            "pt": pt3_stat,
            "ort_spin0": ort3_stat,
            "speedup_ratio_of_medians": ratio_3m,
        }
        print(
            f"  3-Model Tier (Res+Eff+ViT): PT={pt3_stat['median']:6.2f} (IQR {pt3_stat['iqr']:5.2f}) | "
            f"ONNX(spin=0)={ort3_stat['median']:6.2f} (IQR {ort3_stat['iqr']:5.2f}) | ratio_of_medians={ratio_3m:.2f}x"
        )

        # Additivity verification
        sum_2_pt = round(seq_results["isolated_resnet50"]["pt"]["median"] + seq_results["isolated_efficientnet_v2_s"]["pt"]["median"], 2)
        sum_2_ort = round(seq_results["isolated_resnet50"]["ort_spin0"]["median"] + seq_results["isolated_efficientnet_v2_s"]["ort_spin0"]["median"], 2)
        sum_3_pt = round(sum_2_pt + vit_pt_med, 2)
        sum_3_ort = round(sum_2_ort + vit_fp_med, 2)
        additivity = {
            "pt_2cnn_sum_members_ms": sum_2_pt,
            "pt_2cnn_measured_ms": pt2_stat["median"],
            "pt_2cnn_diff_pct": round((pt2_stat["median"] - sum_2_pt) / sum_2_pt * 100.0, 2),
            "ort_2cnn_sum_members_ms": sum_2_ort,
            "ort_2cnn_measured_ms": ort2_stat["median"],
            "ort_2cnn_diff_pct": round((ort2_stat["median"] - sum_2_ort) / sum_2_ort * 100.0, 2),
            "pt_3model_sum_members_ms": sum_3_pt,
            "pt_3model_measured_ms": pt3_stat["median"],
            "pt_3model_diff_pct": round((pt3_stat["median"] - sum_3_pt) / sum_3_pt * 100.0, 2),
            "ort_3model_sum_members_ms": sum_3_ort,
            "ort_3model_measured_ms": ort3_stat["median"],
            "ort_3model_diff_pct": round((ort3_stat["median"] - sum_3_ort) / sum_3_ort * 100.0, 2),
            "monotonic_3model_gt_vit_ort": bool(ort3_stat["median"] > vit_fp_med),
            "monotonic_3model_gt_vit_pt": bool(pt3_stat["median"] > vit_pt_med),
        }
        print(
            f"  Additivity check: 2-CNN ONNX sum={sum_2_ort} vs meas={ort2_stat['median']} ({additivity['ort_2cnn_diff_pct']:+.2f}%) | "
            f"3-Model ONNX sum={sum_3_ort} vs meas={ort3_stat['median']} ({additivity['ort_3model_diff_pct']:+.2f}%)"
        )
        assert additivity["monotonic_3model_gt_vit_ort"], "3-Model ONNX must be slower than isolated ViT-B/16!"

        # Part 1B: Co-Resident Session Contention Study (R3 canonical + thread-split baseline)
        print("\n=== [PART 1B] CO-RESIDENT SESSION CONTENTION + THREAD-SPLIT ABLATION ===")
        r3_obj = json.loads((ROOT / "results" / "revision_r3_audit.json").read_text(encoding="utf-8"))
        r3_3way = r3_obj["r1_prime_latency"]["tier_3model_3way_12blocks"]
        r3_ratio_of_medians = {
            "pt_over_spin0": round(r3_3way["pt"]["median"] / r3_3way["ort_spin0"]["median"], 2),
            "spin1_over_spin0": round(r3_3way["ort_spin1"]["median"] / r3_3way["ort_spin0"]["median"], 2),
            "pt_over_spin1": round(r3_3way["pt"]["median"] / r3_3way["ort_spin1"]["median"], 2),
            "median_of_block_ratios_spin0_vs_pt": r3_3way["spin0_vs_pt"],
            "within_block_spin0_over_spin1_med": r3_3way["within_block_spin0_over_spin1_med"],
            "within_block_spin0_over_spin1_range": r3_3way["within_block_spin0_over_spin1_range"],
            "within_block_reduction_pct_med": r3_3way["within_block_reduction_pct_med"],
            "spin0_faster_blocks": r3_3way["spin0_faster_blocks"],
            "exact_sign_p": r3_3way["exact_sign_p"],
            "exact_perm_p": r3_3way["exact_perm_p"],
        }

        time.sleep(COOLDOWN_SEC)
        ort_i4_s1 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=True) for _, o, _ in models_spec]]
        ort_i4_s0 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=False) for _, o, _ in models_spec]]
        ort_i1_s1 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=1, allow_spinning=True) for _, o, _ in models_spec]]
        ort_i1_s0 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=1, allow_spinning=False) for _, o, _ in models_spec]]

        summ_ts, bm_ts = bench_kway_blocks(
            {
                "intra4_spin1": lambda sess=ort_i4_s1: [s.run(None, {n: dummy_np}) for s, n in sess],
                "intra4_spin0": lambda sess=ort_i4_s0: [s.run(None, {n: dummy_np}) for s, n in sess],
                "intra1_spin1": lambda sess=ort_i1_s1: [s.run(None, {n: dummy_np}) for s, n in sess],
                "intra1_spin0": lambda sess=ort_i1_s0: [s.run(None, {n: dummy_np}) for s, n in sess],
            },
            n_blocks=6,
            reps_per_block=3,
            seed=42,
        )
        del ort_i4_s1, ort_i4_s0, ort_i1_s1, ort_i1_s0
        gc.collect()

        print(
            f"  Co-resident 4-way thread-split (6 blocks): "
            f"i4_s1={summ_ts['intra4_spin1']['median']:.2f} ms | "
            f"i4_s0={summ_ts['intra4_spin0']['median']:.2f} ms | "
            f"i1_s1={summ_ts['intra1_spin1']['median']:.2f} ms | "
            f"i1_s0={summ_ts['intra1_spin0']['median']:.2f} ms"
        )
        part1_out = {
            "pcore_pinned": pcore_pinned,
            "affinity_masks": active_mask,
            "power_scheme": pwr,
            "part1a_clean_sequential": {
                "protocol": "P-core pinned (0x0F), OMP/MKL/OPENBLAS/intra_op=4, inter_op=1, ONNX allow_spinning=0, isolated per-config load, 6s cooldown, warmup=5, N=30",
                "stages_1_2_gates": gates_stat,
                "preprocess_224": prep_stat,
                **seq_results,
                "additivity": additivity,
            },
            "part1b_coresident_contention": {
                "r3_12block_3way": r3_3way,
                "r3_ratio_distinction": r3_ratio_of_medians,
                "thread_split_6block_4way": {
                    **summ_ts,
                    "ratio_of_medians_i4s1_over_i4s0": round(summ_ts["intra4_spin1"]["median"] / summ_ts["intra4_spin0"]["median"], 2),
                    "ratio_of_medians_i1s1_over_i4s0": round(summ_ts["intra1_spin1"]["median"] / summ_ts["intra4_spin0"]["median"], 2),
                    "ratio_of_medians_i4s1_over_i1s1": round(summ_ts["intra4_spin1"]["median"] / summ_ts["intra1_spin1"]["median"], 2),
                },
            },
        }

    # ==========================================================================
    # LOAD CACHED PREDICTIONS, LOGITS & PROBS FOR PARTS 2, 3, 4
    # ==========================================================================
    run_dirs = {
        "res": ROOT / "runs" / "b_v2_resnet50" / "20261201_135846" / "eval",
        "eff": ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239" / "eval",
        "vit": ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739" / "eval",
    }
    logits = {k: {s: np.load(d / f"logits_{s}.npy").astype(np.float64) for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}
    probs = {k: {s: np.load(d / f"probs_{s}.npy").astype(np.float64) for s in ("field_val", "field_test", "other_pool")} for k, d in run_dirs.items()}

    df_fv = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_field_val.csv")
    df_ft = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_field_test.csv")
    df_op = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_other_pool.csv")
    y_fv = df_fv["true_idx"].to_numpy(dtype=np.int64)
    y_ft = df_ft["true_idx"].to_numpy(dtype=np.int64)
    grp_ft = df_ft["group_id"].astype(str).to_numpy()

    g_op = df_op["group_id"].astype(str).to_numpy()
    ug_op = np.array(sorted(set(g_op)))
    perm_op = np.random.default_rng(42).permutation(len(ug_op))
    uval_groups = set(ug_op[perm_op[: len(ug_op) // 2]])
    mask_uval = np.isin(g_op, list(uval_groups))
    mask_utest = ~mask_uval
    assert int(mask_uval.sum()) == 5469 and int(mask_utest.sum()) == 5501
    grp_ut = df_op.loc[mask_utest, "group_id"].astype(str).to_numpy()

    # Locked Stage-III parameters
    w3 = np.array([0.23103831256354718, 0.3035288108202008, 0.46543287661625204], dtype=np.float64)
    w3 /= w3.sum()
    T3 = 0.8220114681818518

    w2 = np.array([0.4797, 0.5203], dtype=np.float64)
    w2 /= w2.sum()
    T2 = 0.8557

    T_ind = {k: float(fit_temperature(logits[k]["field_val"], y_fv)) for k in ("res", "eff", "vit")}

    # Fit EffNetV2-S + ViT-B/16 weights & temperature strictly on field_val
    w_ev, T_ev = fit_simplex_temp_from_probs([probs["eff"]["field_val"], probs["vit"]["field_val"]], y_fv)

    def tier_probs(split_name: str):
        p3 = softmax(np.log(np.clip(w3[0] * probs["res"][split_name] + w3[1] * probs["eff"][split_name] + w3[2] * probs["vit"][split_name], 1e-12, 1.0)) / T3, axis=1)
        p2 = softmax(np.log(np.clip(w2[0] * probs["res"][split_name] + w2[1] * probs["eff"][split_name], 1e-12, 1.0)) / T2, axis=1)
        pev = softmax(np.log(np.clip(w_ev[0] * probs["eff"][split_name] + w_ev[1] * probs["vit"][split_name], 1e-12, 1.0)) / T_ev, axis=1)
        pres = softmax(logits["res"][split_name] / T_ind["res"], axis=1)
        peff = softmax(logits["eff"][split_name] / T_ind["eff"], axis=1)
        pvit = softmax(logits["vit"][split_name] / T_ind["vit"], axis=1)
        return {"3model": p3, "2cnn": p2, "eff_vit": pev, "res": pres, "eff": peff, "vit": pvit}

    def tier_energy(split_name: str):
        z3 = w3[0] * logits["res"][split_name] + w3[1] * logits["eff"][split_name] + w3[2] * logits["vit"][split_name]
        z2 = w2[0] * logits["res"][split_name] + w2[1] * logits["eff"][split_name]
        zev = w_ev[0] * logits["eff"][split_name] + w_ev[1] * logits["vit"][split_name]
        return {
            "3model": T3 * logsumexp(z3 / T3, axis=1),
            "2cnn": T2 * logsumexp(z2 / T2, axis=1),
            "eff_vit": T_ev * logsumexp(zev / T_ev, axis=1),
            "res": T_ind["res"] * logsumexp(logits["res"][split_name] / T_ind["res"], axis=1),
            "eff": T_ind["eff"] * logsumexp(logits["eff"][split_name] / T_ind["eff"], axis=1),
            "vit": T_ind["vit"] * logsumexp(logits["vit"][split_name] / T_ind["vit"], axis=1),
        }

    p_ft_tiers = tier_probs("field_test")
    p_op_tiers = tier_probs("other_pool")
    e_ft_tiers = tier_energy("field_test")
    e_op_tiers = tier_energy("other_pool")

    # ==========================================================================
    # PART 2: PAIRED CLUSTER-BOOTSTRAP TIER COMPARISONS (delta ECE & delta AUROC)
    # ==========================================================================
    print("\n=== [PART 2] PAIRED 1,000-CLUSTER BOOTSTRAP TIER COMPARISONS ===")
    present_lbls = np.sort(np.unique(y_ft))
    y_ood = np.concatenate([np.ones(len(df_ft), dtype=np.int64), np.zeros(int(mask_utest.sum()), dtype=np.int64)])
    grp_ood = np.concatenate([grp_ft, grp_ut])

    tier_summary = {}
    for tname in ("3model", "2cnn", "eff_vit", "vit", "eff", "res"):
        pa = p_ft_tiers[tname]
        preds = np.argmax(pa, axis=1)
        corr = (preds == y_ft).astype(np.float64)
        ece = compute_fixed_ece(corr, pa, n_bins=15)
        top1 = float(np.mean(corr) * 100.0)
        mf1 = float(f1_score(y_ft, preds, labels=present_lbls, average="macro", zero_division=0))
        sc_e = np.concatenate([e_ft_tiers[tname], e_op_tiers[tname][mask_utest]])
        au_e = float(roc_auc_score(y_ood, sc_e))
        fp_e = float(fpr95_roc(y_ood, sc_e) * 100.0)
        tier_summary[tname] = {
            "top1_pct": round(top1, 2),
            "macro_f1": round(mf1, 4),
            "fixed15_ece": round(ece, 4),
            "energy_auroc": round(au_e, 4),
            "energy_fpr95_pct": round(fp_e, 2),
        }
        if tname in T_ind:
            tier_summary[tname]["temperature"] = round(float(T_ind[tname]), 6)
    tier_summary["eff_vit"]["weights"] = [round(float(x), 6) for x in w_ev.tolist()]
    tier_summary["eff_vit"]["temperature"] = round(float(T_ev), 6)
    print(f"  EffNetV2-S + ViT-B/16 (w={tier_summary['eff_vit']['weights']}, T={T_ev:.4f}): "
          f"Top-1={tier_summary['eff_vit']['top1_pct']:.2f}%, ECE={tier_summary['eff_vit']['fixed15_ece']:.4f}, "
          f"Energy AUROC={tier_summary['eff_vit']['energy_auroc']:.4f}, FPR95={tier_summary['eff_vit']['energy_fpr95_pct']:.2f}%")

    # Bootstrap indices on field_test (seed 42, 1000 draws)
    rng_ft = np.random.default_rng(42)
    uniq_ft = np.unique(grp_ft)
    g2i_ft = {g: np.where(grp_ft == g)[0] for g in uniq_ft}
    boot_ft_idx = [np.concatenate([g2i_ft[g] for g in rng_ft.choice(uniq_ft, len(uniq_ft), replace=True)]) for _ in range(1000)]

    # Bootstrap indices on field_test + unknown_test (seed 42, 1000 draws)
    rng_ood = np.random.default_rng(42)
    uniq_ood = np.unique(grp_ood)
    g2i_ood = {g: np.where(grp_ood == g)[0] for g in uniq_ood}
    boot_ood_idx = []
    while len(boot_ood_idx) < 1000:
        idx = np.concatenate([g2i_ood[g] for g in rng_ood.choice(uniq_ood, len(uniq_ood), replace=True)])
        if len(np.unique(y_ood[idx])) == 2:
            boot_ood_idx.append(idx)

    pairs = [
        ("3model_vs_2cnn", "3model", "2cnn"),
        ("3model_vs_vit", "3model", "vit"),
        ("3model_vs_eff", "3model", "eff"),
        ("3model_vs_eff_vit", "3model", "eff_vit"),
        ("eff_vit_vs_2cnn", "eff_vit", "2cnn"),
    ]
    paired_comparisons = {}
    for pname, ta, tb in pairs:
        pa, pb = p_ft_tiers[ta], p_ft_tiers[tb]
        ca = (np.argmax(pa, axis=1) == y_ft).astype(np.float64)
        cb = (np.argmax(pb, axis=1) == y_ft).astype(np.float64)
        obs_dece = compute_fixed_ece(ca, pa, 15) - compute_fixed_ece(cb, pb, 15)
        obs_dacc = float((np.mean(ca) - np.mean(cb)) * 100.0)

        deces = []
        daccs = []
        for idx in boot_ft_idx:
            deces.append(compute_fixed_ece(ca[idx], pa[idx], 15) - compute_fixed_ece(cb[idx], pb[idx], 15))
            daccs.append(float((np.mean(ca[idx]) - np.mean(cb[idx])) * 100.0))
        deces = np.asarray(deces, dtype=np.float64)
        daccs = np.asarray(daccs, dtype=np.float64)
        p_ece = float(min(1.0, 2.0 * min(np.mean(deces <= 0.0), np.mean(deces >= 0.0))))
        p_acc = float(min(1.0, 2.0 * min(np.mean(daccs <= 0.0), np.mean(daccs >= 0.0))))

        sa = np.concatenate([e_ft_tiers[ta], e_op_tiers[ta][mask_utest]])
        sb = np.concatenate([e_ft_tiers[tb], e_op_tiers[tb][mask_utest]])
        obs_dau = float(roc_auc_score(y_ood, sa) - roc_auc_score(y_ood, sb))
        daus = []
        for idx in boot_ood_idx:
            daus.append(roc_auc_score(y_ood[idx], sa[idx]) - roc_auc_score(y_ood[idx], sb[idx]))
        daus = np.asarray(daus, dtype=np.float64)
        p_au = float(min(1.0, 2.0 * min(np.mean(daus <= 0.0), np.mean(daus >= 0.0))))

        paired_comparisons[pname] = {
            "delta_ece": round(obs_dece, 4),
            "delta_ece_ci95": [round(float(np.percentile(deces, 2.5)), 4), round(float(np.percentile(deces, 97.5)), 4)],
            "delta_ece_p": round(p_ece, 4),
            "delta_top1_pp": round(obs_dacc, 2),
            "delta_top1_ci95": [round(float(np.percentile(daccs, 2.5)), 2), round(float(np.percentile(daccs, 97.5)), 2)],
            "delta_top1_p": round(p_acc, 4),
            "delta_energy_auroc": round(obs_dau, 4),
            "delta_energy_auroc_ci95": [round(float(np.percentile(daus, 2.5)), 4), round(float(np.percentile(daus, 97.5)), 4)],
            "delta_energy_auroc_p": round(p_au, 4),
        }
        print(
            f"  {pname:20s}: dECE={obs_dece:+.4f} {paired_comparisons[pname]['delta_ece_ci95']} (p={p_ece:.4f}) | "
            f"dAUROC={obs_dau:+.4f} {paired_comparisons[pname]['delta_energy_auroc_ci95']} (p={p_au:.4f})"
        )

    # ==========================================================================
    # PART 3: SOURCE-CONTROLLED OOD CHECK (PlantWild-only & PlantDoc-only ID)
    # ==========================================================================
    print("\n=== [PART 3] SOURCE-CONTROLLED OOD CHECK (PlantWild-only vs PlantDoc-only ID) ===")
    manifest = pd.read_csv(ROOT / "data" / "manifest_v2.csv", low_memory=False)
    p2orig = dict(zip(manifest[manifest["split"] == "other_pool"]["path"], manifest[manifest["split"] == "other_pool"]["orig_label"]))
    op_orig = np.array([str(p2orig.get(p, "")) for p in df_op["path"]])
    id_prefixes = (
        "apple ", "blueberry ", "cherry ", "corn ", "grape", "orange ", "citrus ",
        "peach ", "bell pepper ", "potato ", "raspberry ", "soybean ", "squash ", "strawberry ", "tomato ",
    )
    is_same_crop = np.array([lbl.startswith(id_prefixes) for lbl in op_orig])
    assert int((mask_utest & is_same_crop).sum()) == 1415
    assert int((mask_utest & ~is_same_crop).sum()) == 4086

    p3_ft, p3_op = p_ft_tiers["3model"], p_op_tiers["3model"]
    e3_ft, e3_op = e_ft_tiers["3model"], e_op_tiers["3model"]
    m3_ft, m3_op = p3_ft.max(axis=1), p3_op.max(axis=1)
    tau_msp, tau_eng = 0.43254680336411044, 4.025562238026182
    pred3_ft = np.argmax(p3_ft, axis=1)

    def ood_slice(id_mask: np.ndarray, ood_mask: np.ndarray):
        n_id, n_oo = int(id_mask.sum()), int(ood_mask.sum())
        y_b = np.concatenate([np.ones(n_id, dtype=np.int64), np.zeros(n_oo, dtype=np.int64)])
        g_b = np.concatenate([grp_ft[id_mask], df_op.loc[ood_mask, "group_id"].astype(str).to_numpy()])
        sc_e = np.concatenate([e3_ft[id_mask], e3_op[ood_mask]])
        sc_m = np.concatenate([m3_ft[id_mask], m3_op[ood_mask]])
        au_e, fp_e = float(roc_auc_score(y_b, sc_e)), float(fpr95_roc(y_b, sc_e) * 100.0)
        au_m, fp_m = float(roc_auc_score(y_b, sc_m)), float(fpr95_roc(y_b, sc_m) * 100.0)

        # 1000-draw cluster CI on AUROC
        rng_s = np.random.default_rng(42)
        ug_s = np.unique(g_b)
        g2i_s = {g: np.where(g_b == g)[0] for g in ug_s}
        b_ae, b_am = [], []
        while len(b_ae) < 1000:
            ix = np.concatenate([g2i_s[g] for g in rng_s.choice(ug_s, len(ug_s), replace=True)])
            if len(np.unique(y_b[ix])) < 2:
                continue
            b_ae.append(roc_auc_score(y_b[ix], sc_e[ix]))
            b_am.append(roc_auc_score(y_b[ix], sc_m[ix]))

        dual_keep_id = (m3_ft[id_mask] >= tau_msp) & (e3_ft[id_mask] >= tau_eng)
        dual_rej_oo = (m3_op[ood_mask] < tau_msp) | (e3_op[ood_mask] < tau_eng)
        return {
            "n_id": n_id,
            "n_ood": n_oo,
            "energy_auroc": round(au_e, 4),
            "energy_auroc_ci95": [round(float(np.percentile(b_ae, 2.5)), 4), round(float(np.percentile(b_ae, 97.5)), 4)],
            "energy_fpr95_pct": round(fp_e, 2),
            "msp_auroc": round(au_m, 4),
            "msp_auroc_ci95": [round(float(np.percentile(b_am, 2.5)), 4), round(float(np.percentile(b_am, 97.5)), 4)],
            "msp_fpr95_pct": round(fp_m, 2),
            "dual_id_cov_pct": round(float(dual_keep_id.mean() * 100.0), 2),
            "dual_id_acc_pct": round(float((pred3_ft[id_mask][dual_keep_id] == y_ft[id_mask][dual_keep_id]).mean() * 100.0), 2),
            "dual_ood_rej_pct": round(float(dual_rej_oo.mean() * 100.0), 2),
        }

    src_ft = df_ft["source"].astype(str).to_numpy()
    id_subsets = {
        "all_field_test_1574": np.ones(len(df_ft), dtype=bool),
        "plantwild_only_1212": src_ft == "plantwild",
        "plantdoc_only_362": src_ft == "plantdoc",
    }
    ood_subsets = {
        "unknown_test_5501": mask_utest,
        "near_ood_same_crop_1415": mask_utest & is_same_crop,
        "far_ood_nontarget_4086": mask_utest & ~is_same_crop,
    }
    part3_out = {}
    for ik, imsk in id_subsets.items():
        part3_out[ik] = {}
        for ok, omsk in ood_subsets.items():
            res_s = ood_slice(imsk, omsk)
            part3_out[ik][ok] = res_s
            print(
                f"  {ik:21s} vs {ok:24s}: Energy AUROC={res_s['energy_auroc']:.4f} {res_s['energy_auroc_ci95']} "
                f"(FPR95={res_s['energy_fpr95_pct']:.2f}%) | MSP AUROC={res_s['msp_auroc']:.4f} | Dual Rej={res_s['dual_ood_rej_pct']:.2f}%"
            )

    # ==========================================================================
    # PART 4: BOTANICAL / CONFUSION-WEIGHTED WRONG-CROP STRESS TEST
    # ==========================================================================
    print("\n=== [PART 4] BOTANICAL & CONFUSION-WEIGHTED WRONG-CROP STRESS TEST ===")
    with open(ROOT / "ml" / "checkpoints" / "classes.json", "r", encoding="utf-8") as f:
        cls_obj = json.load(f)
    classes = cls_obj if isinstance(cls_obj, list) else (cls_obj.get("classes") or [cls_obj[str(i)] for i in range(len(cls_obj))])
    crop_of_class = [c.split("___")[0] for c in classes]
    uniq_crops = sorted(set(crop_of_class))
    crop_to_idx = {c: i for i, c in enumerate(uniq_crops)}

    p3_fv = softmax(np.log(np.clip(w3[0] * probs["res"]["field_val"] + w3[1] * probs["eff"]["field_val"] + w3[2] * probs["vit"]["field_val"], 1e-12, 1.0)) / T3, axis=1)
    pred3_fv = np.argmax(p3_fv, axis=1)
    true_crops_fv = np.array([crop_of_class[int(i)] for i in y_fv])
    pred_crops_fv = np.array([crop_of_class[int(i)] for i in pred3_fv])

    true_crops_ft = np.array([crop_of_class[int(i)] for i in y_ft])
    pred_crops_ft = np.array([crop_of_class[int(i)] for i in pred3_ft])
    ft_crop_cls_counts = pd.Series(y_ft).groupby(true_crops_ft).nunique().to_dict()
    multi8_mask = np.array([ft_crop_cls_counts[cr] >= 2 for cr in true_crops_ft])
    assert int(multi8_mask.sum()) == 1274

    # Oracle masked predictions on field_test
    pred_oracle_ft = np.zeros_like(pred3_ft)
    for i in range(len(y_ft)):
        valid_c = [j for j, cr in enumerate(crop_of_class) if cr == true_crops_ft[i]]
        pred_oracle_ft[i] = valid_c[int(np.argmax(p3_ft[i, valid_c]))]

    crop_mass_ft = np.column_stack([p3_ft[:, [j for j, cr in enumerate(crop_of_class) if cr == cn]].sum(axis=1) for cn in uniq_crops])
    top_crop_ft = crop_mass_ft.argmax(axis=1)

    def build_empirical_confusion_weights(true_c_arr, pred_c_arr, smooth_alpha: float = 0.0):
        mat = np.full((len(uniq_crops), len(uniq_crops)), smooth_alpha, dtype=np.float64)
        for tc, pc in zip(true_c_arr, pred_c_arr):
            if tc != pc:
                mat[crop_to_idx[tc], crop_to_idx[pc]] += 1.0
        for r in range(len(uniq_crops)):
            mat[r, r] = 0.0
            s = mat[r].sum()
            if s > 0:
                mat[r] /= s
            else:
                mat[r] = 1.0 / (len(uniq_crops) - 1)
                mat[r, r] = 0.0
        return mat

    fv_conf_strict = build_empirical_confusion_weights(true_crops_fv, pred_crops_fv, smooth_alpha=0.0)
    fv_conf_smooth = build_empirical_confusion_weights(true_crops_fv, pred_crops_fv, smooth_alpha=0.1)
    ft_conf_strict = build_empirical_confusion_weights(true_crops_ft, pred_crops_ft, smooth_alpha=0.0)

    solanaceae = ["Tomato", "Potato", "Pepper,_bell"]
    sol_set = set(solanaceae)

    def build_solanaceae_weights(fallback_mat):
        mat = fallback_mat.copy()
        for c in solanaceae:
            r = crop_to_idx[c]
            mat[r, :] = 0.0
            for c2 in solanaceae:
                if c2 != c:
                    mat[r, crop_to_idx[c2]] = 0.5
        return mat

    uniform_mat = np.full((len(uniq_crops), len(uniq_crops)), 1.0 / (len(uniq_crops) - 1), dtype=np.float64)
    np.fill_diagonal(uniform_mat, 0.0)
    sol_plus_uniform_mat = build_solanaceae_weights(uniform_mat)
    sol_plus_fv_mat = build_solanaceae_weights(fv_conf_strict)

    auto_ok_all = (pred3_ft == y_ft).astype(np.float64)

    def eval_wrong_crop_scheme(idxs, weight_mat):
        oracle_ok = (pred_oracle_ft[idxs] == y_ft[idxs]).astype(np.float64)
        auto_ok = auto_ok_all[idxs]
        acc_auto = float(auto_ok.mean())
        acc_oracle = float(oracle_ok.mean())

        catch_probs = []
        fb_acc_probs = []
        for i in idxs:
            tc_i = crop_to_idx[true_crops_ft[i]]
            w_row = weight_mat[tc_i]
            caught_vec = np.array([(top_crop_ft[i] != wc_i) and (crop_mass_ft[i, wc_i] < 0.25) for wc_i in range(len(uniq_crops))], dtype=np.float64)
            p_catch = float(np.dot(w_row, caught_vec))
            catch_probs.append(p_catch)
            fb_acc_probs.append(p_catch * float(auto_ok_all[i]))

        mean_catch = float(np.mean(catch_probs))
        mean_fb_acc = float(np.mean(fb_acc_probs))

        rates = {}
        for r in (0.05, 0.10):
            unguarded = (1.0 - r) * acc_oracle
            guarded = (1.0 - r) * acc_oracle + r * mean_fb_acc
            rates[f"r_{int(r*100)}pct"] = {
                "unguarded_top1_pct": round(unguarded * 100.0, 2),
                "guarded_top1_pct": round(guarded * 100.0, 2),
                "gain_pp": round((guarded - unguarded) * 100.0, 2),
            }
        return {
            "n_samples": int(len(idxs)),
            "auto_top1_pct": round(acc_auto * 100.0, 2),
            "oracle_top1_pct": round(acc_oracle * 100.0, 2),
            "guardrail_catch_rate_pct": round(mean_catch * 100.0, 2),
            "wrong_crop_guarded_top1_pct": round(mean_fb_acc * 100.0, 2),
            **rates,
        }

    idx_multi8 = np.where(multi8_mask)[0]
    idx_solanaceae = np.where(np.array([cr in sol_set for cr in true_crops_ft]))[0]
    assert int(len(idx_solanaceae)) == 643  # Tomato 419 + Potato 148 + Pepper 76

    part4_out = {
        "multi8_uniform_13crop": eval_wrong_crop_scheme(idx_multi8, uniform_mat),
        "solanaceae_only_swap_643": eval_wrong_crop_scheme(idx_solanaceae, sol_plus_uniform_mat),
        "multi8_solanaceae_plus_uniform": eval_wrong_crop_scheme(idx_multi8, sol_plus_uniform_mat),
        "multi8_field_val_confusion_strict": eval_wrong_crop_scheme(idx_multi8, fv_conf_strict),
        "multi8_field_val_confusion_smoothed": eval_wrong_crop_scheme(idx_multi8, fv_conf_smooth),
        "multi8_solanaceae_plus_fv_confusion": eval_wrong_crop_scheme(idx_multi8, sol_plus_fv_mat),
        "multi8_field_test_confusion_sensitivity": eval_wrong_crop_scheme(idx_multi8, ft_conf_strict),
    }

    for k, v in part4_out.items():
        print(
            f"  {k:38s}: Catch={v['guardrail_catch_rate_pct']:5.2f}% | "
            f"r=5% Guarded={v['r_5pct']['guarded_top1_pct']:.2f}% (Unguarded {v['r_5pct']['unguarded_top1_pct']:.2f}%) | "
            f"r=10% Guarded={v['r_10pct']['guarded_top1_pct']:.2f}% (Unguarded {v['r_10pct']['unguarded_top1_pct']:.2f}%)"
        )

    out = {
        "part1_cpu_latency": part1_out,
        "part2_paired_tier_comparisons": {
            "tier_summary": tier_summary,
            "paired_comparisons": paired_comparisons,
        },
        "part3_source_controlled_ood": part3_out,
        "part4_botanical_wrong_crop": part4_out,
    }
    assert_no_nans(out)
    out_path = ROOT / "results" / "revision_r4_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} cleanly with 0 NaNs.")


if __name__ == "__main__":
    main()
