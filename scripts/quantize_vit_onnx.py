#!/usr/bin/env python3
"""
Dynamic INT8 Quantization & Parity/Latency Benchmark for Stage-III ViT-B/16 ONNX.

Applies ONNX Runtime shape-inference pre-processing and dynamic QUInt8 quantization
(MatMul, Gemm) to `runs/onnx/vit_b_16.onnx` -> `runs/onnx/vit_b_16_int8.onnx` without
modifying the original FP32 model, then benchmarks:
  1. Single-image (1 x 3 x 224 x 224) CPU latency:
     - vit_b_16 FP32 ORT vs. vit_b_16 INT8 ORT
     - Full FP32 ORT ensemble vs. Hybrid ORT ensemble (FP32 CNNs + INT8 ViT)
  2. pv_clean_test accuracy, flip count, cross-crop/confident errors, and prob parity.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageOps

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.labels import parse_label  # noqa: E402
from ml.analysis.benchmark_latency import get_cpu_name, get_power_plan  # noqa: E402
from ml.evaluate import build_eval_transform  # noqa: E402
from ml.src.datasets import load_unified_class_to_idx  # noqa: E402
from scripts.audit_production import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    DEFAULT_PV_CLEAN_CSV,
    DEFAULT_PV_DIR,
    DEFAULT_UNIFIED_YAML,
    _calibrate_probs,
    _classify_status,
    _collect_38_class_eval_set,
)
from scripts.benchmark_onnx_vs_pytorch import _numpy_softmax, _summarize_timings  # noqa: E402
from scripts.export_onnx import _resolve_repo_path  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("quantize_vit_onnx")

DEFAULT_ONNX_DIR = "runs/onnx"
DEFAULT_VIT_FP32_PATH = "runs/onnx/vit_b_16.onnx"
DEFAULT_VIT_INT8_PATH = "runs/onnx/vit_b_16_int8.onnx"
DEFAULT_RESNET_PATH = "runs/onnx/resnet50.onnx"
DEFAULT_EFFNET_PATH = "runs/onnx/efficientnet_v2_s.onnx"
DEFAULT_REPORT_PATH = "runs/onnx/vit_int8_report.json"

DEFAULT_SIMPLEX_WEIGHTS: Tuple[float, float, float] = (
    0.23103831256354718,
    0.3035288108202008,
    0.46543287661625204,
)
DEFAULT_TEMPERATURE: float = 0.8220114681818518
DEFAULT_CONFIDENT_THRESHOLD: float = 0.7858
DEFAULT_UNCERTAIN_THRESHOLD: float = 0.4325
DEFAULT_OP_TYPES: Tuple[str, ...] = ("MatMul", "Gemm")


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024.0 * 1024.0), 4)


def _create_ort_session(
    onnx_path: Path,
    threads: int = 4,
) -> Tuple[ort.InferenceSession, str, str, Tuple[int, ...]]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, int(threads))
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    in_shape = tuple(int(d) if isinstance(d, int) and d > 0 else 1 for d in in_meta.shape)
    return sess, in_meta.name, out_meta.name, in_shape


def quantize_onnx_model(
    input_onnx_path: Path,
    output_onnx_path: Path,
    op_types_to_quantize: Sequence[str] = DEFAULT_OP_TYPES,
    weight_type: QuantType = QuantType.QUInt8,
) -> Dict[str, Any]:
    """
    Pre-processes `input_onnx_path` via `quant_pre_process` into a temporary file,
    then runs `quantize_dynamic` to produce `output_onnx_path` without altering the source file.
    """
    src = Path(input_onnx_path).resolve()
    dst = Path(output_onnx_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source ONNX model not found: {src}")
    if src == dst:
        raise ValueError(f"Output ONNX path must differ from source path: {dst}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    size_before_mb = _file_size_mb(src)

    with tempfile.TemporaryDirectory(prefix="vit_onnx_quant_") as tmp_dir:
        pre_path = Path(tmp_dir) / f"{src.stem}_preprocessed.onnx"
        logger.info("Running quant_pre_process on %s -> %s", src, pre_path)
        try:
            quant_pre_process(
                input_model=str(src),
                output_model_path=str(pre_path),
            )
        except Exception as exc:
            logger.warning(
                "quant_pre_process symbolic shape inference failed (%s: %s); "
                "retrying with skip_symbolic_shape=True.",
                type(exc).__name__,
                exc,
            )
            quant_pre_process(
                input_model=str(src),
                output_model_path=str(pre_path),
                skip_symbolic_shape=True,
            )

        logger.info(
            "Running quantize_dynamic (ops=%s, weight_type=%s) -> %s",
            list(op_types_to_quantize),
            weight_type.name,
            dst,
        )
        quantize_dynamic(
            model_input=str(pre_path),
            model_output=str(dst),
            op_types_to_quantize=list(op_types_to_quantize),
            weight_type=weight_type,
        )

    # Preserve original metadata properties if quantization dropped them.
    src_model = onnx.load(str(src), load_external_data=False)
    dst_model = onnx.load(str(dst), load_external_data=False)
    if src_model.metadata_props and not dst_model.metadata_props:
        for prop in src_model.metadata_props:
            new_prop = dst_model.metadata_props.add()
            new_prop.key = prop.key
            new_prop.value = prop.value
        onnx.save(dst_model, str(dst))

    size_after_mb = _file_size_mb(dst)
    reduction_pct = (
        round((1.0 - (size_after_mb / size_before_mb)) * 100.0, 2)
        if size_before_mb > 0.0
        else 0.0
    )
    compression_ratio = (
        round(size_before_mb / max(1e-9, size_after_mb), 2) if size_after_mb > 0.0 else 0.0
    )

    logger.info(
        "Quantized size: %.2f MB -> %.2f MB (%.2f%% smaller, %.2fx compression)",
        size_before_mb,
        size_after_mb,
        reduction_pct,
        compression_ratio,
    )
    return {
        "input_onnx_path": str(src),
        "output_onnx_path": str(dst),
        "op_types_to_quantize": list(op_types_to_quantize),
        "weight_type": weight_type.name,
        "size_before_mb": round(size_before_mb, 2),
        "size_after_mb": round(size_after_mb, 2),
        "size_reduction_pct": reduction_pct,
        "compression_ratio": compression_ratio,
    }


def benchmark_vit_and_ensemble(
    resnet_onnx_path: Path,
    effnet_onnx_path: Path,
    vit_fp32_onnx_path: Path,
    vit_int8_onnx_path: Path,
    weights: Sequence[float] = DEFAULT_SIMPLEX_WEIGHTS,
    temperature: float = DEFAULT_TEMPERATURE,
    threads: int = 4,
    warmup: int = 5,
    rounds: int = 5,
    runs_per_round: int = 6,
    input_shape: Optional[Tuple[int, ...]] = None,
) -> Dict[str, Any]:
    """
    Benchmarks CPU inference latency (batch size 1) with interleaved rounds for:
      - vit_b_16 FP32 ORT vs. vit_b_16 INT8 ORT
      - Full FP32 ORT ensemble vs. Hybrid ORT ensemble (FP32 ResNet/EffNet + INT8 ViT)
    """
    norm_w_total = float(sum(weights))
    norm_weights = [float(w) / norm_w_total for w in weights]

    resnet_sess, resnet_in, resnet_out, resnet_shape = _create_ort_session(resnet_onnx_path, threads)
    effnet_sess, effnet_in, effnet_out, effnet_shape = _create_ort_session(effnet_onnx_path, threads)
    vit_fp32_sess, vit_fp32_in, vit_fp32_out, vit_fp32_shape = _create_ort_session(
        vit_fp32_onnx_path, threads
    )
    vit_int8_sess, vit_int8_in, vit_int8_out, vit_int8_shape = _create_ort_session(
        vit_int8_onnx_path, threads
    )

    sample_shape = tuple(input_shape) if input_shape is not None else vit_fp32_shape
    if len(sample_shape) != 4:
        sample_shape = (1, 3, 224, 224)
    rng = np.random.default_rng(42)
    sample_np = np.ascontiguousarray(rng.standard_normal(sample_shape, dtype=np.float32))

    fp32_members = [
        (resnet_sess, resnet_in, resnet_out),
        (effnet_sess, effnet_in, effnet_out),
        (vit_fp32_sess, vit_fp32_in, vit_fp32_out),
    ]
    hybrid_members = [
        (resnet_sess, resnet_in, resnet_out),
        (effnet_sess, effnet_in, effnet_out),
        (vit_int8_sess, vit_int8_in, vit_int8_out),
    ]

    def _run_single(sess: ort.InferenceSession, in_name: str, out_name: str) -> None:
        _ = sess.run([out_name], {in_name: sample_np})

    def _run_ensemble(members: Sequence[Tuple[ort.InferenceSession, str, str]]) -> None:
        weighted_probs: Optional[np.ndarray] = None
        for (sess, in_name, out_name), w in zip(members, norm_weights):
            logits = sess.run([out_name], {in_name: sample_np})[0]
            probs = _numpy_softmax(logits.astype(np.float64))
            term = w * probs
            weighted_probs = term if weighted_probs is None else weighted_probs + term
        assert weighted_probs is not None
        ens_logits = np.log(np.clip(weighted_probs, 1e-12, None))
        _ = _numpy_softmax(ens_logits / max(1e-5, float(temperature)))

    for _ in range(max(1, int(warmup))):
        _run_single(vit_fp32_sess, vit_fp32_in, vit_fp32_out)
        _run_single(vit_int8_sess, vit_int8_in, vit_int8_out)
        _run_ensemble(fp32_members)
        _run_ensemble(hybrid_members)

    timings: Dict[str, List[float]] = {
        "vit_fp32": [],
        "vit_int8": [],
        "ensemble_fp32": [],
        "ensemble_hybrid": [],
    }

    for _ in range(max(1, int(rounds))):
        for _ in range(max(1, int(runs_per_round))):
            t0 = time.perf_counter()
            _run_single(vit_fp32_sess, vit_fp32_in, vit_fp32_out)
            timings["vit_fp32"].append((time.perf_counter() - t0) * 1000.0)

        for _ in range(max(1, int(runs_per_round))):
            t0 = time.perf_counter()
            _run_single(vit_int8_sess, vit_int8_in, vit_int8_out)
            timings["vit_int8"].append((time.perf_counter() - t0) * 1000.0)

        for _ in range(max(1, int(runs_per_round))):
            t0 = time.perf_counter()
            _run_ensemble(fp32_members)
            timings["ensemble_fp32"].append((time.perf_counter() - t0) * 1000.0)

        for _ in range(max(1, int(runs_per_round))):
            t0 = time.perf_counter()
            _run_ensemble(hybrid_members)
            timings["ensemble_hybrid"].append((time.perf_counter() - t0) * 1000.0)

    vit_fp32_stats = _summarize_timings(timings["vit_fp32"])
    vit_int8_stats = _summarize_timings(timings["vit_int8"])
    ens_fp32_stats = _summarize_timings(timings["ensemble_fp32"])
    ens_hybrid_stats = _summarize_timings(timings["ensemble_hybrid"])

    vit_speedup = round(vit_fp32_stats["median_ms"] / max(1e-6, vit_int8_stats["median_ms"]), 2)
    ens_speedup = round(ens_fp32_stats["median_ms"] / max(1e-6, ens_hybrid_stats["median_ms"]), 2)

    return {
        "cpu": get_cpu_name(),
        "power_plan": get_power_plan(),
        "onnxruntime_version": ort.__version__,
        "threads": max(1, int(threads)),
        "warmup": int(warmup),
        "rounds": int(rounds),
        "runs_per_round": int(runs_per_round),
        "input_shape": list(sample_shape),
        "session_shapes": {
            "resnet50": list(resnet_shape),
            "efficientnet_v2_s": list(effnet_shape),
            "vit_b_16_fp32": list(vit_fp32_shape),
            "vit_b_16_int8": list(vit_int8_shape),
        },
        "vit_b_16": {
            "fp32_ort": vit_fp32_stats,
            "int8_ort": vit_int8_stats,
            "speedup_int8_vs_fp32": vit_speedup,
        },
        "ensemble": {
            "fp32_ort": ens_fp32_stats,
            "hybrid_int8_vit_ort": ens_hybrid_stats,
            "speedup_hybrid_vs_fp32": ens_speedup,
        },
    }


def _compute_parity_summary(
    samples: Sequence[Tuple[Path, str]],
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    class_to_idx: Mapping[str, int],
    idx_to_class: Mapping[int, str],
    confident_threshold: float,
    uncertain_threshold: float,
    include_error_counts: bool,
) -> Dict[str, Any]:
    n_samples = len(samples)
    true_indices = np.array([class_to_idx[lbl] for _, lbl in samples], dtype=np.int64)
    preds_a = np.argmax(probs_a, axis=1)
    preds_b = np.argmax(probs_b, axis=1)

    correct_a = int(np.sum(preds_a == true_indices))
    correct_b = int(np.sum(preds_b == true_indices))
    acc_a = round(correct_a / n_samples, 6) if n_samples else 0.0
    acc_b = round(correct_b / n_samples, 6) if n_samples else 0.0

    flips: List[Dict[str, Any]] = []
    for i, (img_p, true_lbl) in enumerate(samples):
        if int(preds_a[i]) != int(preds_b[i]):
            flips.append({
                "image": img_p.name,
                "true_label": true_lbl,
                "pred_fp32": idx_to_class[int(preds_a[i])],
                "prob_fp32": round(float(probs_a[i, preds_a[i]]), 6),
                "pred_quant": idx_to_class[int(preds_b[i])],
                "prob_quant": round(float(probs_b[i, preds_b[i]]), 6),
            })

    diffs = np.abs(probs_a - probs_b)
    summary: Dict[str, Any] = {
        "n_samples": n_samples,
        "fp32_correct": correct_a,
        "quant_correct": correct_b,
        "fp32_top1_accuracy": acc_a,
        "quant_top1_accuracy": acc_b,
        "top1_accuracy_delta": round(acc_b - acc_a, 6),
        "top1_flip_count": len(flips),
        "top1_flips": flips,
        "max_abs_prob_diff": float(np.max(diffs)) if diffs.size else 0.0,
        "mean_abs_prob_diff": float(np.mean(diffs)) if diffs.size else 0.0,
    }

    if include_error_counts:
        cross_crop_a = 0
        cross_crop_b = 0
        confident_err_a = 0
        confident_err_b = 0
        for i, (_, true_lbl) in enumerate(samples):
            true_crop = parse_label(true_lbl)[0]

            pred_cls_a = idx_to_class[int(preds_a[i])]
            conf_a = float(probs_a[i, preds_a[i]])
            status_a = _classify_status(conf_a, confident_threshold, uncertain_threshold)
            if pred_cls_a != true_lbl:
                if parse_label(pred_cls_a)[0] != true_crop:
                    cross_crop_a += 1
                if status_a == "confident":
                    confident_err_a += 1

            pred_cls_b = idx_to_class[int(preds_b[i])]
            conf_b = float(probs_b[i, preds_b[i]])
            status_b = _classify_status(conf_b, confident_threshold, uncertain_threshold)
            if pred_cls_b != true_lbl:
                if parse_label(pred_cls_b)[0] != true_crop:
                    cross_crop_b += 1
                if status_b == "confident":
                    confident_err_b += 1

        summary.update({
            "fp32_cross_crop_error_count": cross_crop_a,
            "hybrid_cross_crop_error_count": cross_crop_b,
            "fp32_confident_error_count": confident_err_a,
            "hybrid_confident_error_count": confident_err_b,
        })

    return summary


def evaluate_pv_clean_test_parity(
    resnet_onnx_path: Path,
    effnet_onnx_path: Path,
    vit_fp32_onnx_path: Path,
    vit_int8_onnx_path: Path,
    samples: Sequence[Tuple[Path, str]],
    class_to_idx: Mapping[str, int],
    weights: Sequence[float] = DEFAULT_SIMPLEX_WEIGHTS,
    temperature: float = DEFAULT_TEMPERATURE,
    confident_threshold: float = DEFAULT_CONFIDENT_THRESHOLD,
    uncertain_threshold: float = DEFAULT_UNCERTAIN_THRESHOLD,
    threads: int = 4,
    img_size: int = 224,
    dataset_source: str = "pv_clean_test",
) -> Dict[str, Any]:
    """
    Evaluates standalone ViT FP32 vs INT8 and Full FP32 vs Hybrid INT8-ViT ORT ensembles
    at batch size 1 using squash `img_size x img_size` preprocessing.
    """
    idx_to_class = {int(v): str(k) for k, v in class_to_idx.items()}
    eval_tf = build_eval_transform({"preprocess": "squash", "img_size": int(img_size)})

    resnet_sess, resnet_in, resnet_out, _ = _create_ort_session(resnet_onnx_path, threads)
    effnet_sess, effnet_in, effnet_out, _ = _create_ort_session(effnet_onnx_path, threads)
    vit_fp32_sess, vit_fp32_in, vit_fp32_out, _ = _create_ort_session(vit_fp32_onnx_path, threads)
    vit_int8_sess, vit_int8_in, vit_int8_out, _ = _create_ort_session(vit_int8_onnx_path, threads)

    n_samples = len(samples)
    n_classes = len(class_to_idx)
    resnet_probs = np.zeros((n_samples, n_classes), dtype=np.float64)
    effnet_probs = np.zeros((n_samples, n_classes), dtype=np.float64)
    vit_fp32_probs = np.zeros((n_samples, n_classes), dtype=np.float64)
    vit_int8_probs = np.zeros((n_samples, n_classes), dtype=np.float64)

    t0 = time.perf_counter()
    for i, (img_path, _) in enumerate(samples):
        with Image.open(img_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            tensor = eval_tf(rgb).unsqueeze(0)
        input_np = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)

        r_logits = resnet_sess.run([resnet_out], {resnet_in: input_np})[0].astype(np.float64)
        e_logits = effnet_sess.run([effnet_out], {effnet_in: input_np})[0].astype(np.float64)
        vf_logits = vit_fp32_sess.run([vit_fp32_out], {vit_fp32_in: input_np})[0].astype(np.float64)
        vi_logits = vit_int8_sess.run([vit_int8_out], {vit_int8_in: input_np})[0].astype(np.float64)

        resnet_probs[i] = _numpy_softmax(r_logits)[0]
        effnet_probs[i] = _numpy_softmax(e_logits)[0]
        vit_fp32_probs[i] = _numpy_softmax(vf_logits)[0]
        vit_int8_probs[i] = _numpy_softmax(vi_logits)[0]

        if (i + 1) % 200 == 0 or (i + 1) == n_samples:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / max(1e-6, elapsed)
            logger.info(
                "Evaluated %d/%d images (%.2f img/s, %.1fs)",
                i + 1,
                n_samples,
                rate,
                elapsed,
            )

    fp32_ens_cal_probs = _calibrate_probs(
        [resnet_probs, effnet_probs, vit_fp32_probs], weights, temperature
    )
    hybrid_ens_cal_probs = _calibrate_probs(
        [resnet_probs, effnet_probs, vit_int8_probs], weights, temperature
    )

    standalone_summary = _compute_parity_summary(
        samples=samples,
        probs_a=vit_fp32_probs,
        probs_b=vit_int8_probs,
        class_to_idx=class_to_idx,
        idx_to_class=idx_to_class,
        confident_threshold=confident_threshold,
        uncertain_threshold=uncertain_threshold,
        include_error_counts=False,
    )
    standalone_formatted = {
        "n_samples": standalone_summary["n_samples"],
        "fp32_correct": standalone_summary["fp32_correct"],
        "int8_correct": standalone_summary["quant_correct"],
        "fp32_top1_accuracy": standalone_summary["fp32_top1_accuracy"],
        "int8_top1_accuracy": standalone_summary["quant_top1_accuracy"],
        "top1_accuracy_delta": standalone_summary["top1_accuracy_delta"],
        "top1_flip_count": standalone_summary["top1_flip_count"],
        "top1_flips": standalone_summary["top1_flips"],
        "max_abs_prob_diff": standalone_summary["max_abs_prob_diff"],
        "mean_abs_prob_diff": standalone_summary["mean_abs_prob_diff"],
    }

    ens_summary = _compute_parity_summary(
        samples=samples,
        probs_a=fp32_ens_cal_probs,
        probs_b=hybrid_ens_cal_probs,
        class_to_idx=class_to_idx,
        idx_to_class=idx_to_class,
        confident_threshold=confident_threshold,
        uncertain_threshold=uncertain_threshold,
        include_error_counts=True,
    )
    ensemble_formatted = {
        "n_samples": ens_summary["n_samples"],
        "fp32_correct": ens_summary["fp32_correct"],
        "hybrid_correct": ens_summary["quant_correct"],
        "fp32_top1_accuracy": ens_summary["fp32_top1_accuracy"],
        "hybrid_top1_accuracy": ens_summary["quant_top1_accuracy"],
        "top1_accuracy_delta": ens_summary["top1_accuracy_delta"],
        "top1_flip_count": ens_summary["top1_flip_count"],
        "top1_flips": ens_summary["top1_flips"],
        "fp32_cross_crop_error_count": ens_summary["fp32_cross_crop_error_count"],
        "hybrid_cross_crop_error_count": ens_summary["hybrid_cross_crop_error_count"],
        "fp32_confident_error_count": ens_summary["fp32_confident_error_count"],
        "hybrid_confident_error_count": ens_summary["hybrid_confident_error_count"],
        "max_abs_calibrated_prob_diff": ens_summary["max_abs_prob_diff"],
        "mean_abs_calibrated_prob_diff": ens_summary["mean_abs_prob_diff"],
    }

    return {
        "dataset_source": dataset_source,
        "n_samples": n_samples,
        "batch_size": 1,
        "preprocess": f"squash_{img_size}x{img_size}",
        "weights": list(weights),
        "temperature": float(temperature),
        "confident_threshold": float(confident_threshold),
        "uncertain_threshold": float(uncertain_threshold),
        "eval_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "standalone_vit_b_16": standalone_formatted,
        "ensemble": ensemble_formatted,
    }


def run_quantize_and_benchmark(
    vit_fp32_onnx_path: Path,
    vit_int8_onnx_path: Path,
    resnet_onnx_path: Path,
    effnet_onnx_path: Path,
    samples: Sequence[Tuple[Path, str]],
    class_to_idx: Mapping[str, int],
    dataset_source: str = "pv_clean_test",
    weights: Sequence[float] = DEFAULT_SIMPLEX_WEIGHTS,
    temperature: float = DEFAULT_TEMPERATURE,
    confident_threshold: float = DEFAULT_CONFIDENT_THRESHOLD,
    uncertain_threshold: float = DEFAULT_UNCERTAIN_THRESHOLD,
    threads: int = 4,
    warmup: int = 5,
    rounds: int = 5,
    runs_per_round: int = 6,
    img_size: int = 224,
    input_shape: Optional[Tuple[int, ...]] = None,
    out_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs INT8 quantization, latency benchmarking, and accuracy parity evaluation."""
    quant_info = quantize_onnx_model(
        input_onnx_path=vit_fp32_onnx_path,
        output_onnx_path=vit_int8_onnx_path,
    )
    latency = benchmark_vit_and_ensemble(
        resnet_onnx_path=resnet_onnx_path,
        effnet_onnx_path=effnet_onnx_path,
        vit_fp32_onnx_path=vit_fp32_onnx_path,
        vit_int8_onnx_path=vit_int8_onnx_path,
        weights=weights,
        temperature=temperature,
        threads=threads,
        warmup=warmup,
        rounds=rounds,
        runs_per_round=runs_per_round,
        input_shape=input_shape,
    )
    accuracy = evaluate_pv_clean_test_parity(
        resnet_onnx_path=resnet_onnx_path,
        effnet_onnx_path=effnet_onnx_path,
        vit_fp32_onnx_path=vit_fp32_onnx_path,
        vit_int8_onnx_path=vit_int8_onnx_path,
        samples=samples,
        class_to_idx=class_to_idx,
        weights=weights,
        temperature=temperature,
        confident_threshold=confident_threshold,
        uncertain_threshold=uncertain_threshold,
        threads=threads,
        img_size=img_size,
        dataset_source=dataset_source,
    )

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quantization": quant_info,
        "latency_benchmark": latency,
        "accuracy_parity": accuracy,
    }

    if out_report_path is not None:
        out_p = Path(out_report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Saved report to %s", out_p)

    return report


def print_comparison_table(report: Mapping[str, Any], out_report_path: Optional[Path] = None) -> None:
    """Prints a clean comparison table of file size, latency, and accuracy parity."""
    q = report["quantization"]
    lat = report["latency_benchmark"]
    acc = report["accuracy_parity"]
    vit_lat = lat["vit_b_16"]
    ens_lat = lat["ensemble"]
    vit_acc = acc["standalone_vit_b_16"]
    ens_acc = acc["ensemble"]

    sep = "=" * 96
    dash = "-" * 96
    print("\n" + sep)
    print(
        f"ViT-B/16 Dynamic INT8 Quantization Report | ORT {lat['onnxruntime_version']} | "
        f"threads={lat['threads']} | CPU: {lat['cpu']}"
    )
    print(sep)
    print(
        f"Model Size: {q['size_before_mb']:.2f} MB (FP32) -> {q['size_after_mb']:.2f} MB (INT8) "
        f"[{q['size_reduction_pct']:.2f}% reduction, {q['compression_ratio']:.2f}x smaller]"
    )
    print(dash)
    print("Latency Comparison (batch_size=1, shape=" + str(lat["input_shape"]) + ")")
    print(
        f"{'Variant':<26} | {'Median (ms)':>11} | {'Mean (ms)':>9} | "
        f"{'p10 (ms)':>8} | {'p90 (ms)':>8} | {'Speedup':>8}"
    )
    print(dash)
    for label, stats, spd in [
        ("vit_b_16 (FP32 ORT)", vit_lat["fp32_ort"], 1.0),
        ("vit_b_16 (INT8 ORT)", vit_lat["int8_ort"], vit_lat["speedup_int8_vs_fp32"]),
        ("Ensemble (Full FP32 ORT)", ens_lat["fp32_ort"], 1.0),
        ("Ensemble (Hybrid INT8-ViT)", ens_lat["hybrid_int8_vit_ort"], ens_lat["speedup_hybrid_vs_fp32"]),
    ]:
        spd_str = "baseline" if spd == 1.0 else f"{spd:.2f}x"
        print(
            f"{label:<26} | {stats['median_ms']:>11.2f} | {stats['mean_ms']:>9.2f} | "
            f"{stats['p10_ms']:>8.2f} | {stats['p90_ms']:>8.2f} | {spd_str:>8}"
        )

    print(dash)
    print(f"Accuracy & Parity Comparison ({acc['dataset_source']}, N={acc['n_samples']}, bs=1)")
    print(
        f"{'Target':<24} | {'FP32 Top-1':>10} | {'Quant Top-1':>11} | {'Flips':>5} | "
        f"{'CrossCrop':>9} | {'ConfErr':>7} | {'MaxDiff':>9} | {'MeanDiff':>9}"
    )
    print(dash)
    print(
        f"{'Standalone vit_b_16':<24} | "
        f"{vit_acc['fp32_top1_accuracy'] * 100:>9.2f}% | "
        f"{vit_acc['int8_top1_accuracy'] * 100:>10.2f}% | "
        f"{vit_acc['top1_flip_count']:>5d} | "
        f"{'n/a':>9} | {'n/a':>7} | "
        f"{vit_acc['max_abs_prob_diff']:>9.2e} | "
        f"{vit_acc['mean_abs_prob_diff']:>9.2e}"
    )
    cc_str = f"{ens_acc['fp32_cross_crop_error_count']}->{ens_acc['hybrid_cross_crop_error_count']}"
    ce_str = f"{ens_acc['fp32_confident_error_count']}->{ens_acc['hybrid_confident_error_count']}"
    print(
        f"{'3-Model Ensemble (cal.)':<24} | "
        f"{ens_acc['fp32_top1_accuracy'] * 100:>9.2f}% | "
        f"{ens_acc['hybrid_top1_accuracy'] * 100:>10.2f}% | "
        f"{ens_acc['top1_flip_count']:>5d} | "
        f"{cc_str:>9} | {ce_str:>7} | "
        f"{ens_acc['max_abs_calibrated_prob_diff']:>9.2e} | "
        f"{ens_acc['mean_abs_calibrated_prob_diff']:>9.2e}"
    )
    print(sep)
    if out_report_path is not None:
        print(f"Saved JSON report to: {out_report_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply dynamic INT8 quantization to vit_b_16.onnx and benchmark latency & parity."
    )
    parser.add_argument("--vit-fp32", default=DEFAULT_VIT_FP32_PATH, help="Source FP32 ViT ONNX.")
    parser.add_argument("--vit-int8", default=DEFAULT_VIT_INT8_PATH, help="Output INT8 ViT ONNX.")
    parser.add_argument("--resnet-onnx", default=DEFAULT_RESNET_PATH, help="ResNet50 FP32 ONNX.")
    parser.add_argument("--effnet-onnx", default=DEFAULT_EFFNET_PATH, help="EfficientNetV2-S FP32 ONNX.")
    parser.add_argument("--pv-dir", default=DEFAULT_PV_DIR, help="PlantVillage color directory.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST_PATH, help="Manifest CSV path.")
    parser.add_argument("--pv-clean-csv", default=DEFAULT_PV_CLEAN_CSV, help="pv_clean_test CSV fallback.")
    parser.add_argument("--unified-yaml", default=DEFAULT_UNIFIED_YAML, help="Unified classes YAML.")
    parser.add_argument("--threads", type=int, default=4, help="ORT intra-op threads (default: 4).")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up runs (default: 5).")
    parser.add_argument("--rounds", type=int, default=5, help="Interleaved rounds (default: 5).")
    parser.add_argument("--runs-per-round", type=int, default=6, help="Timed runs per round (default: 6).")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap on pv_clean_test samples (0 = all 1,342 images; default: 0).",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_REPORT_PATH,
        help="Output JSON report path (default: runs/onnx/vit_int8_report.json).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    vit_fp32_p = _resolve_repo_path(args.vit_fp32, _REPO_ROOT)
    vit_int8_raw = Path(args.vit_int8)
    vit_int8_p = vit_int8_raw if vit_int8_raw.is_absolute() else (_REPO_ROOT / vit_int8_raw)
    resnet_p = _resolve_repo_path(args.resnet_onnx, _REPO_ROOT)
    effnet_p = _resolve_repo_path(args.effnet_onnx, _REPO_ROOT)
    pv_dir = _resolve_repo_path(args.pv_dir, _REPO_ROOT)
    manifest_p = _resolve_repo_path(args.manifest, _REPO_ROOT)
    pv_clean_csv_p = _resolve_repo_path(args.pv_clean_csv, _REPO_ROOT)
    unified_yaml_p = _resolve_repo_path(args.unified_yaml, _REPO_ROOT)
    out_raw = Path(args.out)
    out_p = out_raw if out_raw.is_absolute() else (_REPO_ROOT / out_raw)

    class_to_idx = load_unified_class_to_idx(unified_yaml_p)
    samples, source_desc = _collect_38_class_eval_set(
        pv_dir=pv_dir,
        manifest_path=manifest_p,
        pv_clean_csv_path=pv_clean_csv_p,
    )
    if args.max_samples and int(args.max_samples) > 0:
        samples = samples[: int(args.max_samples)]
        source_desc = f"{source_desc} (first {len(samples)} samples)"

    report = run_quantize_and_benchmark(
        vit_fp32_onnx_path=vit_fp32_p,
        vit_int8_onnx_path=vit_int8_p,
        resnet_onnx_path=resnet_p,
        effnet_onnx_path=effnet_p,
        samples=samples,
        class_to_idx=class_to_idx,
        dataset_source=source_desc,
        weights=DEFAULT_SIMPLEX_WEIGHTS,
        temperature=DEFAULT_TEMPERATURE,
        confident_threshold=DEFAULT_CONFIDENT_THRESHOLD,
        uncertain_threshold=DEFAULT_UNCERTAIN_THRESHOLD,
        threads=args.threads,
        warmup=args.warmup,
        rounds=args.rounds,
        runs_per_round=args.runs_per_round,
        out_report_path=out_p,
    )
    print_comparison_table(report, out_p)


if __name__ == "__main__":
    main()
