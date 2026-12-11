#!/usr/bin/env python3
"""
Quick CPU Latency Benchmark: PyTorch vs. ONNX Runtime on the Stage-III b_v2 3-Model Ensemble.

Measures single-image (1 x 3 x 224 x 224) CPU inference latency across interleaved rounds
for each backbone (resnet50, efficientnet_v2_s, vit_b_16) and the full 3-model ensemble.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.analysis.benchmark_latency import get_cpu_name, get_power_plan  # noqa: E402
from ml.src.model_zoo import load_checkpoint_model  # noqa: E402
from scripts.export_onnx import DEFAULT_STAGE3_CHECKPOINTS, _resolve_repo_path  # noqa: E402


def _summarize_timings(times_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    p10 = float(np.percentile(arr, 10))
    median = float(np.percentile(arr, 50))
    p90 = float(np.percentile(arr, 90))
    mean = float(np.mean(arr))
    return {
        "median_ms": round(median, 2),
        "mean_ms": round(mean, 2),
        "p10_ms": round(p10, 2),
        "p90_ms": round(p90, 2),
        "p90_p10_ratio": round(p90 / max(1e-6, p10), 2),
        "sample_count": len(times_ms),
    }


def _numpy_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def run_benchmark(
    checkpoints: Sequence[Path],
    onnx_dir: Path,
    threads: int = 4,
    warmup: int = 5,
    rounds: int = 5,
    runs_per_round: int = 6,
    temperature: float = 0.8220,
) -> Dict[str, Any]:
    """Benchmarks PyTorch CPU vs. ONNX Runtime CPUExecutionProvider on 3-model ensemble."""
    torch.set_num_threads(max(1, int(threads)))
    configured_threads = torch.get_num_threads()

    pt_models: List[Tuple[str, torch.nn.Module]] = []
    ort_sessions: List[Tuple[str, ort.InferenceSession, str, str]] = []

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = configured_threads
    sess_opts.inter_op_num_threads = 1

    for ckpt in checkpoints:
        ckpt_p = _resolve_repo_path(str(ckpt))
        model, _, arch, _, _ = load_checkpoint_model(ckpt_p, device="cpu")
        model.eval()
        pt_models.append((arch, model))

        onnx_p = onnx_dir / f"{arch}.onnx"
        if not onnx_p.is_file():
            raise FileNotFoundError(
                f"ONNX file not found at {onnx_p}. Run scripts/export_onnx.py first."
            )
        sess = ort.InferenceSession(
            str(onnx_p),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        ort_sessions.append((arch, sess, in_name, out_name))

    weights = [1.0 / len(pt_models)] * len(pt_models)
    rng = np.random.default_rng(42)
    sample_np = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
    sample_t = torch.from_numpy(sample_np)

    def _run_pt_single(model: torch.nn.Module) -> None:
        with torch.inference_mode():
            _ = model(sample_t)

    def _run_ort_single(sess: ort.InferenceSession, in_name: str, out_name: str) -> None:
        _ = sess.run([out_name], {in_name: sample_np})

    def _run_pt_ensemble() -> None:
        with torch.inference_mode():
            weighted_probs = None
            for (_, model), w in zip(pt_models, weights):
                probs = F.softmax(model(sample_t), dim=-1)
                term = w * probs
                weighted_probs = term if weighted_probs is None else weighted_probs + term
            assert weighted_probs is not None
            ens_logits = torch.log(torch.clamp(weighted_probs, min=1e-12))
            _ = F.softmax(ens_logits / temperature, dim=-1)

    def _run_ort_ensemble() -> None:
        weighted_probs = None
        for (_, sess, in_name, out_name), w in zip(ort_sessions, weights):
            logits = sess.run([out_name], {in_name: sample_np})[0]
            probs = _numpy_softmax(logits.astype(np.float64))
            term = w * probs
            weighted_probs = term if weighted_probs is None else weighted_probs + term
        assert weighted_probs is not None
        ens_logits = np.log(np.clip(weighted_probs, 1e-12, None))
        _ = _numpy_softmax(ens_logits / temperature)

    # Warm-up all single models and ensembles
    for _ in range(max(1, int(warmup))):
        for _, model in pt_models:
            _run_pt_single(model)
        for _, sess, in_name, out_name in ort_sessions:
            _run_ort_single(sess, in_name, out_name)
        _run_pt_ensemble()
        _run_ort_ensemble()

    pt_timings: Dict[str, List[float]] = {arch: [] for arch, _ in pt_models}
    ort_timings: Dict[str, List[float]] = {arch: [] for arch, _, _, _ in ort_sessions}
    pt_timings["ensemble"] = []
    ort_timings["ensemble"] = []

    # Interleaved rounds eliminate thermal/frequency drift bias between backends
    for _ in range(max(1, int(rounds))):
        for arch, model in pt_models:
            for _ in range(max(1, int(runs_per_round))):
                t0 = time.perf_counter()
                _run_pt_single(model)
                pt_timings[arch].append((time.perf_counter() - t0) * 1000.0)

        for arch, sess, in_name, out_name in ort_sessions:
            for _ in range(max(1, int(runs_per_round))):
                t0 = time.perf_counter()
                _run_ort_single(sess, in_name, out_name)
                ort_timings[arch].append((time.perf_counter() - t0) * 1000.0)

        for _ in range(max(1, int(runs_per_round))):
            t0 = time.perf_counter()
            _run_pt_ensemble()
            pt_timings["ensemble"].append((time.perf_counter() - t0) * 1000.0)

        for _ in range(max(1, int(runs_per_round))):
            t0 = time.perf_counter()
            _run_ort_ensemble()
            ort_timings["ensemble"].append((time.perf_counter() - t0) * 1000.0)

    comparison: Dict[str, Dict[str, Any]] = {}
    for key in [arch for arch, _ in pt_models] + ["ensemble"]:
        pt_stat = _summarize_timings(pt_timings[key])
        ort_stat = _summarize_timings(ort_timings[key])
        speedup = round(pt_stat["median_ms"] / max(1e-6, ort_stat["median_ms"]), 2)
        comparison[key] = {
            "pytorch": pt_stat,
            "onnxruntime": ort_stat,
            "speedup_vs_pytorch": speedup,
        }

    return {
        "cpu": get_cpu_name(),
        "power_plan": get_power_plan(),
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "threads": configured_threads,
        "warmup": int(warmup),
        "rounds": int(rounds),
        "runs_per_round": int(runs_per_round),
        "models": comparison,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare CPU inference latency between PyTorch and ONNX Runtime on the 3-model ensemble."
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=list(DEFAULT_STAGE3_CHECKPOINTS),
        help="PyTorch checkpoint paths (default: Stage-III b_v2 resnet50, efficientnet_v2_s, vit_b_16).",
    )
    parser.add_argument(
        "--onnx-dir",
        type=str,
        default="runs/onnx",
        help="Directory containing exported <arch>.onnx models (default: runs/onnx).",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU thread count (default: 4).")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up iterations (default: 5).")
    parser.add_argument("--rounds", type=int, default=5, help="Interleaved rounds (default: 5).")
    parser.add_argument(
        "--runs-per-round", type=int, default=6, help="Timed runs per round (default: 6)."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="runs/onnx/latency_benchmark.json",
        help="Output JSON path (default: runs/onnx/latency_benchmark.json).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    onnx_dir = Path(args.onnx_dir)
    if not onnx_dir.is_absolute():
        onnx_dir = _REPO_ROOT / onnx_dir
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _REPO_ROOT / out_path

    ckpt_paths = [_resolve_repo_path(p) for p in args.checkpoints]
    report = run_benchmark(
        checkpoints=ckpt_paths,
        onnx_dir=onnx_dir,
        threads=args.threads,
        warmup=args.warmup,
        rounds=args.rounds,
        runs_per_round=args.runs_per_round,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 92)
    print(
        f"CPU Latency Benchmark: PyTorch {report['torch_version']} vs. "
        f"ONNX Runtime {report['onnxruntime_version']} (threads={report['threads']})"
    )
    print(f"CPU: {report['cpu']}")
    print("=" * 92)
    print(
        f"{'Model':<20} | {'PyTorch Med (ms)':>16} | {'ORT Med (ms)':>12} | "
        f"{'PyTorch p10-p90':>17} | {'ORT p10-p90':>15} | {'Speedup':>7}"
    )
    print("-" * 92)
    for key, stats in report["models"].items():
        pt = stats["pytorch"]
        ort_s = stats["onnxruntime"]
        pt_rng = f"{pt['p10_ms']:.1f}-{pt['p90_ms']:.1f}"
        ort_rng = f"{ort_s['p10_ms']:.1f}-{ort_s['p90_ms']:.1f}"
        print(
            f"{key:<20} | {pt['median_ms']:>16.2f} | {ort_s['median_ms']:>12.2f} | "
            f"{pt_rng:>17} | {ort_rng:>15} | {stats['speedup_vs_pytorch']:>6.2f}x"
        )
    print("-" * 92)
    print(f"Saved JSON report to: {out_path}")


if __name__ == "__main__":
    main()
