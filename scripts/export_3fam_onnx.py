#!/usr/bin/env python3
"""
Stage B3: Export the v3 3-family checkpoints to ONNX (opset=17, dynamo=False):
  - EffNetV2-S:      FP32 ONNX
  - DINOv2 ViT-B/14: Dynamic INT8 (QUInt8 on MatMul/Gemm)
  - BioCLIP 2 ViT-L: Dynamic INT8 (QUInt8 on MatMul/Gemm)

Also saves `class_map.json` and runs PyTorch FP32 vs. ONNX (FP32/INT8) accuracy
parity on `field_test` directly on EC2 so `field_test` images never need to be
downloaded locally.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch
import yaml
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.src.datasets import DEFAULT_SOURCE_ROOTS, ManifestDataset, load_unified_class_to_idx  # noqa: E402
from ml.src.models import build_model, get_normalization_stats  # noqa: E402

EPS = 1e-8


def _resolve_img_size(cfg: Dict[str, Any], default: int = 224) -> int:
    val = cfg.get("img_size") or cfg.get("dataset", {}).get("img_size") or cfg.get("model", {}).get("img_size")
    return int(val) if val is not None else default


def _build_transform(img_size: int, arch: str, preprocess: str = "crop") -> transforms.Compose:
    mean, std = get_normalization_stats(arch)
    ops: List[Any] = []
    if preprocess == "crop":
        ops.extend([transforms.Resize(int(img_size * 256 / 224)), transforms.CenterCrop(img_size)])
    else:
        ops.append(transforms.Resize((img_size, img_size)))
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=list(mean), std=list(std))])
    return transforms.Compose(ops)


def _export_and_quantize(
    name: str,
    run_dir: Path,
    out_dir: Path,
    do_int8: bool,
) -> Tuple[Path, torch.nn.Module, str, int, str, Dict[str, int]]:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    ckpt = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False)
    arch = str(ckpt.get("architecture") or cfg.get("model", {}).get("architecture", "")).lower().strip()
    img_size = _resolve_img_size(cfg, 224)
    preprocess = str(cfg.get("preprocess", "crop")).lower().strip()
    class_to_idx = ckpt.get("class_to_idx") or load_unified_class_to_idx(
        cfg.get("unified_classes", "ml/configs/labels/unified_classes_v3.yaml")
    )
    num_classes = len(class_to_idx)

    model_cfg = dict(cfg)
    model_cfg["model"] = dict(cfg.get("model", {}), architecture=arch, pretrained=False)
    model_cfg["dataset"] = dict(cfg.get("dataset", {}), img_size=img_size)
    model = build_model(model_cfg, num_classes=num_classes, pretrained=False)
    state = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
    model.load_state_dict(state, strict=True)
    model.eval()

    fp32_path = out_dir / f"{name}_fp32.onnx"
    dummy = torch.randn(1, 3, img_size, img_size)
    print(f"[{name}] Exporting FP32 ONNX (opset=17, dynamo=False, input={img_size}x{img_size}, classes={num_classes}) -> {fp32_path}")
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )

    target_path = fp32_path
    if do_int8:
        int8_path = out_dir / f"{name}_int8.onnx"
        print(f"[{name}] Quantizing to dynamic INT8 (QUInt8, MatMul/Gemm) -> {int8_path}")
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
        target_path = int8_path

    return target_path, model, arch, img_size, preprocess, class_to_idx


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / (np.sum(e, axis=1, keepdims=True) + EPS)


def _geo_mean(prob_list: List[np.ndarray]) -> np.ndarray:
    w = 1.0 / len(prob_list)
    log_sum = sum(w * np.log(np.clip(p.astype(np.float64), EPS, 1.0)) for p in prob_list)
    log_sum -= np.max(log_sum, axis=1, keepdims=True)
    g = np.exp(log_sum)
    g /= np.sum(g, axis=1, keepdims=True) + EPS
    return g.astype(np.float32)


def _run_parity_on_field_test(
    name: str,
    pt_model: torch.nn.Module,
    onnx_path: Path,
    manifest: Path,
    class_to_idx: Dict[str, int],
    transform: transforms.Compose,
    intra_op: int = 4,
    max_samples: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    ds = ManifestDataset(
        manifest_path=manifest,
        splits=["field_test"],
        transform=transform,
        class_to_idx=class_to_idx,
        source_roots=DEFAULT_SOURCE_ROOTS,
        use_cache=True,
        filter_unmapped=True,
    )
    if max_samples > 0 and len(ds.samples) > max_samples:
        ds.samples = ds.samples[:max_samples]
        ds.labels = ds.labels[:max_samples]
        ds.sources = ds.sources[:max_samples]
        ds.is_field = ds.is_field[:max_samples]

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_op
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    pt_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pt_model = pt_model.to(pt_device).eval()

    pt_logits_all: List[np.ndarray] = []
    ort_logits_all: List[np.ndarray] = []
    targets_all: List[int] = []
    latencies_ms: List[float] = []

    with torch.no_grad():
        for images, target, _ in loader:
            pt_out = pt_model(images.to(pt_device)).float().cpu().numpy()
            inp_np = images.numpy()
            t0 = time.perf_counter()
            ort_out = sess.run(None, {"input": inp_np})[0]
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            pt_logits_all.append(pt_out)
            ort_logits_all.append(ort_out)
            targets_all.append(int(target.item()))

    pt_logits = np.concatenate(pt_logits_all, axis=0)
    ort_logits = np.concatenate(ort_logits_all, axis=0)
    targets = np.asarray(targets_all, dtype=np.int64)

    pt_probs = _softmax(pt_logits)
    ort_probs = _softmax(ort_logits)
    pt_preds = np.argmax(pt_probs, axis=1)
    ort_preds = np.argmax(ort_probs, axis=1)

    present = sorted(np.unique(targets).tolist())
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    cos_sims = np.sum(pt_logits * ort_logits, axis=1) / (
        np.linalg.norm(pt_logits, axis=1) * np.linalg.norm(ort_logits, axis=1) + EPS
    )

    stats = {
        "onnx_file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "n_samples": int(len(targets)),
        "pt_top1": round(float(np.mean(pt_preds == targets)), 6),
        "ort_top1": round(float(np.mean(ort_preds == targets)), 6),
        "pt_macro_f1": round(float(f1_score(targets, pt_preds, labels=present, average="macro", zero_division=0)), 6),
        "ort_macro_f1": round(float(f1_score(targets, ort_preds, labels=present, average="macro", zero_division=0)), 6),
        "top1_agreement": round(float(np.mean(pt_preds == ort_preds)), 6),
        "max_abs_logit_diff": round(max_diff, 5),
        "mean_cosine_sim": round(float(np.mean(cos_sims)), 6),
        "cpu_median_ms": round(float(np.median(latencies_ms)), 2),
    }
    print(f"[{name}] PARITY: {stats}")
    return pt_probs, ort_probs, targets, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Export v3 3-family ONNX bundle and verify field_test parity.")
    parser.add_argument("--effnet-run", type=Path, required=True)
    parser.add_argument("--dinov2-run", type=Path, required=True)
    parser.add_argument("--bioclip-run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "manifest_v3.csv")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "onnx_3fam_v3")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "results" / "v3_onnx_parity.json")
    parser.add_argument("--intra-op", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full field_test")
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("effnetv2_s", args.effnet_run, False),
        ("dinov2_vitb14", args.dinov2_run, True),
        ("bioclip2_vitl14", args.bioclip_run, True),
    ]

    pt_probs_list: List[np.ndarray] = []
    ort_probs_list: List[np.ndarray] = []
    targets_ref = None
    class_map_ref = None
    model_reports: Dict[str, Any] = {}
    total_size_mb = 0.0

    for name, run_dir, do_int8 in specs:
        onnx_path, model, arch, img_size, preprocess, c2i = _export_and_quantize(
            name=name, run_dir=run_dir, out_dir=args.out_dir, do_int8=do_int8
        )
        total_size_mb += onnx_path.stat().st_size / 1e6
        if class_map_ref is None:
            class_map_ref = c2i

        if not args.skip_parity:
            tf = _build_transform(img_size, arch, preprocess)
            pt_p, ort_p, y_t, stats = _run_parity_on_field_test(
                name=name,
                pt_model=model,
                onnx_path=onnx_path,
                manifest=args.manifest,
                class_to_idx=c2i,
                transform=tf,
                intra_op=args.intra_op,
                max_samples=args.max_samples,
            )
            pt_probs_list.append(pt_p)
            ort_probs_list.append(ort_p)
            targets_ref = y_t
            model_reports[name] = stats
        else:
            model_reports[name] = {"onnx_file": onnx_path.name, "size_mb": round(onnx_path.stat().st_size / 1e6, 2)}

        del model
        gc.collect()

    # Save class_map.json alongside ONNX bundle
    if class_map_ref is not None:
        idx_to_class = {int(v): k for k, v in class_map_ref.items()}
        (args.out_dir / "class_map.json").write_text(
            json.dumps({"class_to_idx": class_map_ref, "idx_to_class": idx_to_class}, indent=2),
            encoding="utf-8",
        )

    ensemble_parity: Dict[str, Any] = {}
    if not args.skip_parity and targets_ref is not None:
        pt_geo = _geo_mean(pt_probs_list)
        ort_geo = _geo_mean(ort_probs_list)
        pt_preds = np.argmax(pt_geo, axis=1)
        ort_preds = np.argmax(ort_geo, axis=1)
        present = sorted(np.unique(targets_ref).tolist())
        ensemble_parity = {
            "n_samples": int(len(targets_ref)),
            "pt_top1": round(float(np.mean(pt_preds == targets_ref)), 6),
            "ort_top1": round(float(np.mean(ort_preds == targets_ref)), 6),
            "pt_macro_f1": round(float(f1_score(targets_ref, pt_preds, labels=present, average="macro", zero_division=0)), 6),
            "ort_macro_f1": round(float(f1_score(targets_ref, ort_preds, labels=present, average="macro", zero_division=0)), 6),
            "top1_agreement": round(float(np.mean(pt_preds == ort_preds)), 6),
            "delta_top1": round(float(np.mean(ort_preds == targets_ref) - np.mean(pt_preds == targets_ref)), 6),
        }

    report = {
        "out_dir": str(args.out_dir),
        "total_deploy_onnx_mb": round(total_size_mb, 2),
        "models": model_reports,
        "ensemble_parity": ensemble_parity,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 76)
    print(f"EXPORT COMPLETE: {args.out_dir} (total deploy ONNX = {total_size_mb:.1f} MB)")
    if ensemble_parity:
        print(
            f"3-Family Parity: PT Top-1={ensemble_parity['pt_top1']:.4%} | "
            f"ORT Top-1={ensemble_parity['ort_top1']:.4%} | "
            f"Agreement={ensemble_parity['top1_agreement']:.4%} | "
            f"Delta={ensemble_parity['delta_top1']:+.4%}"
        )
    print(f"Report saved -> {args.report}")
    print("=" * 76)


if __name__ == "__main__":
    main()
