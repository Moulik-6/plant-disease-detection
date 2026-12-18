#!/usr/bin/env python3
"""
Export trained Stage-III b_v2 PyTorch checkpoints (resnet50, efficientnet_v2_s, vit_b_16)
to static-shape (1 x 3 x 224 x 224) ONNX models in runs/onnx/ and verify logit parity.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.evaluate import _resolve_classifier_linear_layer  # noqa: E402
from ml.src.model_zoo import load_checkpoint_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_onnx")

STATIC_INPUT_SHAPE: Tuple[int, int, int, int] = (1, 3, 224, 224)
DEFAULT_STAGE3_CHECKPOINTS: Tuple[str, ...] = (
    "runs/b_v2_resnet50/20261201_135846/best.pth",
    "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth",
    "runs/b_v2_vit_b_16/20261201_142739/best.pth",
)


class _FeatureCaptureLinear(nn.Module):
    """Wraps the final linear head to capture penultimate features in one forward pass."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.linear = linear
        self.captured_features: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.captured_features = x
        return self.linear(x)


class _DualOutputWrapper(nn.Module):
    """Exposes (logits, features) from a wrapped classifier backbone."""

    def __init__(self, backbone: nn.Module, capture_layer: _FeatureCaptureLinear) -> None:
        super().__init__()
        self.backbone = backbone
        self.capture_layer = capture_layer

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.capture_layer.captured_features = None
        logits = self.backbone(x)
        feats = self.capture_layer.captured_features
        if feats is None:
            raise RuntimeError("Classifier linear head was not invoked during forward pass.")
        if feats.ndim > 2:
            feats = torch.flatten(feats, 1)
        return logits, feats


def _wrap_model_for_feature_export(model: nn.Module) -> _DualOutputWrapper:
    """Replaces the final nn.Linear head with a capture wrapper for dual-output ONNX export."""
    target_linear = _resolve_classifier_linear_layer(model)
    capture_layer = _FeatureCaptureLinear(target_linear)
    replaced = False
    for parent_name, parent_mod in model.named_modules():
        for child_name, child_mod in parent_mod.named_children():
            if child_mod is target_linear:
                setattr(parent_mod, child_name, capture_layer)
                replaced = True
                break
        if replaced:
            break
    if not replaced:
        raise RuntimeError(
            f"Could not attach feature capture wrapper to classifier head {target_linear!r}."
        )
    return _DualOutputWrapper(model, capture_layer).eval()


def _resolve_repo_path(path_str: str, repo_root: Path = _REPO_ROOT) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p.resolve()
    cand = repo_root / p
    return cand.resolve() if cand.exists() else p


def _attach_onnx_metadata(
    onnx_path: Path,
    metadata: Dict[str, str],
) -> None:
    """Attaches key/value metadata properties to an exported ONNX file."""
    model = onnx.load(str(onnx_path))
    existing = {prop.key: prop for prop in model.metadata_props}
    for key, value in metadata.items():
        if key in existing:
            existing[key].value = str(value)
        else:
            prop = model.metadata_props.add()
            prop.key = str(key)
            prop.value = str(value)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


def export_checkpoint_to_onnx(
    checkpoint_path: Path,
    out_dir: Path,
    opset_version: int = 17,
    atol: float = 1e-4,
    num_verify: int = 3,
    seed: int = 42,
    out_filename: Optional[str] = None,
    export_features: bool = False,
) -> Dict[str, Any]:
    """
    Exports one PyTorch checkpoint to a static (1, 3, 224, 224) ONNX file,
    validates via onnx.checker, and verifies max |PyTorch - ORT| parity < atol.
    When export_features=True, exports dual outputs ["logits", "features"] in one pass.
    """
    ckpt_p = _resolve_repo_path(str(checkpoint_path))
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    model, _, arch, class_to_idx, _ = load_checkpoint_model(ckpt_p, device="cpu")
    model.eval()
    export_model: nn.Module = (
        _wrap_model_for_feature_export(model) if export_features else model
    )
    output_names = ["logits", "features"] if export_features else ["logits"]

    out_dir.mkdir(parents=True, exist_ok=True)
    target_name = out_filename or f"{arch}.onnx"
    onnx_path = out_dir / target_name

    dummy_input = torch.randn(*STATIC_INPUT_SHAPE, dtype=torch.float32)
    prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        # PyTorch's fused _native_multi_head_attention fastpath is unsupported by ONNX opset 17.
        torch.backends.mha.set_fastpath_enabled(False)
        torch.onnx.export(
            export_model,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=int(opset_version),
            do_constant_folding=True,
            input_names=["input"],
            output_names=output_names,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)

    meta_props: Dict[str, str] = {
        "architecture": str(arch),
        "num_classes": str(len(class_to_idx)),
        "input_shape": json.dumps(list(STATIC_INPUT_SHAPE)),
        "source_checkpoint": str(ckpt_p),
        "class_to_idx": json.dumps(class_to_idx),
    }
    if export_features:
        meta_props["export_features"] = "true"

    _attach_onnx_metadata(onnx_path, meta_props)

    sess_opts = ort.SessionOptions()
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_meta = sess.get_inputs()[0]
    outputs_meta = sess.get_outputs()
    output_meta = outputs_meta[0]
    if list(input_meta.shape) != list(STATIC_INPUT_SHAPE):
        raise ValueError(
            f"Expected static input shape {list(STATIC_INPUT_SHAPE)} in {onnx_path}, "
            f"got {input_meta.shape}"
        )

    rng = np.random.default_rng(seed)
    max_diff = 0.0
    max_feat_diff = 0.0
    feat_dim: Optional[int] = None
    run_out_names = [m.name for m in outputs_meta] if export_features else [output_meta.name]

    for _ in range(max(1, int(num_verify))):
        sample = rng.standard_normal(STATIC_INPUT_SHAPE, dtype=np.float32)
        with torch.inference_mode():
            pt_out = export_model(torch.from_numpy(sample))
        if export_features:
            pt_logits = pt_out[0].cpu().numpy()
            pt_feats = pt_out[1].cpu().numpy()
            ort_outs = sess.run(run_out_names, {input_meta.name: sample})
            ort_logits, ort_feats = ort_outs[0], ort_outs[1]
            feat_dim = int(ort_feats.shape[-1])
            max_feat_diff = max(max_feat_diff, float(np.max(np.abs(pt_feats - ort_feats))))
        else:
            pt_logits = pt_out.cpu().numpy()
            ort_logits = sess.run(run_out_names, {input_meta.name: sample})[0]
        diff = float(np.max(np.abs(pt_logits - ort_logits)))
        max_diff = max(max_diff, diff)

    if not np.isfinite(max_diff) or max_diff >= atol:
        raise AssertionError(
            f"ONNX parity check failed for {arch} ({onnx_path}): "
            f"max_diff={max_diff:.6e} >= {atol:.6e}"
        )
    if export_features and (not np.isfinite(max_feat_diff) or max_feat_diff >= atol):
        raise AssertionError(
            f"ONNX feature parity check failed for {arch} ({onnx_path}): "
            f"max_feat_diff={max_feat_diff:.6e} >= {atol:.6e}"
        )

    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    record: Dict[str, Any] = {
        "architecture": arch,
        "checkpoint_path": str(ckpt_p),
        "onnx_path": str(onnx_path),
        "input_name": input_meta.name,
        "output_name": output_meta.name,
        "input_shape": list(input_meta.shape),
        "output_shape": list(output_meta.shape),
        "opset_version": int(opset_version),
        "max_logit_diff": max_diff,
        "atol": float(atol),
        "parity_passed": True,
        "size_mb": size_mb,
    }
    if export_features:
        record["export_features"] = True
        record["output_names"] = run_out_names
        record["feature_dim"] = feat_dim
        record["max_feature_diff"] = max_feat_diff

    logger.info(
        "Exported %s -> %s (%.2f MB, shape=%s, max_logit_diff=%.3e < %.1e)",
        arch,
        onnx_path,
        size_mb,
        record["input_shape"],
        max_diff,
        atol,
    )
    return record


def export_all_checkpoints(
    checkpoint_paths: Sequence[Path],
    out_dir: Path,
    opset_version: int = 17,
    atol: float = 1e-4,
    num_verify: int = 3,
    seed: int = 42,
    export_features: bool = False,
) -> Dict[str, Any]:
    """Exports all given checkpoints to out_dir and writes manifest.json."""
    records: List[Dict[str, Any]] = []
    used_names: set[str] = set()

    for ckpt in checkpoint_paths:
        rec = export_checkpoint_to_onnx(
            checkpoint_path=ckpt,
            out_dir=out_dir,
            opset_version=opset_version,
            atol=atol,
            num_verify=num_verify,
            seed=seed,
            export_features=export_features,
        )
        onnx_p = Path(rec["onnx_path"])
        if onnx_p.name in used_names:
            raise ValueError(f"Duplicate output ONNX filename generated: {onnx_p.name}")
        used_names.add(onnx_p.name)
        records.append(rec)

    manifest = {
        "input_shape": list(STATIC_INPUT_SHAPE),
        "opset_version": int(opset_version),
        "atol": float(atol),
        "export_features": bool(export_features),
        "models": records,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved ONNX export manifest to: %s", manifest_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Stage-III b_v2 PyTorch checkpoints to static ONNX models and verify parity."
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=list(DEFAULT_STAGE3_CHECKPOINTS),
        help="Checkpoint .pth paths to export (default: Stage-III b_v2 resnet50, efficientnet_v2_s, vit_b_16).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="runs/onnx",
        help="Output directory for .onnx files and manifest.json (default: runs/onnx).",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Maximum allowed PyTorch vs. ONNX Runtime logit difference (default: 1e-4).",
    )
    parser.add_argument(
        "--num-verify",
        type=int,
        default=3,
        help="Number of random static (1, 3, 224, 224) inputs to verify logit parity (default: 3).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for parity verification.")
    parser.add_argument(
        "--export-features",
        action="store_true",
        help="Export dual outputs (logits, penultimate features) for ViM + ReAct OOD serving.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = _REPO_ROOT / out_dir

    ckpt_paths = [_resolve_repo_path(p) for p in args.checkpoints]
    manifest = export_all_checkpoints(
        checkpoint_paths=ckpt_paths,
        out_dir=out_dir,
        opset_version=args.opset,
        atol=args.atol,
        num_verify=args.num_verify,
        seed=args.seed,
        export_features=args.export_features,
    )

    print("\nONNX Export Summary:")
    print(f"{'Architecture':<20} | {'Shape':<18} | {'Size (MB)':>9} | {'Max Logit Diff':>14} | {'File'}")
    print("-" * 92)
    for rec in manifest["models"]:
        print(
            f"{rec['architecture']:<20} | "
            f"{str(rec['input_shape']):<18} | "
            f"{rec['size_mb']:>9.2f} | "
            f"{rec['max_logit_diff']:>14.3e} | "
            f"{rec['onnx_path']}"
        )


if __name__ == "__main__":
    main()
