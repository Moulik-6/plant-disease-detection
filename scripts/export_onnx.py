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

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.src.model_zoo import load_checkpoint_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_onnx")

STATIC_INPUT_SHAPE: Tuple[int, int, int, int] = (1, 3, 224, 224)
DEFAULT_STAGE3_CHECKPOINTS: Tuple[str, ...] = (
    "runs/b_v2_resnet50/20261201_135846/best.pth",
    "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth",
    "runs/b_v2_vit_b_16/20261201_142739/best.pth",
)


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
) -> Dict[str, Any]:
    """
    Exports one PyTorch checkpoint to a static (1, 3, 224, 224) ONNX file,
    validates via onnx.checker, and verifies max |PyTorch - ORT| logit diff < atol.
    """
    ckpt_p = _resolve_repo_path(str(checkpoint_path))
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    model, _, arch, class_to_idx, _ = load_checkpoint_model(ckpt_p, device="cpu")
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    target_name = out_filename or f"{arch}.onnx"
    onnx_path = out_dir / target_name

    dummy_input = torch.randn(*STATIC_INPUT_SHAPE, dtype=torch.float32)
    prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        # PyTorch's fused _native_multi_head_attention fastpath is unsupported by ONNX opset 17.
        torch.backends.mha.set_fastpath_enabled(False)
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=int(opset_version),
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)

    _attach_onnx_metadata(
        onnx_path,
        {
            "architecture": str(arch),
            "num_classes": str(len(class_to_idx)),
            "input_shape": json.dumps(list(STATIC_INPUT_SHAPE)),
            "source_checkpoint": str(ckpt_p),
            "class_to_idx": json.dumps(class_to_idx),
        },
    )

    sess_opts = ort.SessionOptions()
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_meta = sess.get_inputs()[0]
    output_meta = sess.get_outputs()[0]
    if list(input_meta.shape) != list(STATIC_INPUT_SHAPE):
        raise ValueError(
            f"Expected static input shape {list(STATIC_INPUT_SHAPE)} in {onnx_path}, "
            f"got {input_meta.shape}"
        )

    rng = np.random.default_rng(seed)
    max_diff = 0.0
    for _ in range(max(1, int(num_verify))):
        sample = rng.standard_normal(STATIC_INPUT_SHAPE, dtype=np.float32)
        with torch.inference_mode():
            pt_logits = model(torch.from_numpy(sample)).cpu().numpy()
        ort_logits = sess.run([output_meta.name], {input_meta.name: sample})[0]
        diff = float(np.max(np.abs(pt_logits - ort_logits)))
        max_diff = max(max_diff, diff)

    if not np.isfinite(max_diff) or max_diff >= atol:
        raise AssertionError(
            f"ONNX parity check failed for {arch} ({onnx_path}): "
            f"max_diff={max_diff:.6e} >= {atol:.6e}"
        )

    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    record = {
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
