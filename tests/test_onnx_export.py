"""Unit tests for scripts/export_onnx.py static ONNX export and logit parity verification."""

import json

import onnx
import onnxruntime as ort
import torch

from ml.src.models import build_model
from scripts.export_onnx import STATIC_INPUT_SHAPE, export_all_checkpoints


def test_export_all_checkpoints_static_shape_and_logit_parity(tmp_path):
    """Exports synthetic resnet50 and vit_b_16 checkpoints to static ONNX and verifies <1e-4 diff."""
    class_to_idx = {f"cls_{i}": i for i in range(4)}
    ckpt_paths = []
    for arch in ("resnet50", "vit_b_16"):
        model = build_model({"model": {"architecture": arch}}, num_classes=4, pretrained=False).eval()
        ckpt_p = tmp_path / "ckpts" / arch / "best.pth"
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "architecture": arch,
                "class_to_idx": class_to_idx,
                "config": {"model": {"architecture": arch}},
            },
            ckpt_p,
        )
        ckpt_paths.append(ckpt_p)

    out_dir = tmp_path / "onnx"
    manifest = export_all_checkpoints(
        checkpoint_paths=ckpt_paths,
        out_dir=out_dir,
        opset_version=17,
        atol=1e-4,
        num_verify=2,
        seed=123,
    )

    assert (out_dir / "manifest.json").is_file()
    assert len(manifest["models"]) == 2
    for rec in manifest["models"]:
        onnx_p = out_dir / f"{rec['architecture']}.onnx"
        assert onnx_p.is_file()
        assert rec["input_shape"] == list(STATIC_INPUT_SHAPE)
        assert rec["output_shape"] == [1, 4]
        assert rec["max_logit_diff"] < 1e-4
        assert rec["parity_passed"] is True

        loaded = onnx.load(str(onnx_p))
        onnx.checker.check_model(loaded)

        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        meta = sess.get_modelmeta().custom_metadata_map
        assert meta["architecture"] == rec["architecture"]
        assert json.loads(meta["class_to_idx"]) == class_to_idx
