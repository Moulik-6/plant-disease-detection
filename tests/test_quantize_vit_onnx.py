"""Fast unit tests for scripts/quantize_vit_onnx.py using synthetic ONNX models."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
from PIL import Image

from scripts.quantize_vit_onnx import (
    print_comparison_table,
    quantize_onnx_model,
    run_quantize_and_benchmark,
)


class _TinyMatMulGemmNet(nn.Module):
    """Tiny synthetic network containing both MatMul and Gemm ops for quantization tests."""

    def __init__(self, in_dim: int = 3 * 16 * 16, hidden_dim: int = 32, num_classes: int = 4) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.proj_w = nn.Parameter(torch.randn(in_dim, hidden_dim) * 0.05)
        self.act = nn.ReLU()
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(x.shape[0], -1)
        h = torch.matmul(flat, self.proj_w)
        h = self.act(h)
        return self.fc(h)


def _export_synthetic_onnx(
    out_path: Path,
    img_size: int = 16,
    num_classes: int = 4,
    class_to_idx: Dict[str, int] | None = None,
) -> Path:
    model = _TinyMatMulGemmNet(in_dim=3 * img_size * img_size, hidden_dim=32, num_classes=num_classes)
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )
    if class_to_idx is not None:
        onnx_model = onnx.load(str(out_path))
        prop = onnx_model.metadata_props.add()
        prop.key = "class_to_idx"
        prop.value = json.dumps(class_to_idx)
        onnx.save(onnx_model, str(out_path))
    return out_path


def _create_synthetic_images(
    img_dir: Path,
    classes: List[str],
    img_size: int = 16,
) -> List[Tuple[Path, str]]:
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    samples: List[Tuple[Path, str]] = []
    for idx, cls_name in enumerate(classes):
        arr = rng.integers(0, 255, size=(img_size, img_size, 3), dtype=np.uint8)
        p = img_dir / f"sample_{idx}.png"
        Image.fromarray(arr, mode="RGB").save(p)
        samples.append((p, cls_name))
    return samples


def test_quantize_onnx_model_produces_runnable_int8_and_preserves_fp32(tmp_path: Path) -> None:
    fp32_path = _export_synthetic_onnx(
        tmp_path / "tiny_vit.onnx",
        img_size=16,
        num_classes=4,
        class_to_idx={"Apple___healthy": 0, "Corn___healthy": 1, "Grape___healthy": 2, "Tomato___healthy": 3},
    )
    fp32_bytes = fp32_path.read_bytes()
    int8_path = tmp_path / "tiny_vit_int8.onnx"

    fp32_ops = {node.op_type for node in onnx.load(str(fp32_path)).graph.node}
    assert "MatMul" in fp32_ops or "Gemm" in fp32_ops

    info = quantize_onnx_model(fp32_path, int8_path)
    assert int8_path.is_file()
    assert fp32_path.read_bytes() == fp32_bytes
    assert info["weight_type"] == "QUInt8"
    assert info["size_before_mb"] >= 0.0
    assert info["size_after_mb"] >= 0.0

    q_model = onnx.load(str(int8_path))
    q_ops = {node.op_type for node in q_model.graph.node}
    assert any("Quantize" in op or "Integer" in op for op in q_ops), f"Expected quantized ops, got {q_ops}"
    assert any(p.key == "class_to_idx" for p in q_model.metadata_props)

    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(7).standard_normal((1, 3, 16, 16), dtype=np.float32)
    out = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: x})[0]
    assert out.shape == (1, 4)
    assert np.all(np.isfinite(out))


def test_quantize_onnx_model_rejects_inplace_overwrite(tmp_path: Path) -> None:
    fp32_path = _export_synthetic_onnx(tmp_path / "tiny.onnx", img_size=16, num_classes=4)
    with pytest.raises(ValueError, match="must differ"):
        quantize_onnx_model(fp32_path, fp32_path)


def test_run_quantize_and_benchmark_outputs_valid_report_structure(tmp_path: Path, capsys) -> None:
    classes = [
        "Apple___Apple_scab",
        "Apple___healthy",
        "Tomato___Early_blight",
        "Tomato___healthy",
    ]
    class_to_idx = {c: i for i, c in enumerate(classes)}

    resnet_path = _export_synthetic_onnx(tmp_path / "resnet50.onnx", img_size=16, num_classes=4)
    effnet_path = _export_synthetic_onnx(tmp_path / "efficientnet_v2_s.onnx", img_size=16, num_classes=4)
    vit_fp32_path = _export_synthetic_onnx(tmp_path / "vit_b_16.onnx", img_size=16, num_classes=4)
    vit_int8_path = tmp_path / "vit_b_16_int8.onnx"
    report_path = tmp_path / "vit_int8_report.json"

    samples = _create_synthetic_images(tmp_path / "imgs", classes, img_size=16)

    report = run_quantize_and_benchmark(
        vit_fp32_onnx_path=vit_fp32_path,
        vit_int8_onnx_path=vit_int8_path,
        resnet_onnx_path=resnet_path,
        effnet_onnx_path=effnet_path,
        samples=samples,
        class_to_idx=class_to_idx,
        dataset_source="synthetic_test",
        threads=2,
        warmup=1,
        rounds=2,
        runs_per_round=2,
        img_size=16,
        input_shape=(1, 3, 16, 16),
        out_report_path=report_path,
    )

    assert report_path.is_file()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved == report
    assert set(saved.keys()) == {"timestamp_utc", "quantization", "latency_benchmark", "accuracy_parity"}

    lat = saved["latency_benchmark"]
    for stats in (
        lat["vit_b_16"]["fp32_ort"],
        lat["vit_b_16"]["int8_ort"],
        lat["ensemble"]["fp32_ort"],
        lat["ensemble"]["hybrid_int8_vit_ort"],
    ):
        assert {"median_ms", "mean_ms", "p10_ms", "p90_ms", "sample_count"} <= set(stats.keys())
        assert stats["sample_count"] == 4
    assert lat["vit_b_16"]["speedup_int8_vs_fp32"] > 0.0
    assert lat["ensemble"]["speedup_hybrid_vs_fp32"] > 0.0

    acc = saved["accuracy_parity"]
    assert acc["n_samples"] == 4
    assert {
        "fp32_top1_accuracy",
        "int8_top1_accuracy",
        "top1_flip_count",
        "max_abs_prob_diff",
        "mean_abs_prob_diff",
    } <= set(acc["standalone_vit_b_16"].keys())
    assert {
        "fp32_top1_accuracy",
        "hybrid_top1_accuracy",
        "top1_flip_count",
        "fp32_cross_crop_error_count",
        "hybrid_cross_crop_error_count",
        "fp32_confident_error_count",
        "hybrid_confident_error_count",
        "max_abs_calibrated_prob_diff",
        "mean_abs_calibrated_prob_diff",
    } <= set(acc["ensemble"].keys())

    print_comparison_table(saved, report_path)
    stdout = capsys.readouterr().out
    assert "ViT-B/16 Dynamic INT8 Quantization Report" in stdout
    assert "Ensemble (Hybrid INT8-ViT)" in stdout
