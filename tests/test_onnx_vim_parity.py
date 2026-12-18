"""
Unit and integration tests for dual-output ONNX feature export, ViM+ReAct sidecar fitting,
and optional ViM+ReAct OOD gate serving with safe fallback in PlantDiseasePredictor.
"""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw

from app.ood import load_vim_react_sidecar, score_vim_react_batch
from app.predictor import PlantDiseasePredictor
from app.settings import DEFAULT_CONFIG_PATH, load_settings
from ml.evaluate import _resolve_classifier_linear_layer
from ml.src.datasets import load_unified_class_to_idx
from ml.src.models import build_model
from scripts.build_vim_react_sidecar import fit_vim_react_sidecar_from_arrays
from scripts.export_onnx import STATIC_INPUT_SHAPE, export_all_checkpoints


def _make_leaf(size=(160, 160)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, color=(122, 122, 118))
    draw = ImageDraw.Draw(img)
    draw.ellipse([int(w * 0.2), int(h * 0.14), int(w * 0.8), int(h * 0.86)], fill=(42, 138, 44))
    draw.line([(w // 2, int(h * 0.18)), (w // 2, int(h * 0.84))], fill=(142, 178, 66), width=3)
    return img


def _save_synthetic_checkpoints(tmp_path: Path, arches, num_classes: int):
    class_to_idx = load_unified_class_to_idx()
    if num_classes < len(class_to_idx):
        class_to_idx = {f"cls_{i}": i for i in range(num_classes)}

    ckpt_paths = []
    models = []
    heads = []
    for arch in arches:
        model = build_model(
            {"model": {"architecture": arch}}, num_classes=num_classes, pretrained=False
        ).eval()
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
        models.append(model)
        linear = _resolve_classifier_linear_layer(model)
        w = linear.weight.detach().cpu().numpy().astype(np.float32)
        b = (
            linear.bias.detach().cpu().numpy().astype(np.float32)
            if linear.bias is not None
            else np.zeros(w.shape[0], dtype=np.float32)
        )
        heads.append((w, b))
    return ckpt_paths, models, heads


def test_dual_output_onnx_export_parity_all_backbones(tmp_path):
    """Dual-output ONNX export matches PyTorch logits and pre-hook penultimate features."""
    arches = ("resnet50", "efficientnet_v2_s", "vit_b_16")
    ckpt_paths, models, _ = _save_synthetic_checkpoints(tmp_path, arches, num_classes=6)

    dual_dir = tmp_path / "onnx_dual"
    manifest = export_all_checkpoints(
        checkpoint_paths=ckpt_paths,
        out_dir=dual_dir,
        opset_version=17,
        atol=1e-4,
        num_verify=2,
        seed=7,
        export_features=True,
    )

    assert manifest["export_features"] is True
    sample = np.random.default_rng(99).standard_normal(STATIC_INPUT_SHAPE, dtype=np.float32)
    sample_t = torch.from_numpy(sample)

    for rec, pt_model in zip(manifest["models"], models):
        onnx_p = dual_dir / f"{rec['architecture']}.onnx"
        assert onnx_p.is_file()
        assert rec["export_features"] is True
        assert rec["output_names"] == ["logits", "features"]
        assert rec["max_logit_diff"] < 1e-4
        assert rec["max_feature_diff"] < 1e-4

        onnx.checker.check_model(onnx.load(str(onnx_p)))
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        out_names = [o.name for o in sess.get_outputs()]
        assert out_names == ["logits", "features"]

        # Verify ONNX features match a PyTorch pre-hook on _resolve_classifier_linear_layer
        captured = []
        lin = _resolve_classifier_linear_layer(pt_model)
        hook = lin.register_forward_pre_hook(lambda _m, inp: captured.append(inp[0].detach().cpu().numpy()))
        try:
            with torch.inference_mode():
                pt_logits = pt_model(sample_t).cpu().numpy()
        finally:
            hook.remove()
        pt_feats = captured[0]

        ort_logits, ort_feats = sess.run(out_names, {"input": sample})
        assert np.max(np.abs(pt_logits - ort_logits)) < 1e-4
        assert np.max(np.abs(pt_feats - ort_feats)) < 1e-4

    # Single-output default stays unchanged
    single_dir = tmp_path / "onnx_single"
    single_manifest = export_all_checkpoints(
        checkpoint_paths=ckpt_paths[:1],
        out_dir=single_dir,
        opset_version=17,
        atol=1e-4,
        num_verify=1,
        export_features=False,
    )
    assert single_manifest["export_features"] is False
    assert "output_names" not in single_manifest["models"][0]
    single_sess = ort.InferenceSession(
        str(single_dir / "resnet50.onnx"), providers=["CPUExecutionProvider"]
    )
    assert [o.name for o in single_sess.get_outputs()] == ["logits"]


def test_vim_react_sidecar_fitting_serving_and_safe_fallback(tmp_path, monkeypatch):
    """Fits ViM+ReAct sidecar, verifies dual-output ONNX gating, and checks safe fallbacks."""
    monkeypatch.delenv("APP_OOD_USE_VIM_REACT", raising=False)
    default_s = load_settings(DEFAULT_CONFIG_PATH)
    assert default_s.ood_use_vim_react is False

    monkeypatch.setenv("APP_OOD_USE_VIM_REACT", "1")
    monkeypatch.setenv("APP_VIM_REACT_SIDECAR", str(tmp_path / "custom.npz"))
    enabled_s = load_settings(DEFAULT_CONFIG_PATH)
    assert enabled_s.ood_use_vim_react is True
    assert enabled_s.vim_react_sidecar_path == str(tmp_path / "custom.npz")

    arches = ("resnet50", "efficientnet_v2_s")
    ckpt_paths, models, heads = _save_synthetic_checkpoints(tmp_path, arches, num_classes=38)

    dual_dir = tmp_path / "onnx_dual"
    export_all_checkpoints(
        checkpoint_paths=ckpt_paths,
        out_dir=dual_dir,
        opset_version=17,
        atol=1e-4,
        num_verify=1,
        export_features=True,
    )
    single_dir = tmp_path / "onnx_single"
    export_all_checkpoints(
        checkpoint_paths=ckpt_paths,
        out_dir=single_dir,
        opset_version=17,
        atol=1e-4,
        num_verify=1,
        export_features=False,
    )

    rng = np.random.default_rng(12)
    train_feats, train_logits, val_feats, val_logits = [], [], [], []
    for (w, b) in heads:
        dim = w.shape[1]
        tr_f = rng.normal(0.0, 0.5, size=(48, dim)).astype(np.float32)
        va_f = rng.normal(0.0, 0.5, size=(24, dim)).astype(np.float32)
        train_feats.append(tr_f)
        train_logits.append((tr_f @ w.T + b).astype(np.float64))
        val_feats.append(va_f)
        val_logits.append((va_f @ w.T + b).astype(np.float64))

    sidecar_path = tmp_path / "vim_react_sidecar.npz"
    meta = fit_vim_react_sidecar_from_arrays(
        model_names=arches,
        weights=[0.4, 0.6],
        temperature=0.9,
        train_features=train_feats,
        train_logits=train_logits,
        val_features=val_feats,
        val_logits=val_logits,
        heads=heads,
        out_path=sidecar_path,
    )
    assert sidecar_path.is_file()
    assert meta["size_mb"] < 15.0

    canonical_sidecar = Path("results/stage3/vim_react_sidecar.npz")
    if canonical_sidecar.is_file():
        assert canonical_sidecar.stat().st_size < 15 * 1024 * 1024

    sidecar = load_vim_react_sidecar(sidecar_path)
    batch_scores = score_vim_react_batch(val_feats, val_logits, sidecar)
    assert batch_scores["fused_score"].shape == (24,)

    calib_path = Path("results/stage2/calibration/b_ensemble.json")
    monkeypatch.setenv("APP_CHECKPOINTS", ",".join(str(p) for p in ckpt_paths))
    monkeypatch.setenv("APP_CALIBRATION", str(calib_path))
    monkeypatch.setenv("APP_WEIGHTS", "0.4,0.6")
    monkeypatch.setenv("APP_DEVICE", "cpu")

    # 1. Opt-in disabled -> stays on Energy+MSP
    pred_off = PlantDiseasePredictor(
        backend="onnx",
        onnx_dir=dual_dir,
        gradcam=False,
        ood_use_vim_react=False,
        vim_react_sidecar_path=sidecar_path,
    )
    assert pred_off.vim_react_active is False

    # 2. Missing sidecar -> safe fallback to Energy+MSP
    pred_missing = PlantDiseasePredictor(
        backend="onnx",
        onnx_dir=dual_dir,
        gradcam=False,
        ood_use_vim_react=True,
        vim_react_sidecar_path=tmp_path / "does_not_exist.npz",
    )
    assert pred_missing.vim_react_active is False
    res_missing = pred_missing.predict(_make_leaf())
    assert res_missing["status"] in ("confident", "uncertain", "not_recognised")

    # 3. Single-output ONNX -> safe fallback to Energy+MSP
    pred_single = PlantDiseasePredictor(
        backend="onnx",
        onnx_dir=single_dir,
        gradcam=False,
        ood_use_vim_react=True,
        vim_react_sidecar_path=sidecar_path,
    )
    assert pred_single.vim_react_active is False
    res_single = pred_single.predict(_make_leaf())
    assert res_single["status"] in ("confident", "uncertain", "not_recognised")

    # 4. Dual-output ONNX + valid sidecar -> ViM+ReAct active and controls OOD gating
    pred_active = PlantDiseasePredictor(
        backend="onnx",
        onnx_dir=dual_dir,
        gradcam=False,
        ood_use_vim_react=True,
        vim_react_sidecar_path=sidecar_path,
    )
    assert pred_active.vim_react_active is True
    assert pred_active.vim_react_sidecar is not None

    leaf_img = _make_leaf()
    pred_active.vim_react_sidecar["fused_threshold"] = 1e6
    ood_res = pred_active.predict(leaf_img)
    assert ood_res["status"] == "not_recognised"
    assert isinstance(ood_res["energy_score"], float)

    pred_active.vim_react_sidecar["fused_threshold"] = -1e6
    pass_res = pred_active.predict(leaf_img)
    assert pass_res["confidence"] >= 0.0
