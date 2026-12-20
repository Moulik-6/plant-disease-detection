import ctypes
import gc
import inspect
import os
import pathlib
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
import yaml
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, os.getcwd())
from ml.src.models import build_model

OUT = pathlib.Path("runs/onnx_3fam")
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("effnetv2_s",      "runs/b_v2_efficientnet_v2_s/20261201_131239",                  224, False),
    ("dinov2_vitb14",   "runs/t2_dinov2_vitb14_vit_base_patch14_dinov2/20261220_082749", 392, True),
    ("bioclip2_vitl14", "runs/t2_bioclip2_probe_bioclip2_vit_l14/20261220_062806",       224, True),
]

class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]

def ram_mb():
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / (1024**2), pmc.PeakWorkingSetSize / (1024**2)

def resolve_img_size(cfg, default_sz):
    for section in ("data", "model", "transforms", "eval"):
        d = cfg.get(section, {})
        if isinstance(d, dict):
            for k in ("img_size", "image_size", "input_size", "resolution"):
                if k in d and isinstance(d[k], int):
                    return d[k]
    return default_sz

def resolve_arch(cfg, ckpt):
    for k in ("arch", "model_name", "backbone", "name"):
        if isinstance(ckpt.get(k), str):
            return ckpt[k]
    m = cfg.get("model", {})
    if isinstance(m, str):
        return m
    if isinstance(m, dict):
        for k in ("arch", "name", "model_name", "backbone", "type"):
            if isinstance(m.get(k), str):
                return m[k]
    for k in ("arch", "model_name", "backbone"):
        if isinstance(cfg.get(k), str):
            return cfg[k]
    return None

def instantiate_model(cfg, ckpt, num_classes, img_sz):
    sig = inspect.signature(build_model)
    params = sig.parameters
    arch = resolve_arch(cfg, ckpt)
    kwargs = {}
    for k in ("config", "cfg"):
        if k in params:
            kwargs[k] = cfg
    for k in ("arch", "model_name", "name", "backbone"):
        if k in params and arch is not None:
            kwargs[k] = arch
    if "num_classes" in params:
        kwargs["num_classes"] = num_classes
    if "pretrained" in params:
        kwargs["pretrained"] = False
    for k in ("img_size", "image_size"):
        if k in params:
            kwargs[k] = img_sz
    m_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    for k in ("dropout", "drop_rate", "head_dropout", "freeze_backbone"):
        if k in params and k in m_cfg:
            kwargs[k] = m_cfg[k]
    try:
        return build_model(**kwargs)
    except Exception as e:
        print(f"build_model{sig} failed with kwargs={list(kwargs.keys())} (arch={arch}): {e}")
        raise

final_onnx = {}

for name, run_dir, default_sz, do_int8 in MODELS:
    run_path = pathlib.Path(run_dir)
    cfg = yaml.safe_load((run_path / "config.yaml").read_text(encoding="utf-8"))
    img_sz = resolve_img_size(cfg, default_sz)
    ckpt = torch.load(run_path / "best.pth", map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
    num_classes = len(ckpt.get("class_to_idx", {})) or 38

    print(f"\n[{name}] Loading PyTorch model (arch={resolve_arch(cfg, ckpt)}, input={img_sz}x{img_sz}, classes={num_classes})...")
    model = instantiate_model(cfg, ckpt, num_classes, img_sz)
    model.load_state_dict(state, strict=True)
    model.eval()

    x = torch.randn(1, 3, img_sz, img_sz)
    with torch.no_grad():
        pt_logits = model(x).numpy()

    fp32_path = OUT / f"{name}_fp32.onnx"
    if not fp32_path.exists():
        print(f"[{name}] Exporting FP32 ONNX -> {fp32_path} ...")
        torch.onnx.export(
            model, x, str(fp32_path),
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"], dynamo=False,
        )

    target_path = fp32_path
    if do_int8:
        int8_path = OUT / f"{name}_int8.onnx"
        if not int8_path.exists():
            print(f"[{name}] Quantizing to dynamic INT8 -> {int8_path} ...")
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                op_types_to_quantize=["MatMul", "Gemm"],
                weight_type=QuantType.QUInt8,
            )
        target_path = int8_path

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(target_path), sess_options=so, providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"input": x.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    cos_sim = float(np.dot(pt_logits[0], ort_logits[0]) / (np.linalg.norm(pt_logits[0]) * np.linalg.norm(ort_logits[0]) + 1e-8))
    print(f"[{name}] Ready: {target_path.name} ({target_path.stat().st_size/1e6:.1f} MB)  max_diff={max_diff:.4f}  cos_sim={cos_sim:.6f}")

    final_onnx[name] = (target_path, img_sz)
    del model, ckpt, state, sess
    gc.collect()

print("\n=== LOADING FULL 3-FAMILY ONNX ENSEMBLE (4 intra-op / 1 inter-op threads) ===")
sessions = {}
inputs = {}
so = ort.SessionOptions()
so.intra_op_num_threads = 4
so.inter_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

for name, (path, sz) in final_onnx.items():
    sessions[name] = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    inputs[name] = np.random.randn(1, 3, sz, sz).astype(np.float32)

for _ in range(2):
    for name, sess in sessions.items():
        sess.run(None, {"input": inputs[name]})

N_RUNS = 5
times = {k: [] for k in sessions}
total_times = []
for _ in range(N_RUNS):
    t_all = time.perf_counter()
    for name, sess in sessions.items():
        t0 = time.perf_counter()
        sess.run(None, {"input": inputs[name]})
        times[name].append((time.perf_counter() - t0) * 1000)
    total_times.append((time.perf_counter() - t_all) * 1000)

cur_ram, peak_ram = ram_mb()
total_disk = sum(p.stat().st_size for p, _ in final_onnx.values()) / 1e6

print(f"\n{'Model':20s}   {'File':>8s}   {'Median ms':>10s}   {'Mean ms':>9s}")
print("-" * 56)
for name, (path, _) in final_onnx.items():
    print(f"{name:20s}   {path.stat().st_size/1e6:6.1f}MB   {np.median(times[name]):8.1f}ms   {np.mean(times[name]):7.1f}ms")
print("-" * 56)
print(f"{'3-FAMILY TOTAL':20s}   {total_disk:6.1f}MB   {np.median(total_times):8.1f}ms   {np.mean(total_times):7.1f}ms")
print(f"Process RAM: current={cur_ram:.0f} MB   peak={peak_ram:.0f} MB")
