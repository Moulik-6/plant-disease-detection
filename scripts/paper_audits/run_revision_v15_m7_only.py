import gc, json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from PIL import Image

from app.quality_gate import check_image_quality
from app.plant_gate import check_is_plant
from ml.src.models import build_model

ROOT = Path(__file__).resolve().parents[2]
torch.set_num_threads(4)

rng_im = np.random.default_rng(42)
arr_im = np.zeros((480, 640, 3), dtype=np.uint8)
arr_im[:, :, 1] = rng_im.integers(90, 180, size=(480, 640), dtype=np.uint8)
arr_im[:, :, 0] = rng_im.integers(30, 80, size=(480, 640), dtype=np.uint8)
arr_im[:, :, 2] = rng_im.integers(25, 70, size=(480, 640), dtype=np.uint8)
pil_im = Image.fromarray(arr_im)
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

def prep_tensor(im):
    rz = im.resize((224, 224), Image.BILINEAR)
    x = np.transpose(np.asarray(rz, dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
    return ((x - mean) / std).astype(np.float32)

dummy_np = prep_tensor(pil_im)
dummy_pt = torch.from_numpy(dummy_np)

def make_ort(path, intra=4, allow_spinning=True):
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if not allow_spinning:
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

def load_pt(arch, ckpt_path):
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = None
    if isinstance(raw, dict) and isinstance(raw.get("config"), dict) and "model" in raw["config"]:
        cfg = raw["config"]
    else:
        cfg = {"model": {"name": arch, "arch": arch, "architecture": arch, "backbone": arch, "dropout": 0.2, "dropout_rate": 0.2, "pretrained": False}}
    m = build_model(cfg, num_classes=38, pretrained=False)
    sd = raw
    if isinstance(raw, dict):
        for k in ("ema_state_dict", "model_state_dict", "state_dict", "model"):
            if k in raw and isinstance(raw[k], dict):
                sd = raw[k]
                break
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m

def stats_ms(arr):
    a = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(42)
    boots = [np.median(rng.choice(a, len(a), replace=True)) for _ in range(1000)]
    return {
        "median": round(float(np.median(a)), 2),
        "mean": round(float(np.mean(a)), 2),
        "iqr": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "ci95_median": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
        "first10_med": round(float(np.median(a[:10])), 2),
        "last10_med": round(float(np.median(a[-10:])), 2),
    }

def bench_single(fn, n_warmup=5, n_trials=30, cooldown_s=0.0):
    for _ in range(n_warmup): fn()
    times = []
    for _ in range(n_trials):
        if cooldown_s > 0: time.sleep(cooldown_s)
        t0 = time.perf_counter(); fn(); times.append((time.perf_counter() - t0) * 1000)
    return stats_ms(times)

def bench_interleaved(pt_fn, ort_fn, n_warmup=5, n_trials=30, cooldown_s=0.15):
    for _ in range(n_warmup):
        pt_fn(); ort_fn()
    t_pt, t_ort = [], []
    for i in range(n_trials):
        time.sleep(cooldown_s)
        if i % 2 == 0:
            t0 = time.perf_counter(); pt_fn();  t_pt.append((time.perf_counter() - t0) * 1000)
            time.sleep(cooldown_s)
            t0 = time.perf_counter(); ort_fn(); t_ort.append((time.perf_counter() - t0) * 1000)
        else:
            t0 = time.perf_counter(); ort_fn(); t_ort.append((time.perf_counter() - t0) * 1000)
            time.sleep(cooldown_s)
            t0 = time.perf_counter(); pt_fn();  t_pt.append((time.perf_counter() - t0) * 1000)
    return stats_ms(t_pt), stats_ms(t_ort)

models_spec = [
    ("resnet50",          ROOT / "runs/onnx/resnet50.onnx",          ROOT / "runs/b_v2_resnet50/20261201_135846/best.pth"),
    ("efficientnet_v2_s", ROOT / "runs/onnx/efficientnet_v2_s.onnx", ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth"),
    ("vit_b_16",          ROOT / "runs/onnx/vit_b_16.onnx",          ROOT / "runs/b_v2_vit_b_16/20261201_142739/best.pth"),
]

m7_out = {}

# 0. Stages 1-2 & Preprocess
m7_out["gates_1_2"]  = bench_single(lambda: (check_image_quality(pil_im), check_is_plant(pil_im)), n_warmup=5, n_trials=30)
m7_out["preprocess"] = bench_single(lambda: prep_tensor(pil_im), n_warmup=5, n_trials=30)
print(f"  Stages 1-2 Gates          : {m7_out['gates_1_2']['median']:6.2f} ms (IQR {m7_out['gates_1_2']['iqr']:.2f}, CI {m7_out['gates_1_2']['ci95_median']})")
print(f"  Preprocess (640x480->224) : {m7_out['preprocess']['median']:6.2f} ms (IQR {m7_out['preprocess']['iqr']:.2f}, CI {m7_out['preprocess']['ci95_median']})")

# A. Isolated per-backbone interleaved PT vs ORT
for arch, onnx_p, pth_p in models_spec:
    time.sleep(2.0)
    pt_m = load_pt(arch, pth_p)
    ort_s = make_ort(onnx_p, intra=4, allow_spinning=True)
    in_name = ort_s.get_inputs()[0].name
    with torch.no_grad():
        st_pt, st_ort = bench_interleaved(
            lambda: pt_m(dummy_pt),
            lambda: ort_s.run(None, {in_name: dummy_np}),
            n_warmup=5, n_trials=30, cooldown_s=0.10
        )
    sp = round(st_pt["median"] / st_ort["median"], 2)
    m7_out[f"isolated_{arch}"] = {"pytorch": st_pt, "onnx": st_ort, "speedup_median": sp}
    print(f"  Isolated {arch:18s}: PT={st_pt['median']:6.2f} ms (CI {st_pt['ci95_median']}) | ONNX={st_ort['median']:6.2f} ms (CI {st_ort['ci95_median']}) | {sp}x")
    del pt_m, ort_s; gc.collect()

# B. 2-Model CNN Tier (ResNet-50 + EfficientNetV2-S) interleaved
time.sleep(2.0)
pt_2 = [load_pt(a, p) for a, _, p in models_spec[:2]]
ort_2 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=True) for _, o, _ in models_spec[:2]]]
with torch.no_grad():
    st_pt2, st_ort2 = bench_interleaved(
        lambda: [m(dummy_pt) for m in pt_2],
        lambda: [s.run(None, {n: dummy_np}) for s, n in ort_2],
        n_warmup=5, n_trials=30, cooldown_s=0.15
    )
sp2 = round(st_pt2["median"] / st_ort2["median"], 2)
m7_out["tier_2cnn"] = {"pytorch": st_pt2, "onnx": st_ort2, "speedup_median": sp2}
print(f"  2-CNN Tier (Res+Eff)      : PT={st_pt2['median']:6.2f} ms (CI {st_pt2['ci95_median']}) | ONNX={st_ort2['median']:6.2f} ms (CI {st_ort2['ci95_median']}) | {sp2}x")
del pt_2, ort_2; gc.collect()

# C. 3-Model Full Ensemble Cooled Interleaved (allow_spinning=True, cooldown=0.25s)
time.sleep(3.0)
pt_3 = [load_pt(a, p) for a, _, p in models_spec]
ort_3 = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=True) for _, o, _ in models_spec]]
with torch.no_grad():
    st_pt3, st_ort3 = bench_interleaved(
        lambda: [m(dummy_pt) for m in pt_3],
        lambda: [s.run(None, {n: dummy_np}) for s, n in ort_3],
        n_warmup=5, n_trials=30, cooldown_s=0.25
    )
sp3 = round(st_pt3["median"] / st_ort3["median"], 2)
m7_out["tier_3model_cooled_spin1"] = {"pytorch": st_pt3, "onnx": st_ort3, "speedup_median": sp3}
print(f"  3-Model Cooled (spin=1)   : PT={st_pt3['median']:6.2f} ms (CI {st_pt3['ci95_median']}) | ONNX={st_ort3['median']:6.2f} ms (CI {st_ort3['ci95_median']}) | {sp3}x")

# D. 3-Model Full Ensemble Sustained Interleaved (allow_spinning=True, cooldown=0.0s)
time.sleep(3.0)
with torch.no_grad():
    st_pt3s, st_ort3s = bench_interleaved(
        lambda: [m(dummy_pt) for m in pt_3],
        lambda: [s.run(None, {n: dummy_np}) for s, n in ort_3],
        n_warmup=5, n_trials=30, cooldown_s=0.0
    )
sp3s = round(st_pt3s["median"] / st_ort3s["median"], 2)
m7_out["tier_3model_sustained_spin1"] = {"pytorch": st_pt3s, "onnx": st_ort3s, "speedup_median": sp3s}
print(f"  3-Model Sustained (spin=1): PT={st_pt3s['median']:6.2f} ms (1st10={st_pt3s['first10_med']}, last10={st_pt3s['last10_med']}) | "
      f"ONNX={st_ort3s['median']:6.2f} ms (1st10={st_ort3s['first10_med']}, last10={st_ort3s['last10_med']}) | {sp3s}x")
del ort_3; gc.collect()

# E. 3-Model Full Ensemble Cooled Interleaved with allow_spinning=0 (diagnoses thread-pool spin contention!)
time.sleep(3.0)
ort_3_ns = [(s, s.get_inputs()[0].name) for s in [make_ort(o, intra=4, allow_spinning=False) for _, o, _ in models_spec]]
with torch.no_grad():
    st_pt3n, st_ort3n = bench_interleaved(
        lambda: [m(dummy_pt) for m in pt_3],
        lambda: [s.run(None, {n: dummy_np}) for s, n in ort_3_ns],
        n_warmup=5, n_trials=30, cooldown_s=0.25
    )
sp3n = round(st_pt3n["median"] / st_ort3n["median"], 2)
m7_out["tier_3model_cooled_spin0"] = {"pytorch": st_pt3n, "onnx": st_ort3n, "speedup_median": sp3n}
print(f"  3-Model Cooled (spin=0)   : PT={st_pt3n['median']:6.2f} ms (CI {st_pt3n['ci95_median']}) | ONNX={st_ort3n['median']:6.2f} ms (CI {st_ort3n['ci95_median']}) | {sp3n}x")

(ROOT / "results" / "revision_v15_m7.json").write_text(json.dumps(m7_out, indent=2), encoding="utf-8")
print("\nSaved results/revision_v15_m7.json")
