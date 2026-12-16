import gc, inspect, json, time, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, softmax
import yaml, torch, onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.quality_gate import check_image_quality
from app.plant_gate import check_is_plant
from ml.src.models import build_model
from ml.analysis.gradcam import get_target_layers_and_transform
from pytorch_grad_cam import GradCAM

torch.set_num_threads(4)
cfg = yaml.safe_load((ROOT / "app/config.v2.yaml").read_text(encoding="utf-8"))
ood_json = json.loads((ROOT / "results/stage3/ood_ablation_report.json").read_text(encoding="utf-8"))
w = ood_json.get("config", {}).get("weights", [0.23103831256354718, 0.3035288108202008, 0.46543287661625204])
T = float(ood_json.get("config", {}).get("temperature", 0.8220114681818518))

print("build_model signature:", inspect.signature(build_model))

rng_im = np.random.default_rng(42)
arr_im = np.zeros((480, 640, 3), dtype=np.uint8)
arr_im[:, :, 1] = rng_im.integers(90, 180, size=(480, 640), dtype=np.uint8)
arr_im[:, :, 0] = rng_im.integers(30, 80, size=(480, 640), dtype=np.uint8)
arr_im[:, :, 2] = rng_im.integers(25, 70, size=(480, 640), dtype=np.uint8)
pil_im = Image.fromarray(arr_im)
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

def prep_tensor(im):
    rz = im.resize((224, 224), Image.BILINEAR)
    x = np.asarray(rz, dtype=np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None, ...]
    return (x - mean) / std

dummy_np = prep_tensor(pil_im)
dummy_pt = torch.from_numpy(dummy_np)

def make_ort(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])

def load_pt(arch, ckpt_path):
    sig = inspect.signature(build_model).parameters
    kwargs = {}
    if "num_classes" in sig: kwargs["num_classes"] = 38
    if "pretrained" in sig: kwargs["pretrained"] = False
    if "dropout" in sig: kwargs["dropout"] = 0.2
    if "dropout_rate" in sig: kwargs["dropout_rate"] = 0.2
    first_param = list(sig.keys())[0]
    if first_param in ("arch", "architecture", "model_name", "name"):
        m = build_model(arch, **kwargs)
    else:
        m = build_model({"model": {"architecture": arch, "pretrained": False, "dropout": 0.2}}, num_classes=38) if "config" in sig else build_model(arch, **kwargs)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("ema_state_dict", ck.get("model_state_dict", ck))
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m

def bench(fn, name, n_warm=5, n_run=30):
    for _ in range(n_warm): fn()
    ts = []
    for _ in range(n_run):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000.0)
    med, p95 = float(np.median(ts)), float(np.percentile(ts, 95))
    print(f"  {name:42s}: median={med:6.2f} ms (p95={p95:6.2f} ms)")
    return med

t_gate = bench(lambda: (check_image_quality(pil_im, cfg), check_is_plant(pil_im, cfg)), "Stages 1-2: Quality + Plant Gates")
t_prep = bench(lambda: prep_tensor(pil_im), "Preprocess (640x480 -> 224x224 norm)")

res_ckpt = "runs/b_v2_resnet50/20261201_135846/best.pth"
eff_ckpt = "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth"
vit_ckpt = "runs/b_v2_vit_b_16/20261201_142739/best.pth"

single_res = {}
for label, arch, ckpt, onnx_p in [
    ("ResNet-50", "resnet50", res_ckpt, "runs/onnx/resnet50.onnx"),
    ("EfficientNetV2-S", "efficientnet_v2_s", eff_ckpt, "runs/onnx/efficientnet_v2_s.onnx"),
    ("ViT-B/16", "vit_b_16", vit_ckpt, "runs/onnx/vit_b_16.onnx"),
]:
    m_pt = load_pt(arch, ckpt)
    with torch.inference_mode():
        tp = bench(lambda: m_pt(dummy_pt), f"PyTorch FP32 {label} (isolated)")
    del m_pt; gc.collect()
    s_ox = make_ort(onnx_p); in_n = s_ox.get_inputs()[0].name
    to = bench(lambda: s_ox.run(None, {in_n: dummy_np}), f"ONNX FP32    {label} (isolated)")
    del s_ox; gc.collect()
    single_res[label] = (tp, to)
    print(f"    -> {label} speedup: {tp/to:.2f}x")

s_vq = make_ort("runs/onnx/vit_b_16_int8.onnx"); in_vq = s_vq.get_inputs()[0].name
t_vq = bench(lambda: s_vq.run(None, {in_vq: dummy_np}), "ONNX QUInt8  ViT-B/16 (isolated)")
del s_vq; gc.collect()
print(f"    -> ViT QUInt8 vs FP32 ONNX speedup: {single_res['ViT-B/16'][1]/t_vq:.2f}x")

m_r, m_e = load_pt("resnet50", res_ckpt), load_pt("efficientnet_v2_s", eff_ckpt)
with torch.inference_mode():
    t_2cnn_pt = bench(lambda: (m_r(dummy_pt), m_e(dummy_pt)), "PyTorch FP32 2-CNN Tier (isolated)")
del m_r, m_e; gc.collect()

s_r, s_e = make_ort("runs/onnx/resnet50.onnx"), make_ort("runs/onnx/efficientnet_v2_s.onnx")
ir, ie = s_r.get_inputs()[0].name, s_e.get_inputs()[0].name
def fn_2cnn_ox():
    z1 = s_r.run(None, {ir: dummy_np})[0]; z2 = s_e.run(None, {ie: dummy_np})[0]
    p1, p2 = softmax(z1, axis=1), softmax(z2, axis=1)
    _ = 0.8557 * logsumexp((0.4797*z1 + 0.5203*z2)/0.8557, axis=1)
    return softmax(np.log(np.clip(0.4797*p1 + 0.5203*p2, 1e-12, 1.0))/0.8557, axis=1)
t_2cnn_ox = bench(fn_2cnn_ox, "ONNX FP32    2-CNN Tier (isolated)")
print(f"    -> 2-CNN PyTorch/ONNX speedup: {t_2cnn_pt/t_2cnn_ox:.2f}x")

s_v = make_ort("runs/onnx/vit_b_16.onnx"); iv = s_v.get_inputs()[0].name
def fn_3ens_ox():
    z1 = s_r.run(None, {ir: dummy_np})[0]; z2 = s_e.run(None, {ie: dummy_np})[0]; z3 = s_v.run(None, {iv: dummy_np})[0]
    p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
    _ = T * logsumexp((w[0]*z1 + w[1]*z2 + w[2]*z3)/T, axis=1)
    return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0))/T, axis=1)
t_3ens_ox = bench(fn_3ens_ox, "ONNX FP32    3-Model Ensemble (3-sess)")

def fn_e2e_ox():
    check_image_quality(pil_im, cfg); check_is_plant(pil_im, cfg)
    x = prep_tensor(pil_im)
    z1 = s_r.run(None, {ir: x})[0]; z2 = s_e.run(None, {ie: x})[0]; z3 = s_v.run(None, {iv: x})[0]
    p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
    _ = T * logsumexp((w[0]*z1 + w[1]*z2 + w[2]*z3)/T, axis=1)
    return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0))/T, axis=1)
t_e2e_ox = bench(fn_e2e_ox, "End-to-End ONNX (Gates+Prep+3-Model)")
del s_v; gc.collect()

s_vq = make_ort("runs/onnx/vit_b_16_int8.onnx"); ivq = s_vq.get_inputs()[0].name
def fn_3hyb_ox():
    z1 = s_r.run(None, {ir: dummy_np})[0]; z2 = s_e.run(None, {ie: dummy_np})[0]; z3 = s_vq.run(None, {ivq: dummy_np})[0]
    p1, p2, p3 = softmax(z1, axis=1), softmax(z2, axis=1), softmax(z3, axis=1)
    _ = T * logsumexp((w[0]*z1 + w[1]*z2 + w[2]*z3)/T, axis=1)
    return softmax(np.log(np.clip(w[0]*p1 + w[1]*p2 + w[2]*p3, 1e-12, 1.0))/T, axis=1)
t_3hyb_ox = bench(fn_3hyb_ox, "ONNX Hybrid  3-Model QUInt8 (3-sess)")
del s_r, s_e, s_vq; gc.collect()

m_r, m_e, m_v = load_pt("resnet50", res_ckpt), load_pt("efficientnet_v2_s", eff_ckpt), load_pt("vit_b_16", vit_ckpt)
with torch.inference_mode():
    t_3ens_pt = bench(lambda: (m_r(dummy_pt), m_e(dummy_pt), m_v(dummy_pt)), "PyTorch FP32 3-Model Ensemble (3-mod)")
del m_e, m_v; gc.collect()

t_layers, r_tf = get_target_layers_and_transform(m_r, "resnet50")
cam_obj = GradCAM(model=m_r, target_layers=t_layers, reshape_transform=r_tf)
t_cam = bench(lambda: cam_obj(input_tensor=dummy_pt), "Grad-CAM Stage (ResNet-50 layer4[-1])", n_warm=3, n_run=15)

print(f"\n  SUMMARY RATIOS (SAME SESSION, ISOLATED):")
print(f"    3-Model PyTorch ({t_3ens_pt:.2f}) / ONNX ({t_3ens_ox:.2f}) = {t_3ens_pt/t_3ens_ox:.2f}x")
print(f"    3-Model ONNX ({t_3ens_ox:.2f}) / 2-CNN ONNX ({t_2cnn_ox:.2f}) = {t_3ens_ox/t_2cnn_ox:.2f}x")
print(f"    3-Model FP32 ({t_3ens_ox:.2f}) / Hybrid QUInt8 ({t_3hyb_ox:.2f}) = {t_3ens_ox/t_3hyb_ox:.2f}x")
print(f"    E2E Additive (Gates {t_gate:.2f} + Prep {t_prep:.2f} + 3M {t_3ens_ox:.2f} = {t_gate+t_prep+t_3ens_ox:.2f}) vs Measured E2E ({t_e2e_ox:.2f} ms)")
print(f"    E2E + Optional Grad-CAM additive = {t_e2e_ox + t_cam:.2f} ms")
