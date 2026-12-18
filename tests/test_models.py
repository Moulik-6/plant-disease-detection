import sys
import types

import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from ml.evaluate import _resolve_classifier_linear_layer, build_eval_transform
from ml.src.model_zoo import build_any_model, load_checkpoint_model
from ml.src.models import CLIP_MEAN, CLIP_STD, build_model
from ml.train import build_transforms


@pytest.mark.parametrize("arch", ["resnet50", "efficientnet_v2_s", "vit_b_16"])
def test_architecture_forward_pass(arch):
    """Verify that each core backbone can be instantiated (pretrained=False) and execute a forward pass."""
    cfg = {
        "model": {
            "architecture": arch,
            "pretrained": False,
            "dropout": 0.2,
        },
        "dataset": {"img_size": 224}
    }
    model = build_any_model(config=cfg, num_classes=38, pretrained=False)
    model.eval()

    # Synthetic batch of size 2
    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(dummy_input)

    assert out.shape == (2, 38), f"Expected output shape (2, 38) for {arch}, got {out.shape}"
    assert not torch.isnan(out).any(), f"Forward pass produced NaNs for {arch}"


def test_checkpoint_roundtrip(tmp_path):
    """Verify saving a model state dict and loading it back through load_checkpoint_model."""
    cfg = {
        "model": {"architecture": "resnet50", "pretrained": False, "dropout": 0.1},
        "dataset": {"img_size": 224}
    }
    model = build_any_model(config=cfg, num_classes=38, pretrained=False)

    ckpt_path = tmp_path / "test_model.pth"
    dummy_class_to_idx = {f"class_{i}": i for i in range(38)}
    payload = {
        "state_dict": model.state_dict(),
        "architecture": "resnet50",
        "class_to_idx": dummy_class_to_idx,
        "config": cfg,
    }
    torch.save(payload, ckpt_path)

    loaded_model, loaded_cfg, loaded_arch, loaded_c2i, loaded_i2c = load_checkpoint_model(
        checkpoint_path=ckpt_path,
        device="cpu"
    )

    assert loaded_model is not None
    assert loaded_arch == "resnet50"
    assert len(loaded_c2i) == 38
    assert len(loaded_i2c) == 38

    # Verify parameter match
    p_orig = next(model.parameters())
    p_loaded = next(loaded_model.parameters())
    assert torch.equal(p_orig, p_loaded), "Model weights did not match after checkpoint round-trip"


def test_fusion_model_stage_freezing_and_eval_mode():
    """Verify FusionModel stage freezing, layer graduation, and train/eval mode behaviour."""
    try:
        from ml.src.fusion import FusionModel
    except ImportError:
        pytest.skip("FusionModel fixes not merged yet; skipping fusion tests.")

    model = FusionModel(num_classes=38, mode="concat", pretrained=False)

    # 1. In Stage 1: backbones must be frozen
    model.set_stage(1)
    assert model.stage == 1
    for p in model.efficientnet.parameters():
        assert not p.requires_grad, "EfficientNet params should be frozen in stage 1"
    for p in model.vit.parameters():
        assert not p.requires_grad, "ViT params should be frozen in stage 1"
    for p in model.head.parameters():
        assert p.requires_grad, "Head params should be trainable in stage 1"

    # In stage 1, train() must keep backbones in eval() mode
    model.train(True)
    assert not model.efficientnet.training, "EfficientNet should remain in eval mode during stage 1"
    assert not model.vit.training, "ViT should remain in eval mode during stage 1"
    assert model.head.training, "Head should follow train mode"

    # 2. In Stage 2: backbones partially unfrozen
    model.set_stage(2)
    assert model.stage == 2

    # In stage 2, train() keeps BatchNorm in eval mode
    model.train(True)
    for m in model.efficientnet.modules():
        if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.BatchNorm2d, nn.BatchNorm1d)):
            assert not m.training, "EfficientNet BatchNorm layers must stay in eval mode during stage 2"

    # Forward pass sanity check
    model.eval()
    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(dummy_input)
    assert out.shape == (2, 38)


def test_fusion_resume_stage1_to_stage2_boundary():
    """Verify resuming FusionModel across Stage 1 -> Stage 2 skips mismatched 1-group optimizer restore."""
    from ml.src.fusion import FusionModel
    from ml.train import build_fusion_optimizer, restore_optimizer_and_scheduler

    model = FusionModel(num_classes=4, mode="concat", pretrained=False)
    cfg = {"fusion": {"stage1_epochs": 4, "stage2_lr_backbone": 1e-5}}

    opt_s1, sched_s1 = build_fusion_optimizer(model, epoch=3, cfg=cfg, total_epochs=10)
    ckpt_s1 = {
        "epoch": 3,
        "optimizer_state_dict": opt_s1.state_dict(),
        "scheduler_state_dict": sched_s1.state_dict(),
    }

    opt_s2, sched_s2 = build_fusion_optimizer(model, epoch=4, cfg=cfg, total_epochs=10)
    assert restore_optimizer_and_scheduler(opt_s2, sched_s2, ckpt_s1) is False
    assert len(opt_s2.param_groups) == 2

    opt_s2_next, sched_s2_next = build_fusion_optimizer(model, epoch=5, cfg=cfg, total_epochs=10)
    ckpt_s2 = {
        "epoch": 4,
        "optimizer_state_dict": opt_s2.state_dict(),
        "scheduler_state_dict": sched_s2.state_dict(),
    }
    assert restore_optimizer_and_scheduler(opt_s2_next, sched_s2_next, ckpt_s2) is True


def test_timm_img_size_forwarding_and_fallbacks(monkeypatch):
    """Verify build_model forwards img_size & dynamic_img_size=True when accepted and falls back cleanly."""
    recorded_calls = []

    class DummyModel(nn.Module):
        def __init__(self, num_classes=38):
            super().__init__()
            self.head = nn.Linear(16, num_classes)

        def get_classifier(self):
            return self.head

        def forward(self, x):
            return self.head(torch.zeros(x.size(0), 16, device=x.device, dtype=x.dtype))

    def fake_create_model_full(arch, pretrained=True, num_classes=38, drop_rate=0.0, **kwargs):
        recorded_calls.append((arch, kwargs))
        return DummyModel(num_classes=num_classes)

    fake_timm = types.SimpleNamespace(create_model=fake_create_model_full)
    monkeypatch.setitem(sys.modules, "timm", fake_timm)

    for size in (224, 392):
        cfg = {
            "model": {"architecture": "vit_base_patch14_dinov2", "pretrained": False, "dropout": 0.1},
            "img_size": size,
        }
        m = build_model(cfg, num_classes=38, pretrained=False)
        assert isinstance(m, DummyModel)

    assert recorded_calls[0] == ("vit_base_patch14_dinov2", {"img_size": 224, "dynamic_img_size": True})
    assert recorded_calls[1] == ("vit_base_patch14_dinov2", {"img_size": 392, "dynamic_img_size": True})

    # Fallback 1: reject dynamic_img_size only
    recorded_calls.clear()

    def fake_create_model_no_dynamic(arch, pretrained=True, num_classes=38, drop_rate=0.0, **kwargs):
        if "dynamic_img_size" in kwargs:
            raise TypeError("unexpected keyword argument 'dynamic_img_size'")
        recorded_calls.append((arch, kwargs))
        return DummyModel(num_classes=num_classes)

    monkeypatch.setitem(sys.modules, "timm", types.SimpleNamespace(create_model=fake_create_model_no_dynamic))
    build_model(
        {"model": {"architecture": "vit_small_patch14_dinov2"}, "dataset": {"img_size": 392}},
        num_classes=38,
        pretrained=False,
    )
    assert recorded_calls == [("vit_small_patch14_dinov2", {"img_size": 392})]

    # Fallback 2: ConvNeXt-style model rejecting both dynamic_img_size and img_size
    recorded_calls.clear()

    def fake_create_model_convnext(arch, pretrained=True, num_classes=38, drop_rate=0.0, **kwargs):
        if "dynamic_img_size" in kwargs or "img_size" in kwargs:
            raise TypeError("unexpected keyword argument 'img_size'")
        recorded_calls.append((arch, kwargs))
        return DummyModel(num_classes=num_classes)

    monkeypatch.setitem(sys.modules, "timm", types.SimpleNamespace(create_model=fake_create_model_convnext))
    build_model(
        {"model": {"architecture": "convnext_small.fb_in22k_ft_in1k_384"}, "img_size": 384},
        num_classes=38,
        pretrained=False,
    )
    assert recorded_calls == [("convnext_small.fb_in22k_ft_in1k_384", {})]


def test_bioclip2_missing_open_clip_raises_import_error(monkeypatch):
    """Verify clean ImportError when open_clip_torch is not installed."""
    monkeypatch.setitem(sys.modules, "open_clip", None)
    with pytest.raises(ImportError, match="open_clip_torch"):
        build_model(
            {"model": {"architecture": "bioclip2_vit_l14"}, "img_size": 224},
            num_classes=38,
            pretrained=False,
        )


def test_bioclip2_wrapper_frozen_probe_and_heads(monkeypatch):
    """Verify BioCLIP 2 open_clip adapter supports frozen backbone, MLP/linear heads, and CLIP stats."""

    class FakeVisual(nn.Module):
        def __init__(self):
            super().__init__()
            self.output_dim = 64
            self.proj = nn.Linear(3, 64)

        def forward(self, x):
            return self.proj(x.mean(dim=(-2, -1)))

    class FakeClipModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = FakeVisual()

    fake_open_clip = types.SimpleNamespace(
        create_model=lambda name, pretrained=None: FakeClipModel()
    )
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)

    cfg = {
        "model": {
            "architecture": "bioclip2_vit_l14",
            "freeze_backbone": True,
            "dropout": 0.1,
            "head_type": "mlp",
            "head_hidden_dim": 32,
        },
        "img_size": 224,
    }
    model = build_model(cfg, num_classes=38, pretrained=False)
    model.train(True)

    assert not model.visual.training
    assert all(not p.requires_grad for p in model.visual.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    assert model.clip_mean == CLIP_MEAN
    assert model.clip_std == CLIP_STD

    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 38)

    head_linear = _resolve_classifier_linear_layer(model)
    assert isinstance(head_linear, nn.Linear)
    assert head_linear.out_features == 38


def test_resolve_classifier_linear_layer_timm_vit_and_convnext():
    """Verify _resolve_classifier_linear_layer resolves timm ViT and ConvNeXt heads."""

    class TimmViTLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(384, 38)

        def get_classifier(self):
            return self.head

    class NormMlpHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(768)
            self.fc = nn.Linear(768, 38)

    class TimmConvNeXtLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = NormMlpHead()

        def get_classifier(self):
            return self.head.fc

    vit_linear = _resolve_classifier_linear_layer(TimmViTLike())
    assert vit_linear.in_features == 384 and vit_linear.out_features == 38

    cnx_linear = _resolve_classifier_linear_layer(TimmConvNeXtLike())
    assert cnx_linear.in_features == 768 and cnx_linear.out_features == 38


@pytest.mark.parametrize("img_size,expected_resize", [(384, 438), (392, 448), (224, 256)])
def test_crop_resize_scaling_for_high_res(img_size, expected_resize):
    """Verify preprocess='crop' scales Resize(int(img_size * 256 / 224)) before CenterCrop."""
    cfg = {
        "img_size": img_size,
        "preprocess": "crop",
        "augmentation": "baseline",
        "model": {"architecture": "efficientnet_v2_s"},
    }
    train_tf, train_eval_tf = build_transforms(cfg)
    eval_tf = build_eval_transform(cfg)

    for tf in (train_eval_tf, eval_tf):
        resize_ops = [t for t in tf.transforms if isinstance(t, transforms.Resize)]
        crop_ops = [t for t in tf.transforms if isinstance(t, transforms.CenterCrop)]
        assert len(resize_ops) == 1
        assert resize_ops[0].size == expected_resize
        assert len(crop_ops) == 1
        assert crop_ops[0].size == (img_size, img_size)

    sample = Image.new("RGB", (600, 500), color=(120, 160, 90))
    assert train_tf(sample).shape == (3, img_size, img_size)
    assert eval_tf(sample).shape == (3, img_size, img_size)
