from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ml.distill import (
    CachedTeacherLogits,
    LiveTeacherEnsemble,
    compute_kd_loss,
    distill_one_epoch,
    save_atomic_checkpoint,
    validate_distill_splits,
)
from ml.src.models import CLIP_MEAN, CLIP_STD
from ml.train import ModelEMA, load_inherited_config


class _SyntheticIndexedDataset(Dataset):
    def __init__(self, num_samples: int = 8, num_classes: int = 4, img_size: int = 32):
        torch.manual_seed(0)
        self.images = torch.randn(num_samples, 3, img_size, img_size)
        self.labels = torch.arange(num_samples) % num_classes
        self.is_field = [i % 2 == 0 for i in range(num_samples)]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.images[idx], int(self.labels[idx]), idx


class _TinyConvClassifier(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_validate_distill_splits_enforces_train_only():
    assert validate_distill_splits(["pv_train", "field_train"]) == ["pv_train", "field_train"]
    assert validate_distill_splits(["pv_train", "pv_train"]) == ["pv_train"]

    for forbidden in (["unknown_val"], ["other_pool"], ["pv_train", "other_pool"], ["field_test"], []):
        with pytest.raises(ValueError):
            validate_distill_splits(forbidden)


def test_compute_kd_loss_and_gradients():
    student_logits = torch.randn(4, 6, requires_grad=True)
    teacher_logits = torch.randn(4, 6)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    loss_ce_only, ce_val, kl_val = compute_kd_loss(
        student_logits, teacher_logits, targets, alpha=0.0, temperature=4.0
    )
    expected_ce = F.cross_entropy(student_logits, targets)
    assert torch.allclose(loss_ce_only, expected_ce)
    assert torch.allclose(ce_val, expected_ce)
    assert kl_val.item() == 0.0

    loss_kd, ce_kd, kl_kd = compute_kd_loss(
        student_logits, teacher_logits, targets, alpha=0.5, temperature=4.0
    )
    assert torch.isfinite(loss_kd) and loss_kd.item() > 0.0
    assert torch.isfinite(ce_kd) and torch.isfinite(kl_kd)
    loss_kd.backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()


def test_distill_one_epoch_cached_and_live_cpu_smoke(tmp_path):
    ds = _SyntheticIndexedDataset(num_samples=8, num_classes=4, img_size=32)
    loader = DataLoader(ds, batch_size=4, shuffle=False)

    # 1. Cached teacher logits (.npy + .npz with manifest_row_idx alignment)
    raw_logits = np.random.default_rng(42).normal(size=(8, 4)).astype(np.float32)
    npy_path = tmp_path / "teacher1.npy"
    np.save(npy_path, raw_logits)

    npz_path = tmp_path / "teacher2.npz"
    perm = np.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=np.int64)
    np.savez(npz_path, logits=raw_logits[perm], manifest_row_idx=(100 + perm))

    cached_provider = CachedTeacherLogits.from_paths(
        paths=[npy_path, npz_path],
        weights=[0.4, 0.6],
        manifest_row_indices=[100 + i for i in range(8)],
    )

    student = _TinyConvClassifier(num_classes=4)
    ema = ModelEMA(student, decay=0.99)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-2)
    before_weights = student.net[-1].weight.detach().clone()

    avg_loss, avg_ce, avg_kl, acc, n_field = distill_one_epoch(
        student=student,
        teacher_provider=cached_provider,
        dataloader=loader,
        optimizer=opt,
        device=torch.device("cpu"),
        alpha=0.5,
        temperature=4.0,
        model_ema=ema,
        is_field_flags=ds.is_field,
    )
    assert np.isfinite(avg_loss) and np.isfinite(avg_ce) and np.isfinite(avg_kl)
    assert 0.0 <= acc <= 1.0
    assert n_field == 4
    assert not torch.equal(before_weights, student.net[-1].weight)

    # 2. Live teacher ensemble with cross-resolution and cross-normalization adaptation
    teacher_a = _TinyConvClassifier(num_classes=4)
    teacher_b = _TinyConvClassifier(num_classes=4)
    live_provider = LiveTeacherEnsemble(
        teachers=[teacher_a, teacher_b],
        weights=[0.5, 0.5],
        teacher_img_sizes=[28, 32],
        teacher_norms=[(CLIP_MEAN, CLIP_STD), (CLIP_MEAN, CLIP_STD)],
    )
    avg_loss_live, _, _, _, _ = distill_one_epoch(
        student=student,
        teacher_provider=live_provider,
        dataloader=loader,
        optimizer=opt,
        device=torch.device("cpu"),
        alpha=0.7,
        temperature=3.0,
    )
    assert np.isfinite(avg_loss_live)

    # 3. Atomic checkpoint save pattern (no lingering .tmp)
    last_path = tmp_path / "last.pth"
    best_path = tmp_path / "best.pth"
    save_atomic_checkpoint({"state_dict": student.state_dict(), "epoch": 0}, last_path)
    save_atomic_checkpoint({"state_dict": ema.state_dict(), "architecture": "efficientnet_v2_s"}, best_path)
    assert last_path.exists()
    assert best_path.exists()
    assert not (tmp_path / "last.pth.tmp").exists()
    assert not (tmp_path / "best.pth.tmp").exists()


def test_track2_configs_load_cleanly():
    repo_root = Path(__file__).resolve().parents[1]
    expected = {
        "t2_dinov2_vits14.yaml": (224, "vit_small_patch14_dinov2", False),
        "t2_dinov2_vitb14.yaml": (392, "vit_base_patch14_dinov2", False),
        "t2_bioclip2_probe.yaml": (224, "bioclip2_vit_l14", True),
        "t2_effnetv2s_384.yaml": (384, "efficientnet_v2_s", False),
        "t2_convnext_s_384.yaml": (384, "convnext_small.fb_in22k_ft_in1k_384", False),
    }
    for fname, (img_size, arch, freeze) in expected.items():
        cfg = load_inherited_config(repo_root / "configs" / fname)
        assert cfg["img_size"] == img_size
        assert cfg["model"]["architecture"] == arch
        assert cfg["model"]["freeze_backbone"] is freeze
        assert cfg["training"]["precision"] == "bf16"
        assert cfg["cutmix"]["enabled"] is False
        assert validate_distill_splits(cfg["dataset"]["train_splits"]) == ["pv_train", "field_train"]
