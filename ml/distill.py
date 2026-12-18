#!/usr/bin/env python3
"""
Offline Knowledge Distillation (KD) Pipeline for AgriScan Plant Disease Detection.

Trains a fast CPU-friendly student (default: efficientnet_v2_s at 224px/288px, <150 ms
CPU ONNX) using a convex combination of temperature-scaled KL-divergence against teacher
ensemble logits and hard-label cross-entropy strictly on `pv_train` + `field_train`
(never `unknown_val` or `other_pool`).

Supports:
  - Cached teacher logits (.npy / .npz / .pt) or live multi-teacher checkpoints
  - Atomic checkpointing (`last.pth.tmp` / `best.pth.tmp` -> `os.replace`)
  - Full `--resume` recovery compatible with `scripts/spot_helpers.sh`
"""

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

_repo_root = str(Path(__file__).resolve().parents[1])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from ml.src.datasets import ManifestDataset, load_unified_class_to_idx  # noqa: E402
from ml.src.model_zoo import build_any_model, load_checkpoint_model  # noqa: E402
from ml.src.models import IMAGENET_MEAN, IMAGENET_STD, get_normalization_stats  # noqa: E402
from ml.src.sampling import build_weighted_sampler  # noqa: E402
from ml.src.utils import set_seed  # noqa: E402
from ml.train import (  # noqa: E402
    ModelEMA,
    apply_dot_overrides,
    build_cosine_warmup_scheduler,
    build_transforms,
    evaluate_split,
    get_git_commit,
    load_inherited_config,
    resolve_channels_last,
    resolve_precision,
    restore_optimizer_and_scheduler,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("distill")

ALLOWED_DISTILL_TRAIN_SPLITS: frozenset[str] = frozenset({"pv_train", "field_train"})


def validate_distill_splits(train_splits: Sequence[str]) -> List[str]:
    """
    Validates that distillation training splits are non-empty and strictly limited
    to `pv_train` and `field_train` (never `unknown_val`, `other_pool`, or test splits).
    """
    cleaned: List[str] = []
    seen: Set[str] = set()
    for sp in train_splits:
        name = str(sp).strip()
        if not name or name in seen:
            continue
        if name not in ALLOWED_DISTILL_TRAIN_SPLITS:
            raise ValueError(
                f"Disallowed distillation training split '{name}'. "
                f"Only {sorted(ALLOWED_DISTILL_TRAIN_SPLITS)} are permitted."
            )
        seen.add(name)
        cleaned.append(name)

    if not cleaned:
        raise ValueError(
            "Distillation requires at least one training split from ['pv_train', 'field_train']."
        )
    return cleaned


def compute_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.5,
    temperature: float = 4.0,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes Knowledge Distillation loss:
      alpha * T^2 * KL(softmax(z_t / T) || softmax(z_s / T)) + (1 - alpha) * CE(z_s, y)
    Returns (total_loss, ce_loss, kl_loss).
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"KD alpha must be in [0, 1], got {alpha}")
    if temperature <= 0.0:
        raise ValueError(f"KD temperature must be > 0, got {temperature}")

    ce_loss = F.cross_entropy(student_logits, targets, label_smoothing=label_smoothing)
    if alpha == 0.0:
        zero_kl = torch.zeros_like(ce_loss)
        return ce_loss, ce_loss, zero_kl

    log_p_student = F.log_softmax(student_logits.float() / temperature, dim=-1)
    p_teacher = F.softmax(teacher_logits.detach().float() / temperature, dim=-1)
    kl_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (temperature ** 2)
    total_loss = alpha * kl_loss + (1.0 - alpha) * ce_loss
    return total_loss, ce_loss, kl_loss


def save_atomic_checkpoint(payload: Dict[str, Any], target_path: Path) -> None:
    """Atomically writes checkpoint to `<filename>.tmp` and replaces `target_path`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def normalize_teacher_weights(
    num_teachers: int,
    weights: Optional[Sequence[float]] = None,
) -> List[float]:
    """Validates and normalizes teacher ensemble weights to sum to 1.0."""
    if num_teachers <= 0:
        raise ValueError("At least one teacher must be provided.")
    if not weights:
        return [1.0 / num_teachers] * num_teachers
    if len(weights) != num_teachers:
        raise ValueError(
            f"Expected {num_teachers} teacher weights, got {len(weights)}."
        )
    parsed = [float(w) for w in weights]
    if any(w < 0.0 for w in parsed):
        raise ValueError(f"Teacher weights must be non-negative, got {parsed}")
    total = sum(parsed)
    if total <= 0.0:
        raise ValueError(f"Sum of teacher weights must be > 0, got {total}")
    return [w / total for w in parsed]


def _load_single_logit_source(
    path: Union[str, Path],
    manifest_row_indices: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """
    Loads cached teacher logits from `.npy`, `.npz`, or `.pt`/`.pth`.
    When `manifest_row_idx` / `row_indices` metadata is stored in `.npz` or `.pt` and
    `manifest_row_indices` is supplied, aligns rows to the target dataset order.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Cached teacher logits file not found: {p}")

    suffix = p.suffix.lower()
    row_keys: Optional[np.ndarray] = None

    if suffix == ".npy":
        arr = np.load(str(p), allow_pickle=False)
    elif suffix == ".npz":
        with np.load(str(p), allow_pickle=False) as data:
            if "logits" not in data:
                raise KeyError(f"Expected 'logits' array in {p}; found {list(data.keys())}")
            arr = data["logits"]
            if "manifest_row_idx" in data:
                row_keys = data["manifest_row_idx"]
            elif "row_indices" in data:
                row_keys = data["row_indices"]
    elif suffix in (".pt", ".pth"):
        obj = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(obj, torch.Tensor):
            arr = obj.numpy()
        elif isinstance(obj, dict) and "logits" in obj:
            raw_logits = obj["logits"]
            arr = raw_logits.numpy() if isinstance(raw_logits, torch.Tensor) else np.asarray(raw_logits)
            raw_keys = obj.get("manifest_row_idx")
            if raw_keys is None:
                raw_keys = obj.get("row_indices")
            if raw_keys is not None:
                row_keys = raw_keys.numpy() if isinstance(raw_keys, torch.Tensor) else np.asarray(raw_keys)
        else:
            raise ValueError(f"Unsupported .pt/.pth logit payload structure in {p}")
    else:
        raise ValueError(f"Unsupported cached logits extension '{suffix}' in {p}")

    tensor = torch.as_tensor(arr, dtype=torch.float32)
    if tensor.ndim != 2:
        raise ValueError(f"Expected 2D (N, C) logits in {p}, got shape {tuple(tensor.shape)}")

    if row_keys is not None and manifest_row_indices is not None:
        key_to_pos = {int(k): idx for idx, k in enumerate(row_keys.tolist())}
        aligned_positions: List[int] = []
        for m_idx in manifest_row_indices:
            pos = key_to_pos.get(int(m_idx))
            if pos is None:
                raise KeyError(
                    f"Manifest row {m_idx} missing from cached teacher logits {p}."
                )
            aligned_positions.append(pos)
        tensor = tensor[aligned_positions]
    elif manifest_row_indices is not None and tensor.size(0) != len(manifest_row_indices):
        raise ValueError(
            f"Cached logits row count ({tensor.size(0)}) does not match dataset size "
            f"({len(manifest_row_indices)}) for {p}."
        )

    return tensor


class CachedTeacherLogits:
    """Serves precomputed (optionally ensembled) teacher logits indexed by dataset sample index."""

    def __init__(self, logits: torch.Tensor) -> None:
        if logits.ndim != 2:
            raise ValueError(f"Expected 2D logits tensor, got shape {tuple(logits.shape)}")
        self.logits = logits.float().contiguous()

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[Union[str, Path]],
        weights: Optional[Sequence[float]] = None,
        manifest_row_indices: Optional[Sequence[int]] = None,
    ) -> "CachedTeacherLogits":
        norm_weights = normalize_teacher_weights(len(paths), weights)
        blended: Optional[torch.Tensor] = None
        for p, w in zip(paths, norm_weights):
            t = _load_single_logit_source(p, manifest_row_indices=manifest_row_indices)
            if blended is None:
                blended = w * t
            else:
                if t.shape != blended.shape:
                    raise ValueError(
                        f"Teacher logit shape mismatch: {tuple(t.shape)} vs {tuple(blended.shape)}"
                    )
                blended = blended + w * t
        assert blended is not None
        return cls(blended)

    def get_logits(
        self,
        images: torch.Tensor,
        row_idxs: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        del images
        idx_cpu = row_idxs.detach().to("cpu", dtype=torch.long)
        return self.logits.index_select(0, idx_cpu).to(device, non_blocking=True)


class LiveTeacherEnsemble:
    """Runs one or more frozen teacher checkpoints on the fly to produce ensemble logits."""

    def __init__(
        self,
        teachers: Sequence[nn.Module],
        weights: Optional[Sequence[float]] = None,
        teacher_img_sizes: Optional[Sequence[Optional[int]]] = None,
        teacher_norms: Optional[Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]] = None,
        student_mean: Tuple[float, float, float] = IMAGENET_MEAN,
        student_std: Tuple[float, float, float] = IMAGENET_STD,
        precision: str = "fp32",
    ) -> None:
        self.teachers = list(teachers)
        self.weights = normalize_teacher_weights(len(self.teachers), weights)
        self.teacher_img_sizes = list(teacher_img_sizes) if teacher_img_sizes else [None] * len(self.teachers)
        self.teacher_norms = list(teacher_norms) if teacher_norms else [(IMAGENET_MEAN, IMAGENET_STD)] * len(self.teachers)
        self.student_mean = student_mean
        self.student_std = student_std
        self.precision = precision

        for model in self.teachers:
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)

    @classmethod
    def from_checkpoints(
        cls,
        checkpoint_paths: Sequence[Union[str, Path]],
        weights: Optional[Sequence[float]] = None,
        device: Union[str, torch.device] = "cpu",
        student_mean: Tuple[float, float, float] = IMAGENET_MEAN,
        student_std: Tuple[float, float, float] = IMAGENET_STD,
        precision: str = "fp32",
    ) -> "LiveTeacherEnsemble":
        models_list: List[nn.Module] = []
        img_sizes: List[Optional[int]] = []
        norms: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = []

        for ckpt_path in checkpoint_paths:
            model, ckpt_cfg, arch, _, _ = load_checkpoint_model(
                checkpoint_path=ckpt_path,
                device=device,
            )
            t_size = ckpt_cfg.get("img_size") or ckpt_cfg.get("dataset", {}).get("img_size")
            img_sizes.append(int(t_size) if t_size is not None else None)
            norms.append(get_normalization_stats(arch))
            models_list.append(model)

        return cls(
            teachers=models_list,
            weights=weights,
            teacher_img_sizes=img_sizes,
            teacher_norms=norms,
            student_mean=student_mean,
            student_std=student_std,
            precision=precision,
        )

    @staticmethod
    def _adapt_batch(
        images: torch.Tensor,
        target_size: Optional[int],
        src_mean: Tuple[float, float, float],
        src_std: Tuple[float, float, float],
        dst_mean: Tuple[float, float, float],
        dst_std: Tuple[float, float, float],
    ) -> torch.Tensor:
        x = images
        if (src_mean, src_std) != (dst_mean, dst_std):
            s_mean = torch.tensor(src_mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            s_std = torch.tensor(src_std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            d_mean = torch.tensor(dst_mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            d_std = torch.tensor(dst_std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            x = (x * s_std + s_mean - d_mean) / d_std
        if target_size is not None and (x.shape[-2] != target_size or x.shape[-1] != target_size):
            x = F.interpolate(x, size=(target_size, target_size), mode="bilinear", align_corners=False)
        return x

    @torch.no_grad()
    def get_logits(
        self,
        images: torch.Tensor,
        row_idxs: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        del row_idxs
        use_cuda = device.type == "cuda"
        use_amp = self.precision in ("fp16", "bf16") and use_cuda
        amp_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16

        ensemble_logits: Optional[torch.Tensor] = None
        for model, weight, t_size, (t_mean, t_std) in zip(
            self.teachers, self.weights, self.teacher_img_sizes, self.teacher_norms
        ):
            batch_in = self._adapt_batch(
                images,
                target_size=t_size,
                src_mean=self.student_mean,
                src_std=self.student_std,
                dst_mean=t_mean,
                dst_std=t_std,
            )
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(batch_in).float()
            ensemble_logits = weight * logits if ensemble_logits is None else (ensemble_logits + weight * logits)

        assert ensemble_logits is not None
        return ensemble_logits


def distill_one_epoch(
    student: nn.Module,
    teacher_provider: Union[CachedTeacherLogits, LiveTeacherEnsemble],
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    alpha: float = 0.5,
    temperature: float = 4.0,
    label_smoothing: float = 0.0,
    grad_clip: float = 1.0,
    precision: str = "fp32",
    channels_last: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
    model_ema: Optional[ModelEMA] = None,
    is_field_flags: Optional[Sequence[bool]] = None,
    smoke: bool = False,
) -> Tuple[float, float, float, float, int]:
    """Runs one epoch of KD student training and returns (loss, ce_loss, kl_loss, acc, distinct_field)."""
    student.train()
    use_cuda = device.type == "cuda"

    total_loss = 0.0
    total_ce = 0.0
    total_kl = 0.0
    total_correct = 0
    total_samples = 0
    distinct_field_indices: Set[int] = set()

    for batch_idx, (images, targets, row_idxs) in enumerate(dataloader):
        if smoke and batch_idx >= 20:
            break

        if is_field_flags is not None:
            for r_idx in row_idxs.cpu().tolist():
                if r_idx < len(is_field_flags) and is_field_flags[r_idx]:
                    distinct_field_indices.add(r_idx)

        if images.dim() == 4 and use_cuda and channels_last:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        teacher_logits = teacher_provider.get_logits(images, row_idxs, device)

        optimizer.zero_grad(set_to_none=True)

        if precision == "fp16":
            with torch.autocast(device_type="cuda" if use_cuda else "cpu", dtype=torch.float16, enabled=use_cuda):
                student_logits = student(images)
                loss, ce_loss, kl_loss = compute_kd_loss(
                    student_logits=student_logits,
                    teacher_logits=teacher_logits,
                    targets=targets,
                    alpha=alpha,
                    temperature=temperature,
                    label_smoothing=label_smoothing,
                )
        elif precision == "bf16":
            with torch.autocast(device_type="cuda" if use_cuda else "cpu", dtype=torch.bfloat16, enabled=use_cuda):
                student_logits = student(images)
                loss, ce_loss, kl_loss = compute_kd_loss(
                    student_logits=student_logits,
                    teacher_logits=teacher_logits,
                    targets=targets,
                    alpha=alpha,
                    temperature=temperature,
                    label_smoothing=label_smoothing,
                )
        else:
            student_logits = student(images)
            loss, ce_loss, kl_loss = compute_kd_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                targets=targets,
                alpha=alpha,
                temperature=temperature,
                label_smoothing=label_smoothing,
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=grad_clip)
            optimizer.step()

        if model_ema is not None:
            model_ema.update(student)

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        total_ce += float(ce_loss.item()) * bs
        total_kl += float(kl_loss.item()) * bs
        total_correct += int((student_logits.argmax(dim=-1) == targets).sum().item())
        total_samples += bs

    if total_samples == 0:
        return 0.0, 0.0, 0.0, 0.0, len(distinct_field_indices)

    return (
        total_loss / total_samples,
        total_ce / total_samples,
        total_kl / total_samples,
        total_correct / total_samples,
        len(distinct_field_indices),
    )


def _flatten_multi_arg(values: Sequence[Union[str, List[str]]]) -> List[str]:
    out: List[str] = []
    for item in values:
        if isinstance(item, list):
            out.extend(str(sub).strip() for sub in item if str(sub).strip())
        elif str(item).strip():
            out.append(str(item).strip())
    return out


def _parse_weights(raw_weights: Optional[str], cfg_weights: Optional[Sequence[float]]) -> Optional[List[float]]:
    if raw_weights:
        return [float(x.strip()) for x in raw_weights.split(",") if x.strip()]
    if cfg_weights:
        return [float(x) for x in cfg_weights]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline Knowledge Distillation for AgriScan Student Models."
    )
    parser.add_argument("--exp", type=str, default=None, help="Experiment YAML config path")
    parser.add_argument("--set", action="append", nargs="+", default=[], help="Dot-notation config overrides")
    parser.add_argument("--resume", type=str, default=None, help="Path to last.pth or run directory to resume")
    parser.add_argument("--smoke", action="store_true", help="Run 20 batches/epoch for 2 epochs")
    parser.add_argument("--teacher-logits", action="append", nargs="+", default=[], help="Cached teacher logit file(s)")
    parser.add_argument("--teacher-ckpt", action="append", nargs="+", default=[], help="Live teacher checkpoint(s)")
    parser.add_argument("--teacher-weights", type=str, default=None, help="Comma-separated teacher weights")
    parser.add_argument("--alpha", type=float, default=None, help="KD weight in [0, 1] (default: 0.5)")
    parser.add_argument("--temperature", type=float, default=None, help="KD temperature > 0 (default: 4.0)")
    parser.add_argument("--student-arch", type=str, default=None, help="Student architecture (default: efficientnet_v2_s)")
    parser.add_argument("--img-size", type=int, default=None, help="Student input resolution (e.g. 224 or 288)")

    args = parser.parse_args()
    dot_overrides = _flatten_multi_arg(args.set)

    resume_path: Optional[Path] = None
    if args.resume:
        res = Path(args.resume).resolve()
        res_file = res / "last.pth" if res.is_dir() else res
        if not res_file.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {res_file}")
        resume_path = res_file

    if args.exp:
        config = load_inherited_config(args.exp)
    elif resume_path:
        parent_cfg = resume_path.parent / "config.yaml"
        if parent_cfg.exists():
            config = load_inherited_config(parent_cfg)
        else:
            ckpt_peek = torch.load(resume_path, map_location="cpu", weights_only=False)
            config = ckpt_peek.get("full_config") or ckpt_peek.get("config", {})
    else:
        default_base = Path("ml/configs/experiment/base.yaml")
        config = load_inherited_config(default_base) if default_base.exists() else {}

    if dot_overrides:
        config = apply_dot_overrides(config, dot_overrides)

    model_cfg = config.setdefault("model", {})
    if args.student_arch:
        model_cfg["architecture"] = args.student_arch
    elif "architecture" not in model_cfg:
        model_cfg["architecture"] = "efficientnet_v2_s"

    architecture = str(model_cfg["architecture"]).lower().strip()
    if args.img_size is not None:
        config["img_size"] = int(args.img_size)
        config.setdefault("dataset", {})["img_size"] = int(args.img_size)

    dataset_cfg = config.setdefault("dataset", {})
    training_cfg = config.setdefault("training", {})
    distill_cfg = config.setdefault("distill", {})

    train_splits = validate_distill_splits(
        dataset_cfg.get("train_splits") or config.get("train_splits") or ["pv_train", "field_train"]
    )
    val_splits = list(dataset_cfg.get("val_splits") or config.get("val_splits") or ["field_val", "pv_val"])

    alpha = float(args.alpha if args.alpha is not None else distill_cfg.get("alpha", 0.5))
    temperature = float(args.temperature if args.temperature is not None else distill_cfg.get("temperature", 4.0))
    distill_cfg["alpha"] = alpha
    distill_cfg["temperature"] = temperature

    seed = int(config.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_channels_last = resolve_channels_last(training_cfg.get("channels_last", "auto"), architecture)
    precision = resolve_precision(training_cfg.get("precision", "auto"), use_cuda)
    training_cfg["precision"] = precision
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    class_to_idx = load_unified_class_to_idx(
        config.get("unified_classes", "ml/configs/labels/unified_classes.yaml")
    )
    num_classes = len(class_to_idx)
    train_transform, eval_transform = build_transforms(config)

    manifest_csv = config.get("manifest_path", "data/manifest_v2.csv")
    source_roots = config.get("sources", {})
    use_cache = config.get("use_cache", True)
    split_column = dataset_cfg.get("split_column", "split")
    source_filter = dataset_cfg.get("source_filter")
    exclude_sources = dataset_cfg.get("exclude_sources") or []

    train_dataset = ManifestDataset(
        manifest_path=manifest_csv,
        splits=train_splits,
        transform=train_transform,
        class_to_idx=class_to_idx,
        source_roots=source_roots,
        use_cache=use_cache,
        filter_unmapped=True,
        split_column=split_column,
        source_filter=source_filter,
        exclude_sources=exclude_sources,
    )

    is_windows = (sys.platform == "win32") or (os.name == "nt")
    configured_workers = config.get("dataloader", {}).get("num_workers")
    num_workers = (0 if is_windows else 6) if configured_workers is None else int(configured_workers)
    persistent_workers = num_workers > 0
    prefetch_factor = 4 if persistent_workers else None
    batch_size = int(training_cfg.get("batch_size", 32))

    train_sampler = build_weighted_sampler(train_dataset, config=config)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )

    val_loaders: Dict[str, torch.utils.data.DataLoader] = {}
    for v_split in val_splits:
        v_ds = ManifestDataset(
            manifest_path=manifest_csv,
            splits=[v_split],
            transform=eval_transform,
            class_to_idx=class_to_idx,
            source_roots=source_roots,
            use_cache=use_cache,
            filter_unmapped=True,
            split_column=split_column,
            source_filter=source_filter,
            exclude_sources=exclude_sources,
        )
        val_loaders[v_split] = torch.utils.data.DataLoader(
            v_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_cuda,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )

    teacher_logit_paths = _flatten_multi_arg(args.teacher_logits) or list(
        distill_cfg.get("teacher_logits") or []
    )
    teacher_ckpt_paths = _flatten_multi_arg(args.teacher_ckpt) or list(
        distill_cfg.get("teacher_checkpoints") or []
    )
    teacher_weights = _parse_weights(args.teacher_weights, distill_cfg.get("teacher_weights"))

    student_mean, student_std = get_normalization_stats(architecture)
    teacher_provider: Union[CachedTeacherLogits, LiveTeacherEnsemble]
    if teacher_logit_paths:
        manifest_rows = [int(s["manifest_row_idx"]) for s in train_dataset.samples]
        teacher_provider = CachedTeacherLogits.from_paths(
            paths=teacher_logit_paths,
            weights=teacher_weights,
            manifest_row_indices=manifest_rows,
        )
        logger.info("Loaded cached teacher logits from %d source(s).", len(teacher_logit_paths))
    elif teacher_ckpt_paths:
        teacher_provider = LiveTeacherEnsemble.from_checkpoints(
            checkpoint_paths=teacher_ckpt_paths,
            weights=teacher_weights,
            device=device,
            student_mean=student_mean,
            student_std=student_std,
            precision=precision,
        )
        logger.info("Loaded %d live teacher checkpoint(s).", len(teacher_ckpt_paths))
    else:
        raise ValueError(
            "Provide cached teacher logits (--teacher-logits / distill.teacher_logits) "
            "or live teacher checkpoints (--teacher-ckpt / distill.teacher_checkpoints)."
        )

    student = build_any_model(config, num_classes=num_classes)
    if use_cuda and use_channels_last:
        student = student.to(memory_format=torch.channels_last)
    student = student.to(device)

    base_lr = float(training_cfg.get("learning_rate", 1e-4))
    weight_decay = float(training_cfg.get("weight_decay", 1e-4))
    label_smoothing = float(training_cfg.get("label_smoothing", 0.0))
    total_epochs = 2 if args.smoke else int(training_cfg.get("epochs", 25))
    warmup_epochs = 1 if args.smoke else int(training_cfg.get("warmup_epochs", 2))
    min_lr = float(training_cfg.get("min_lr", 1e-6))
    grad_clip = float(training_cfg.get("gradient_clip", 1.0))

    val_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(student.parameters(), lr=base_lr, weight_decay=weight_decay)
    scheduler = build_cosine_warmup_scheduler(
        optimizer=optimizer,
        epochs=total_epochs,
        warmup_epochs=warmup_epochs,
        base_lr=base_lr,
        min_lr=min_lr,
    )
    scaler = torch.amp.GradScaler("cuda") if (precision == "fp16" and use_cuda) else None

    raw_ema_cfg = config.get("ema", {})
    if isinstance(raw_ema_cfg, bool):
        ema_enabled = raw_ema_cfg
        ema_decay = 0.999
    else:
        ema_cfg = raw_ema_cfg or {}
        ema_enabled = bool(ema_cfg.get("enabled", True))
        ema_decay = float(ema_cfg.get("decay", 0.999))
    model_ema: Optional[ModelEMA] = ModelEMA(student, decay=ema_decay) if ema_enabled else None

    start_epoch = 0
    resumed_from_epoch: Optional[int] = None
    best_metric = -float("inf")
    best_epoch = 0
    best_snapshot: Dict[str, Any] = {}

    if resume_path:
        run_dir = resume_path.parent
        exp_name = config.get("exp_name") or run_dir.parent.name
        ckpt_full = torch.load(resume_path, map_location=device, weights_only=False)
        resumed_from_epoch = int(ckpt_full.get("epoch", 0))
        start_epoch = resumed_from_epoch + 1
        student.load_state_dict(ckpt_full["model_state_dict"])
        if model_ema is not None:
            ema_sd = ckpt_full.get("ema_state_dict")
            model_ema.load_state_dict(ema_sd if ema_sd is not None else student.state_dict())
        restore_optimizer_and_scheduler(optimizer, scheduler, ckpt_full)
        if scaler is not None and ckpt_full.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt_full["scaler_state_dict"])
        best_metric = float(ckpt_full.get("best_metric", -float("inf")))
        best_epoch = int(ckpt_full.get("best_epoch", 0))
        if (run_dir / "metrics.json").exists():
            try:
                with open(run_dir / "metrics.json", "r", encoding="utf-8") as f:
                    best_snapshot = json.load(f).get("best_epoch_metrics", {})
            except Exception:
                pass
        if ckpt_full.get("torch_rng") is not None:
            torch.set_rng_state(ckpt_full["torch_rng"].cpu().to(torch.uint8))
        if use_cuda and ckpt_full.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ckpt_full["cuda_rng"].cpu().to(torch.uint8))
        if ckpt_full.get("numpy_rng") is not None:
            np.random.set_state(ckpt_full["numpy_rng"])
        if ckpt_full.get("python_rng") is not None:
            random.setstate(ckpt_full["python_rng"])
        logger.info("Resumed KD run from %s (epoch %d)", resume_path, start_epoch)
    else:
        exp_name = config.get("exp_name") or Path(args.exp or "t2_kd_distill").stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path("runs") / f"{exp_name}_{architecture}" / timestamp
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Initialized KD run directory: %s", run_dir.resolve())

    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    git_hash = get_git_commit()
    with open(run_dir / "git_commit.txt", "w", encoding="utf-8") as f:
        f.write(git_hash + "\n")

    log_csv_path = run_dir / "log.csv"
    if not log_csv_path.exists():
        headers = ["epoch", "lr", "train_loss", "train_ce", "train_kl", "train_acc", "distinct_field_images"]
        for v_split in val_splits:
            headers.extend([f"{v_split}_loss", f"{v_split}_acc", f"{v_split}_macro_f1"])
        headers.append("epoch_time_sec")
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(headers)

    selection_metric = config.get("selection", {}).get("metric", "field_val_macro_f1")
    early_stop_cfg = config.get("early_stopping", {})
    early_stop_enabled = bool(early_stop_cfg.get("enabled", True))
    patience = int(early_stop_cfg.get("patience", 7))
    patience_counter = 0

    img_size_val = int(config.get("img_size") or dataset_cfg.get("img_size", 224))
    ckpt_config = {
        "model": {
            "architecture": architecture,
            "pretrained": False,
            "dropout": float(model_cfg.get("dropout", 0.2)),
            "freeze_backbone": bool(model_cfg.get("freeze_backbone", False)),
        },
        "dataset": {"img_size": img_size_val},
    }

    run_start_time = time.time()
    last_trained_epoch = start_epoch

    for epoch in range(start_epoch, total_epochs):
        last_trained_epoch = epoch + 1
        epoch_t0 = time.time()
        current_lr = scheduler.get_last_lr()[0]

        train_loss, train_ce, train_kl, train_acc, num_distinct_field = distill_one_epoch(
            student=student,
            teacher_provider=teacher_provider,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            alpha=alpha,
            temperature=temperature,
            label_smoothing=label_smoothing,
            grad_clip=grad_clip,
            precision=precision,
            channels_last=use_channels_last,
            scaler=scaler,
            model_ema=model_ema,
            is_field_flags=train_dataset.is_field,
            smoke=args.smoke,
        )
        scheduler.step()

        eval_model = model_ema.module if model_ema is not None else student
        epoch_metrics: Dict[str, float] = {}
        for v_split, v_loader in val_loaders.items():
            v_loss, v_acc, v_f1, _ = evaluate_split(
                model=eval_model,
                dataloader=v_loader,
                criterion=val_criterion,
                device=device,
                use_cuda=use_cuda,
                channels_last=use_channels_last,
                smoke=args.smoke,
                precision=precision,
            )
            epoch_metrics[f"{v_split}_loss"] = v_loss
            epoch_metrics[f"{v_split}_acc"] = v_acc
            epoch_metrics[f"{v_split}_macro_f1"] = v_f1

        epoch_elapsed = round(time.time() - epoch_t0, 2)
        logger.info(
            "Epoch [%d/%d] LR=%.2e | Loss=%.4f (CE=%.4f, KL=%.4f) Acc=%.4f | field_val_F1=%.4f | %.1fs",
            epoch + 1,
            total_epochs,
            current_lr,
            train_loss,
            train_ce,
            train_kl,
            train_acc,
            epoch_metrics.get(selection_metric, 0.0),
            epoch_elapsed,
        )

        csv_row = [
            epoch + 1,
            f"{current_lr:.6e}",
            f"{train_loss:.4f}",
            f"{train_ce:.4f}",
            f"{train_kl:.4f}",
            f"{train_acc:.4f}",
            num_distinct_field,
        ]
        for v_split in val_splits:
            csv_row.extend([
                f"{epoch_metrics.get(f'{v_split}_loss', 0.0):.4f}",
                f"{epoch_metrics.get(f'{v_split}_acc', 0.0):.4f}",
                f"{epoch_metrics.get(f'{v_split}_macro_f1', 0.0):.4f}",
            ])
        csv_row.append(epoch_elapsed)
        with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(csv_row)

        last_ckpt = {
            "model_state_dict": student.state_dict(),
            "state_dict": student.state_dict(),
            "ema_state_dict": model_ema.state_dict() if model_ema is not None else None,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "architecture": architecture,
            "mode": None,
            "class_to_idx": class_to_idx,
            "config": ckpt_config,
            "full_config": config,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if use_cuda else None,
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }
        save_atomic_checkpoint(last_ckpt, run_dir / "last.pth")

        current_selection_metric = epoch_metrics.get(selection_metric)
        if current_selection_metric is None:
            candidates = [v for k, v in epoch_metrics.items() if "macro_f1" in k] or list(epoch_metrics.values())
            current_selection_metric = candidates[0] if candidates else train_acc

        if current_selection_metric > best_metric:
            best_metric = current_selection_metric
            best_epoch = epoch + 1
            best_snapshot = dict(epoch_metrics)
            best_snapshot.update({
                "train_loss": train_loss,
                "train_ce": train_ce,
                "train_kl": train_kl,
                "train_acc": train_acc,
            })
            patience_counter = 0

            best_weights = model_ema.state_dict() if model_ema is not None else student.state_dict()
            best_payload = {
                "model_state_dict": best_weights,
                "state_dict": best_weights,
                "model_state": best_weights,
                "architecture": architecture,
                "mode": None,
                "class_to_idx": class_to_idx,
                "config": ckpt_config,
            }
            save_atomic_checkpoint(best_payload, run_dir / "best.pth")
            logger.info(">>> Best student saved at epoch %d (%s=%.4f)", best_epoch, selection_metric, best_metric)
        else:
            patience_counter += 1
            if early_stop_enabled and patience_counter >= patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", patience)
                break

    total_time = round(time.time() - run_start_time, 2)
    final_metrics = {
        "experiment_name": exp_name,
        "architecture": architecture,
        "precision": precision,
        "distill": {"alpha": alpha, "temperature": temperature},
        "selection_metric": selection_metric,
        "best_epoch": best_epoch,
        "best_metric_value": best_metric,
        "best_epoch_metrics": best_snapshot,
        "total_epochs_trained": last_trained_epoch,
        "total_training_time_sec": total_time,
        "smoke": args.smoke,
        "git_commit": git_hash,
    }
    if resumed_from_epoch is not None:
        final_metrics["resumed_from_epoch"] = resumed_from_epoch

    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)


if __name__ == "__main__":
    main()
