"""
Pure-NumPy ViM + ReAct-Energy OOD scoring helpers for runtime serving and offline sidecar calibration.
"""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def compute_energy_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Computes Helmholtz ID energy T * logsumexp(logits / T) (higher = more ID)."""
    t_val = max(1e-5, float(temperature))
    scaled = np.asarray(logits, dtype=np.float64) / t_val
    max_z = np.max(scaled, axis=-1, keepdims=True)
    lse = max_z + np.log(np.sum(np.exp(scaled - max_z), axis=-1, keepdims=True))
    return (t_val * lse[..., 0]).astype(np.float64)


def compute_vim_scores(
    features: np.ndarray,
    logits: np.ndarray,
    vim_params: Mapping[str, Any],
) -> np.ndarray:
    """Computes ViM ID score = 1 - P(virtual_logit) in [0, 1] (higher = ID)."""
    u = np.asarray(vim_params["u"], dtype=np.float64)
    v_null = np.asarray(vim_params["v_null"], dtype=np.float64)
    alpha = float(vim_params["alpha"])

    centered = np.asarray(features, dtype=np.float64) - u[None, :]
    res_norm = np.linalg.norm(centered @ v_null, axis=1)
    v_logit = alpha * res_norm
    z = np.asarray(logits, dtype=np.float64)
    aug_logits = np.concatenate([z, v_logit[:, None]], axis=1)
    aug_probs = _stable_softmax(aug_logits)
    return (1.0 - aug_probs[:, -1]).astype(np.float64)


def compute_react_logits(
    features: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    clip_threshold: float,
) -> np.ndarray:
    """Applies upper activation clipping min(h, c) (ReAct) before the linear head."""
    clipped = np.minimum(np.asarray(features, dtype=np.float32), np.float32(clip_threshold))
    return (clipped @ np.asarray(weight, dtype=np.float32).T + np.asarray(bias, dtype=np.float32)).astype(
        np.float64
    )


def load_vim_react_sidecar(sidecar_path: Path) -> Dict[str, Any]:
    """Loads a ViM+ReAct .npz sidecar without pickle and parses per-model parameters."""
    required_global = (
        "model_names",
        "weights",
        "temperature",
        "vim_val_mean",
        "vim_val_std",
        "react_energy_val_mean",
        "react_energy_val_std",
        "fused_threshold",
    )
    with np.load(str(sidecar_path), allow_pickle=False) as data:
        for key in required_global:
            if key not in data.files:
                raise ValueError(f"Missing required sidecar key '{key}' in {sidecar_path}")

        model_names = [str(x) for x in data["model_names"].tolist()]
        weights = np.asarray(data["weights"], dtype=np.float64)
        temperature = float(np.asarray(data["temperature"]).item())
        vim_mean = float(np.asarray(data["vim_val_mean"]).item())
        vim_std = max(1e-8, float(np.asarray(data["vim_val_std"]).item()))
        react_mean = float(np.asarray(data["react_energy_val_mean"]).item())
        react_std = max(1e-8, float(np.asarray(data["react_energy_val_std"]).item()))
        fused_threshold = float(np.asarray(data["fused_threshold"]).item())

        members: List[Dict[str, Any]] = []
        for idx, arch in enumerate(model_names):
            member_keys = (
                f"m{idx}_u",
                f"m{idx}_v_null",
                f"m{idx}_alpha",
                f"m{idx}_head_w",
                f"m{idx}_head_b",
                f"m{idx}_react_clip",
            )
            for mkey in member_keys:
                if mkey not in data.files:
                    raise ValueError(f"Missing required sidecar key '{mkey}' in {sidecar_path}")

            members.append({
                "architecture": arch,
                "u": np.asarray(data[f"m{idx}_u"], dtype=np.float64),
                "v_null": np.asarray(data[f"m{idx}_v_null"], dtype=np.float64),
                "alpha": float(np.asarray(data[f"m{idx}_alpha"]).item()),
                "head_w": np.asarray(data[f"m{idx}_head_w"], dtype=np.float32),
                "head_b": np.asarray(data[f"m{idx}_head_b"], dtype=np.float32),
                "react_clip": float(np.asarray(data[f"m{idx}_react_clip"]).item()),
            })

    return {
        "model_names": model_names,
        "weights": weights,
        "temperature": temperature,
        "vim_val_mean": vim_mean,
        "vim_val_std": vim_std,
        "react_energy_val_mean": react_mean,
        "react_energy_val_std": react_std,
        "fused_threshold": fused_threshold,
        "members": members,
    }


def score_vim_react_batch(
    features_list: Sequence[np.ndarray],
    logits_list: Sequence[np.ndarray],
    sidecar: Mapping[str, Any],
    weights: Optional[Sequence[float]] = None,
    temperature: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Computes ViM, ReAct-Energy, and fused z(ViM) + z(ReAct-Energy) ID scores
    (higher = more likely in-distribution) for a batch of aligned ensemble outputs.
    """
    members = sidecar["members"]
    if len(features_list) != len(members) or len(logits_list) != len(members):
        raise ValueError(
            f"Expected {len(members)} member feature/logit arrays, got "
            f"{len(features_list)} and {len(logits_list)}."
        )

    w_raw = np.asarray(
        list(weights) if weights is not None else list(sidecar["weights"]),
        dtype=np.float64,
    )
    w_norm = w_raw / np.sum(w_raw)
    t_use = float(temperature if temperature is not None else sidecar["temperature"])

    vim_ens: Optional[np.ndarray] = None
    react_logits_ens: Optional[np.ndarray] = None

    for weight, feat, logit, m_params in zip(w_norm, features_list, logits_list, members):
        vim_m = compute_vim_scores(feat, logit, m_params)
        react_z = compute_react_logits(
            feat,
            m_params["head_w"],
            m_params["head_b"],
            m_params["react_clip"],
        )
        v_term = float(weight) * vim_m
        r_term = float(weight) * react_z
        vim_ens = v_term if vim_ens is None else vim_ens + v_term
        react_logits_ens = r_term if react_logits_ens is None else react_logits_ens + r_term

    assert vim_ens is not None and react_logits_ens is not None
    react_energy_ens = compute_energy_from_logits(react_logits_ens, temperature=t_use)

    z_vim = (vim_ens - float(sidecar["vim_val_mean"])) / max(1e-8, float(sidecar["vim_val_std"]))
    z_react = (react_energy_ens - float(sidecar["react_energy_val_mean"])) / max(
        1e-8, float(sidecar["react_energy_val_std"])
    )
    return {
        "vim": vim_ens,
        "react_energy": react_energy_ens,
        "z_vim": z_vim,
        "z_react": z_react,
        "fused_score": z_vim + z_react,
    }
