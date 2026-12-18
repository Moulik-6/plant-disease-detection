from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
CLIP_MEAN: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
BIOCLIP2_HUB_ID = "hf-hub:imageomics/bioclip-2"


def get_normalization_stats(
    architecture: str,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Returns (mean, std) normalization statistics appropriate for the architecture."""
    if str(architecture or "").lower().strip().startswith("bioclip"):
        return CLIP_MEAN, CLIP_STD
    return IMAGENET_MEAN, IMAGENET_STD


def _resolve_img_size(config: Dict[str, Any]) -> Optional[int]:
    """Resolves integer input image size from model, top-level, or dataset config."""
    model_cfg = config.get("model", {}) if isinstance(config, dict) else {}
    dataset_cfg = config.get("dataset", {}) if isinstance(config, dict) else {}
    raw = (
        model_cfg.get("img_size")
        or (config.get("img_size") if isinstance(config, dict) else None)
        or (dataset_cfg.get("img_size") if isinstance(dataset_cfg, dict) else None)
    )
    return int(raw) if raw is not None else None


class BioCLIP2Classifier(nn.Module):
    """OpenCLIP visual encoder wrapper with a linear or MLP classification head."""

    def __init__(
        self,
        visual: nn.Module,
        in_features: int,
        num_classes: int,
        dropout: float = 0.2,
        freeze_backbone: bool = False,
        head_type: str = "linear",
        head_hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.visual = visual
        self.freeze_backbone = bool(freeze_backbone)
        self.clip_mean = CLIP_MEAN
        self.clip_std = CLIP_STD

        head_mode = str(head_type or "linear").lower().strip()
        if head_mode == "mlp" or head_hidden_dim is not None:
            hidden_dim = int(head_hidden_dim or max(256, in_features // 2))
            layers = [
                nn.LayerNorm(in_features),
                nn.Linear(in_features, hidden_dim),
                nn.GELU(),
            ]
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            layers.append(nn.Linear(hidden_dim, num_classes))
            self.head: nn.Module = nn.Sequential(*layers)
        elif dropout > 0:
            self.head = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            self.head = nn.Linear(in_features, num_classes)

        if self.freeze_backbone:
            for param in self.visual.parameters():
                param.requires_grad = False
            self.visual.eval()

    def get_classifier(self) -> nn.Module:
        return self.head

    def train(self, mode: bool = True) -> "BioCLIP2Classifier":
        super().train(mode)
        if self.freeze_backbone:
            self.visual.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.visual(x)
        else:
            features = self.visual(x)
        return self.head(features)


def _infer_visual_output_dim(visual: nn.Module, img_size: int = 224) -> int:
    """Determines the embedding dimension produced by an open_clip visual encoder."""
    out_dim = getattr(visual, "output_dim", None)
    if isinstance(out_dim, int) and out_dim > 0:
        return out_dim
    proj = getattr(visual, "proj", None)
    if isinstance(proj, torch.Tensor) and proj.ndim == 2:
        return int(proj.shape[1])
    with torch.no_grad():
        dummy = torch.zeros(1, 3, img_size, img_size)
        out = visual(dummy)
    return int(out.shape[-1])


def _build_bioclip2_model(
    model_cfg: Dict[str, Any],
    num_classes: int,
    pretrained: bool,
    dropout: float,
    freeze_backbone: bool,
    img_size: Optional[int],
) -> BioCLIP2Classifier:
    """Instantiates BioCLIP2Classifier via open_clip_torch."""
    try:
        import open_clip
    except ImportError as exc:
        raise ImportError(
            "Architecture 'bioclip2_vit_l14' requires 'open_clip_torch'. "
            "Install it with `pip install open_clip_torch`."
        ) from exc

    clip_model_name = str(model_cfg.get("clip_model_name") or BIOCLIP2_HUB_ID)
    if pretrained:
        clip_model = open_clip.create_model(clip_model_name)
    else:
        try:
            clip_model = open_clip.create_model(clip_model_name, pretrained=None)
        except TypeError:
            clip_model = open_clip.create_model(clip_model_name)

    visual = clip_model.visual
    in_features = _infer_visual_output_dim(visual, img_size=img_size or 224)
    return BioCLIP2Classifier(
        visual=visual,
        in_features=in_features,
        num_classes=num_classes,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
        head_type=str(model_cfg.get("head_type", "linear")),
        head_hidden_dim=model_cfg.get("head_hidden_dim"),
    )


def _create_timm_model(
    timm_module: Any,
    architecture: str,
    pretrained: bool,
    num_classes: int,
    dropout: float,
    img_size: Optional[int],
) -> nn.Module:
    """Calls timm.create_model, forwarding img_size and dynamic_img_size=True when accepted."""
    base_kwargs: Dict[str, Any] = {
        "pretrained": pretrained,
        "num_classes": num_classes,
        "drop_rate": dropout,
    }
    candidate_extras: List[Dict[str, Any]] = []
    if img_size is not None:
        candidate_extras.append({"img_size": img_size, "dynamic_img_size": True})
        candidate_extras.append({"img_size": img_size})
    else:
        candidate_extras.append({"dynamic_img_size": True})
    candidate_extras.append({})

    last_type_error: Optional[TypeError] = None
    for extra in candidate_extras:
        try:
            return timm_module.create_model(architecture, **base_kwargs, **extra)
        except TypeError as exc:
            msg = str(exc)
            if (
                "dynamic_img_size" in msg
                or "img_size" in msg
                or "unexpected keyword" in msg
            ):
                last_type_error = exc
                continue
            raise

    assert last_type_error is not None
    raise last_type_error


def build_model(
    config: dict,
    num_classes: int,
    pretrained: Optional[bool] = None
) -> nn.Module:
    """
    Model factory to instantiate classification backbones:
    - resnet50 (torchvision)
    - efficientnet_v2_s / efficientnet_v2_m / efficientnet_v2_l (torchvision)
    - vit_b_16 (torchvision)
    - bioclip2_vit_l14 (open_clip hf-hub:imageomics/bioclip-2)
    - Any model supported by timm if timm is installed.

    Allows replacing the final classification head and freezing backbones.
    """
    model_cfg = config.get("model", {})
    architecture = str(model_cfg.get("architecture", "resnet50")).lower().strip()

    if pretrained is None:
        pretrained = model_cfg.get("pretrained", True)

    dropout = model_cfg.get("dropout", 0.2)
    freeze_backbone = model_cfg.get("freeze_backbone", False)
    img_size = _resolve_img_size(config)

    # 1. ResNet family (e.g. resnet50, resnet18, resnet34, resnet101)
    if architecture.startswith("resnet"):
        weights = "DEFAULT" if pretrained else None
        if hasattr(models, architecture):
            model = getattr(models, architecture)(weights=weights)
        else:
            raise ValueError(f"Unknown torchvision ResNet variant: {architecture}")

        in_features = model.fc.in_features
        if dropout > 0:
            model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes)
            )
        else:
            model.fc = nn.Linear(in_features, num_classes)

        if freeze_backbone:
            for name, param in model.named_parameters():
                if not name.startswith("fc"):
                    param.requires_grad = False

        return model

    # 2. EfficientNetV2 family (e.g. efficientnet_v2_s, efficientnet_v2_m, efficientnet_v2_l)
    elif architecture.startswith("efficientnet"):
        weights = "DEFAULT" if pretrained else None
        if hasattr(models, architecture):
            model = getattr(models, architecture)(weights=weights)
        else:
            raise ValueError(f"Unknown torchvision EfficientNet variant: {architecture}")

        # In torchvision efficientnet_v2, classifier is Sequential(Dropout, Linear)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

        if freeze_backbone:
            for name, param in model.named_parameters():
                if not name.startswith("classifier"):
                    param.requires_grad = False

        return model

    # 3. Vision Transformer family (e.g. vit_b_16, vit_b_32, vit_l_16)
    elif architecture.startswith("vit"):
        weights = "DEFAULT" if pretrained else None
        if hasattr(models, architecture):
            model = getattr(models, architecture)(weights=weights)
            in_features = model.heads.head.in_features
            if dropout > 0:
                model.heads = nn.Sequential(
                    nn.Dropout(p=dropout),
                    nn.Linear(in_features, num_classes)
                )
            else:
                model.heads.head = nn.Linear(in_features, num_classes)

            if freeze_backbone:
                for name, param in model.named_parameters():
                    if not name.startswith("heads"):
                        param.requires_grad = False

            return model
        # If not directly on torchvision, fallback to timm check below

    # 3b. BioCLIP 2 (open_clip visual encoder + linear/MLP head)
    elif architecture.startswith("bioclip"):
        return _build_bioclip2_model(
            model_cfg=model_cfg,
            num_classes=num_classes,
            pretrained=bool(pretrained),
            dropout=float(dropout),
            freeze_backbone=bool(freeze_backbone),
            img_size=img_size,
        )

    # 4. Fallback: timm (PyTorch Image Models)
    try:
        import timm
        model = _create_timm_model(
            timm_module=timm,
            architecture=architecture,
            pretrained=bool(pretrained),
            num_classes=num_classes,
            dropout=float(dropout),
            img_size=img_size,
        )
        if freeze_backbone:
            # freeze all except classifier head
            for param in model.parameters():
                param.requires_grad = False
            for param in model.get_classifier().parameters():
                param.requires_grad = True
        return model
    except ImportError:
        pass
    except Exception as e:
        raise ValueError(
            f"Failed to create model '{architecture}' via timm: {e}"
        )

    raise ValueError(
        f"Unsupported architecture '{architecture}'. "
        f"Supported standard architectures: resnet50, efficientnet_v2_s, vit_b_16, or install timm."
    )
