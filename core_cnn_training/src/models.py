"""Classification backbones via timm (ResNet50, EfficientNet-B0, ConvNeXt-T)."""
from __future__ import annotations

from typing import Any

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def build_classifier(
    name: str = "resnet50",
    num_classes: int = 1,
    pretrained: bool = True,
    drop_rate: float = 0.0,
) -> Any:
    """Return a timm model that outputs logits of shape (B, num_classes).

    Default num_classes=1 for binary BCE-with-logits.
    """
    if not HAS_TORCH:
        raise ImportError("torch/timm required")
    try:
        import timm
    except ImportError as e:
        raise ImportError("Install timm: pip install timm") from e

    name = name.lower().replace("_", "")
    mapping = {
        "resnet50": "resnet50",
        "efficientnetb0": "efficientnet_b0",
        "efficientnet_b0": "efficientnet_b0",
        "convnextt": "convnext_tiny",
        "convnext_tiny": "convnext_tiny",
        "convnext-tiny": "convnext_tiny",
    }
    model_id = mapping.get(name, name)
    model = timm.create_model(
        model_id,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )
    return model


class ClassifierWrapper(nn.Module if HAS_TORCH else object):  # type: ignore
    """Thin wrapper: forward returns logits (B,) for binary or (B,C) for multi."""

    def __init__(self, backbone: Any, num_classes: int = 1) -> None:
        if not HAS_TORCH:
            raise ImportError("torch required")
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        logits = self.backbone(x)
        if self.num_classes == 1 and logits.ndim == 2 and logits.shape[1] == 1:
            logits = logits.squeeze(1)
        return logits
