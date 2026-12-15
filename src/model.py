"""Önceden eğitilmiş (ImageNet) omurga + yeni sınıflandırıcı kafa.

Neden transfer learning: ~9 bin eğitim görüntüsü, 25 sınıf ve görüntüler
küçük. Sıfırdan eğitilen ağ bu veriyle ImageNet ağırlıklarının gerisinde
kalır; ImageNet'te öğrenilen düşük/orta seviye özellikler (kenar, doku,
renk) yemek görüntülerine de aktarılabilir.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from .config import MODEL_CHOICES


class SimpleCNN(nn.Module):
    """Sade, kendi yazdığımız CNN — rastgele başlangıç, önceden eğitilmiş ağırlık yok.

    5 blok: [Conv3x3 -> BatchNorm -> ReLU] x2 -> MaxPool, kanallar 32-64-128-256-256.
    Ardından global ortalama havuzlama -> Dropout -> Linear. ~2,5 M parametre.
    İsimler (features / pool / classifier) Grad-CAM ve OOD kodlarıyla uyumlu.
    """

    def __init__(self, num_classes: int, widths=(32, 64, 128, 256, 256), dropout: float = 0.3):
        super().__init__()
        blocks, cin = [], 3
        for i, w in enumerate(widths):
            layers = []
            for _ in range(2):
                layers += [nn.Conv2d(cin, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
                cin = w
            if i < len(widths) - 1:           # son blokta havuzlama yok: Grad-CAM için uzamsal harita kalsın
                layers.append(nn.MaxPool2d(2))
            blocks.append(nn.Sequential(*layers))
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(cin, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name not in MODEL_CHOICES:
        raise ValueError(f"Bilinmeyen model: {name}; seçenekler: {MODEL_CHOICES}")
    if name == "simple_cnn":
        return SimpleCNN(num_classes)       # pretrained yok sayılır
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:  # mobilenet_v3_large
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def head_module(model: nn.Module, name: str) -> nn.Module:
    return model.fc if name.startswith("resnet") else model.classifier


def set_backbone_trainable(model: nn.Module, name: str, trainable: bool) -> None:
    head_ids = {id(p) for p in head_module(model, name).parameters()}
    for p in model.parameters():
        p.requires_grad = True if id(p) in head_ids else trainable


def gradcam_layer(model: nn.Module, name: str) -> nn.Module:
    return model.layer4[-1] if name.startswith("resnet") else model.features[-1]


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
