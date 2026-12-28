"""The networks. Each one is wrapped with the input normalization it needs.

Food0, ResBlock and AdvancedFoodCNN have the same layers as in the first version of this project
(notebooks/learning/04), so the corrected results compare the same architectures.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Food0(nn.Module):
    """Three double-conv blocks, then a flattened feature map into a linear layer."""

    def __init__(self, num_classes: int = len(CLASSES), width: int = 32, image_size: int = 224):
        super().__init__()

        def block(inputs: int, outputs: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(inputs, outputs, 3, padding=1),
                nn.BatchNorm2d(outputs),
                nn.ReLU(),
                nn.Conv2d(outputs, outputs, 3, padding=1),
                nn.BatchNorm2d(outputs),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.box1 = block(3, width)
        self.box2 = block(width, width * 2)
        self.box3 = block(width * 2, width * 4)
        flattened = width * 4 * (image_size // 8) ** 2  # 100,352 inputs at 224 px
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.box3(self.box2(self.box1(x))))


class ResBlock(nn.Module):
    """Two convolutions with a skip connection, projected when the shape changes."""

    def __init__(self, inputs: int, outputs: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.shortcut = nn.Sequential()
        if stride != 1 or inputs != outputs:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False), nn.BatchNorm2d(outputs)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + self.shortcut(x))


class AdvancedFoodCNN(nn.Module):
    """A small ResNet: a stem and four stages of one block each, 64 to 512 channels."""

    feature_dim = 512

    def __init__(self, num_classes: int = len(CLASSES), width: int = 64):
        super().__init__()
        self.prep = nn.Sequential(
            nn.Conv2d(3, width, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = ResBlock(width, width)
        self.layer2 = ResBlock(width, width * 2, stride=2)
        self.layer3 = ResBlock(width * 2, width * 4, stride=2)
        self.layer4 = ResBlock(width * 4, width * 8, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.5), nn.Linear(width * 8, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.prep(x)))))
        return self.classifier(self.avgpool(x))


class TinyFoodCNN(nn.Module):
    """The distillation student: depthwise separable convolutions, about 270k parameters.

    Plain ReLU rather than a smoother activation, because it folds into the quantized convolution.
    """

    def __init__(self, num_classes: int = len(CLASSES)):
        super().__init__()

        def separable(inputs: int, outputs: int, stride: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(inputs, inputs, 3, stride, 1, groups=inputs, bias=False),
                nn.BatchNorm2d(inputs),
                nn.ReLU(),
                nn.Conv2d(inputs, outputs, 1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(),
            )

        self.features = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU()
            ),
            separable(32, 64, 1),
            separable(64, 128, 2),
            separable(128, 128, 1),
            separable(128, 256, 2),
            separable(256, 256, 1),
            separable(256, 512, 2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(512, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.avgpool(self.features(x)))


class FrozenBackbone(nn.Module):
    """A feature extractor that never changes, plus a trainable linear head.

    Switching off gradients is not enough to freeze a network: in training mode BatchNorm keeps
    updating its running statistics. The backbone therefore stays in eval mode at all times.
    """

    def __init__(self, backbone: nn.Module, feature_dim: int, num_classes: int = len(CLASSES)):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(feature_dim, num_classes))
        self.train()

    def train(self, mode: bool = True) -> FrozenBackbone:
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.backbone(x))


class Classifier(nn.Module):
    """A network together with its own normalization. Takes RGB images in [0, 1].

    Keeping the normalization inside the model means a teacher and a student can be handed the
    same image tensor, and an exported file needs no separate preprocessing constants.
    """

    def __init__(
        self,
        net: nn.Module,
        mean: tuple[float, ...] = IMAGENET_MEAN,
        std: tuple[float, ...] = IMAGENET_STD,
        input_size: int | None = None,
    ):
        super().__init__()
        self.net = net
        self.input_size = input_size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def head_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.net.classifier.parameters() if p.requires_grad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_size is not None and x.shape[-1] != self.input_size:
            size = (self.input_size, self.input_size)
            x = F.interpolate(x, size, mode="bilinear", align_corners=False, antialias=True)
        return self.net((x - self.mean) / self.std)


# --- pretrained backbones -------------------------------------------------------------------

EFFNET_DIM = 1280
DINOV3_DIM = 768
DINOV3_NAME = "convnext_tiny.dinov3_lvd1689m"


def effnet_backbone(pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 up to its pooled 1280-dimensional features."""
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    net.classifier = nn.Identity()
    return net.eval()


def effnet_transform():
    """The preprocessing the EfficientNet weights were evaluated with."""
    from torchvision.models import EfficientNet_B0_Weights

    return EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()


def dinov3_backbone(pretrained: bool = True) -> nn.Module:
    """DINOv3 ConvNeXt-Tiny from timm, returning 768-dimensional pooled features."""
    import timm

    return timm.create_model(DINOV3_NAME, pretrained=pretrained, num_classes=0).eval()


def dinov3_transform(backbone: nn.Module):
    import timm

    config = timm.data.resolve_model_data_config(backbone)
    return timm.data.create_transform(**config, is_training=False)


def effnet_frozen(pretrained: bool = True) -> Classifier:
    transform = effnet_transform()
    return Classifier(
        FrozenBackbone(effnet_backbone(pretrained), EFFNET_DIM),
        tuple(transform.mean),
        tuple(transform.std),
        input_size=224,
    )


def dinov3_frozen(pretrained: bool = True) -> Classifier:
    backbone = dinov3_backbone(pretrained)
    config = backbone.pretrained_cfg
    return Classifier(
        FrozenBackbone(backbone, DINOV3_DIM), config["mean"], config["std"], input_size=224
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
