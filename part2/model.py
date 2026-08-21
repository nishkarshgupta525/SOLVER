import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms

IMAGE_SIZE = 224  # ResNet-18's expected ImageNet input size
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
NUM_CLASSES = 10

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def build_transform() -> transforms.Compose:
    """Grayscale (1ch) -> 3ch replicate -> resize to ResNet-18 input size -> ImageNet normalize."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_frozen_backbone(pretrained: bool = True) -> nn.Module:
    """ResNet-18 with fc replaced by Identity (outputs 512-d penultimate features).
    All backbone layers frozen (feature-extraction mode).

    `pretrained=False` builds the same architecture without downloading ImageNet weights --
    used when the weights are being restored from a saved checkpoint instead, which keeps
    inference fully offline.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Identity()
    for param in backbone.parameters():
        param.requires_grad = False
    backbone.eval()
    return backbone


def unfreeze_late_layers(backbone: nn.Module) -> None:
    """Unfreeze layer4 (the last residual block) for fine-tuning, keep earlier layers frozen."""
    for param in backbone.layer4.parameters():
        param.requires_grad = True


class ClassifierHead(nn.Module):
    def __init__(self, in_features: int = 512, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class FullModel(nn.Module):
    """backbone + head combined, used for fine-tuning and for inference/prediction."""

    def __init__(self, backbone: nn.Module, head: ClassifierHead):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)
