
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


def create_model(num_classes=4, pretrained=True):

    weights = ResNet18_Weights.DEFAULT if pretrained else None

    model = resnet18(weights=weights)

    # Replace the original 1000-class output layer
    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    return model
