
import torch.nn as nn
from torchvision import models


def build_model(model_name, num_classes=23, pretrained=True):

    if model_name == "mobilenet_v2":
        weights = (
            models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        )
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    elif model_name == "efficientnet_b0":
        weights = (
            models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model
