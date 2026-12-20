"""Models.

AlzheimerCNN is the original three-layer network, kept so the old results
stay reproducible. ResNet18 pretrained on ImageNet is the default now.

WHY PRETRAINED. Training from scratch on 3,808 images means learning edges,
textures and shapes from nothing. ImageNet weights already encode those, so
fine-tuning starts from a far better place. This is standard practice for
small medical image sets, and it is the single biggest change here.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class AlzheimerCNN(nn.Module):
    """The original from-scratch CNN. 1 input channel, 128x128 input."""

    def __init__(self):
        super(AlzheimerCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.flatten_dim = 128 * 16 * 16
        self.fc1 = nn.Linear(self.flatten_dim, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, self.flatten_dim)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def build_resnet18(num_classes=2, dropout=0.3):
    """ResNet18 with ImageNet weights, head replaced for this task.

    Input is 3-channel 224x224: the grayscale slice is repeated across the
    three channels so the pretrained first layer is used as trained.
    """
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Sequential(nn.Dropout(dropout),
                           nn.Linear(net.fc.in_features, num_classes))
    return net


ARCHITECTURES = {
    "resnet18": {"build": build_resnet18, "channels": 3, "img_size": 224},
    "cnn": {"build": lambda num_classes=2: AlzheimerCNN(),
            "channels": 1, "img_size": 128},
}


def build_model(arch="resnet18", num_classes=2):
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{arch}'. "
                         f"Choose from {list(ARCHITECTURES)}.")
    return ARCHITECTURES[arch]["build"](num_classes=num_classes)


def gradcam_target_layers(model, arch):
    """The last convolutional block, which is what Grad-CAM attributes to."""
    return [model.layer4[-1]] if arch == "resnet18" else [model.conv3]
