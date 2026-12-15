"""Backbone factory. SSRN follows the official ResNet-8 spectral/spatial design."""
from pathlib import Path
import sys
import torch
import torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'HSI_SSFTT/cls_SSFTT_IP'))
from SSFTTnet import SSFTTnet


class ConvBNReLU3D(nn.Module):
    def __init__(self, cin, cout, kernel, stride=(1, 1, 1)):
        super().__init__()
        padding = 'same' if stride == (1, 1, 1) else (0, 0, 3)
        self.conv = nn.Conv3d(cin, cout, kernel, stride=stride,
                              padding=padding, bias=False)
        self.norm = nn.BatchNorm3d(cout)

    def forward(self, x):
        return torch.relu(self.norm(self.conv(x)))


class SpectralResidual(nn.Module):
    def __init__(self, channels=24):
        super().__init__()
        self.norm1 = nn.BatchNorm3d(channels)
        self.conv1 = nn.Conv3d(channels, channels, (1, 1, 7), padding='same', bias=False)
        self.norm2 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, (1, 1, 7), padding='same', bias=False)
        self.shortcut = nn.Identity()

    def forward(self, x):
        residual = self.conv1(torch.relu(self.norm1(x)))
        residual = self.conv2(torch.relu(self.norm2(residual)))
        return self.shortcut(x) + residual


class SpatialResidual(nn.Module):
    def __init__(self, channels=24):
        super().__init__()
        self.norm1 = nn.BatchNorm3d(channels)
        self.conv1 = nn.Conv3d(channels, channels, (3, 3, 1), padding='same', bias=False)
        self.norm2 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, (3, 3, 1), padding='same', bias=False)

    def forward(self, x):
        residual = self.conv1(torch.relu(self.norm1(x)))
        residual = self.conv2(torch.relu(self.norm2(residual)))
        return x + residual


class SSRNNet(nn.Module):
    """PyTorch reimplementation of the official SSRN ResNet-8 for 5x5 PCA patches."""
    def __init__(self, num_classes):
        super().__init__()
        self.stem = ConvBNReLU3D(1, 24, (1, 1, 7))
        self.spectral = SpectralResidual(24)
        self.spectral_norm = nn.BatchNorm3d(24)
        self.spectral_project = ConvBNReLU3D(24, 64, (1, 1, 30))
        self.spatial_stem = ConvBNReLU3D(64, 12, (3, 3, 64))
        self.spatial = SpatialResidual(12)
        self.spatial_norm = nn.BatchNorm3d(12)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(12, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.spectral(x)
        x = torch.relu(self.spectral_norm(x))
        x = self.spectral_project(x)
        x = self.spatial_stem(x)
        x = self.spatial(x)
        x = torch.relu(self.spatial_norm(x))
        x = nn.functional.adaptive_avg_pool3d(x, 1).flatten(1)
        return self.classifier(self.dropout(x))


class CNN2DNet(nn.Module):
    """Compact spatial CNN operating on the same PCA-transformed patches."""
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(30, 16, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(32)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.25)
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = x.squeeze(1)
        x = torch.relu(self.norm1(self.conv1(x)))
        x = nn.functional.max_pool2d(x, 2)
        x = torch.relu(self.norm2(self.conv2(x)))
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))


def build_model(backbone, num_classes, pca_dim=30):
    if backbone == 'ssftt':
        return SSFTTnet(num_classes=num_classes, pca_dim=pca_dim)
    if backbone == 'ssrn':
        return SSRNNet(num_classes=num_classes)
    if backbone == 'cnn2d':
        return CNN2DNet(num_classes=num_classes)
    raise ValueError(backbone)
