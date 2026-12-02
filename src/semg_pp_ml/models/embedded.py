"""
Embedded/TinyML models (PyTorch) for edge deployment (nRF52840).

- ``tiny_feature_mlp`` (Model A): 30 features (MAV, RMS, WL, ZC, SSC x 6 channels) ->
  32 -> 16 -> classes. The device computes the features while it streams.
- ``tiny_cnn`` (Model B): small 1D CNN on the filtered window (WINDOW x CHANNELS).
"""
from __future__ import annotations

from typing import Tuple, Dict, Any
import torch
import torch.nn as nn
from .deep_learning import PyTorchModelWrapper

N_FEATURES_PER_CHANNEL = 5  # MAV, RMS, WL, ZC, SSC


class PyTorchTinyFeatureMLP(nn.Module):
    def __init__(self, n_inputs: int, n_classes: int, params: Dict[str, Any]):
        super().__init__()
        units = params.get('tiny_feature_mlp_units', [32, 16])
        layers = []
        prev_u = n_inputs
        for u in units:
            layers.append(nn.Linear(prev_u, u))
            layers.append(nn.ReLU())
            prev_u = u
        layers.append(nn.Linear(prev_u, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PyTorchTinyCNN(nn.Module):
    def __init__(self, input_shape: Tuple, n_classes: int, params: Dict[str, Any]):
        super().__init__()
        n_channels = input_shape[1]
        filters = params.get('tiny_cnn_filters', [16, 8])
        kernels = params.get('tiny_cnn_kernels', [5, 3])

        self.features = nn.Sequential(
            nn.Conv1d(n_channels, filters[0], kernel_size=kernels[0], padding=kernels[0]//2),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(filters[0], filters[1], kernel_size=kernels[1], padding=kernels[1]//2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(filters[1], 16),
            nn.ReLU(),
            nn.Linear(16, n_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def create_tiny_feature_mlp(input_shape: Tuple, n_classes: int, lr: float, params: Dict[str, Any]) -> PyTorchModelWrapper:
    if len(input_shape) != 1:
        raise ValueError("tiny_feature_mlp takes feature vectors (N, features); "
                         "use `semg export-tinyml` to build them from acquisition windows")
    net = PyTorchTinyFeatureMLP(input_shape[0], n_classes, params)
    return PyTorchModelWrapper(net, input_shape, n_classes, lr, 'tiny_feature_mlp')


def create_tiny_cnn(input_shape: Tuple, n_classes: int, lr: float, params: Dict[str, Any]) -> PyTorchModelWrapper:
    net = PyTorchTinyCNN(input_shape, n_classes, params)
    return PyTorchModelWrapper(net, input_shape, n_classes, lr, 'tiny_cnn')


EMBEDDED_MODELS = {
    'tiny_feature_mlp': create_tiny_feature_mlp,
    'tiny_cnn': create_tiny_cnn,
}

EMBEDDED_NAMES = {
    'tiny_feature_mlp': 'Tiny feature MLP (nRF52840, Model A)',
    'tiny_cnn': 'Tiny CNN (nRF52840, Model B)',
}
