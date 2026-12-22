"""TinyML-scale host models used as steganographic carriers.

The reframing's IoT setting is *microcontroller / edge-TPU* scale, where there
is far less parameter headroom than the ImageNet ResNets NeuPerm evaluated. This
module provides:

* :class:`TinyKWS` -- a small keyword-spotting-style CNN (configurable width) as
  a plain ``nn.Sequential`` of Conv/Linear layers with ReLU and no BatchNorm, so
  its **permutation symmetry is exact and easy to apply** for the NeuPerm
  defense closer (:mod:`edgeml_stego.neuperm`).
* :func:`build_tinyml_zoo` -- several independent seeds/widths for the capacity
  sweep and detector splits.
* :func:`tinykws_keras_twin` -- an equivalent Keras model (optional, TF only)
  used purely to validate the NumPy quantizer against a real ``tf.lite``
  full-integer conversion.

Widths are chosen so the default model holds a few-KB payload (TinyML scale),
and the family spans an order of magnitude of parameter counts for the √n
capacity fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TinyKWSConfig:
    """Shape of a :class:`TinyKWS` model.

    The layer connectivity is fixed (conv1 -> conv2 -> gap -> fc1 -> fc2) so the
    permutation sanitizer knows exactly which channel axes to permute together.
    """

    in_channels: int = 1
    conv1: int = 16
    conv2: int = 32
    fc1: int = 64
    num_classes: int = 12


class TinyKWS(nn.Module):
    """Keyword-spotting-scale CNN with an exact, known permutation symmetry.

    Forward expects ``(B, in_channels, H, W)`` log-mel-spectrogram-like input
    with ``H, W >= 3``. No BatchNorm, so single-sample inference works and the
    channel permutation ``neuperm`` applies is function-exact.
    """

    def __init__(self, config: TinyKWSConfig = TinyKWSConfig()) -> None:
        super().__init__()
        self.config = config
        self.conv1 = nn.Conv2d(config.in_channels, config.conv1, 3, padding=1)
        self.conv2 = nn.Conv2d(config.conv1, config.conv2, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(config.conv2, config.fc1)
        self.fc2 = nn.Linear(config.fc1, config.num_classes)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.pool(x).flatten(1)
        x = self.act(self.fc1(x))
        return self.fc2(x)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_tinykws(
    config: TinyKWSConfig = TinyKWSConfig(), *, seed: int | None = None
) -> TinyKWS:
    """Build a (randomly initialised) TinyKWS model, optionally seeded."""
    if seed is not None:
        torch.manual_seed(int(seed))
    model = TinyKWS(config)
    model.eval()
    return model


def build_tinyml_zoo(
    *,
    widths: tuple[int, ...] = (8, 16, 24, 32, 48),
    seeds_per_width: int = 2,
    num_classes: int = 12,
) -> list[tuple[str, TinyKWS]]:
    """A family of TinyKWS models spanning ~10x in parameter count.

    Returns ``(label, model)`` pairs. ``widths`` scales conv2/fc1 together so
    the parameter count sweeps a decade for the √n capacity fit.
    """
    zoo: list[tuple[str, TinyKWS]] = []
    for width in widths:
        config = TinyKWSConfig(
            conv1=max(4, width // 2), conv2=width, fc1=2 * width, num_classes=num_classes
        )
        for s in range(seeds_per_width):
            seed = 1000 * width + s
            zoo.append((f"tinykws_w{width}_s{s}", build_tinykws(config, seed=seed)))
    return zoo


def tinykws_keras_twin(config: TinyKWSConfig = TinyKWSConfig()):
    """Build a Keras TinyKWS twin for real ``tf.lite`` full-integer validation.

    Requires TensorFlow. The architecture mirrors :class:`TinyKWS` so the NumPy
    quantizer's int8 codes/scales can be compared against a genuine TFLite
    full-integer conversion on a representative dataset. Returns the Keras model.
    """
    import tensorflow as tf

    layers = tf.keras.layers
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(16, 16, config.in_channels)),
            layers.Conv2D(config.conv1, 3, padding="same", activation="relu"),
            layers.Conv2D(config.conv2, 3, padding="same", activation="relu"),
            layers.GlobalAveragePooling2D(),
            layers.Dense(config.fc1, activation="relu"),
            layers.Dense(config.num_classes),
        ]
    )
    return model
