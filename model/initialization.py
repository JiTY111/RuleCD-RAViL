"""Seed-compatible initialization of the published projection sequence."""

from torch import nn


def advance_projection_rng(channels: int) -> None:
    """Preserve the RNG position preceding the decoder and rule-field layers."""
    nn.Linear(2 * channels, channels)
    nn.Linear(channels, channels)
