"""Instruction-conditioned feature-level rule-field modulation."""

from __future__ import annotations

import torch
import torch.nn as nn


class RuleFieldModulation(nn.Module):
    """Encode R_topo and R_metric, apply FiLM, and produce channel-wise gate G."""

    def __init__(
        self,
        context_dim: int = 256,
        rule_ch: int = 2,
        hidden_dim: int = 64,
        out_channels: int = 256,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_channels = out_channels
        self.rule_conv = nn.Sequential(
            nn.Conv2d(rule_ch, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.film_controller = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        self.gate_generator = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, kernel_size=3, padding=1), nn.Sigmoid()
        )

    def forward(
        self, rule_fields: torch.Tensor, segmentation_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            rule_fields: [B, 2, H, W]
            segmentation_embedding: [B, context_dim]
        Returns:
            gate: [B, out_channels, H, W] in (0, 1)
        """
        B = segmentation_embedding.shape[0]
        spatial_feats = self.rule_conv(rule_fields)
        ctrl = self.film_controller(segmentation_embedding.to(dtype=spatial_feats.dtype))
        gamma = ctrl[:, : self.hidden_dim].view(B, self.hidden_dim, 1, 1)
        beta = ctrl[:, self.hidden_dim :].view(B, self.hidden_dim, 1, 1)
        modulated = spatial_feats * gamma + beta
        return self.gate_generator(modulated)
