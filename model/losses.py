"""Final-mask focal BCE and Dice losses used by RAViL."""

import torch
import torch.nn.functional as F


def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Soft dice loss. pred: raw logits [B,1,H,W], target: binary [B,1,H,W]."""
    pred_flat = pred.sigmoid().flatten(1)
    target_flat = target.flatten(1).float()
    intersection = (pred_flat * target_flat).sum(1)
    return 1.0 - (2.0 * intersection + smooth) / (pred_flat.sum(1) + target_flat.sum(1) + smooth)


def focal_bce_loss(
    pred: torch.Tensor, target: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0
) -> torch.Tensor:
    """Focal binary cross-entropy loss on logits."""
    bce = F.binary_cross_entropy_with_logits(pred, target.float(), reduction="none")
    pt = torch.exp(-bce)
    return (alpha * (1 - pt) ** gamma * bce).mean()
