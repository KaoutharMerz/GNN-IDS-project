from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_loss_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 2.0,
    alpha: float | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Focal loss for binary and multiclass logits.
    """
    if logits.ndim == 1 or (logits.ndim == 2 and logits.size(1) == 1):
        logits_bin = logits.view(-1)
        targets_bin = targets.float().view(-1)
        bce = F.binary_cross_entropy_with_logits(logits_bin, targets_bin, reduction="none")
        pt = torch.exp(-bce)
        loss = ((1.0 - pt) ** gamma) * bce
        if alpha is not None:
            alpha_t = alpha * targets_bin + (1.0 - alpha) * (1.0 - targets_bin)
            loss = alpha_t * loss
    else:
        targets_mc = targets.long().view(-1)
        ce = F.cross_entropy(logits, targets_mc, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** gamma) * ce
        if alpha is not None:
            loss = alpha * loss

    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    return loss.mean()


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, *, temperature: float = 0.2) -> torch.Tensor:
    """
    SimCLR-style NT-Xent on two augmented views of the same node set.
    """
    if z1.size(0) != z2.size(0):
        raise ValueError("z1 and z2 must have the same number of rows.")

    z1 = F.normalize(z1, p=2, dim=1)
    z2 = F.normalize(z2, p=2, dim=1)

    n = z1.size(0)
    representations = torch.cat([z1, z2], dim=0)  # [2N, D]
    sim = torch.mm(representations, representations.t()) / temperature  # [2N, 2N]

    # Mask self-similarities.
    eye = torch.eye(2 * n, device=sim.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, float("-inf"))

    # Positive pair index: i <-> i+N.
    pos_idx = torch.arange(2 * n, device=sim.device)
    pos_idx = (pos_idx + n) % (2 * n)

    return F.cross_entropy(sim, pos_idx)

