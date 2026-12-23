"""Candidate-weighted binary metrics with ties and one-class splits."""

import torch
from torch import Tensor
from torch.nn import functional as F


def auc(scores: Tensor, labels: Tensor) -> float | None:
    labels = labels.double()
    pos = labels.sum().item()
    neg = labels.numel() - pos
    if not pos or not neg:
        return None
    values, order = scores.sort()
    _, counts = torch.unique_consecutive(values, return_counts=True)
    # 1-based average rank of each tie group.
    ranks = counts.cumsum(0) - (counts.double() - 1) / 2
    rank_sum = (ranks.repeat_interleave(counts) * labels[order]).sum().item()
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def report(logits: Tensor, labels: Tensor, tasks: tuple[str, ...]) -> dict:
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if not torch.isfinite(losses).all():
        raise ValueError("non-finite predictions or labels")
    return {
        "candidates": len(labels),
        "log_loss": losses.mean().item(),
        "tasks": {
            task: {
                "auc": auc(logits[:, j], labels[:, j]),
                "log_loss": losses[:, j].mean().item(),
                "positives": int(labels[:, j].sum().item()),
            }
            for j, task in enumerate(tasks)
        },
    }
