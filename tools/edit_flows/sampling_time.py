"""Convert integrated edit rates into per-step event probabilities."""

from __future__ import annotations
import torch
from torch import Tensor


def _event_probability(mu: Tensor, mode: str) -> Tensor:
    """作用：将事件速率换算为事件概率。输入：累计速率和模式。输出：同形状概率张量。"""
    if mode == "poisson":
        return 1 - torch.exp(-mu)
    if mode == "linear":
        return torch.clamp(mu, min=0.0, max=1.0)
    raise ValueError(f"Unsupported event_prob_mode: {mode}")
