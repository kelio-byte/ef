"""用途：计算合法编辑位置与 token 分布，并执行插入和删除。
输入：状态 token、模型 logits 及编辑动作。
输出：合法概率分布和编辑后的状态序列。
"""

import torch
from torch import Tensor

from tools.edit_flows.utils.tokens import BOS_TOKEN, GAP_TOKEN, PAD_TOKEN, UNK_TOKEN


# These IDs are model-internal structural symbols, not molecular output
# tokens.  Training targets never select them as INSERT/SUBSTITUTE outputs.
FORBIDDEN_OUTPUT_TOKEN_IDS = (PAD_TOKEN, BOS_TOKEN, GAP_TOKEN, UNK_TOKEN)
# Model padding paths use a large finite negative sentinel rather than -inf.
# Treat it as zero probability before conditional-Q renormalization, otherwise
# an all-masked row could be accidentally revived as a uniform distribution.
LOG_ZERO_CUTOFF = -1e8


def edit_position_masks(
    x_t: Tensor,
    *,
    pad_token: int = PAD_TOKEN,
) -> tuple[Tensor, Tensor]:
    """标记可插入位置和可删除位置。"""
    if x_t.ndim != 2:
        raise ValueError("x_t must have shape [batch, length]")
    non_pad = x_t != pad_token
    insert_positions = non_pad
    delete_positions = non_pad.clone()
    if delete_positions.shape[1] > 0:
        delete_positions[:, 0] = False
    return insert_positions, delete_positions


def legal_token_log_probs(
    log_probs: Tensor,
    *,
    current_tokens: Tensor | None = None,
    forbidden_token_ids: tuple[int, ...] = FORBIDDEN_OUTPUT_TOKEN_IDS,
) -> tuple[Tensor, Tensor]:
    """作用：屏蔽非法输出 token 并重新归一化。输入：token 对数概率及可选当前 token。输出：合法对数概率和归一化常数。"""
    if log_probs.ndim != 3:
        raise ValueError("log_probs must have shape [batch, length, vocab]")
    if current_tokens is not None and current_tokens.shape != log_probs.shape[:2]:
        raise ValueError(
            "current_tokens must have shape [batch, length] matching log_probs"
        )

    vocab_size = log_probs.shape[-1]
    allowed = torch.ones(vocab_size, dtype=torch.bool, device=log_probs.device)
    for token_id in forbidden_token_ids:
        if 0 <= int(token_id) < vocab_size:
            allowed[int(token_id)] = False

    masked = log_probs.masked_fill(log_probs <= LOG_ZERO_CUTOFF, float("-inf"))
    masked = masked.masked_fill(~allowed.view(1, 1, -1), float("-inf"))
    if current_tokens is not None:
        token_indices = current_tokens.clamp(0, vocab_size - 1).unsqueeze(-1)
        masked = masked.scatter(2, token_indices, float("-inf"))

    log_normalizer = torch.logsumexp(masked, dim=-1)
    has_legal_token = torch.isfinite(log_normalizer).unsqueeze(-1)
    normalized = masked - log_normalizer.unsqueeze(-1)
    normalized = torch.where(has_legal_token, normalized, masked)
    return normalized, log_normalizer


def apply_ins_del_operations(
    x_t: Tensor,
    ins_mask: Tensor,
    del_mask: Tensor,
    ins_tokens: Tensor,
    max_seq_len: int = 512,
    pad_token: int = PAD_TOKEN,
) -> Tensor:
    """Emit kept tokens and insertions independently, allowing both events at a position."""
    batch_size, seq_len = x_t.shape
    device = x_t.device
    if ins_mask.shape != x_t.shape or del_mask.shape != x_t.shape or ins_tokens.shape != x_t.shape:
        raise ValueError("Action masks and inserted tokens must match the input shape")
    if max_seq_len < 1:
        raise ValueError("max_seq_len must be positive")
    valid = x_t != pad_token
    keep = valid & ~del_mask
    insert = valid & ins_mask
    widths = keep.long() + insert.long()
    new_lengths = widths.sum(dim=1)
    max_new_len = min(int(new_lengths.max().item()), max_seq_len)
    if max_new_len == 0:
        return torch.full(
            (batch_size, 1),
            pad_token,
            dtype=x_t.dtype,
            device=device,
        )

    x_new = torch.full(
        (batch_size, max_new_len),
        pad_token,
        dtype=x_t.dtype,
        device=device,
    )

    rows = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, seq_len)
    positions = widths.cumsum(dim=1) - widths
    keep_valid = keep & (positions < max_new_len)
    x_new[rows[keep_valid], positions[keep_valid]] = x_t[keep_valid]
    insert_positions = positions + keep.long()
    insert_valid = insert & (insert_positions < max_new_len)
    x_new[rows[insert_valid], insert_positions[insert_valid]] = ins_tokens[insert_valid]
    return x_new
