"""用途：提供 K=1、M 可配置分支采样所需的随机数、动作和候选筛选辅助函数。
输入：模型分布、编辑状态、分支信息和随机种子。
输出：采样动作、子候选及概率信息；不负责展开 R 次独立运行。
"""

from __future__ import annotations
from typing import List, Tuple, TYPE_CHECKING
import math
import torch
from torch import Tensor
from tools.edit_flows.ops import (
    apply_ins_del_operations,
    edit_position_masks,
    legal_token_log_probs,
)
from tools.edit_flows.utils.tokens import PAD_TOKEN, BOS_TOKEN
from tools.edit_flows.sampling_time import _event_probability

if TYPE_CHECKING:
    from .sampler import Branch


def _mix_child_seed(parent_seed: int, step: int, child_index: int) -> int:
    """作用：为子分支生成稳定随机种子。输入：父种子、步数和子分支序号。输出：子分支种子整数。"""
    if child_index < 0:
        raise ValueError(f"child_index must be >= 0, got {child_index}")
    if child_index == 0:
        return int(parent_seed)
    mask = (1 << 64) - 1
    x = (
        int(parent_seed) & mask
        ^ (step + 1) * 11400714819323198485 & mask
        ^ (child_index + 1) * 15111065706836454659 & mask
    )
    x = (x ^ x >> 30) * 13787848793156543929 & mask
    x = (x ^ x >> 27) * 10723151780598845931 & mask
    x ^= x >> 31
    return x & (1 << 63) - 1


def _select_k1m_child(
    candidates: List[Branch],
    keys: List[Tuple[int, ...]],
    origin_key: Tuple[int, ...],
    changed_state_bonus: float,
) -> Branch:
    """合并相同状态并按出现次数和变化奖励保留一个候选。

    输入：M 个子候选、对应状态键、原始状态键和变化奖励。
    输出：得分最高的唯一状态代表；平分时选 seed 最小者。
    """
    if not candidates or len(candidates) != len(keys):
        raise ValueError("Candidates and state keys must be non-empty and aligned")
    grouped: dict[Tuple[int, ...], tuple[Branch, int]] = {}
    for candidate, key in zip(candidates, keys):
        current = grouped.get(key)
        if current is None:
            grouped[key] = (candidate, 1)
            continue
        representative, count = current
        if candidate.seed < representative.seed:
            representative = candidate
        grouped[key] = (representative, count + 1)

    return max(
        grouped.items(),
        key=lambda item: (
            math.log(item[1][1])
            + changed_state_bonus * float(item[0] != origin_key),
            -item[1][0].seed,
        ),
    )[1][0]


def _select_k1m_child_indices(
    child_states: Tensor,
    origin_states: Tensor,
    child_seeds: list[int],
    changed_state_bonus: float,
    n_children: int = 2,
) -> Tensor:
    """Select one child per parent with exact tensor grouping on the input device.

    Child rows are flattened in parent-major order. Token rows use right padding
    and keep BOS at position zero, so padded row equality matches the canonical
    token keys used by ``_select_k1m_child``. The returned indices stay on the
    input device. This supports arbitrary M without copying states to Python.
    """
    if child_states.ndim != 2 or origin_states.ndim != 2:
        raise ValueError("Child and origin states must be rank-2 token batches")
    batch_size = origin_states.shape[0]
    if (
        not isinstance(n_children, int)
        or isinstance(n_children, bool)
        or n_children < 1
        or child_states.shape[0] != batch_size * n_children
        or len(child_seeds) != batch_size * n_children
    ):
        raise ValueError("Expected n_children aligned children per origin state")

    width = max(child_states.shape[1], origin_states.shape[1])
    if child_states.shape[1] < width:
        child_states = torch.nn.functional.pad(
            child_states, (0, width - child_states.shape[1]), value=PAD_TOKEN
        )
    if origin_states.shape[1] < width:
        origin_states = torch.nn.functional.pad(
            origin_states, (0, width - origin_states.shape[1]), value=PAD_TOKEN
        )

    grouped_children = child_states.reshape(batch_size, n_children, width)
    same_state = (
        grouped_children.unsqueeze(2) == grouped_children.unsqueeze(1)
    ).all(dim=-1)
    occurrence_count = same_state.sum(dim=-1).to(torch.float64)
    changed = (
        grouped_children != origin_states.unsqueeze(1)
    ).any(dim=-1)
    scores = occurrence_count.log() + float(changed_state_bonus) * changed.to(
        torch.float64
    )

    # The CPU reference first ranks unique states and then picks the lowest-seed
    # representative of the winning state. Ranking every child by the shared
    # state score and then by seed is equivalent, including exact score ties.
    best_score = scores.max(dim=1, keepdim=True).values
    score_ties = scores == best_score
    seeds = torch.as_tensor(
        child_seeds, dtype=torch.int64, device=child_states.device
    ).reshape(batch_size, n_children)
    max_seed = torch.iinfo(seeds.dtype).max
    best_seed = torch.where(score_ties, seeds, max_seed).min(dim=1).values
    winning_child = score_ties & (seeds == best_seed.unsqueeze(1))
    return winning_child.to(torch.long).argmax(dim=1)


def _token_keys_batch(
    x_t: Tensor, pad_token: int, bos_token: int
) -> List[Tuple[int, ...]]:
    """作用：将一批状态编码为可比较键。输入：token 张量和 PAD/BOS 编号。输出：逐行 token 元组列表。"""
    rows = x_t.detach().cpu().tolist()
    excluded = (pad_token, bos_token)
    return [tuple((token for token in row if token not in excluded)) for row in rows]


def _apply_edits_batch(
    x_t: Tensor, actions: dict, max_seq_len: int, pad_token: int
) -> Tensor:
    """作用：批量执行已采样编辑。输入：状态、动作和序列长度限制。输出：编辑后的状态张量。"""
    return apply_ins_del_operations(
        x_t,
        actions["ins_mask"],
        actions["del_mask"],
        actions["ins_tokens"],
        max_seq_len=max_seq_len,
        pad_token=pad_token,
    )


def _total_edit_rate(x_t: Tensor, log_rates: Tensor) -> Tensor:
    """Sum insertion and deletion rates over legal edit positions."""
    insert_positions, delete_positions = edit_position_masks(x_t)
    rates = torch.exp(log_rates)
    lambda_ins = rates[:, :, 0] * insert_positions
    lambda_del = rates[:, :, 1] * delete_positions
    return (lambda_ins + lambda_del).sum(dim=1, keepdim=True)


def _stateless_uniform(
    seeds: Tensor, step: int, seq_len: int, stream: int, dtype: torch.dtype
) -> Tensor:
    """作用：生成可复现的无状态均匀随机数。输入：种子、步数、位置、随机流编号和 dtype。输出：均匀随机张量。"""
    modulus = 2147483647
    positions = torch.arange(
        1, seq_len + 1, dtype=torch.int64, device=seeds.device
    ).unsqueeze(0)
    x = torch.remainder(
        torch.remainder(seeds.to(torch.int64), modulus).unsqueeze(1) * 48271
        + (step + 1) * 69621
        + positions * 1013904223
        + (stream + 1) * 1664525,
        modulus,
    )
    x = torch.bitwise_xor(x, torch.bitwise_right_shift(x, 16))
    x = torch.remainder(x * 73856093 + 19349663, modulus)
    x = torch.bitwise_xor(x, torch.bitwise_right_shift(x, 13))
    return ((x.to(torch.float64) + 0.5) / modulus).to(dtype)


def _sample_tokens_from_uniform(log_probs: Tensor, uniform: Tensor) -> Tensor:
    """作用：从 token 类别分布中采样。输入：对数概率和均匀随机数。输出：采样 token 编号张量。"""
    cdf = torch.exp(log_probs).cumsum(dim=-1)
    return (cdf < uniform.unsqueeze(-1)).sum(dim=-1).clamp_max(log_probs.shape[-1] - 1)


def _sample_actions_per_branch(
    branch_seeds: Tensor,
    x_t: Tensor,
    log_rates: Tensor,
    log_ins_probs: Tensor,
    step_size: Tensor,
    pad_token: int,
    event_prob_mode: str,
    step: int,
) -> dict:
    """Independently sample insertion and deletion events at each position."""
    seeds = branch_seeds.to(device=x_t.device, dtype=torch.int64)
    (legal_log_ins_probs, ins_log_normalizer) = legal_token_log_probs(log_ins_probs)
    (insert_positions, delete_positions) = edit_position_masks(
        x_t, pad_token=pad_token
    )
    ins_sample_positions = insert_positions & torch.isfinite(ins_log_normalizer)
    rates = torch.exp(log_rates)
    lambda_ins = rates[:, :, 0] * ins_sample_positions.to(rates.dtype)
    lambda_del = rates[:, :, 1] * delete_positions.to(rates.dtype)
    ins_prob = _event_probability(step_size * lambda_ins, event_prob_mode)
    del_prob = _event_probability(step_size * lambda_del, event_prob_mode)
    seq_len = x_t.shape[1]
    ins_mask = (
        _stateless_uniform(seeds, step, seq_len, stream=0, dtype=lambda_ins.dtype)
        < ins_prob
    )
    del_mask = (
        _stateless_uniform(seeds, step, seq_len, stream=1, dtype=lambda_del.dtype)
        < del_prob
    )
    ins_tokens = _sample_tokens_from_uniform(
        legal_log_ins_probs,
        _stateless_uniform(seeds, step, seq_len, stream=3, dtype=log_ins_probs.dtype),
    )
    ins_mask &= ins_sample_positions
    del_mask &= delete_positions
    ins_tokens = ins_tokens.masked_fill(~ins_mask, pad_token)
    return {
        "ins_mask": ins_mask,
        "del_mask": del_mask,
        "ins_tokens": ins_tokens,
        "ins_token_log_normalizer": ins_log_normalizer,
        "insert_position_mask": insert_positions,
        "delete_position_mask": delete_positions,
        "effective_log_rates": log_rates,
    }
