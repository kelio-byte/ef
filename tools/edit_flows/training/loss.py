"""用途：计算编辑流训练使用的 Bregman 损失。
输入：模型速率预测、对齐状态掩码和调度系数。
输出：可反向传播的训练损失。
"""

import torch
from torch import Tensor

from tools.edit_flows.training.rate_scale import get_rate_scale


def bregman_loss(
    log_ux_cat: Tensor,
    z_gap_mask: Tensor,
    z_pad_mask: Tensor,
    uz_mask: Tensor,
    t: Tensor,
    scheduler,
    use_rate_reparam: bool = False,
    clamp_kappa: bool = False,
    clamp_max: float = 50.0,
) -> Tensor:
    """作用：计算一个批次的 Bregman 训练目标。输入：模型对数速率、对齐掩码、时间和调度选项。输出：批次平均损失标量。"""
    from tools.edit_flows.training.z_space import fill_gap_tokens_with_repeats_log

    if log_ux_cat.shape[-1] != uz_mask.shape[-1]:
        raise ValueError("Two-action rates and supervision must have the same action count")
    ux_cat = torch.exp(log_ux_cat)
    sched_coeff = get_rate_scale(
        t, scheduler, clamp_max=clamp_max, clamp_kappa=clamp_kappa
    )
    log_uz_cat = fill_gap_tokens_with_repeats_log(log_ux_cat, z_gap_mask, z_pad_mask)
    if use_rate_reparam:
        u_tot = ux_cat.sum(dim=(1, 2))
        ce_term = (log_uz_cat * uz_mask).sum(dim=(1, 2))
        per_sample_loss = sched_coeff.squeeze(-1) * (u_tot - ce_term)
    else:
        u_tot = ux_cat.sum(dim=(1, 2))
        ce_term = (log_uz_cat * uz_mask * sched_coeff.unsqueeze(-1)).sum(dim=(1, 2))
        per_sample_loss = u_tot - ce_term

    loss = per_sample_loss.mean()
    return loss
