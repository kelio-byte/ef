"""用途：按时间和状态缩放模型预测的编辑速率。
输入：时间张量、状态 token 及模型输出的速率参数。
输出：用于计算编辑分布的速率张量。
"""

import math

import torch
from torch import Tensor

from tools.edit_flows.scheduler import KappaScheduler

LOG_EPS = -1e9


def get_rate_scale(
    t: Tensor,
    scheduler: KappaScheduler,
    clamp_max: float = 50.0,
    clamp_kappa: bool = False,
    eps: float = 1e-8,
) -> Tensor:
    """作用：计算时间桥接的速率缩放因子。输入：时间、调度器和限幅选项。输出：每个时间点的缩放张量。"""
    kappa_t = scheduler(t)
    deriv_t = scheduler.derivative(t)
    if clamp_kappa:
        scale = deriv_t * torch.clamp(1.0 / (1.0 - kappa_t + eps), max=clamp_max)
    else:
        scale = torch.clamp(deriv_t / (1.0 - kappa_t + eps), max=clamp_max)
    return scale


def apply_rate_parameterization(
    log_base_rates: Tensor,
    t: Tensor,
    scheduler: KappaScheduler,
    use_rate_reparam: bool = False,
    clamp_max: float = 50.0,
    clamp_kappa: bool = False,
    log_eps: float = LOG_EPS,
) -> Tensor:
    """作用：按配置转换基础对数速率。输入：基础速率、时间和调度参数。输出：变换后的对数速率。"""
    if not use_rate_reparam:
        return log_base_rates

    scale = get_rate_scale(t, scheduler, clamp_max=clamp_max, clamp_kappa=clamp_kappa)
    log_scale = torch.log(scale.clamp_min(1e-12)).unsqueeze(1)
    return log_base_rates + log_scale
