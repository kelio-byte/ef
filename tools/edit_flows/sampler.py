"""用途：执行每条独立采样运行中的 K=1、M 可配置分支转移。
输入：模型、当前状态、产品记忆、时间步及随机种子。
输出：每条运行最终保留的候选状态；n_runs 次运行由调用方展开。
"""

from dataclasses import dataclass
import math
import torch
from torch import Tensor
from .sampler_helpers import (
    _mix_child_seed,
    _token_keys_batch,
    _sample_actions_per_branch,
    _apply_edits_batch,
    _select_k1m_child,
    _select_k1m_child_indices,
    _total_edit_rate,
)
from .ops import edit_position_masks
from tools.edit_flows.utils.tokens import PAD_TOKEN, BOS_TOKEN


def _advance_time(current, step_size, step, n_steps):
    return 1.0 if step == n_steps - 1 else current + step_size


@dataclass
class Branch:
    """作用：保存一条采样分支的状态。输入：状态、时间和随机种子。输出：可逐步更新的分支记录。"""

    x_t: Tensor
    t: float
    seed: int


@torch.inference_mode()
def sample_branches(
    model,
    x_0,
    sample_seeds,
    product_memory,
    product_memory_padding_mask,
    n_steps=100,
    max_seq_len=96,
    n_children=2,
    changed_state_bonus=0.5,
    child_selection_backend="auto",
    statistics=None,
    diagnostics=None,
    trace_steps: dict[int, list[dict]] | None = None,
    trace_rate_steps: dict[int, set[int]] | None = None,
    visualization_steps: dict[int, list[dict]] | None = None,
    proposal_observer=None,
    *,
    resume_tokens=None,
    start_step=0,
    start_time=0.0,
    stop_step=None,
    record_actions=False,
):
    """作用：批量推进每条输入的 K=1、M 子候选分支。输入：模型、初始状态、调度器、种子、产品记忆及 M。输出：每条输入的最终 token 状态。

    独立运行数由 inference.predict 构造；本函数每步采样 M 个候选，按状态频数和变化奖励保留一个。
    child_selection_backend='cpu' 会强制使用 CPU 状态分组，选择评分规则不变；
    'auto' 使用输入张量所在设备执行任意 M 的候选状态分组和选择。
    trace_steps 可选地把指定 batch 行的逐步状态和总速率写入对应列表；
    trace_rate_steps 可选地为指定行和步骤额外保存逐位置、经掩码过滤的速率。
    proposal_observer 仅用于 auto 后端，按步只读观察候选和原始选择，不得修改张量。
    """
    device = x_0.device
    batch_size = x_0.shape[0]
    # x_0 must remain the original product for the changed-state bonus.
    current = x_0 if resume_tokens is None else resume_tokens
    stop_step = n_steps if stop_step is None else stop_step
    if not 0 <= start_step <= stop_step <= n_steps or current.shape[0] != batch_size:
        raise ValueError("Invalid continuation range or batch")
    if (
        len(sample_seeds) != batch_size
        or not isinstance(n_steps, int)
        or isinstance(n_steps, bool)
        or n_steps < 1
    ):
        raise ValueError("Invalid seed count or step count")
    if trace_rate_steps is not None and trace_steps is None:
        raise ValueError("trace_rate_steps requires trace_steps")
    if diagnostics is not None or visualization_steps is not None:
        raise ValueError("Three-action diagnostics are not supported in the two-action runtime")
    if (
        not isinstance(n_children, int)
        or isinstance(n_children, bool)
        or n_children < 1
    ):
        raise ValueError("n_children must be a positive integer")
    if child_selection_backend not in ("auto", "cpu"):
        raise ValueError("child_selection_backend must be 'auto' or 'cpu'")
    gpu_selection = child_selection_backend == "auto"
    if proposal_observer is not None and not gpu_selection:
        raise ValueError("proposal_observer requires the auto selection backend")
    origin_keys = (
        None
        if gpu_selection
        else _token_keys_batch(x_0, PAD_TOKEN, BOS_TOKEN)
    )
    branch_keys = list(origin_keys) if origin_keys is not None else None
    if diagnostics is not None:
        diagnostics.begin_batch()
    branches = [
        Branch(current[b : b + 1], start_time, sample_seeds[b])
        for b in range(batch_size)
    ]
    nfe_counts = [0] * batch_size if statistics is not None else None
    selected_events = torch.zeros(3, dtype=torch.long, device=device) if statistics is not None else None
    model_calls = 0
    for step in range(start_step, stop_step):
        flat = [(b, s) for b, s in enumerate(branches) if s.t < 1.0]
        if not flat:
            break
        if nfe_counts is not None:
            model_calls += 1
            for b, _ in flat:
                nfe_counts[b] += 1
        branch_tensors = [s.x_t for _, s in flat]
        widths = [x.shape[1] for x in branch_tensors]
        max_l = max(widths)
        if all(width == max_l for width in widths):
            x_batch = torch.cat(branch_tensors, dim=0)
        else:
            x_batch = torch.full(
                (len(flat), max_l), PAD_TOKEN, dtype=torch.long, device=device
            )
            for i, tensor in enumerate(branch_tensors):
                x_batch[i, : tensor.shape[1]] = tensor
        t_vals = torch.tensor(
            [s.t for _, s in flat], dtype=torch.float, device=device
        ).unsqueeze(-1)
        parent_sample_indices = torch.tensor(
            [b for b, _ in flat], dtype=torch.long, device=device
        )
        memory = product_memory.index_select(0, parent_sample_indices)
        memory_mask = product_memory_padding_mask.index_select(0, parent_sample_indices)
        # Models with stochastic internal routes need the *parent* seed.  The
        # two M2 children below intentionally share this one model forward.
        route_kwargs = {}
        if getattr(model, "uses_parent_route_seed", False):
            route_kwargs = {
                "route_seeds": torch.tensor(
                    [s.seed for _, s in flat], dtype=torch.int64, device=device
                ),
                "route_step": step,
            }
        rates, ins = model(
            x_batch,
            t_vals,
            x_batch == PAD_TOKEN,
            product_memory=memory,
            product_memory_padding_mask=memory_mask,
            **route_kwargs,
        )
        # Same grid for full and segmented calls; correct float32 drift on the final step.
        h = 1.0 - t_vals if step == n_steps - 1 else torch.full_like(t_vals, 1.0 / n_steps)
        parent_values = [i for i in range(len(flat)) for _ in range(n_children)]
        parent_indices = torch.tensor(parent_values, dtype=torch.long, device=device)
        x_children = x_batch.index_select(0, parent_indices)
        lr = rates.index_select(0, parent_indices)
        li = ins.index_select(0, parent_indices)
        hc = h.index_select(0, parent_indices)
        seed_values = [
            _mix_child_seed(s.seed, step, c)
            for _, s in flat
            for c in range(n_children)
        ]
        seeds = torch.tensor(seed_values, dtype=torch.int64, device=device)
        actions = _sample_actions_per_branch(
            seeds,
            x_children,
            lr,
            li,
            hc,
            pad_token=PAD_TOKEN,
            event_prob_mode="poisson",
            step=step,
        )
        h_values = hc.squeeze(-1).cpu().tolist()
        x_next = _apply_edits_batch(x_children, actions, max_seq_len, PAD_TOKEN)
        parent_ids = [b for b, _ in flat]
        chosen_rows = [] if trace_steps is not None or statistics is not None else None
        if gpu_selection:
            initial_states = x_0.index_select(0, parent_sample_indices)
            selected_children = _select_k1m_child_indices(
                x_next,
                initial_states,
                seed_values,
                changed_state_bonus,
                n_children=n_children,
            )
            if proposal_observer is not None:
                proposal_observer(
                    step=step, parents=flat, states=x_batch, h=h, log_rates=rates,
                    log_ins_probs=ins, actions=actions, children=x_next,
                    child_seeds=seed_values, selected=selected_children,
                )
            selected_row_values = []
            for parent_i, ((b, state), child_i) in enumerate(
                zip(flat, selected_children.cpu().tolist())
            ):
                child_row = parent_i * n_children + child_i
                selected_row_values.append(child_row)
                if chosen_rows is not None:
                    chosen_rows.append(child_row)
                branches[b] = Branch(
                    x_next[child_row : child_row + 1],
                    _advance_time(
                        state.t, h_values[child_row], step, n_steps
                    ),
                    seed_values[child_row],
                )
            if diagnostics is not None:
                parent_keys = _token_keys_batch(x_batch, PAD_TOKEN, BOS_TOKEN)
                selected_rows = torch.tensor(
                    selected_row_values, dtype=torch.long, device=device
                )
                selected_keys = _token_keys_batch(
                    x_next.index_select(0, selected_rows), PAD_TOKEN, BOS_TOKEN
                )
            else:
                parent_keys = selected_keys = None
        else:
            keys = _token_keys_batch(x_next, PAD_TOKEN, BOS_TOKEN)
            candidates = {b: [] for b, _ in flat}
            child_keys = {b: [] for b, _ in flat}
            for i, parent_i in enumerate(parent_values):
                b, s = flat[parent_i]
                candidates[b].append(
                    Branch(
                        x_next[i : i + 1],
                        _advance_time(s.t, h_values[i], step, n_steps),
                        seed_values[i],
                    )
                )
                child_keys[b].append(keys[i])
            parent_keys = [branch_keys[b] for b in parent_ids]
            selected_keys = []
            for parent_i, (b, _) in enumerate(flat):
                selected = _select_k1m_child(
                    candidates[b], child_keys[b], origin_keys[b], changed_state_bonus
                )
                branches[b] = selected
                selected_key = next(
                    key
                    for candidate, key in zip(candidates[b], child_keys[b])
                    if candidate is selected
                )
                if chosen_rows is not None:
                    child_i = next(
                        i for i, candidate in enumerate(candidates[b])
                        if candidate is selected
                    )
                    chosen_rows.append(parent_i * n_children + child_i)
                branch_keys[b] = selected_key
                selected_keys.append(selected_key)
        if selected_events is not None:
            rows = torch.tensor(chosen_rows, dtype=torch.long, device=device)
            selected_ins = actions["ins_mask"].index_select(0, rows)
            selected_del = actions["del_mask"].index_select(0, rows)
            selected_events += torch.stack((
                selected_ins.sum(), selected_del.sum(), (selected_ins & selected_del).sum()
            ))
        if trace_steps is not None:
            traced = [(i, b, state) for i, (b, state) in enumerate(flat) if b in trace_steps]
            if traced:
                trace_total_rate = _total_edit_rate(x_batch, rates)
                for parent_i, b, state in traced:
                    child_row = chosen_rows[parent_i]
                    before = [int(v) for v in x_batch[parent_i].tolist() if v != PAD_TOKEN]
                    after = [int(v) for v in branches[b].x_t[0].tolist() if v != PAD_TOKEN]
                    record = {
                        "step": step,
                        "t_start": state.t,
                        "t_end": branches[b].t,
                        "h": float(h[parent_i].item()),
                        "total_edit_rate": float(trace_total_rate[parent_i].item()),
                        "before_ids": before,
                        "after_ids": after,
                        "insert_events": int(actions["ins_mask"][child_row].sum().item()),
                        "delete_events": int(actions["del_mask"][child_row].sum().item()),
                        "simultaneous_insert_delete_events": int(
                            (actions["ins_mask"][child_row] & actions["del_mask"][child_row]).sum().item()
                        ),
                        "selected_child": child_row - parent_i * n_children,
                    }
                    if record_actions:
                        inserted = actions["ins_tokens"][child_row].tolist()
                        deleted = actions["del_mask"][child_row].tolist()
                        events = []
                        for pos, (token, delete) in enumerate(zip(inserted, deleted)):
                            if delete:
                                events.append(("delete", pos, None))
                            if token != PAD_TOKEN:
                                events.append(("insert", pos, token))
                        record.update(events=events, seed=branches[b].seed,
                                      width=branches[b].x_t.shape[1])
                    if trace_rate_steps is not None and step in trace_rate_steps.get(b, ()):
                        row_rates = rates[parent_i].exp()
                        insert_mask, delete_mask = edit_position_masks(x_batch[parent_i : parent_i + 1])
                        masked_rates = torch.stack(
                            (
                                row_rates[:, 0] * insert_mask[0],
                                row_rates[:, 1] * delete_mask[0],
                            ),
                            dim=-1,
                        )
                        record["position_rates"] = [
                            {
                                "token_id": int(token_id),
                                "insert": float(values[0]),
                                "delete": float(values[1]),
                            }
                            for token_id, values in zip(x_batch[parent_i].tolist(), masked_rates.tolist())
                            if token_id != PAD_TOKEN
                        ]
                        if not math.isclose(
                            float(masked_rates.sum()), record["total_edit_rate"],
                            rel_tol=1e-5, abs_tol=1e-6,
                        ):
                            raise RuntimeError("Position rates do not sum to the traced total rate")
                    trace_steps[b].append(record)
    out_len = max(s.x_t.shape[1] for s in branches)
    out = torch.full((batch_size, out_len), PAD_TOKEN, dtype=torch.long, device=device)
    for row, state in enumerate(branches):
        out[row, : state.x_t.shape[1]] = state.x_t
    if nfe_counts is not None:
        inserted, deleted, simultaneous = selected_events.cpu().tolist()
        statistics["selected_insert_events"] = statistics.get("selected_insert_events", 0) + inserted
        statistics["selected_delete_events"] = statistics.get("selected_delete_events", 0) + deleted
        statistics["selected_simultaneous_events"] = statistics.get("selected_simultaneous_events", 0) + simultaneous
        statistics["model_calls"] = statistics.get("model_calls", 0) + model_calls
        statistics["nfe_total"] = statistics.get("nfe_total", 0) + sum(nfe_counts)
        histogram = statistics.setdefault("nfe_histogram", {})
        for count in nfe_counts:
            histogram[str(count)] = histogram.get(str(count), 0) + 1
    return out
