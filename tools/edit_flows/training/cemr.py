"""Validation CEMR on cached conditional-bridge states at fixed time points."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from tools.edit_flows.training.z_space import make_ut_mask_from_z, rm_gap_tokens, sample_cond_zt
from tools.edit_flows.utils.tokens import BOS_TOKEN, GAP_TOKEN, PAD_TOKEN


def time_bounds(options):
    """Resolve a uniform-time window; absent bounds retain the historical [0, 1) protocol."""
    lower = float(options.get('time_min', 0.0))
    upper = float(options.get('time_max', 1.0))
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError('CEMR time bounds must satisfy 0 <= time_min < time_max <= 1')
    return lower, upper


def validation_protocol(cfg):
    """Settings that must stay fixed when comparing or resuming CEMR scores."""
    options = cfg.get('validation_cemr', {}) or {}
    if 'times' in options:
        values = options['times']
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError('validation_cemr.times must be a nonempty list')
        if any(isinstance(value, bool) for value in values):
            raise ValueError('CEMR time points must be numeric times, not booleans')
        times = [float(value) for value in values]
        if (any(not 0.0 <= value < 1.0 for value in times)
                or any(left >= right for left, right in zip(times, times[1:]))):
            raise ValueError('CEMR time points must increase strictly within [0, 1)')
        if any(key in options for key in ('draws_per_view', 'time_seed', 'time_min', 'time_max')):
            raise ValueError('Fixed CEMR times cannot be combined with random-time settings')
        return dict(draws=len(times), times=times,
                    bridge_seed=int(options.get('bridge_seed', 20261027)))
    lower, upper = time_bounds(options)
    draws = int(options.get('draws_per_view', 3))
    if draws < 1:
        raise ValueError('validation_cemr.draws_per_view must be positive')
    return dict(draws=draws, time_seed=int(options.get('time_seed', 20261026)),
                bridge_seed=int(options.get('bridge_seed', 20261027)),
                time_min=lower, time_max=upper)


def action_masses(log_rates, log_ins, z_gap, uz):
    """Return total and unique target-action mass per state in the loss action space.

    Aligned GAP events may point to the same insertion action. Count that action
    once in the numerator; retain all model actions, including special tokens,
    in the denominator. No inference legality mask or scheduler weight is used.
    """
    batch, length, vocab = log_ins.shape
    joint = torch.cat((log_rates[:, :, 0, None] + log_ins,
                       log_rates[:, :, 1, None]), dim=-1)
    masses = joint.double().exp()
    total = masses.sum((1, 2))
    positions = (~z_gap).long().cumsum(1).sub(1).clamp(0, length - 1)
    row, col, action = uz.nonzero(as_tuple=True)
    nops = vocab + 1
    unique = torch.unique((row * length + positions[row, col]) * nops + action)
    rows = torch.div(unique, length * nops, rounding_mode='floor')
    pos = torch.div(unique, nops, rounding_mode='floor') % length
    acts = unique % nops
    correct = torch.zeros(batch, dtype=torch.float64, device=joint.device)
    correct.scatter_add_(0, rows, masses[rows, pos, acts])
    if not torch.isfinite(total).all() or not torch.isfinite(correct).all():
        raise FloatingPointError('Nonfinite CEMR action mass')
    if (correct > total + 1e-9).any():
        raise RuntimeError('CEMR correct mass exceeds total mass')
    return total, correct


def bank_identity(data_dir, cfg, vocab):
    files = {}
    for name in ['example.vocab.src', 'val/val_aligned_src.txt',
                 'val/val_aligned_tgt.txt', 'val/src-val.txt', 'val/tgt-val.txt']:
        path = Path(data_dir) / name
        if path.exists():
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
            files[name] = digest.hexdigest()
    protocol = validation_protocol(cfg)
    identity = dict(version=2, action_space="insert_delete", files=files, model_vocab=vocab,
                    draws=protocol['draws'], bridge_seed=protocol['bridge_seed'],
                    scheduler=cfg['scheduler'], alignment=cfg['align_fn'])
    if 'times' in protocol:
        identity['times'] = protocol['times']
    else:
        # Preserve historical random-time bank identities for resumed runs.
        identity['time_seed'] = protocol['time_seed']
        if (protocol['time_min'], protocol['time_max']) != (0.0, 1.0):
            identity.update(time_min=protocol['time_min'], time_max=protocol['time_max'])
    return identity


class CEMRBank:
    def __init__(self, path, identity):
        with np.load(path, allow_pickle=False) as bank:
            if json.loads(str(bank['identity'])) != identity:
                raise ValueError('Validation CEMR bank data/protocol fingerprint changed')
            self.goal = bank['z1'].copy()
            self.product = bank['product'].copy()
            self.states = bank['z_t'].copy()
            self.times = bank['t'].copy()
            self.lengths = bank['lengths'].copy()
        self.vocab = identity['model_vocab']
        self.fixed_times = identity.get('times')
        if self.fixed_times is None:
            self.time_min, self.time_max = time_bounds(identity)
        else:
            self.time_min, self.time_max = min(self.fixed_times), max(self.fixed_times)
            expected = np.asarray(self.fixed_times, dtype=np.float32)[:, None]
            if (self.times.shape != (len(self.fixed_times), len(self.goal))
                    or not np.array_equal(self.times, np.broadcast_to(expected, self.times.shape))):
                raise ValueError('Cached CEMR times differ from the configured fixed time points')
        if len(self.goal) == 0:
            raise ValueError('CEMR bank has no validation examples')

    @staticmethod
    def create(path, identity, dataset, align_fn, scheduler):
        from tools.edit_flows.data.dataset import collate_fn
        if identity['draws'] < 1:
            raise ValueError('validation_cemr.draws_per_view must be positive')
        aligned = []
        for start in range(0, len(dataset), 256):
            x0, x1 = collate_fn([dataset[i] for i in range(start, min(start+256, len(dataset)))])
            a, b = align_fn(x0, x1)
            for source, target in zip(a, b):
                source = source[source != PAD_TOKEN].tolist()
                target = target[target != PAD_TOKEN].tolist()
                if len(source) != len(target):
                    raise ValueError('CEMR aligned pair lengths differ')
                aligned.append((source, target))
        if not aligned:
            raise ValueError('CEMR requires a nonempty validation split')
        lengths = np.array([len(a)+1 for a, b in aligned], dtype=np.int32)
        z0 = torch.full((len(aligned), int(lengths.max())), PAD_TOKEN, dtype=torch.int32)
        z1 = torch.full_like(z0, PAD_TOKEN)
        products = [[BOS_TOKEN]+[t for t in a if t != GAP_TOKEN] for a, b in aligned]
        product = np.full((len(aligned), max(map(len, products))), PAD_TOKEN, dtype=np.int32)
        for i, ((a, b), p) in enumerate(zip(aligned, products)):
            z0[i, 0] = z1[i, 0] = BOS_TOKEN
            z0[i, 1:len(a)+1] = torch.tensor(a, dtype=torch.int32)
            z1[i, 1:len(b)+1] = torch.tensor(b, dtype=torch.int32)
            product[i, :len(p)] = p
        # Isolated CPU RNG: the saved bank is identical across checkpoints and
        # restarts and never consumes the training stream's random numbers.
        with torch.random.fork_rng(devices=[]):
            if 'times' in identity:
                times = torch.tensor(identity['times'], dtype=torch.float32)
                times = times[:, None, None].expand(-1, len(aligned), 1).clone()
            else:
                gen = torch.Generator().manual_seed(identity['time_seed'])
                times = torch.rand((identity['draws'], len(aligned), 1), generator=gen)
                lower, upper = time_bounds(identity)
                if (lower, upper) != (0.0, 1.0):
                    times = times * (upper - lower) + lower
            torch.set_rng_state(torch.Generator().manual_seed(identity['bridge_seed']).get_state())
            states = np.stack([sample_cond_zt(z0, z1, t, identity['model_vocab'], scheduler).numpy()
                               for t in times])
        path = Path(path)
        temporary = path.with_name(path.name+f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(temporary, identity=json.dumps(identity, sort_keys=True),
                            z1=z1.numpy(), product=product, z_t=states,
                            t=times[:, :, 0].numpy(), lengths=lengths)
        temporary.replace(path)

    def evaluate(self, model, scheduler, device, cfg, batch_size, context=None, max_batches=None):
        if cfg.get('use_rate_reparam', False):
            raise ValueError('CEMR validation currently requires unscaled Bregman rates')
        if batch_size <= 0 or (max_batches is not None and max_batches <= 0):
            raise ValueError('CEMR validation batch limits must be positive')
        rank = context.rank if context is not None else 0
        world = context.world_size if context is not None else 1
        base_model = model.module if hasattr(model, 'module') else model
        was_training = model.training
        precision = torch.get_float32_matmul_precision()
        model.eval()
        torch.set_float32_matmul_precision('high')
        totals = torch.zeros(3, device=device, dtype=torch.float64)
        per_time = (torch.zeros((len(self.fixed_times), 3), device=device, dtype=torch.float64)
                    if self.fixed_times is not None else None)
        n = len(self.goal) if max_batches is None else min(len(self.goal), max_batches*batch_size)
        try:
            with torch.inference_mode():
                # Disjoint global batches: no DistributedSampler padding or
                # duplicate examples, and no DDP collectives inside the forward.
                for begin in range(rank*batch_size, n, world*batch_size):
                    end = min(begin+batch_size, n)
                    length = int(self.lengths[begin:end].max())
                    goal = torch.as_tensor(self.goal[begin:end, :length], device=device, dtype=torch.long)
                    prod = torch.as_tensor(self.product[begin:end], device=device, dtype=torch.long)
                    prod = prod[:, :int((prod != PAD_TOKEN).sum(1).max())]
                    pmask = prod == PAD_TOKEN
                    memory = base_model.encode_product(prod, pmask)
                    for r in range(len(self.states)):
                        zt = torch.as_tensor(self.states[r, begin:end, :length], device=device, dtype=torch.long)
                        t = torch.as_tensor(self.times[r, begin:end, None], device=device)
                        xt, pad, gap, zpad = rm_gap_tokens(zt)
                        uz = make_ut_mask_from_z(zt, goal, self.vocab)
                        t_model = scheduler(t) if cfg.get('time_input', 't') == 'kappa' else t
                        lr, li = base_model(xt, t_model, pad, product_memory=memory,
                                            product_memory_padding_mask=pmask)
                        total, correct = action_masses(lr, li, gap, uz)
                        totals[0] += total.sum()
                        totals[1] += correct.sum()
                        totals[2] += end-begin
                        if per_time is not None:
                            per_time[r, 0] += total.sum()
                            per_time[r, 1] += correct.sum()
                            per_time[r, 2] += end-begin
            if world > 1:
                torch.distributed.all_reduce(totals)
                if per_time is not None:
                    torch.distributed.all_reduce(per_time)
            mass, correct, count = totals.cpu().tolist()
            if count != n*len(self.states) or mass <= 0:
                raise RuntimeError('Invalid CEMR validation coverage or rate denominator')
            result = dict(cemr=correct/mass, total_rate_mass=mass/count,
                          correct_rate_mass=correct/count, states=count, views=n,
                          cemr_time_min=self.time_min, cemr_time_max=self.time_max)
            if per_time is not None:
                for time, (time_mass, time_correct, time_count) in zip(self.fixed_times, per_time.cpu().tolist()):
                    if time_count != n or time_mass <= 0:
                        raise RuntimeError('Invalid per-time CEMR coverage or rate denominator')
                    label = str(time).removesuffix('.0')
                    result[f'cemr_at_t{label}'] = time_correct/time_mass
            return result
        finally:
            torch.set_float32_matmul_precision(precision)
            model.train(was_training)
