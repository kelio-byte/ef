"""Reusable, label-free interface to the insert/delete baseline."""
from dataclasses import asdict, dataclass, replace

import torch
from torch import Tensor

from evaluation.ranking import Candidate, rank_views
from .inference import CHECKPOINT, ROOT, load_model, sample_batch, CHANGED_STATE_BONUS
from .sampler import sample_branches
from .sampler_helpers import _mix_child_seed
from .sampling_time import _event_probability
from .ops import edit_position_masks, legal_token_log_probs, FORBIDDEN_OUTPUT_TOKEN_IDS
from .state import EditState, EditAction, EditTrajectory, SamplingConfig
from .tokenizer import Tokenizer
from .utils.files import sha256
from .utils.tokens import BOS_TOKEN, GAP_TOKEN, PAD_TOKEN


@dataclass(frozen=True)
class RatePrediction:
    insert: Tensor
    delete: Tensor
    insert_token_probs: Tensor
    insert_mask: Tensor
    delete_mask: Tensor

    def event_probabilities(self, h: float):
        """Per-proposal Poisson probabilities, before K=1 selection."""
        if not 0 <= h <= 1:
            raise ValueError("h must be in [0, 1]")
        return tuple(_event_probability(h * rate, "poisson") for rate in (self.insert, self.delete))


@dataclass(frozen=True)
class Generation:
    raw: list[list[str]]
    candidates: list[Candidate]
    invalid_by_run: list[int]
    trajectories: list[list[EditTrajectory]] | None


class EditFlowAPI:
    def __init__(self, checkpoint=CHECKPOINT, vocab=None,
                 device="cpu", codes=ROOT / "data/raw/SPE_ChEMBL.txt", merges=500):
        self.device = torch.device(device)
        torch.set_float32_matmul_precision("high")
        with torch.random.fork_rng(devices=[]):
            self.model, self.config, token2id = load_model(checkpoint, vocab, self.device)
        self.checkpoint_sha256 = sha256(checkpoint)
        self.tokenizer = Tokenizer(token2id, codes, merges)
        self._cached = None

    def _validate(self, tokens):
        if not (1 <= len(tokens) <= self.model.max_seq_len) or tokens[0] != BOS_TOKEN:
            raise ValueError("Expected BOS and a sequence within max_seq_len")
        if any(type(i) is not int or i not in self.tokenizer.id2token
               or i in (PAD_TOKEN, GAP_TOKEN, BOS_TOKEN) for i in tokens[1:]):
            raise ValueError("Invalid state token")

    def _product(self, product, tokenized):
        ids = (BOS_TOKEN, *self.tokenizer.encode(product, tokenized=tokenized))
        self._validate(ids)
        if len(ids) == 1:
            raise ValueError("Empty product")
        return ids

    def initial_state(self, product: str, *, tokenized=False, sampling=SamplingConfig(),
                      seed=42, view_index=0, run_index=0):
        """Zero-based view and run indices, matching the file sampler."""
        if any(type(i) is not int or i < 0 for i in (view_index, run_index)):
            raise ValueError("Expected nonnegative view and run indices")
        ids = self._product(product, tokenized)
        return EditState(ids, ids, 0.0, 0, _mix_child_seed(seed, view_index, run_index + 1),
                         sampling, self.checkpoint_sha256, len(ids))

    def _check(self, state):
        if state.checkpoint_sha256 != self.checkpoint_sha256:
            raise ValueError("Checkpoint mismatch")
        self._validate(state.product)
        self._validate(state.tokens)
        if not len(state.tokens) <= state.width <= self.model.max_seq_len:
            raise ValueError("Invalid padded width")

    def _inputs(self, state):
        self._check(state)
        cached = self._cached
        if cached is None or cached[0] != state.product:
            product = torch.tensor([state.product], device=self.device)
            mask = product == PAD_TOKEN
            cached = (state.product, product, self.model.encode_product(product, mask), mask)
            self._cached = cached
        x = torch.tensor([state.tokens + (PAD_TOKEN,) * (state.width - len(state.tokens))],
                         device=self.device)
        return (x, *cached[1:])

    @torch.inference_mode()
    def predict_rates(self, state: EditState, *, t=None) -> RatePrediction:
        time = state.t if t is None else float(t)
        if t is not None and not 0 <= time <= 1:
            raise ValueError("Time must be in [0,1]")
        x, _, memory, mask = self._inputs(state)
        times = torch.tensor([[time]], dtype=torch.float, device=self.device)
        rates, logits = self.model(x, times, x == PAD_TOKEN, product_memory=memory,
                                   product_memory_padding_mask=mask)
        probs, norm = legal_token_log_probs(logits)
        insert, delete = edit_position_masks(x)
        insert = insert & torch.isfinite(norm)
        n = len(state.tokens)
        return RatePrediction((rates[..., 0].exp() * insert)[0, :n],
                              (rates[..., 1].exp() * delete)[0, :n],
                              probs[0, :n].exp(), insert[0, :n], delete[0, :n])

    @torch.inference_mode()
    def advance(self, state: EditState, n_steps: int) -> EditTrajectory:
        """Advance by at most n_steps on the original grid; never reset seed or origin."""
        if type(n_steps) is not int or n_steps < 0:
            raise ValueError("Expected a nonnegative number of steps")
        x, product, memory, mask = self._inputs(state)
        stop = min(state.step + n_steps, state.sampling.n_steps)
        records = {0: []}
        sample_branches(
            self.model, product, [state.seed], memory, mask,
            max_seq_len=self.model.max_seq_len, changed_state_bonus=CHANGED_STATE_BONUS,
            resume_tokens=x, start_step=state.step, start_time=state.t, stop_step=stop,
            trace_steps=records, record_actions=True, **asdict(state.sampling),
        )
        return EditTrajectory.from_records(state, records[0])

    def apply_edit(self, state: EditState, action: EditAction) -> EditState:
        """Apply a single external action without advancing time or changing the seed."""
        self._check(state)
        pos, token = action.position, action.token_id
        ids = state.tokens
        if type(pos) is not int or not 0 <= pos < len(ids):
            raise ValueError("Position outside sequence")
        if action.operation == "insert":
            if (type(token) is not int or token not in self.tokenizer.id2token
                    or token in FORBIDDEN_OUTPUT_TOKEN_IDS):
                raise ValueError("Invalid insertion token")
            ids = ids[:pos + 1] + (token,) + ids[pos + 1:]
        elif action.operation == "delete":
            if pos == 0 or token is not None:
                raise ValueError("Deletion requires a non-BOS position and no token")
            ids = ids[:pos] + ids[pos + 1:]
        else:
            raise ValueError("This checkpoint supports only insert and delete")
        self._validate(ids)
        return replace(state, tokens=ids, width=len(ids))

    def generate(self, product: str | list[str], *, tokenized=False, n_runs=9,
                 sampling=SamplingConfig(), seed=42, view_offset=0,
                 aggregation_mode="view_support", return_trajectories=False) -> Generation:
        """One product or its ordered views. No augmentation or target lookup."""
        views = [product] if isinstance(product, str) else list(product)
        if not views or type(n_runs) is not int or n_runs < 1:
            raise ValueError("Expected views and a positive run count")
        if type(view_offset) is not int or view_offset < 0:
            raise ValueError("Expected nonnegative view offset")
        products = [self._product(view, tokenized) for view in views]
        raw, paths = [], [] if return_trajectories else None
        for start in range(0, len(products), 32):
            batch = products[start:start + 32]
            traces = {i: [] for i in range(len(batch) * n_runs)} if return_trajectories else None
            out, seeds = sample_batch(self.model, [p[1:] for p in batch],
                                      self.device, sampling, n_runs, seed,
                                      view_offset + start, traces=traces)
            rows = out.cpu().tolist()
            width = max(map(len, batch))
            for i, origin in enumerate(batch):
                indices = range(i * n_runs, (i + 1) * n_runs)
                raw.append([self.tokenizer.decode(t for t in rows[j] if t not in (BOS_TOKEN, PAD_TOKEN))
                            for j in indices])
                if paths is not None:
                    initial = EditState(origin, origin, 0.0, 0, seeds[i * n_runs],
                                        sampling, self.checkpoint_sha256, width)
                    paths.append([EditTrajectory.from_records(replace(initial, seed=seeds[j]), traces[j])
                                  for j in indices])
        ranked, invalid = rank_views(raw, aggregation_mode)
        return Generation(raw, ranked, invalid, paths)
