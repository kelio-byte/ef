"""Immutable K=1 snapshots. Indices include BOS; insertions follow their anchor."""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path


@dataclass(frozen=True)
class SamplingConfig:
    n_steps: int = 100
    n_children: int = 2
    child_selection_backend: str = "auto"

    def __post_init__(self):
        for value in self.n_steps, self.n_children:
            if type(value) is not int or value < 1:
                raise ValueError("n_steps and n_children must be positive integers")
        if self.child_selection_backend not in ("auto", "cpu"):
            raise ValueError("Unknown selection backend")


@dataclass(frozen=True)
class EditAction:
    operation: str
    position: int
    token_id: int | None = None


@dataclass(frozen=True)
class EditState:
    product: tuple[int, ...]
    tokens: tuple[int, ...]
    t: float
    step: int
    seed: int
    sampling: SamplingConfig
    checkpoint_sha256: str
    width: int

    def __post_init__(self):
        object.__setattr__(self, "product", tuple(self.product))
        object.__setattr__(self, "tokens", tuple(self.tokens))
        if type(self.step) is not int or not 0 <= self.step <= self.sampling.n_steps:
            raise ValueError("Step outside the sampling grid")
        # The baseline accumulates float32 h in Python until the final step.
        if not 0 <= self.t <= 1.000001:
            raise ValueError("Time outside the sampling grid")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Expected a nonnegative int64 branch seed")

    def to_json(self):
        return json.dumps(asdict(self), allow_nan=False)

    @classmethod
    def from_json(cls, text):
        values = json.loads(text)
        options = values["sampling"]
        if options.pop("time_grid", "uniform") != "uniform":
            raise ValueError("Cannot resume a non-uniform legacy trajectory on the fixed grid")
        values["sampling"] = SamplingConfig(**{k: options[k] for k in
                                              ("n_steps", "n_children", "child_selection_backend")})
        return cls(**values)


@dataclass(frozen=True)
class EditTransition:
    before: EditState
    actions: tuple[EditAction, ...]
    after: EditState
    selected_child: int
    h: float
    truncated: int


@dataclass(frozen=True)
class EditTrajectory:
    initial_state: EditState
    transitions: tuple[EditTransition, ...]

    @property
    def final_state(self):
        return self.transitions[-1].after if self.transitions else self.initial_state

    def at(self, step: int):
        """Access an absolute sampling step, also for partial trajectories."""
        if not self.initial_state.step <= step <= self.final_state.step:
            raise IndexError(step)
        index = step - self.initial_state.step
        return self.transitions[index - 1].after if index else self.initial_state

    @classmethod
    def from_records(cls, initial, records):
        state = initial
        transitions = []
        for record in records:
            after = replace(state, tokens=tuple(record["after_ids"]), t=record["t_end"],
                            step=state.step + 1, seed=record["seed"], width=record["width"])
            actions = tuple(EditAction(*event) for event in record["events"])
            length = len(state.tokens) + sum(1 if a.operation == "insert" else -1 for a in actions)
            transitions.append(EditTransition(state, actions, after, record["selected_child"],
                                              record["h"], length - len(after.tokens)))
            state = after
        return cls(initial, tuple(transitions))

    def save(self, path):
        records = [dict(after_ids=t.after.tokens, t_end=t.after.t, seed=t.after.seed,
                        width=t.after.width, selected_child=t.selected_child, h=t.h,
                        events=[(a.operation, a.position, a.token_id) for a in t.actions])
                   for t in self.transitions]
        with Path(path).open("x") as stream:
            json.dump(dict(version=1, initial=asdict(self.initial_state), records=records),
                      stream, allow_nan=False)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data["version"] != 1:
            raise ValueError("Unsupported trajectory version")
        return cls.from_records(EditState.from_json(json.dumps(data["initial"])), data["records"])
