"""Process-local tool factories. Listing tools never imports model dependencies."""
from collections.abc import Callable
from threading import RLock


def _edit_flows(**options):
    from .edit_flows.api import EditFlowAPI

    return EditFlowAPI(**options)


def _molecule_analysis():
    from .molecule_analysis import api

    return api


def _forward_prediction(**options):
    from .forward_prediction.api import ForwardPredictionAPI

    return ForwardPredictionAPI(**options)


_factories = {
    "edit_flows": _edit_flows,
    "forward_prediction": _forward_prediction,
    "molecule_analysis": _molecule_analysis,
}
_instances = {}
_lock = RLock()


def register_tool(name: str, factory: Callable) -> None:
    """Register a trusted constructor without instantiating it."""
    if not isinstance(name, str) or not name.strip() or not callable(factory):
        raise ValueError("Expected a tool name and a callable factory")
    with _lock:
        if name in _factories:
            raise ValueError(f"Tool already registered: {name}")
        _factories[name] = factory


def list_tools() -> tuple[str, ...]:
    with _lock:
        return tuple(sorted(_factories))


def get_tool(name: str, **options):
    """Reuse one instance per name and set of hashable constructor arguments."""
    with _lock:
        if name not in _factories:
            raise KeyError(f"Unknown tool: {name}")
        if name in ("edit_flows", "forward_prediction"):
            options.setdefault("device", "cpu")
        key = (name, tuple(sorted(options.items())))
        if key not in _instances:
            _instances[key] = _factories[name](**options)
        return _instances[key]


def clear_tools() -> None:
    """Drop cached references without invalidating instances held by callers."""
    with _lock:
        _instances.clear()
