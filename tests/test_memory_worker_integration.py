import ast
import importlib
import sys
import types
from pathlib import Path

import pytest

_MODULE_NAME = "SpecEmbedding.utils.task_memory_budget"


class _FakeRandom:
    def __init__(self, name, calls):
        self._name = name
        self._calls = calls

    def seed(self, value):
        self._calls.append((self._name, value))


def _load_seed_worker(monkeypatch, protect_current_worker, calls):
    source_path = Path(__file__).resolve().parents[1] / "train_align.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "seed_worker"
    )
    isolated = ast.Module(body=[function], type_ignores=[])

    def initial_seed():
        calls.append(("torch.initial_seed",))
        return 2**32 + 17

    namespace = {
        "torch": types.SimpleNamespace(initial_seed=initial_seed),
        "np": types.SimpleNamespace(random=_FakeRandom("numpy.seed", calls)),
        "random": _FakeRandom("python.seed", calls),
    }
    exec(compile(isolated, str(source_path), "exec"), namespace)

    package = types.ModuleType("SpecEmbedding")
    package.__path__ = []
    utils_package = types.ModuleType("SpecEmbedding.utils")
    utils_package.__path__ = []
    protection_module = types.ModuleType(_MODULE_NAME)
    protection_module.protect_current_worker = protect_current_worker
    monkeypatch.setitem(sys.modules, "SpecEmbedding", package)
    monkeypatch.setitem(sys.modules, "SpecEmbedding.utils", utils_package)
    monkeypatch.setitem(sys.modules, _MODULE_NAME, protection_module)
    return namespace["seed_worker"], calls


def test_worker_protection_runs_before_rng_seeding(monkeypatch):
    events = []

    def protect_current_worker():
        events.append(("protect",))

    seed_worker, _ = _load_seed_worker(monkeypatch, protect_current_worker, events)
    seed_worker(4)

    assert events == [
        ("protect",),
        ("torch.initial_seed",),
        ("numpy.seed", 17),
        ("python.seed", 17),
    ]


def test_worker_protection_failure_stops_before_rng_calls(monkeypatch):
    events = []

    def protect_current_worker():
        events.append(("protect",))
        raise RuntimeError("worker memory budget rejected")

    seed_worker, _ = _load_seed_worker(monkeypatch, protect_current_worker, events)

    with pytest.raises(RuntimeError, match="worker memory budget rejected"):
        seed_worker(4)

    assert events == [("protect",)]


def test_unconfigured_worker_keeps_original_seed_calls_and_values(monkeypatch):
    monkeypatch.delenv("SPECEMBED_MEMORY_BUDGET_PROTOCOL", raising=False)
    memory_budget = importlib.import_module(_MODULE_NAME)
    events = []

    def protect_current_worker():
        memory_budget.protect_current_worker()
        events.append(("protect",))

    seed_worker, _ = _load_seed_worker(monkeypatch, protect_current_worker, events)
    seed_worker(4)

    assert events == [
        ("protect",),
        ("torch.initial_seed",),
        ("numpy.seed", 17),
        ("python.seed", 17),
    ]
