import ast
import pickle
import random
import sys
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace

import pytest


def _validation_source_nodes():
    source_path = Path(__file__).resolve().parents[1] / "SpecEmbedding/utils/retrieval_validation.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    callback = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_protect_retrieval_validation_worker"
    )
    validator = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AlignmentRetrievalValidator"
    )
    loader = next(
        node
        for node in validator.body
        if isinstance(node, ast.FunctionDef) and node.name == "molecule_loader"
    )
    return source_path, callback, loader


def _compile_callback(import_hook, monkeypatch):
    source_path, callback_node, _ = _validation_source_nodes()
    module_name = f"_validation_worker_callback_test_{id(import_hook)}"
    module = ModuleType(module_name)
    module.__dict__["__builtins__"] = {"__import__": import_hook}
    monkeypatch.setitem(sys.modules, module_name, module)
    code = compile(ast.Module(body=[callback_node], type_ignores=[]), str(source_path), "exec")
    exec(code, module.__dict__)
    return module.__dict__[callback_node.name]


def test_callback_lazily_calls_guard_without_rng_changes_or_arguments(monkeypatch):
    imports = []
    guard_calls = []

    def guard():
        guard_calls.append(())

    def import_hook(name, globals_, locals_, fromlist, level):
        imports.append((name, tuple(fromlist), level))
        assert name == "SpecEmbedding.utils.task_memory_budget"
        return SimpleNamespace(protect_current_worker=guard)

    callback = _compile_callback(import_hook, monkeypatch)
    assert imports == []
    rng_state = random.getstate()

    callback(worker_id=7)

    assert imports == [("SpecEmbedding.utils.task_memory_budget", ("protect_current_worker",), 0)]
    assert guard_calls == [()]
    assert random.getstate() == rng_state
    assert pickle.loads(pickle.dumps(callback)) is callback


def test_callback_propagates_guard_failure(monkeypatch):
    failure = RuntimeError("worker budget registration failed")

    def guard():
        raise failure

    def import_hook(name, globals_, locals_, fromlist, level):
        assert name == "SpecEmbedding.utils.task_memory_budget"
        return SimpleNamespace(protect_current_worker=guard)

    callback = _compile_callback(import_hook, monkeypatch)

    with pytest.raises(RuntimeError, match="worker budget registration failed"):
        callback(worker_id=2)


def test_molecule_loader_preserves_settings_and_installs_callback():
    source_path, callback_node, loader_node = _validation_source_nodes()
    loader_calls = []
    collate = object()
    result = object()

    def fake_loader(dataset, **kwargs):
        loader_calls.append((dataset, kwargs))
        return result

    def import_hook(name, globals_, locals_, fromlist, level):
        assert name == "SpecEmbedding.utils.task_memory_budget"
        return SimpleNamespace(protect_current_worker=lambda: None)

    namespace = {"__name__": "retrieval_validation_test", "DataLoader": fake_loader, "mol_collate_fn": collate}
    namespace["__builtins__"] = {"__import__": import_hook}
    code = compile(ast.Module(body=[callback_node, loader_node], type_ignores=[]), str(source_path), "exec")
    exec(code, namespace)

    molecules = object()
    generator = object()
    settings = SimpleNamespace(mol_batch_size=32, num_workers=4)
    validator = SimpleNamespace(molecules=molecules, settings=settings)
    returned_loader = MethodType(namespace["molecule_loader"], validator)(generator)

    assert returned_loader is result
    assert len(loader_calls) == 1
    dataset, kwargs = loader_calls[0]
    assert dataset is molecules
    assert kwargs == {
        "batch_size": 32,
        "num_workers": 4,
        "shuffle": False,
        "collate_fn": collate,
        "generator": generator,
        "worker_init_fn": namespace[callback_node.name],
    }
