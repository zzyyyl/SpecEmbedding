from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from SpecEmbedding.utils import pairwise_pressure_probe as pressure


def _write_source(root: Path, relative: str, value: bytes) -> dict:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return {"path": str(path.resolve()), "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}


def _int64_hash(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(int(value).to_bytes(8, "little", signed=True))
    return digest.hexdigest()


def test_source_rebinding_requires_identical_relative_bytes_and_records_paths(tmp_path):
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    bindings = {"root": str(old_root), "files": {}}
    for relative, content in (
        ("SpecEmbedding/core.py", b"fixed-core"),
        ("params.yaml", b"frozen-params"),
    ):
        bindings["files"][relative] = _write_source(old_root, relative, content)
        _write_source(new_root, relative, content)
    params = bindings["files"].pop("params.yaml")
    bindings["params"] = params

    receipt = pressure.compare_bound_source_tree(bindings, new_root)

    assert receipt["all_relative_files_match"] is True
    assert receipt["file_count_including_params"] == 2
    paths = {item["relative_path"]: item for item in receipt["path_compatibility"]}
    assert paths["SpecEmbedding/core.py"]["path_changed"] is True
    assert paths["params.yaml"]["path_changed"] is True
    assert paths["SpecEmbedding/core.py"]["old_path"] != paths["SpecEmbedding/core.py"]["new_path"]

    (new_root / "SpecEmbedding/core.py").write_bytes(b"modified-core")
    with pytest.raises(ValueError, match="changed"):
        pressure.compare_bound_source_tree(bindings, new_root)


def test_execution_root_must_be_the_frozen_r6_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pressure.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="8c891b4\n"),
    )
    with pytest.raises(ValueError, match="Expected frozen R6 commit"):
        pressure._verify_r6_commit(tmp_path)


def test_r3_pairwise_source_comment_change_fails_before_ast_compatibility(tmp_path):
    old_root = tmp_path / "r3-source"
    new_root = tmp_path / "current-source"
    receipts = {}
    core = (
        "MEMORY_PROTOCOL_ENV = 'x'\nSMILES_LENGTH_BINS = ()\nSMILES_TAIL_COUNT = 0\n"
        "def _proc_memory_bytes(): pass\n"
        "def _require(): pass\n"
        "def _active_memory_guard_report(): pass\n"
        "def _require_protected_launch(): pass\n"
        "def candidate_smiles_length_census(): pass\n"
        "def validate_guard_limits(): pass\n"
    )
    for relative in pressure.SHAPE_CODE_FILES:
        old_content = f"unchanged: {relative}\n".encode()
        current_content = old_content
        if relative == "SpecEmbedding/utils/pairwise_resource_probe.py":
            old_content = f"# R3 frozen comment\n{core}".encode()
            current_content = f"# changed comment only\n{core}".encode()
        receipts[relative] = _write_source(old_root, relative, old_content)
        _write_source(new_root, relative, current_content)
    old_pairwise_path = Path(receipts["SpecEmbedding/utils/pairwise_resource_probe.py"]["path"])
    old_pairwise_path.write_text(f"# edited old comment only\n{core}", encoding="utf-8")

    shape_result = {"source_and_input_bindings": {"source_files": receipts}}

    with pytest.raises(ValueError, match="Bound R3 original pairwise source changed"):
        pressure.validate_shape_source_compatibility(shape_result, new_root)


def test_cli_from_new_checkout_activates_r6_before_core_guard_import(tmp_path):
    checkout = tmp_path / "new-helper-checkout"
    source_root = tmp_path / "frozen-r6"
    helper_dir = checkout / "SpecEmbedding" / "utils"
    for root in (checkout, source_root):
        package = root / "SpecEmbedding"
        (package / "utils").mkdir(parents=True)
        (package / "__init__.py").write_text("\n", encoding="utf-8")
        (package / "utils" / "__init__.py").write_text("\n", encoding="utf-8")
    (checkout / "SpecEmbedding" / "utils" / "task_memory_budget.py").write_text(
        "SOURCE_ROOT = 'new-helper-checkout'\n", encoding="utf-8"
    )
    (source_root / "SpecEmbedding" / "utils" / "task_memory_budget.py").write_text(
        "SOURCE_ROOT = 'frozen-r6'\n", encoding="utf-8"
    )

    project_root = Path(__file__).resolve().parents[1]
    shutil.copyfile(
        project_root / "SpecEmbedding" / "utils" / "pairwise_pressure_probe.py",
        helper_dir / "pairwise_pressure_probe.py",
    )
    shutil.copyfile(project_root / "probe_pairwise_pressure.py", checkout / "probe_pairwise_pressure.py")
    script = """
import sys
from pathlib import Path
from probe_pairwise_pressure import _load_pressure_module

module = _load_pressure_module()
source_root = Path(sys.argv[1]).resolve()
module._verify_r6_commit = lambda root: 'synthetic-r6'

class Core:
    def _run_bounded_phase(self, label, seconds, function, **kwargs):
        from SpecEmbedding.utils import task_memory_budget
        assert task_memory_budget.SOURCE_ROOT == 'frozen-r6'
        print(Path(task_memory_budget.__file__).resolve())
        return {'state': 'contract-passed'}

module._load_core_from_root = lambda *args, **kwargs: Core()
result = module.run_pressure_probe(source_root=source_root, max_seconds=1)
assert result['state'] == 'contract-passed'
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(source_root)],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert Path(result.stdout.strip()).is_relative_to(source_root.resolve())


def test_cli_prints_reported_output_root_directory(monkeypatch, capsys, tmp_path):
    output_root = str(tmp_path / "pressure-output")
    monkeypatch.setattr(
        pressure,
        "run_pressure_probe",
        lambda **kwargs: {
            "state": "complete_resource_only_pressure_probe",
            "output_root": output_root,
            "elapsed_seconds": 1.5,
        },
    )

    exit_code = pressure.main([
        "--prepare-manifest", "prepare.json",
        "--shape-result", "shape.json",
        "--shape-status", "shape-status.json",
        "--source-root", "R6",
        "--output-root", output_root,
        "--device", "cuda:0",
        "--expected-gpu-uuid", "GPU-test",
    ])

    printed = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert printed["output_root"] == output_root
    assert printed["output_root"].endswith("pressure-output")


def test_dataset_to_raw_query_pairs_are_a_full_permutation_and_match_shape_batch():
    dataset_to_raw = list(reversed(range(128)))
    selected_dataset = [127, 0, 64] + [
        index for index in range(128) if index not in {127, 0, 64}
    ]
    selected_raw = [dataset_to_raw[index] for index in selected_dataset]
    shape = {
        "row_shape_bounds": {
            "dataset_to_raw_query_sha256_le_int64": _int64_hash(dataset_to_raw),
        },
        "registered_epoch1_sampler": {
            "maximum_bound_batch": {
                "dataset_indices": selected_dataset,
                "raw_query_indices": selected_raw,
            },
        },
    }

    result = pressure.validate_shape_dataset_pairing(dataset_to_raw, shape)

    assert result["permutation_verified"] is True
    assert result["selected_batch_pairing_verified"] is True
    shape["registered_epoch1_sampler"]["maximum_bound_batch"]["raw_query_indices"][0] = 1000
    with pytest.raises(ValueError, match="pair differs"):
        pressure.validate_shape_dataset_pairing(dataset_to_raw, shape)


def test_shape_batch_contract_checks_padding_mask_and_exact_negative_budget():
    pressure.validate_stress_batch_contract(
        batch_size=128,
        token_width=100,
        mask_is_bool=True,
        all_masked_rows=0,
        negative_counts=[16] * 128,
    )

    with pytest.raises(ValueError, match="padding mask"):
        pressure.validate_stress_batch_contract(
            batch_size=128, token_width=100, mask_is_bool=False,
            all_masked_rows=0, negative_counts=[16] * 128,
        )
    with pytest.raises(ValueError, match="empty spectrum"):
        pressure.validate_stress_batch_contract(
            batch_size=128, token_width=100, mask_is_bool=True,
            all_masked_rows=1, negative_counts=[16] * 128,
        )
    with pytest.raises(ValueError, match="16 stress negatives"):
        pressure.validate_stress_batch_contract(
            batch_size=128, token_width=100, mask_is_bool=True,
            all_masked_rows=0, negative_counts=[16] * 127 + [15],
        )


def test_production_cpu_collate_accepts_small_and_empty_natural_negative_pools():
    import numpy as np
    import torch
    from torch_geometric.data import Data

    from SpecEmbedding.data.datasets_candidates import CandidateExample, candidate_align_collate_fn
    from SpecEmbedding.utils.graphormer_probe import summarize_candidate_batch
    from SpecEmbedding.utils.training_candidates import NegativeCandidates

    def graph(index):
        return Data(
            x=torch.tensor([[index + 1]], dtype=torch.long),
            edge_index=torch.empty((2, 0), dtype=torch.long),
        )

    examples = []
    cursor = 0
    for raw_query, negative_count in enumerate((0, 3, 16)):
        anchor = (
            torch.zeros((1, 100), dtype=torch.float32),
            torch.zeros((1, 100), dtype=torch.float32),
            torch.zeros((1, 100), dtype=torch.bool),
            [graph(100 + raw_query)],
            [f"target-{raw_query}"],
        )
        molecule_indices = np.arange(cursor, cursor + negative_count, dtype=np.int32)
        source_positions = np.arange(negative_count, dtype=np.int16)
        identities = tuple(f"negative-{index}" for index in molecule_indices)
        sampled = NegativeCandidates(molecule_indices, source_positions, identities)
        negative_graphs = [graph(int(index)) for index in molecule_indices]
        examples.append(CandidateExample(anchor, negative_graphs, sampled, raw_query))
        cursor += negative_count

    batch = candidate_align_collate_fn(examples)
    report = summarize_candidate_batch(
        batch, expected_queries=3, max_negatives=16
    ).as_dict()
    observed_counts = (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist()

    assert observed_counts == [0, 3, 16]
    assert report["logical_queries"] == 3
    assert report["negative_graphs"] == 19
    assert report["negative_min"] == 0
    assert report["negative_max"] == 16


def test_seeded_stress_rebuild_repeats_tiny_augmented_anchor(monkeypatch):
    import numpy as np

    from SpecEmbedding.data.datasets_align import AlignGraphDataset
    from SpecEmbedding.utils.pairwise_resource_probe import SAMPLER_SEED, _seed_cpu

    spectrum = {
        "mz": np.array([500, 100, 200, 300, 400, 600], dtype=np.float32),
        "intensity": np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float32),
        "mask": np.zeros(6, dtype=np.bool_),
        "smiles": "CC",
    }
    base = AlignGraphDataset(
        data={"CC": [spectrum]},
        keys=np.array(["CC"], dtype=object),
        n_views=1,
        is_augment=True,
        augment_config={
            "prob": 1.0,
            "removal_max": 0.5,
            "removal_intensity": 0.95,
            "rate_intensity": 0.25,
            "node_drop_rate": 0.0,
            "edge_mask_rate": 0.0,
            "edge_mask_mode": "independent_rows",
        },
        full_spectra=True,
        graph_policy="rdkit_sanitized",
    )
    monkeypatch.setattr(
        pressure, "_shape_stress_batch", lambda context, _shape: context.full_spectrum_item(0)
    )
    core = SimpleNamespace(SAMPLER_SEED=SAMPLER_SEED, _seed_cpu=_seed_cpu)

    first, first_label = pressure._seeded_shape_stress_batch(core, base, {})
    second, second_label = pressure._seeded_shape_stress_batch(core, base, {})

    assert SAMPLER_SEED == 42
    assert first_label == second_label == "CC"
    for key in ("mz", "intensity", "mask"):
        assert np.array_equal(first[key], second[key])
    assert np.array_equal(first["mask"], np.array([False, False, False, False, True, True]))
    assert not np.array_equal(first["intensity"], spectrum["intensity"])


@dataclass
class _StressSpec:
    role: str
    candidate_index: int | None
    source_position: int | None
    identity_2d: str
    smiles: str
    smiles_length: int


def test_stress_specs_preserve_real_distinct_negative_2d_identities():
    valid = [
        _StressSpec("positive", None, None, "POSITIVE", "CC", 2),
        _StressSpec("negative", 11, 0, "NEG_A", "CCC", 3),
        _StressSpec("negative", 12, 1, "NEG_B", "CCCC", 4),
    ]
    pressure.validate_stress_identity_specs(valid, negative_count=2)

    duplicate_identity = [valid[0], valid[1], _StressSpec("negative", 13, 2, "NEG_A", "CCO", 3)]
    with pytest.raises(ValueError, match="duplicate"):
        pressure.validate_stress_identity_specs(duplicate_identity, negative_count=2)
    target_as_negative = [valid[0], valid[1], _StressSpec("negative", 13, 2, "POSITIVE", "CCO", 3)]
    with pytest.raises(ValueError, match="positive identity"):
        pressure.validate_stress_identity_specs(target_as_negative, negative_count=2)


class _FakeTensor:
    def __init__(self, elements: int, bytes_per_element: int):
        self.elements = elements
        self.bytes_per_element = bytes_per_element

    def numel(self):
        return self.elements

    def element_size(self):
        return self.bytes_per_element


class _FakeGraph:
    def __init__(self, elements: int):
        self.values = {"x": _FakeTensor(elements, 4), "edge_index": _FakeTensor(elements * 2, 8)}

    def to_dict(self):
        return self.values


class _FakeBaseDataset:
    def __init__(self):
        self.graph_cache_size = 0
        self._mol_cache = OrderedDict()

    def get_mol_graph(self, label, smiles=None):
        raise AssertionError("Positive graph cache path is not used by this synthetic test")


class _FakeLruDataset:
    def __init__(self, capacity: int):
        self.graph_cache_size = capacity
        self._graphs = OrderedDict()
        self.base = _FakeBaseDataset()

    def _graph(self, molecule: int):
        if molecule in self._graphs:
            graph = self._graphs.pop(molecule)
            self._graphs[molecule] = graph
            return graph
        graph = _FakeGraph(molecule)
        if self.graph_cache_size:
            self._graphs[molecule] = graph
            if len(self._graphs) > self.graph_cache_size:
                self._graphs.popitem(last=False)
        return graph


def test_cache_telemetry_tracks_tensor_bytes_hits_evictions_and_entry_cap():
    dataset = _FakeLruDataset(capacity=2)
    pressure.instrument_candidate_graph_cache(dataset)

    dataset._graph(1)
    dataset._graph(2)
    dataset._graph(1)
    dataset._graph(3)

    counters = dataset._pressure_cache_counters
    assert len(dataset._graphs) == 2
    assert counters["observed_max_entries"] == 2
    assert counters["hits"] == 1
    assert counters["misses"] == 3
    assert counters["evictions"] == 1
    assert counters["tensor_bytes"] == pressure.graph_tensor_bytes(dataset._graphs[1]) + pressure.graph_tensor_bytes(
        dataset._graphs[3]
    )
    assert counters["tensor_bytes"] > 0


def test_cache_sidecar_snapshot_reports_positive_graph_lru_separately():
    dataset = _FakeLruDataset(capacity=2)
    dataset.base.graph_cache_size = 2

    def get_mol_graph(label, smiles=None):
        key = label if smiles is None else (label, smiles)
        if key in dataset.base._mol_cache:
            graph = dataset.base._mol_cache.pop(key)
            dataset.base._mol_cache[key] = graph
            return graph
        graph = _FakeGraph(int(label))
        dataset.base._mol_cache[key] = graph
        if len(dataset.base._mol_cache) > dataset.base.graph_cache_size:
            dataset.base._mol_cache.popitem(last=False)
        return graph

    dataset.base.get_mol_graph = get_mol_graph
    pressure.instrument_candidate_graph_cache(dataset)
    dataset.base.get_mol_graph(1)
    dataset.base.get_mol_graph(2)
    dataset.base.get_mol_graph(1)
    dataset.base.get_mol_graph(3)

    snapshot = pressure._cache_snapshot(SimpleNamespace(inner=dataset), 0, 4, 4)

    assert snapshot["candidate_graph_cache"]["entries"] == 0
    assert snapshot["positive_graph_cache"]["entries"] == 2
    assert snapshot["positive_graph_cache"]["entry_cap"] == 2
    assert snapshot["positive_graph_cache"]["tensor_bytes"] == (
        pressure.graph_tensor_bytes(dataset.base._mol_cache[1])
        + pressure.graph_tensor_bytes(dataset.base._mol_cache[3])
    )
    assert snapshot["positive_graph_cache"]["hits"] == 1
    assert snapshot["positive_graph_cache"]["misses"] == 3
    assert snapshot["positive_graph_cache"]["evictions"] == 1


def test_reconstructed_graph_stats_and_arbitrary_bound_fail_closed_on_difference():
    expected = {
        "logical_queries": 128,
        "positive_graphs": 128,
        "negative_graphs": 2048,
        "total_graphs": 2176,
        "maximum_graphs_for_B128_N16": 2176,
        "actual_unaugmented_graph_tensor_counts": {"total_nodes": 114437, "total_directed_edges": 237562},
        "string_length_node_upper_bound_for_this_batch": 281200,
        "simple_graph_directed_edge_theoretical_ceiling_for_this_batch": 51181392,
        "graph_policy": "rdkit_sanitized; no Chem.AddHs; unaugmented production smiles_to_graph tensors",
    }
    assert pressure.compare_reconstructed_shape(expected, expected)["mismatches"] == []
    with pytest.raises(ValueError, match="exactly match"):
        pressure.compare_reconstructed_shape({**expected, "total_graphs": 2175}, expected)

    arbitrary = {"logical_queries": 128, "node_upper_bound": 509200,
                 "scope": "order-independent sum of largest query bounds"}
    summary = pressure.summarize_arbitrary_b128_bound(arbitrary)
    assert summary["simple_graph_directed_edge_ceiling"] == 509200 * 509199
    assert summary["materialized"] is False
    assert "not an observed" in summary["interpretation"]

