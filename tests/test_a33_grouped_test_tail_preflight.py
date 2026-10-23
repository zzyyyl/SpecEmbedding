from __future__ import annotations

import copy
import hashlib
import os
import resource
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from SpecEmbedding.utils import a33_grouped_tail_preflight as preflight
from SpecEmbedding.utils import task_memory_budget, task_memory_guard


def _execution_settings(*, max_graphs: int = 512, max_padded_pairs: int = 20_000) -> dict:
    return {
        "schema_version": "graphormer-execution-v1",
        "enabled": True,
        "chunking": "greedy_contiguous",
        "max_graphs": max_graphs,
        "max_padded_pairs": max_padded_pairs,
        "activation_checkpoint": False,
        "use_reentrant": False,
        "preserve_rng_state": False,
        "device_anchor": "chunk_x",
        "graph_order": "input",
        "relation_slice": "packed_contiguous_v1",
        "over_budget": "fail",
    }


def _offset_file(root: Path, name: str, counts: list[int]) -> tuple[Path, str]:
    path = root / f"{name}.bin"
    values = np.empty(len(counts) + 1, dtype="<i8")
    values[0] = 0
    np.cumsum(np.asarray(counts, dtype="<i8"), out=values[1:])
    values.tofile(path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _scan(
    root: Path, node_counts: list[int], edge_counts: list[int], *, pair_budget: int = 20_000,
    max_graphs: int = 512,
) -> dict:
    node_path, node_sha = _offset_file(root, "node_ptr", node_counts)
    edge_path, edge_sha = _offset_file(root, "edge_ptr", edge_counts)
    return preflight.scan_offset_arrays(
        node_path,
        edge_path,
        molecule_count=len(node_counts),
        x_node_count=sum(node_counts),
        edge_count=sum(edge_counts),
        node_ptr_sha256=node_sha,
        edge_ptr_sha256=edge_sha,
        execution_settings=_execution_settings(max_graphs=max_graphs, max_padded_pairs=pair_budget),
        molecule_batch_size=512,
        n_heads=2,
    )


def test_scan_hashes_full_offsets_and_keeps_maximum_representative_and_actual_final_batch(
    tmp_path: Path,
) -> None:
    node_counts = [5] * 1_024 + [3]
    edge_counts = [8] * 512 + [9] * 512 + [4]

    result = _scan(tmp_path, node_counts, edge_counts)

    assert result["state"] == "complete_scan"
    assert result["molecule_count"] == 1_025
    assert result["batch_count"] == 3
    assert result["node_count_min"] == 3
    assert result["node_count_max"] == 5
    assert len(result["full_order_batch_plan_sha256"]) == 64
    assert result["node_ptr"]["read_only_scan"] is True
    assert result["edge_ptr"]["read_only_scan"] is True
    critical_by_index = {batch["batch_index"]: batch for batch in result["critical_batches"]}
    assert list(critical_by_index) == [1, 2]
    assert "max_chunk_padded_pairs" in critical_by_index[1]["critical_reasons"]
    assert result["critical_batch_selection_by_metric"]["max_chunk_padded_pairs"] == {
        "maximum": 18_432,
        "tied_formal_batch_count": 2,
        "selected_batch_index": 1,
        "tie_breaker_key": [18_432, 2_560, 4_608, 2_560, 4_608, 5, 512],
    }
    assert result["maxima_tie_count_unit"] == "formal_order_molecule_batches"
    assert critical_by_index[2]["critical_reasons"] == ["last_molecule_batch"]
    assert critical_by_index[2]["graph_index_start"] == 1_024
    assert critical_by_index[2]["graphs"] == 1
    assert result["critical_selection"]["all_tied_batches_enumerated"] is False
    assert result["critical_selection"]["oom_guarantee"] is False


def test_scan_bounds_more_than_sixteen_tied_max_graph_chunks_and_represents_every_maximum(
    tmp_path: Path,
) -> None:
    node_counts = [nodes for nodes in range(1, 21) for _ in range(512)]
    edge_counts = [edges for edges in range(1, 21) for _ in range(512)]

    result = _scan(tmp_path, node_counts, edge_counts, pair_budget=100_000, max_graphs=128)

    assert result["state"] == "complete_scan"
    assert result["batch_count"] == 20
    assert len(result["full_order_batch_plan_sha256"]) == 64
    assert result["maxima"]["max_chunk_graphs"] == 128
    assert result["maxima_tie_counts"]["max_chunk_graphs"] == 20
    assert result["critical_batch_selection_by_metric"]["max_chunk_graphs"] == {
        "maximum": 128,
        "tied_formal_batch_count": 20,
        "selected_batch_index": 19,
        "tie_breaker_key": [56_448, 2_560, 2_560, 10_240, 10_240, 20, 128],
    }
    assert result["critical_selection"] == {
        "rule": "one actual batch representative per registered maximum plus the actual final formal-order batch",
        "tie_breaker_fields_in_order": [
            "max_chunk_padded_pairs",
            "max_chunk_nodes",
            "max_chunk_edges",
            "nodes",
            "edges",
            "max_graph_nodes",
            "max_chunk_graphs",
        ],
        "tie_breaker_order": "lexicographically largest resource tuple",
        "fully_equal_tie": "earliest formal-order batch",
        "all_tied_batches_enumerated": False,
        "actual_final_batch_always_retained": True,
        "oom_guarantee": False,
    }

    selected_batch_by_index = {batch["batch_index"]: batch for batch in result["critical_batches"]}
    field_by_metric = {
        "max_graph_nodes": "max_graph_nodes",
        "max_batch_nodes": "nodes",
        "max_batch_edges": "edges",
        "max_chunk_padded_pairs": "max_chunk_padded_pairs",
        "max_chunk_nodes": "max_chunk_nodes",
        "max_chunk_edges": "max_chunk_edges",
        "max_chunk_graphs": "max_chunk_graphs",
    }
    assert len(selected_batch_by_index) <= len(result["maxima"]) + 1
    for metric, selection in result["critical_batch_selection_by_metric"].items():
        selected_batch = selected_batch_by_index[selection["selected_batch_index"]]
        assert selected_batch[field_by_metric[metric]] == result["maxima"][metric] == selection["maximum"]
        assert selection["tied_formal_batch_count"] == result["maxima_tie_counts"][metric]

    assert result["critical_batches"][-1]["batch_index"] == 19
    assert "last_molecule_batch" in result["critical_batches"][-1]["critical_reasons"]


def test_scan_uses_earliest_batch_when_maximum_and_tie_break_tuple_are_equal(tmp_path: Path) -> None:
    result = _scan(tmp_path, [5] * 1_024, [8] * 1_024)

    assert result["maxima_tie_counts"]["max_chunk_graphs"] == 2
    assert result["critical_batch_selection_by_metric"]["max_chunk_graphs"] == {
        "maximum": 512,
        "tied_formal_batch_count": 2,
        "selected_batch_index": 0,
        "tie_breaker_key": [18_432, 2_560, 4_096, 2_560, 4_096, 5, 512],
    }
    assert [batch["batch_index"] for batch in result["critical_batches"]] == [0, 1]
    assert "max_chunk_graphs" in result["critical_batches"][0]["critical_reasons"]
    assert "last_molecule_batch" in result["critical_batches"][1]["critical_reasons"]


def test_metadata_plan_matches_production_greedy_contiguous_spans() -> None:
    result = preflight._metadata_batch_plan(
        [1, 2, 7, 2], _execution_settings(max_graphs=3, max_padded_pairs=100)
    )

    assert result == ((0, 2), (2, 3), (3, 4))


def test_formal_zero_worker_collate_path_has_scannable_graph_slices() -> None:
    import torch
    from torch.utils.data import Dataset
    from torch_geometric.data import Data

    from SpecEmbedding.utils.graphormer_execution import GraphormerExecutionSettings

    class SyntheticMolecules(Dataset):
        def __init__(self) -> None:
            self.graphs = []
            for nodes, edges in ((2, 1), (3, 2)):
                self.graphs.append({
                    "graph": Data(
                        x=torch.zeros((nodes, 6), dtype=torch.long),
                        edge_index=torch.zeros((2, edges), dtype=torch.long),
                        edge_attr=torch.zeros((edges, 3), dtype=torch.long),
                    ),
                    "original_idx": len(self.graphs),
                })

        def __len__(self) -> int:
            return len(self.graphs)

        def __getitem__(self, index: int) -> dict:
            return self.graphs[index]

    batch = preflight._batch_from_formal_dataset(SyntheticMolecules(), [0, 1], 512)
    actual = preflight._actual_batch_summary(
        batch,
        batch_index=0,
        global_start=0,
        settings=GraphormerExecutionSettings.from_dict(_execution_settings()),
        n_heads=2,
    )

    assert actual["graphs"] == 2
    assert actual["nodes"] == 5
    assert actual["edges"] == 3
    assert actual["chunk_plan"][0]["graphs"] == 2
    assert actual["chunk_plan"][0]["padded_pairs"] == 32


def test_scan_blocks_when_any_single_graph_exceeds_the_pair_budget(tmp_path: Path) -> None:
    node_counts = [2] * 513
    node_counts[2] = 10
    edge_counts = [1] * 513

    result = _scan(tmp_path, node_counts, edge_counts, pair_budget=100)

    assert result["state"] == "blocked_single_graph_exceeds_pair_budget"
    assert result["over_budget_graph_count"] == 1
    assert result["worst_over_budget_graph"] == {
        "graph_index": 2,
        "graph_nodes": 10,
        "single_graph_padded_pairs": 121,
    }


def test_scan_rejects_offset_hash_mismatch(tmp_path: Path) -> None:
    node_path, node_sha = _offset_file(tmp_path, "node_ptr", [2, 3])
    edge_path, edge_sha = _offset_file(tmp_path, "edge_ptr", [1, 2])

    with pytest.raises(ValueError, match="offset bytes differ"):
        preflight.scan_offset_arrays(
            node_path,
            edge_path,
            molecule_count=2,
            x_node_count=5,
            edge_count=3,
            node_ptr_sha256="0" * 64,
            edge_ptr_sha256=edge_sha,
            execution_settings=_execution_settings(),
            n_heads=2,
        )

    assert len(node_sha) == 64


def test_full_scan_binding_keeps_manifest_payload_separate_from_file_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def write(name: str, payload: bytes) -> Path:
        path = tmp_path / name
        path.write_bytes(payload)
        return path

    checkpoint_path = write("best_model_stage2.pth", b"selected-checkpoint-bytes")
    selection_path = write("alignment_selection.json", b"selection")
    freeze_path = write("selection_freeze.json", b"freeze")
    params_path = write("params.yaml", b"retrieval-validation")
    index_path = write("index.pt", b"synthetic-index-metadata-only")
    input_receipt_path = write("input-receipt.json", b"input-receipt")
    query_manifest_path = write("query-manifest.json", b"query-manifest")
    graph_manifest_path = write("graph-manifest.json", b"graph-manifest")
    graph_audit_path = write("graph-audit.json", b"graph-audit")

    def record(path: Path) -> dict:
        return preflight._file_record(path, preflight.sha256_file(path))

    settings = {"mol_batch_size": 512, "num_workers": 0, "spec_batch_size": 512, "top_k": [1, 5, 10, 20]}
    declared_index_sha = preflight.sha256_file(index_path)
    raw_input_receipt = {
        "input_sha256": {"/synthetic/dataset_manifest.json": "a" * 64},
        "index_sha256": declared_index_sha,
        "molecules": 3,
    }
    inputs = {
        "receipt_payload": raw_input_receipt,
        "input_dir": str(tmp_path),
        "index": record(index_path),
        "index_sha256_declared": declared_index_sha,
        "index_sha256_verified_by_scan": False,
        "index_stat_signature": list(preflight._stat_signature(index_path)),
        "receipt": record(input_receipt_path),
        "manifest": {**record(query_manifest_path), "queries": 17_556},
        "molecules": 3,
        "candidate_type": "mass",
    }
    graph_payload = {
        "files": {
            "x": {"shape": [17, 6]},
            "edge_index": {"shape": [31, 2]},
            "node_ptr": {"sha256": "b" * 64},
            "edge_ptr": {"sha256": "c" * 64},
        }
    }
    graph_binding = {
        "directory": str(tmp_path / "graph-cache"),
        "manifest_payload": graph_payload,
        "manifest": record(graph_manifest_path),
        "audit": record(graph_audit_path),
    }
    source = {"formal_source_commit": "d" * 40, "synthetic": True}
    model = {
        "checkpoint": record(checkpoint_path),
        "checkpoint_sha256_verified": True,
        "checkpoint_hash_seconds": 0.01,
        "selection": record(selection_path),
        "freeze": record(freeze_path),
        "model_config": {
            "graphormer": {"n_heads": 2},
            "graphormer_execution": _execution_settings(),
        },
        "graphormer_relations": {"cache": "synthetic"},
        "source": source,
    }
    params = {"settings": settings, "receipt": {**record(params_path), "retrieval_validation": settings}}
    offsets = {"node_ptr_path": tmp_path / "node_ptr.bin", "edge_ptr_path": tmp_path / "edge_ptr.bin"}

    monkeypatch.setattr(preflight, "verify_outer_memory_guard", lambda: {"task_rss_source": "synthetic-wrapper"})
    monkeypatch.setattr(
        preflight,
        "validate_output_storage_context",
        lambda **_kwargs: {"memory_supervisor_receipt": {"path": "/synthetic/terminal.json"}},
    )
    monkeypatch.setattr(
        preflight,
        "_load_scan_binding",
        lambda **_kwargs: (model, inputs, graph_binding, params, offsets),
    )

    def scan_offsets(*args, **kwargs):
        assert args == (offsets["node_ptr_path"], offsets["edge_ptr_path"])
        assert kwargs["molecule_count"] == 3
        assert kwargs["x_node_count"] == 17
        assert kwargs["edge_count"] == 31
        assert kwargs["node_ptr_sha256"] == "b" * 64
        assert kwargs["edge_ptr_sha256"] == "c" * 64
        assert kwargs["execution_settings"] == _execution_settings()
        assert kwargs["molecule_batch_size"] == 512
        assert kwargs["n_heads"] == 2
        return {"state": "complete_scan", "full_order_batch_plan_sha256": "e" * 64}

    monkeypatch.setattr(preflight, "scan_offset_arrays", scan_offsets)
    monkeypatch.setattr(preflight, "_canonical_source_binding", lambda *_args: source)
    monkeypatch.setattr(preflight, "_process_rss_snapshot", lambda: {"rss_bytes": 1, "hwm_bytes": 1})

    result = preflight.scan_grouped_test_tail(
        checkpoint=checkpoint_path,
        input_dir=tmp_path,
        manifest_path=query_manifest_path,
        selection_freeze=freeze_path,
        params_path=params_path,
        graph_cache=tmp_path / "graph-cache",
        candidate_type="mass",
        expected_source_commit="d" * 40,
        output_dir=tmp_path / "audit-output",
        runtime_root=tmp_path / "runtime-cache",
        memory_supervisor_output_dir=tmp_path / "supervisor",
    )

    assert result["graph_cache"]["manifest_payload"] == graph_payload
    assert result["graph_cache"]["manifest"] == record(graph_manifest_path)
    assert result["input"]["receipt"] == record(input_receipt_path)
    assert result["input"]["receipt_payload"] == raw_input_receipt
    assert result["params"]["receipt"] == params["receipt"]


def test_runtime_scan_binding_requires_exact_selection_input_and_params_receipts() -> None:
    scan = {
        "checkpoint": {"path": "/fixed/checkpoint.pth", "sha256": "a" * 64},
        "selection": {"path": "/fixed/alignment_selection.json", "sha256": "b" * 64},
        "selection_freeze": {"path": "/fixed/freeze.json", "sha256": "c" * 64},
        "input": {
            "receipt": {"path": "/fixed/receipt.json", "sha256": "d" * 64},
            "receipt_payload": {"input_sha256": {"/fixed/dataset_manifest.json": "e" * 64}},
            "index": {"path": "/fixed/index.pt"},
            "index_sha256_declared": "f" * 64,
            "manifest": {"path": "/fixed/query_manifest.json", "sha256": "1" * 64},
        },
        "params": {
            "settings": {"mol_batch_size": 512, "num_workers": 0},
            "receipt": {
                "path": "/fixed/params.yaml",
                "sha256": "2" * 64,
                "retrieval_validation": {"mol_batch_size": 512, "num_workers": 0},
            },
        },
        "source": {"formal_source": {"commit": "3" * 40}, "evaluator_source": {"sha256": "4" * 64}},
        "graphormer_relations": {"relation_sha256": "5" * 64},
    }
    runtime = {
        "model_kind": "graphormer",
        "checkpoint_sha256": scan["checkpoint"]["sha256"],
        "freeze_receipt": scan["selection_freeze"],
        "settings": copy.deepcopy(scan["params"]["settings"]),
        "source": scan["source"]["formal_source"],
        "evaluator": scan["source"]["evaluator_source"],
        "graphormer_binding": scan["graphormer_relations"],
        "binding": {
            "checkpoint": scan["checkpoint"],
            "selection": scan["selection"],
            "input_receipt": scan["input"]["receipt"],
            "index": {"path": scan["input"]["index"]["path"], "sha256": scan["input"]["index_sha256_declared"]},
            "manifest": scan["input"]["manifest"],
            "params": copy.deepcopy(scan["params"]["receipt"]),
            "input_sources": scan["input"]["receipt_payload"]["input_sha256"],
        },
    }

    preflight._validate_runtime_matches_scan(runtime, scan)
    for field, mutate in (
        ("selection", lambda altered: altered["binding"]["selection"].update(sha256="6" * 64)),
        ("input receipt", lambda altered: altered["binding"]["input_receipt"].update(path="/other/receipt.json")),
        ("params receipt", lambda altered: altered["binding"]["params"].update(path="/other/params.yaml")),
    ):
        altered = copy.deepcopy(runtime)
        mutate(altered)
        with pytest.raises(ValueError):
            preflight._validate_runtime_matches_scan(altered, scan)


def test_outer_guard_fails_closed_without_the_supervisor_protocol_marker() -> None:
    with pytest.raises(ValueError, match="protocol marker is absent"):
        preflight.verify_outer_memory_guard(environ={})


def test_outer_guard_accepts_only_matching_pid_starttime_sid_and_finite_rlimits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid, starttime, sid = 41_002, 8_123_456, 40_000
    as_limit, data_limit = 8 * 1024**3, 2 * 1024**3
    read_fd, write_fd = os.pipe()
    environ = {
        task_memory_budget.PROTOCOL_ENV: "1",
        task_memory_budget.MAIN_PID_ENV: str(pid),
        task_memory_budget.MAIN_STARTTIME_ENV: str(starttime),
        task_memory_budget.MAIN_SID_ENV: str(sid),
        task_memory_budget.MAIN_AS_ENV: str(as_limit),
        task_memory_budget.MAIN_DATA_ENV: str(data_limit),
        task_memory_budget.REGISTER_FD_ENV: str(read_fd),
    }
    try:
        monkeypatch.setattr(preflight.os, "getpid", lambda: pid)
        monkeypatch.setattr(preflight.os, "getsid", lambda _pid: sid)
        monkeypatch.setattr(
            task_memory_guard,
            "read_process_identity",
            lambda: SimpleNamespace(pid=pid, starttime=starttime),
        )
        monkeypatch.setattr(
            preflight.resource,
            "getrlimit",
            lambda which: (as_limit, as_limit) if which == resource.RLIMIT_AS else (data_limit, data_limit),
        )

        result = preflight.verify_outer_memory_guard(environ=environ)
        monkeypatch.setattr(
            preflight.resource,
            "getrlimit",
            lambda which: (as_limit - 1, as_limit - 1)
            if which == resource.RLIMIT_AS
            else (data_limit, data_limit),
        )
        with pytest.raises(ValueError, match="RLIMIT_AS differs"):
            preflight.verify_outer_memory_guard(environ=environ)
    finally:
        os.close(read_fd)
        os.close(write_fd)

    assert result["pid"] == pid
    assert result["starttime"] == starttime
    assert result["sid"] == sid
    assert result["rlimit_as_bytes"] == [as_limit, as_limit]
    assert result["rlimit_data_bytes"] == [data_limit, data_limit]
    assert result["supervised_helper_data_limit_bytes"] is None
    assert result["supervised_helper_data_limit_scope"] == (
        "per supervised helper process RLIMIT_DATA; not a DataLoader worker count"
    )
    assert result["data_loader_worker_count_verified_by_guard"] is False


def test_outer_guard_accepts_bounded_supervised_helper_budget_without_changing_main_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid, starttime, sid = 42_003, 8_223_456, 41_000
    as_limit, data_limit, helper_data_limit = 8 * 1024**3, 2 * 1024**3, 1 * 1024**3
    read_fd, write_fd = os.pipe()
    environ = {
        task_memory_budget.PROTOCOL_ENV: "1",
        task_memory_budget.MAIN_PID_ENV: str(pid),
        task_memory_budget.MAIN_STARTTIME_ENV: str(starttime),
        task_memory_budget.MAIN_SID_ENV: str(sid),
        task_memory_budget.MAIN_AS_ENV: str(as_limit),
        task_memory_budget.MAIN_DATA_ENV: str(data_limit),
        task_memory_budget.WORKER_DATA_ENV: str(helper_data_limit),
        task_memory_budget.REGISTER_FD_ENV: str(read_fd),
    }
    try:
        monkeypatch.setattr(preflight.os, "getpid", lambda: pid)
        monkeypatch.setattr(preflight.os, "getsid", lambda _pid: sid)
        monkeypatch.setattr(
            task_memory_guard,
            "read_process_identity",
            lambda: SimpleNamespace(pid=pid, starttime=starttime),
        )
        monkeypatch.setattr(
            preflight.resource,
            "getrlimit",
            lambda which: (as_limit, as_limit) if which == resource.RLIMIT_AS else (data_limit, data_limit),
        )

        result = preflight.verify_outer_memory_guard(environ=environ)
    finally:
        os.close(read_fd)
        os.close(write_fd)

    assert result["pid"] == pid
    assert result["starttime"] == starttime
    assert result["sid"] == sid
    assert result["rlimit_as_bytes"] == [as_limit, as_limit]
    assert result["rlimit_data_bytes"] == [data_limit, data_limit]
    assert result["registration_pipe_fd"] == read_fd
    assert result["supervised_helper_data_limit_bytes"] == helper_data_limit
    assert result["supervised_helper_data_limit_env"] == task_memory_budget.WORKER_DATA_ENV
    assert result["data_loader_worker_count_verified_by_guard"] is False


@pytest.mark.parametrize(
    "worker_limit",
    ["", "0", "-1", "+1", "invalid", "2147483649", None, 1],
)
def test_supervised_helper_budget_rejects_invalid_or_over_main_limits(worker_limit) -> None:
    env = {task_memory_budget.WORKER_DATA_ENV: worker_limit}

    with pytest.raises(ValueError, match="Supervisor helper DATA limit"):
        preflight._supervised_helper_data_limit(env, 2 * 1024**3)


def test_formal_runtime_requires_zero_dataloader_workers_separately() -> None:
    preflight._require_zero_dataloader_workers({"num_workers": 0}, source="Formal runtime")

    with pytest.raises(ValueError, match="Formal runtime must bind DataLoader num_workers=0"):
        preflight._require_zero_dataloader_workers({"num_workers": 1}, source="Formal runtime")


def test_git_commit_binding_reads_a_linked_worktree_without_git_processes(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    worktree_git_dir = tmp_path / "common" / "worktrees" / "source"
    ref_path = tmp_path / "common" / "refs" / "heads" / "a33"
    source_root.mkdir()
    worktree_git_dir.mkdir(parents=True)
    ref_path.parent.mkdir(parents=True)
    commit = "a" * 40
    (source_root / ".git").write_text("gitdir: ../common/worktrees/source\n", encoding="utf-8")
    (worktree_git_dir / "commondir").write_text("../..\n", encoding="utf-8")
    (worktree_git_dir / "HEAD").write_text("ref: refs/heads/a33\n", encoding="ascii")
    ref_path.write_text(f"{commit}\n", encoding="ascii")

    assert preflight._git_commit_without_subprocess(source_root) == commit


def test_receipt_writer_creates_a_new_exclusive_directory(tmp_path: Path) -> None:
    output = tmp_path / "audit"

    receipt_path = preflight.write_receipt(output, {"state": "synthetic"})

    assert receipt_path == output / "receipt.json"
    assert '"state": "synthetic"' in receipt_path.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing an existing"):
        preflight.write_receipt(output, {"state": "overwrite"})
