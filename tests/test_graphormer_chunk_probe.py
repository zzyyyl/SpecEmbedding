from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from SpecEmbedding.data.datasets_candidates import CandidateAlignmentBatch
from SpecEmbedding.utils.graphormer_chunk_probe import (
    EXECUTION_PRESET,
    TAIL_CASES,
    ChunkProbeError,
    _sampler_batch,
    _verify_execution_config,
    batch_execution_plan,
    candidate_batch_summary,
    verify_legacy_source_bindings,
    verify_tail_evidence,
    write_json_new,
)
from SpecEmbedding.utils.graphormer_execution import GraphormerExecutionSettings


def _graph(nodes: int) -> Data:
    return Data(
        x=torch.arange(nodes * 2, dtype=torch.float32).reshape(nodes, 2),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_attr=torch.empty((0, 3), dtype=torch.long),
    )


def _candidate_batch(node_counts: list[int]) -> CandidateAlignmentBatch:
    nodes = (node_counts + [1] * 128)[:128]
    positives = Batch.from_data_list([_graph(2) for _ in range(128)])
    negatives = Batch.from_data_list([_graph(nodes) for nodes in nodes])
    return CandidateAlignmentBatch(
        anchor=(torch.zeros(128, 1), torch.zeros(128, 1), torch.ones(128, 1, dtype=torch.bool), positives,
                torch.arange(128)),
        negative_graphs=negatives,
        negative_ptr=torch.arange(129, dtype=torch.long),
        raw_query_indices=torch.arange(128, dtype=torch.long),
        candidate_indices=torch.arange(128, dtype=torch.long),
        source_positions=torch.zeros(128, dtype=torch.long),
    )


def test_execution_preset_is_strict_and_plans_input_order() -> None:
    settings = GraphormerExecutionSettings.from_dict(EXECUTION_PRESET)
    batch = _candidate_batch([2, 391, 3, 4])

    summary = candidate_batch_summary(batch)
    plan = batch_execution_plan(batch, settings)

    assert summary["logical_queries"] == 128
    assert summary["negative_graphs"] == 128
    assert plan["positive"]["order"] == "input"
    assert plan["negative"]["spans"][0]["start"] == 0
    assert plan["negative"]["spans"][-1]["stop"] == 128
    assert settings.as_dict() == EXECUTION_PRESET


def test_sampler_epoch_mapping_is_exact_for_dataset_epoch() -> None:
    masses = np.arange(1, 129, dtype=np.float64)
    raw = np.arange(128, dtype=np.int64)
    report = _sampler_batch(
        masses,
        raw,
        raw_query_index=0,
        dataset_epoch=1,
        batch_size=32,
        block_size=16,
        seed=42,
        expected_queries=128,
    )

    assert report["sampler_epoch_before_iter"] == 0
    assert report["sampler_audit"]["epoch"] == 1
    assert len(report["dataset_indices"]) == 32
    assert report["target_raw_query_index"] == 0


def test_legacy_source_binding_is_manifest_driven(tmp_path: Path) -> None:
    source_file = tmp_path / "source.py"
    params_file = tmp_path / "params.yaml"
    source_file.write_text("source\n", encoding="utf-8")
    params_file.write_text("params\n", encoding="utf-8")
    from SpecEmbedding.utils.graphormer_chunk_probe import file_receipt

    source_receipt = file_receipt(source_file)
    params_receipt = file_receipt(params_file)
    manifest = {
        "source_bindings": {
            "files": {"module": {"path": str(source_file), "sha256": source_receipt["sha256"]}},
            "params": {"path": str(params_file), "sha256": params_receipt["sha256"]},
        }
    }

    verified = verify_legacy_source_bindings(manifest, require_original_worktree=False)
    assert verified["files"]["module"]["sha256"] == source_receipt["sha256"]
    source_file.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ChunkProbeError, match="Legacy source changed"):
        verify_legacy_source_bindings(manifest, require_original_worktree=False)


def test_write_json_new_refuses_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    write_json_new(path, {"state": "first"})
    with pytest.raises(ChunkProbeError, match="overwrite"):
        write_json_new(path, {"state": "second"})
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "first"


def test_tail_evidence_validates_true_node_ptr_and_bindings(tmp_path: Path) -> None:
    metadata = tmp_path / "candidate.pkl"
    metadata.write_bytes(b"metadata")
    node_ptr = tmp_path / "node_ptr.bin"
    graph_cache = tmp_path / "graph_cache"
    graph_cache.mkdir()
    for name in ("manifest.json", "audit.json", "inputs.json", "preparation.json"):
        (graph_cache / name).write_text(name, encoding="utf-8")
    graph_count = 5_711_753
    pointers = np.memmap(node_ptr, dtype="<i8", mode="w+", shape=(graph_count + 1,))
    pointers[955539] = 10
    pointers[955540] = 401
    pointers[1651890] = 500
    pointers[1651891] = 850
    pointers.flush()
    del pointers
    (graph_cache / "node_ptr.bin").symlink_to(node_ptr)

    from SpecEmbedding.utils.graphormer_chunk_probe import directory_receipt, file_receipt

    metadata_receipt = file_receipt(metadata)
    node_receipt = file_receipt(node_ptr)
    cache_receipt = directory_receipt(
        graph_cache, ("manifest.json", "audit.json", "inputs.json", "preparation.json", "node_ptr.bin")
    )
    bindings = {
        "candidate_metadata": metadata_receipt,
        "graph_node_ptr": node_receipt,
        "graph_manifest": cache_receipt["files"]["manifest.json"],
        "graph_audit": cache_receipt["files"]["audit.json"],
        "graph_inputs": cache_receipt["files"]["inputs.json"],
        "graph_preparation": cache_receipt["files"]["preparation.json"],
    }
    records = []
    for name, case in TAIL_CASES.items():
        records.append({
            "candidate_index": case["candidate_index"],
            "node_count": case["original_node_count"],
            "raw_query_indices": [case["raw_query_index"]],
            "sampling_exposure": {
                "first_graph_sampled_epoch_by_raw_query": {
                    str(case["raw_query_index"]): case["dataset_epoch"]
                }
            },
            "row_details": [{
                "candidate_identity_is_eligible_negative": True,
                "identity_filter_status": "eligible_negative_2d_identity",
            }],
        })
    receipt = {
        "state": "complete_train_graph_tail_diagnostic",
        "node_ptr_summary": {"graph_count": graph_count},
        "input_bindings": {"critical_fingerprints_after": bindings},
        "tail_analysis": {"records": records},
    }
    receipt_path = tmp_path / "tail_receipt.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    verification = {
        "state": "verified_train_graph_tail_diagnostic",
        "receipt_sha256": __import__("hashlib").sha256(receipt_path.read_bytes()).hexdigest(),
        "candidate_graphs": graph_count,
        "tail_graphs": 14,
        "all_tail_graphs_eligible_and_sampled_within_registered_horizon": True,
        "formal_training_performed": False,
        "gpu_used": False,
        "fresh_full_graph_audit_performed": False,
    }
    verification_path = tmp_path / "root_verification.json"
    verification_path.write_text(json.dumps(verification), encoding="utf-8")

    result = verify_tail_evidence(receipt_path, verification_path, metadata, node_ptr, graph_cache)
    assert result["cases"]["tail391"]["node_ptr_span"] == [10, 401]
    assert result["cases"]["tail350"]["node_ptr_span"] == [500, 850]


def test_execution_config_rejects_drift(tmp_path: Path) -> None:
    path = tmp_path / "execution.json"
    path.write_text(json.dumps({**EXECUTION_PRESET, "max_graphs": 64}), encoding="utf-8")
    with pytest.raises(ChunkProbeError, match="Execution config differs"):
        _verify_execution_config(path)
