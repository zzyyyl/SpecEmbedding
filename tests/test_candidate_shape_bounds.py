from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import diagnose_candidate_shape_bounds as diagnostic
from SpecEmbedding.utils import candidate_shape_bounds as bounds


def _metadata_for_bound_tests():
    return {
        "target_smiles": ["C", "CO"],
        "target_identity_2d": ["TARGET00000001", "TARGET00000002"],
        "mol_smiles": ["C", "C(C)", "CC", "CCCC", "O", "NNNNN", "CO", "CCC", "N"],
        "mol_identity_2d": [
            "TARGET00000001", "TARGET00000001", "GROUP000000001", "GROUP000000001",
            "GROUP000000002", "GROUP000000003", "TARGET00000002", "GROUP000000004",
            "GROUP000000005",
        ],
        "candidate_indices": [[0, 1, 2, 3, 4, 5], [6, 7, 8, -1, -1, -1]],
        "source_positions": [[0, 1, 2, 3, 4, 5], [0, 1, 2, -1, -1, -1]],
        "query_target_rows": [0, 0, 1, 0],
    }


def test_row_bound_excludes_target_identity_and_deduplicates_groups():
    metadata = _metadata_for_bound_tests()

    result = bounds.target_row_shape_bound(metadata, 0, negative_count=2)
    specs = bounds.row_stress_graph_specs(metadata, 0, 7, negative_count=2)

    assert result.target_smiles_length == 1
    assert result.distinct_negative_identities == 3
    assert result.selected_negative_group_lengths == (5, 4)
    assert result.node_upper_bound == 10
    assert [spec.role for spec in specs] == ["positive", "negative", "negative"]
    assert [spec.identity_2d for spec in specs[1:]] == ["GROUP000000003", "GROUP000000001"]
    assert all(spec.identity_2d != "TARGET00000001" for spec in specs[1:])
    # The longer alternate entry in the target's positive identity group is excluded.
    assert all(spec.candidate_index != 1 for spec in specs[1:])


def test_small_negative_pool_uses_every_available_identity():
    metadata = _metadata_for_bound_tests()

    result = bounds.target_row_shape_bound(metadata, 1, negative_count=16)
    specs = bounds.row_stress_graph_specs(metadata, 1, 2, negative_count=16)

    assert result.distinct_negative_identities == 2
    assert result.selected_negative_group_lengths == (3, 1)
    assert result.node_upper_bound == 6
    assert len(specs) == 3
    assert {spec.identity_2d for spec in specs[1:]} == {"GROUP000000004", "GROUP000000005"}


def test_unique_target_row_bounds_map_back_to_repeated_queries():
    metadata = _metadata_for_bound_tests()

    row_bounds = bounds.all_target_row_shape_bounds(metadata, negative_count=16)
    query_bounds = bounds.map_row_bounds_to_queries(row_bounds, metadata["query_target_rows"])

    assert row_bounds == (11, 6)
    assert query_bounds == (11, 11, 6, 11)
    assert len(row_bounds) == 2
    assert len(query_bounds) == 4


def test_top_b128_is_an_order_independent_sum_of_largest_query_bounds():
    result = bounds.arbitrary_batch_node_upper_bound([1, 9, 4, 8, 5, 3], batch_size=3)

    assert result["logical_queries"] == 3
    assert result["raw_query_indices"] == [1, 3, 4]
    assert result["per_query_node_upper_bounds"] == [9, 8, 5]
    assert result["node_upper_bound"] == 22
    assert "not an observed sampler batch" in result["scope"]


def test_largest_sampler_batch_requires_one_complete_order_and_selects_maximum():
    bounds_by_query = [1, 9, 4, 8, 5, 3]
    sampler_order = [[0, 2, 4], [1, 3, 5]]

    result = bounds.largest_bound_sampler_batch(
        bounds_by_query, iter(sampler_order), expected_queries=6, batch_size=3
    )

    assert result["sampler_batch_index"] == 1
    assert result["dataset_indices"] == [1, 3, 5]
    assert result["node_upper_bound"] == 20

    with pytest.raises(bounds.ShapeBoundsError, match="duplicated"):
        bounds.largest_bound_sampler_batch(
            bounds_by_query, [[0, 1, 2], [2, 4, 5]], expected_queries=6, batch_size=3
        )


def test_sampler_uses_verified_nonidentity_dataset_to_raw_mapping():
    raw_query_bounds = (2, 100, 3, 4)
    dataset_to_raw_query = (2, 0, 3, 1)
    order_sha256 = bounds.hash_integer_sequence(dataset_to_raw_query)

    assert bounds.validate_dataset_to_raw_query_order(
        dataset_to_raw_query,
        expected_queries=4,
        expected_sha256=order_sha256,
    ) == order_sha256
    dataset_query_bounds = bounds.reorder_raw_query_values_for_dataset(
        raw_query_bounds, dataset_to_raw_query
    )
    assert dataset_query_bounds == (3, 2, 4, 100)

    selected_dataset_batch = bounds.largest_bound_sampler_batch(
        dataset_query_bounds,
        [[0, 1], [2, 3]],
        expected_queries=4,
        batch_size=2,
    )
    selected_batch = bounds.map_sampler_batch_to_raw_queries(
        selected_dataset_batch, dataset_to_raw_query
    )

    assert selected_batch["dataset_indices"] == [2, 3]
    assert selected_batch["raw_query_indices"] == [3, 1]
    assert selected_batch["per_query_node_upper_bounds"] == [4, 100]
    assert selected_batch["node_upper_bound"] == 104
    # Treating sampler dataset IDs as raw IDs would instead score the first batch 102.
    assert sum(raw_query_bounds[index] for index in selected_batch["dataset_indices"]) == 7


def test_dataset_to_raw_order_rejects_receipt_hash_or_permutation_mismatch():
    with pytest.raises(bounds.ShapeBoundsError, match="receipt SHA"):
        bounds.validate_dataset_to_raw_query_order(
            (2, 0, 3, 1), expected_queries=4, expected_sha256="0" * 64
        )
    with pytest.raises(bounds.ShapeBoundsError, match="complete permutation"):
        bounds.validate_dataset_to_raw_query_order(
            (2, 0, 3, 3),
            expected_queries=4,
            expected_sha256=bounds.hash_integer_sequence((2, 0, 3, 3)),
        )


def test_actual_graph_tensor_counts_are_separate_from_string_upper_bounds():
    metadata = {
        "target_smiles": ["C1CC1"],
        "target_identity_2d": ["TARGET00000001"],
        "mol_smiles": ["C1CC1", "C1CCCCC1", "CC"],
        "mol_identity_2d": ["TARGET00000001", "GROUP000000001", "GROUP000000002"],
        "candidate_indices": [[0, 1, 2]],
        "source_positions": [[0, 1, 2]],
        "query_target_rows": [0],
    }
    actual = {"C1CC1": (3, 6), "C1CCCCC1": (6, 12), "CC": (2, 2)}

    result = bounds.actual_batch_graph_shape_summary(
        metadata, [0], lambda smiles: actual[smiles], negative_count=1
    )

    counts = result["actual_unaugmented_graph_tensor_counts"]
    assert result["total_graphs"] == 2
    assert result["positive_graphs"] == 1
    assert result["negative_graphs"] == 1
    assert counts["total_nodes"] == 9
    assert counts["total_directed_edges"] == 18
    assert result["string_length_node_upper_bound_for_this_batch"] == 13
    assert result["simple_graph_directed_edge_theoretical_ceiling_for_this_batch"] == 76
    assert result["theoretical_edge_ceiling_slack"] == 58
    assert counts["total_nodes"] < result["string_length_node_upper_bound_for_this_batch"]
    assert "not a proven global maximum" in result["scope"]


def test_guard_report_requires_expected_process_limits_and_rss():
    report = {
        "protocol": "1",
        "pid": 123,
        "session_id": 123,
        "limits_verified": True,
        "rlimit_as_bytes": {"soft": 16 * bounds.GIB, "hard": 16 * bounds.GIB,
                             "registered": 16 * bounds.GIB},
        "rlimit_data_bytes": {"soft": 8 * bounds.GIB, "hard": 8 * bounds.GIB,
                               "registered": 8 * bounds.GIB},
        "process_memory_bytes": {"rss": 2 * bounds.GIB},
    }

    observed = bounds.validate_guard_report(report)
    assert observed["limits_verified"] is True
    assert observed["task_rss_stop_bytes"] == 8 * bounds.GIB

    bad = {**report, "rlimit_data_bytes": {"soft": 7, "hard": 7, "registered": 7}}
    with pytest.raises(bounds.ShapeBoundsError, match="RLIMIT_DATA"):
        bounds.validate_guard_report(bad)

    bad_rss = {**report, "process_memory_bytes": {"rss": 9 * bounds.GIB}}
    with pytest.raises(bounds.ShapeBoundsError, match="RSS"):
        bounds.validate_guard_report(bad_rss)


def test_output_directory_must_be_new_and_child_headroom_must_be_clear(tmp_path: Path):
    output = tmp_path / "new-diagnostic"
    assert bounds.require_new_output_directory(output, require_data1=False) == output.resolve()
    with pytest.raises(FileExistsError):
        bounds.require_new_output_directory(output, require_data1=False)

    healthy = bounds.validate_host_and_children(256 * bounds.GIB, ())
    assert healthy["owned_child_processes_verified_empty"] is True
    with pytest.raises(bounds.ShapeBoundsError, match="128 GiB"):
        bounds.validate_host_and_children(127 * bounds.GIB, ())
    with pytest.raises(bounds.ShapeBoundsError, match="child processes"):
        bounds.validate_host_and_children(256 * bounds.GIB, (999,))


def test_cli_checks_guard_before_creating_output_or_loading_inputs(tmp_path: Path, monkeypatch):
    output = tmp_path / "must-not-be-created"

    def reject_guard():
        raise bounds.ShapeBoundsError("synthetic guard refusal")

    monkeypatch.setattr(diagnostic, "_protected_resource_snapshot", reject_guard)
    with pytest.raises(bounds.ShapeBoundsError, match="synthetic guard refusal"):
        diagnostic.main(["--output", str(output)])

    assert not output.exists()


def test_prepare_manifest_parent_paths_and_candidate_input_must_match(tmp_path: Path):
    root = tmp_path / "prepared_inputs_02"
    data = root / "MassSpecGym"
    data.mkdir(parents=True)
    metadata_path = root / "metadata.pkl"
    metadata_path.write_bytes(b"metadata fixture")
    runtime_path = root / "runtime.yaml"
    runtime = {"fixture": True}
    runtime_path.write_text("fixture: true\n", encoding="utf-8")
    candidate_path = root / "candidate_input.json"
    candidate_input = {
        "schema_version": 1,
        "state": "verified_training_candidates",
        "provenance": {
            "path": str(metadata_path.resolve()),
            "sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "dataset_manifest_sha256": "dataset-sha",
        },
    }
    candidate_path.write_text(json.dumps(candidate_input), encoding="utf-8")
    candidate_receipt = bounds.file_receipt(candidate_path)
    selection_path = root / "selection.json"
    selection = {
        "candidate_training_input": {"path": candidate_receipt["path"], "sha256": candidate_receipt["sha256"]},
        "data_path": str(data.resolve()),
        "config_snapshot": runtime,
    }
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    manifest = {
        "runtime_root": str(root.resolve()),
        "parent": {
            "selection": bounds.file_receipt(selection_path),
            "runtime": bounds.file_receipt(runtime_path),
        },
        "candidate_input": candidate_receipt["path"],
        "candidate_input_fingerprint": {
            "path": candidate_receipt["path"], "sha256": candidate_receipt["sha256"]
        },
        "inputs": {
            "candidate_input_receipt": candidate_receipt,
            "candidate_source": {
                "metadata": {**bounds.file_receipt(metadata_path)},
            },
        },
        "data_path": str(data.resolve()),
        "fresh_data_audit": {"dataset_manifest_sha256": "dataset-sha"},
    }
    manifest_path = root / "prepare_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = bounds.validate_manifest_selection_bindings(
        manifest,
        selection,
        runtime,
        candidate_input,
        manifest_path=manifest_path,
        selection_path=selection_path,
        runtime_path=runtime_path,
        candidate_input_path=candidate_path,
        data_path=data,
    )
    assert result["candidate_metadata_expected"]["sha256"] == candidate_input["provenance"]["sha256"]
    assert result["data_path"] == str(data.resolve())

    tampered = {**selection, "data_path": str(tmp_path / "other-data")}
    with pytest.raises(bounds.ShapeBoundsError, match="selection/data path"):
        bounds.validate_manifest_selection_bindings(
            manifest,
            tampered,
            runtime,
            candidate_input,
            manifest_path=manifest_path,
            selection_path=selection_path,
            runtime_path=runtime_path,
            candidate_input_path=candidate_path,
            data_path=data,
        )


def test_prepare_manifest_is_pinned_to_reviewed_prepare02_path(tmp_path: Path):
    path = tmp_path / "other-prepare-manifest.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(bounds.ShapeBoundsError, match="pinned to the reviewed"):
        bounds.validate_fixed_prepare_manifest(path, {})


def test_parent_recipe_uses_canonical_fulltrain_root_counts():
    runtime = {
        "fulltrain": {
            "expected_counts": {"train": 194_119, "val": 19_429, "test": 17_556},
            "exclude_val_query_indices": [7686, 7687, 7688, 8464, 8465, 8466],
            "candidate_types": ["mass"],
            "v15": {"graph_policy": "rdkit_sanitized"},
        },
        "train": {"align": {
            "batch_size": 128,
            "batching": "mass_blocks",
            "mass_block_size": 32,
            "candidate_supervision": {"enabled": True, "negative_count": 16},
        }},
        "model": {"mol_encoder": {"graph_policy": "rdkit_sanitized"}},
    }
    exclusions = runtime["fulltrain"]["exclude_val_query_indices"]
    selection = {
        "exclude_val_query_indices": exclusions,
        "fulltrain_audit": {
            "dataset_manifest_sha256": "dataset-sha",
            "epochs": [{"epoch": 1, "batching": {"scheme": "mass_blocks", "epoch": 1}}],
        },
    }
    manifest = {
        "fresh_data_audit": {
            "dataset_manifest_sha256": "dataset-sha",
            "validation_exclusion_report": {"query_indices": exclusions},
        },
    }

    recipe = bounds.validate_parent_recipe(selection, runtime, manifest)
    assert recipe["expected_counts"]["train"] == 194_119
    assert recipe["registered_epoch1_batching_audit"]["epoch"] == 1

    wrong_layout = {
        **runtime,
        "fulltrain": {key: value for key, value in runtime["fulltrain"].items() if key != "expected_counts"},
    }
    wrong_layout["fulltrain"]["v15"]["expected_counts"] = runtime["fulltrain"]["expected_counts"]
    with pytest.raises(bounds.ShapeBoundsError, match="canonical fulltrain.expected_counts"):
        bounds.validate_parent_recipe(selection, wrong_layout, manifest)


def test_loaded_index_must_match_metadata_dataset_and_full_index_receipts():
    full_index = {
        "queries": 194_119,
        "target_rows": 25_046,
        "candidate_width": 256,
        "molecules": 5_711_753,
        "candidate_entries": 6_350_650,
        "positive_queries": 194_119,
        "raw_query_indices_sha256": "e5476d78fcc72f3c77e8c6df2f153e13e4df2c664fec01ec29781fd98a059714",
    }
    source = {
        "metadata": {
            "path": "/data1/metadata.pkl", "bytes": 10,
            "sha256": bounds.EXPECTED_CANDIDATE_METADATA_SHA256,
        },
        "receipt.json": {"path": "/data1/receipt.json", "bytes": 10, "sha256": "receipt-sha"},
        "verification.json": {
            "path": "/data1/verification.json", "bytes": 10, "sha256": "verification-sha"
        },
    }
    inputs = {
        "candidate_input_receipt": {"path": "/data1/candidate.json", "sha256": "candidate-input-sha"},
        "candidate_source": source,
        "dataset": {
            "dataset_manifest.json": {"sha256": bounds.EXPECTED_DATASET_MANIFEST_SHA256},
            "train.pkl": {"sha256": "train-sha"},
            "candidates_mass.pkl": {"sha256": "mass-sha"},
        },
    }
    manifest = {
        "full_index": full_index,
        "inputs": inputs,
        "fresh_data_audit": {
            "dataset_manifest_sha256": bounds.EXPECTED_DATASET_MANIFEST_SHA256,
        },
    }
    index = SimpleNamespace(
        provenance={
            "path": "/data1/metadata.pkl",
            "sha256": bounds.EXPECTED_CANDIDATE_METADATA_SHA256,
            "receipt_sha256": "receipt-sha",
            "verification_sha256": "verification-sha",
        },
        metadata={
            "source_data_manifest_sha256": bounds.EXPECTED_DATASET_MANIFEST_SHA256,
            "source_train_sha256": "train-sha",
            "source_candidates_sha256": "mass-sha",
            "graph_policy": "rdkit_sanitized",
            "candidate_type": "mass",
            "split": "train",
            "forcing": False,
        },
    )

    result = bounds.validate_loaded_candidate_index(
        index,
        full_index,
        {"path": "/data1/candidate.json", "sha256": "candidate-input-sha"},
        manifest,
    )
    assert result["natural_no_forcing_mass_index"] is True
    assert result["metadata"]["sha256"] == bounds.EXPECTED_CANDIDATE_METADATA_SHA256

    wrong_summary = {**full_index, "queries": 128}
    with pytest.raises(bounds.ShapeBoundsError, match="full-index receipt"):
        bounds.validate_loaded_candidate_index(
            index,
            wrong_summary,
            {"path": "/data1/candidate.json", "sha256": "candidate-input-sha"},
            manifest,
        )


def test_dataset_receipts_match_small_manifest_fixture(tmp_path: Path):
    data = tmp_path / "MassSpecGym"
    data.mkdir()
    outputs = {}
    expected_inputs = {}
    for name, content in {
        "train.pkl": b"train",
        "val.pkl": b"validation",
        "test.pkl": b"test",
        "candidates_mass.pkl": b"mass candidates",
        "invalid_graph_mass.jsonl": b"{}\n",
    }.items():
        path = data / name
        path.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        if name == "invalid_graph_mass.jsonl":
            expected_inputs[name] = {"path": str(path.resolve()), "bytes": len(content), "sha256": digest}
        else:
            outputs[name] = {"records": 1, "sha256": digest}
            if name != "test.pkl":
                expected_inputs[name] = {"path": str(path.resolve()), "bytes": len(content), "sha256": digest}

    dataset_manifest = {
        "outputs": outputs,
        "candidate_audits": {"mass": {"graph_rejections": {
            "file": "invalid_graph_mass.jsonl",
            "sha256": expected_inputs["invalid_graph_mass.jsonl"]["sha256"],
        }}},
    }
    manifest_path = data / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(dataset_manifest), encoding="utf-8")
    expected_inputs["dataset_manifest.json"] = bounds.file_receipt(manifest_path)
    prepared_manifest = {
        "inputs": {"dataset": expected_inputs},
        "fresh_data_audit": {"input_outputs": {
            "test.pkl": {"records": 1, "sha256": outputs["test.pkl"]["sha256"]},
        }},
    }

    result = bounds.verify_dataset_manifest_inputs(prepared_manifest, data)
    assert result["source_receipts_checked"] == [
        "train.pkl", "val.pkl", "test.pkl", "candidates_mass.pkl", "invalid_graph_mass.jsonl"
    ]

    prepared_manifest["inputs"]["dataset"]["train.pkl"]["sha256"] = "wrong"
    with pytest.raises(bounds.ShapeBoundsError, match="train.pkl"):
        bounds.verify_dataset_manifest_inputs(prepared_manifest, data)
