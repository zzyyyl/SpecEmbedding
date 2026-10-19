from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from matchms import Spectrum
from torch.utils.data import DataLoader

import SpecEmbedding.utils.graphormer_phase_probe as phase_probe
import SpecEmbedding.utils.retrieval_validation as retrieval_validation
from SpecEmbedding.data.datasets_align import AlignGraphDataset, align_collate_fn
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset
from SpecEmbedding.utils.graphormer_phase_probe import (
    FORMAL_CASES,
    PhaseProbeError,
    _build_validation_runtime,
    _target_cache_coverage,
    run_phase_checkpoint_ab_lifecycle,
    run_phase_lifecycle,
    validate_cache_bounds_receipt,
    validate_gpu_invocation,
)
from SpecEmbedding.utils.graphormer_relations import (
    GraphormerRelationCache,
    GraphormerRelationSettings,
)
from SpecEmbedding.utils.massspecgym_v15 import identity
from SpecEmbedding.utils.molecule_graph_cache import (
    audit_graph_cache,
    build_graph_cache,
    graph_cache_provenance,
)
from SpecEmbedding.utils.retrieval_validation import (
    AlignmentRetrievalValidator,
    build_validation_index,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


def _sequence(smiles: str, index: int) -> dict[str, object]:
    return {
        "smiles": smiles,
        "mz": np.asarray([100.0 + index, 50.0, 25.0, 0.0], dtype=np.float32),
        "intensity": np.asarray([2.0, 1.0, 0.5, 0.0], dtype=np.float32),
        "mask": np.asarray([False, False, False, True]),
    }


def _graphormer_model_config() -> dict:
    return {
        "type": "graphormer",
        "spec_encoder": {
            "embedding_dim": 8,
            "n_head": 2,
            "n_layer": 1,
            "dim_feedward": 16,
            "dim_target": 8,
            "feedward_activation": "selu",
        },
        "mol_encoder": {
            "emb_dim": 8,
            "n_layers": 1,
            "dropout_rate": 0.0,
            "size_feature_dim": 4,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.0, "tau": 0.2},
        "graphormer": {
            "hidden_dim": 8,
            "n_layers": 1,
            "n_heads": 2,
            "ffn_dim": 16,
            "dropout_rate": 0.0,
            "size_feature_dim": 4,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "max_distance": 16,
            "max_degree": 8,
            "max_hops": 2,
            "initialization_seed": 42,
            "initialization_scheme": "graphormer_v1",
            "graph_policy": "rdkit_sanitized",
        },
        "graphormer_execution": {
            "schema_version": "graphormer-execution-v1",
            "enabled": True,
            "chunking": "greedy_contiguous",
            "max_graphs": 128,
            "max_padded_pairs": 1_048_576,
            "activation_checkpoint": True,
            "use_reentrant": False,
            "preserve_rng_state": True,
            "device_anchor": "chunk_x",
            "graph_order": "input",
            "relation_slice": "packed_contiguous_v1",
            "over_budget": "fail",
        },
    }


def _build_synthetic_context(tmp_path: Path, *, phase_name: str = "phase"):
    train_smiles = ["CCO", "CCN", "CCC", "CCCC"]
    molecule_smiles = [*train_smiles, "CO", "CN"]
    augment = {
        "prob": 0.0,
        "node_drop_rate": 0.0,
        "edge_mask_rate": 0.0,
        "edge_mask_mode": "independent_rows",
        "removal_max": 0.2,
        "removal_intensity": 0.3,
        "rate_intensity": 0.15,
    }
    relation_settings = GraphormerRelationSettings(
        max_distance=16,
        max_degree=8,
        max_hops=2,
        backend="python",
    )
    train_relation_cache = GraphormerRelationCache(relation_settings, max_bytes=1 << 20)
    train_data = {identity(smiles): [_sequence(smiles, index)]
                  for index, smiles in enumerate(train_smiles)}
    train_keys = [identity(smiles) for smiles in train_smiles]
    base = AlignGraphDataset(
        data=train_data,
        keys=train_keys,
        n_views=1,
        is_augment=True,
        graph_cache_size=2,
        full_spectra=True,
        graph_policy="rdkit_sanitized",
        augment_config=augment,
        graphormer_settings=relation_settings,
        graphormer_cache=train_relation_cache,
    )

    target_identities = [identity(smiles) for smiles in train_smiles]
    molecule_identities = [identity(smiles) for smiles in molecule_smiles]
    candidate_indices = np.tile(np.arange(len(molecule_smiles), dtype=np.int32), (len(train_smiles), 1))
    source_positions = np.tile(np.arange(len(molecule_smiles), dtype=np.int16), (len(train_smiles), 1))
    positive_mask = np.zeros(candidate_indices.shape, dtype=np.bool_)
    positive_mask[np.arange(len(train_smiles)), np.arange(len(train_smiles))] = True
    metadata = {
        "graph_policy": "rdkit_sanitized",
        "target_smiles": list(train_smiles),
        "target_identity_2d": list(target_identities),
        "mol_smiles": list(molecule_smiles),
        "mol_identity_2d": list(molecule_identities),
        "candidate_indices": candidate_indices,
        "source_positions": source_positions,
        "positive_mask": positive_mask,
        "query_target_rows": np.arange(len(train_smiles), dtype=np.int32),
        "raw_query_indices": np.arange(len(train_smiles), dtype=np.int32),
    }
    candidates = TrainingCandidateIndex(
        metadata,
        {"dataset_manifest_sha256": "a" * 64},
        pool_cache_size=4,
    )
    candidate_dataset = CandidateAlignDataset(
        base,
        candidates,
        dataset_manifest_sha256="a" * 64,
        negative_count=2,
        seed=42,
        graph_cache_size=5,
    )
    context = {
        "candidate_dataset": candidate_dataset,
        "candidate_settings": {"loss_weight": 2.0},
        "classified": {"train_data": train_data},
        "fulltrain_audit": {"expected_epoch_counts": {"train": 4, "val": 3}},
        "masses": np.asarray([100.0, 101.0, 102.0, 103.0], dtype=np.float64),
        "relation_cache": train_relation_cache,
    }

    val_smiles = ["CCO", "CCN", "CCC"]
    raw = [
        Spectrum(
            mz=np.asarray([30.0, 40.0], dtype=np.float64),
            intensities=np.asarray([0.3, 1.0], dtype=np.float64),
            metadata={"smiles": smiles, "precursor_mz": 80.0, "identity_2d": identity(smiles)},
            metadata_harmonization=False,
        )
        for smiles in val_smiles
    ]
    val_candidates = {
        smiles: [smiles, *(value for value in ["CCO", "CCN", "CCC", "CO"] if value != smiles)]
        for smiles in val_smiles
    }
    index = build_validation_index(
        raw,
        val_candidates,
        [],
        {},
        {"max_len": 4, "show_progress_bar": False},
    )
    index["dataset_manifest_sha256"] = "b" * 64
    val_settings = SimpleNamespace(
        num_workers=0,
        mol_batch_size=2,
        spec_batch_size=2,
        top_k=(1, 2),
    )
    val_relation_cache = GraphormerRelationCache(relation_settings, max_bytes=1 << 20)
    retrieval = AlignmentRetrievalValidator(
        index,
        val_settings,
        tmp_path / phase_name / "scratch" / "resource_only_retrieval",
        graphormer_settings=relation_settings,
        graphormer_cache=val_relation_cache,
    )
    val_data = {identity(smiles): [_sequence(smiles, index)]
                for index, smiles in enumerate(val_smiles)}
    val_dataset = AlignGraphDataset(
        data=val_data,
        keys=[identity(smiles) for smiles in val_smiles],
        n_views=1,
        is_augment=False,
        graph_cache_size=2,
        full_spectra=True,
        graph_policy="rdkit_sanitized",
        augment_config=augment,
        graphormer_settings=relation_settings,
        graphormer_cache=GraphormerRelationCache(relation_settings, max_bytes=1 << 20),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=align_collate_fn,
    )
    return context, val_loader, retrieval, index, val_relation_cache


def test_validation_runtime_binds_real_index_cache_and_shared_relation_runtime(tmp_path, monkeypatch):
    data_path = tmp_path / "synthetic_data"
    data_path.mkdir()
    raw = [
        Spectrum(
            mz=np.asarray([30.0, 40.0], dtype=np.float64),
            intensities=np.asarray([0.3, 1.0], dtype=np.float64),
            metadata={"smiles": smiles, "precursor_mz": 80.0, "identity_2d": identity(smiles)},
            metadata_harmonization=False,
        )
        for smiles in ("CCO", "CCN", "CCC")
    ]
    with (data_path / "val.pkl").open("wb") as handle:
        import pickle

        pickle.dump(raw, handle)
    output_receipt = {
        "val.pkl": {
            "sha256": hashlib.sha256((data_path / "val.pkl").read_bytes()).hexdigest(),
            "records": len(raw),
        }
    }
    (data_path / "dataset_manifest.json").write_text(
        json.dumps({"state": "complete_synthetic_source_audit", "outputs": output_receipt}),
        encoding="utf-8",
    )
    dataset_manifest_sha256 = hashlib.sha256(
        (data_path / "dataset_manifest.json").read_bytes()
    ).hexdigest()
    monkeypatch.setattr(
        retrieval_validation,
        "verify_dataset",
        lambda *_args: {"outputs": output_receipt},
    )

    tokenizer_config = {"max_len": 4, "show_progress_bar": False}
    index = build_validation_index(
        raw,
        {
            "CCO": ["CCO", "CCN", "CC"],
            "CCN": ["CCN", "CCC"],
            "CCC": ["CCC", "CCO"],
        },
        [],
        {},
        tokenizer_config,
        workers=1,
    )
    index.update(
        dataset_manifest_sha256=dataset_manifest_sha256,
        dataset_outputs=output_receipt,
        graph_policy="rdkit_sanitized",
    )
    index_path = tmp_path / "validation_index.pt"
    torch.save(index, index_path)
    index_sha256 = hashlib.sha256(index_path.read_bytes()).hexdigest()
    index_sidecar = {"sha256": index_sha256}
    index_path.with_suffix(".json").write_text(json.dumps(index_sidecar), encoding="utf-8")

    graph_path = tmp_path / "validation_graph_cache"
    provenance = graph_cache_provenance(
        index["mol_smiles"],
        index_sha256=index_sha256,
        dataset_manifest_sha256=dataset_manifest_sha256,
    )
    build_graph_cache(index["mol_smiles"], graph_path, provenance, workers=1, chunk_size=2)
    audit_graph_cache(index["mol_smiles"], graph_path, provenance, workers=1, chunk_size=2)

    def file_receipt(path: Path) -> dict[str, object]:
        return {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }

    relation_runtime = GraphormerRelationCache(
        GraphormerRelationSettings(max_distance=16, max_degree=8, max_hops=2, backend="python"),
        max_bytes=1 << 20,
    )
    relation_runtime_config = {
        "backend": "python",
        "source_fingerprint": relation_runtime.implementation_fingerprint,
        "schema_version": relation_runtime.settings.schema_version,
        "cache_max_bytes": relation_runtime.max_bytes,
    }
    train_relation_config = {**relation_runtime_config, "cache_max_bytes": 64}
    config = {
        "data": {"tokenizer": tokenizer_config},
        "model": {
            "graphormer": _graphormer_model_config()["graphormer"],
            "mol_encoder": {"graph_policy": "rdkit_sanitized"},
        },
        "retrieval_validation": {
            "mol_batch_size": 2,
            "spec_batch_size": 2,
            "num_workers": 0,
            "top_k": [1, 2],
            "graphormer_relations": relation_runtime_config,
        },
        "train": {
            "align": {
                "batch_size": 2,
                "graph_cache_size": 2,
                "graphormer_relations": train_relation_config,
            }
        },
        "augmentation": {
            "prob": 0.0,
            "node_drop_rate": 0.0,
            "edge_mask_rate": 0.0,
            "edge_mask_mode": "independent_rows",
            "removal_max": 0.2,
            "removal_intensity": 0.3,
            "rate_intensity": 0.15,
        },
    }
    expected_counts = {"train": 4, "val": len(raw), "test": 0}
    legacy_cache_receipts = {
        "manifest.json": file_receipt(graph_path / "manifest.json"),
        "audit.json": file_receipt(graph_path / "audit.json"),
    }
    inputs = {
        "config": config,
        "legacy": {
            "expected_counts": expected_counts,
            "exclude_val_query_indices": [],
            "inputs": {"validation_graph_cache": legacy_cache_receipts},
        },
        "data_path": str(data_path),
        "validation_index_path": index_path,
        "validation_graph_cache_path": graph_path,
        "input_receipts": {
            "validation_index_sidecar": file_receipt(index_path.with_suffix(".json")),
        },
    }
    val_data = {
        identity(smiles): [
            {
                "smiles": smiles,
                "mz": sequence["mz"],
                "intensity": sequence["intensity"],
                "mask": sequence["mask"],
            }
        ]
        for smiles, sequence in zip(
            ("CCO", "CCN", "CCC"),
            retrieval_validation.Tokenizer(**tokenizer_config).tokenize_sequence(raw),
            strict=True,
        )
    }
    classified = {"val_data": val_data, "val_keys": sorted(val_data)}

    monkeypatch.setattr(phase_probe, "FORMAL_VALIDATION_QUERIES", len(raw))
    monkeypatch.setattr(phase_probe, "FORMAL_VALIDATION_MOLECULES", len(index["mol_smiles"]))
    fulltrain_audit = {
        "expected_epoch_counts": {
            "train": phase_probe.FORMAL_TRAIN_QUERIES,
            "val": len(raw),
        }
    }

    result = _build_validation_runtime(
        inputs, tmp_path / "phase_output", classified, fulltrain_audit,
    )

    assert result["index"]["raw_query_indices"] == [0, 1, 2]
    assert result["index_binding"]["index"]["sha256"] == index_sha256
    assert result["index_binding"]["identity_policy"] == index["identity_policy"]
    assert result["graph_binding"]["manifest_sha256"] == legacy_cache_receipts["manifest.json"]["sha256"]
    assert result["graph_binding"]["audit_sha256"] == legacy_cache_receipts["audit.json"]["sha256"]
    assert result["graph_cache"].manifest["provenance"] == provenance

    val_dataset = result["val_loader"].dataset
    expected_indices = [(key, offset) for key in classified["val_keys"] for offset in range(len(val_data[key]))]
    random.Random(42).shuffle(expected_indices)
    assert val_dataset._spectrum_indices == expected_indices
    assert val_dataset.graphormer_cache is result["retrieval_validator"].graphormer_cache
    assert val_dataset.graphormer_cache is result["val_relation_cache"]
    assert val_dataset.graphormer_settings == result["retrieval_validator"].graphormer_settings
    assert val_dataset.graphormer_cache.max_bytes == 1 << 20

    misspelled_receipts = dict(legacy_cache_receipts)
    misspelled_receipts["manifest"] = misspelled_receipts.pop("manifest.json")
    bad_inputs = {**inputs, "legacy": {**inputs["legacy"], "inputs": {
        "validation_graph_cache": misspelled_receipts,
    }}}
    with pytest.raises(PhaseProbeError, match="Missing receipt.*manifest"):
        _build_validation_runtime(
            bad_inputs, tmp_path / "phase_output_bad_receipt", classified, fulltrain_audit,
        )


def _invoke_synthetic_lifecycle(tmp_path: Path, *, phase_name: str = "phase",
                                expected_train_queries: int | None = None):
    root = tmp_path / phase_name
    (root / "scratch").mkdir(parents=True)
    context, val_loader, retrieval, index, val_relation_cache = _build_synthetic_context(
        tmp_path, phase_name=phase_name,
    )
    selection_by_case = {
        "canonical": [0, 1],
        "tail350": [1, 2],
        "tail391": [2, 3],
    }

    def select_case(_context, case):
        return {"dataset_indices": selection_by_case[case]}, 1

    from SpecEmbedding.utils.graphormer_recovery_probe import _production_loader_batch

    report = run_phase_lifecycle(
        context=context,
        model_config=_graphormer_model_config(),
        train_settings={
            "batch_size": 2,
            "mass_block_size": 2,
            "lr": 1e-3,
            "weight_decay": 0.0,
        },
        val_loader=val_loader,
        retrieval_validator=retrieval,
        validation_index_binding={"synthetic_only": True, "queries": len(index["sequences"])},
        validation_graph_binding={"synthetic_only": True},
        output_root=root,
        device="cpu",
        expected_train_queries=(len(context["candidate_dataset"])
                                if expected_train_queries is None else expected_train_queries),
        expected_val_queries=len(val_loader.dataset),
        expected_validation_molecules=len(index["mol_smiles"]),
        case_selector=select_case,
        batch_loader=lambda dataset, indices, epoch: _production_loader_batch(
            dataset, indices, epoch=epoch,
        ),
        allow_synthetic_for_tests=True,
    )
    return report, root, context, val_loader, retrieval, index, val_relation_cache


def test_complete_synthetic_production_lifecycle_and_strict_checkpoint_reload(tmp_path):
    assert not torch.cuda.is_initialized()


def test_checkpoint_ab_runs_real_training_path_and_compares_all_state(tmp_path):
    context, _val_loader, _retrieval, _index, _cache = _build_synthetic_context(
        tmp_path, phase_name="checkpoint_ab",
    )
    root = tmp_path / "checkpoint_ab_output"
    (root / "scratch").mkdir(parents=True)
    cases = {"canonical": [0, 1], "tail350": [1, 2], "tail391": [2, 3]}

    def select(_context, case):
        return {"dataset_indices": cases[case]}, 1

    model_config = _graphormer_model_config()
    model_config["graphormer"]["dropout_rate"] = 0.1
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    report = run_phase_checkpoint_ab_lifecycle(
        context=context,
        model_config=model_config,
        train_settings={"batch_size": 2, "mass_block_size": 2, "lr": 1e-3, "weight_decay": 0.0},
        output_root=root,
        device="cpu",
        expected_train_queries=len(context["candidate_dataset"]),
        case_selector=select,
        allow_synthetic_for_tests=True,
    )

    assert report["state"] == phase_probe.CHECKPOINT_AB_COMPLETE_STATE
    assert report["formal_result"] is False
    assert report["formal_checkpoint_reusable"] is False
    assert report["test_used"] is False
    assert report["synthetic_only"] is True
    assert report["full_validation_runtime_built"] is False
    assert report["training_steps"] == 18
    assert report["warmup_steps"] == 6
    assert report["timed_steps"] == 12
    assert [case["case"] for case in report["measured_cases"]] == list(FORMAL_CASES)
    assert all(len(case["pairs"]) == 3 for case in report["measured_cases"])
    for case in report["measured_cases"]:
        assert case["batch_sha256"]
        assert case["chunk_plan"]["positive"]["padded_attention_pairs_total"] > 0
        assert case["chunk_plan"]["negative"]["padded_attention_pairs_total"] > 0
        for pair in case["pairs"]:
            on, off = pair["checkpoint_on"], pair["checkpoint_off"]
            assert on["batch_sha256"] == off["batch_sha256"] == case["batch_sha256"]
            assert on["step"]["state_before_sha256"] == report["initial_model_state_sha256"]
            assert off["step"]["state_before_sha256"] == report["initial_model_state_sha256"]
            assert on["input_graph_devices_before"] == {"positive": "cpu", "negative": "cpu"}
            assert off["input_graph_devices_before"] == {"positive": "cpu", "negative": "cpu"}
            assert on["input_graph_devices_after"] == {"positive": "cpu", "negative": "cpu"}
            assert off["input_graph_devices_after"] == {"positive": "cpu", "negative": "cpu"}
            assert pair["comparison"]["post_rng_exact_match"] is True
            for label in ("loss", "clipped_gradients", "updated_parameters", "optimizer_slots"):
                assert pair["comparison"][label]["passed"] is True
                error_key = "max_abs" if label == "loss" else "max_abs_error"
                assert pair["comparison"][label][error_key] is not None
                if label != "loss":
                    assert pair["comparison"][label]["sha256_on"]
                    assert pair["comparison"][label]["sha256_off"]
    assert not torch.cuda.is_initialized()
    report, root, _context, val_loader, retrieval, index, val_relation_cache = (
        _invoke_synthetic_lifecycle(tmp_path)
    )

    assert report["formal_result"] is False
    assert report["test_used"] is False
    assert [step["case"] for step in report["measured_train_steps"]] == list(FORMAL_CASES)
    assert all(step["batch"]["queries"] == 2 and step["batch"]["negative_graphs"] == 4
               for step in report["measured_train_steps"])
    assert all(step["step"]["loss_finite"] and step["step"]["parameters_updated"]
               for step in report["measured_train_steps"])
    assert len({step["step"]["state_after_sha256"] for step in report["measured_train_steps"]}) == 3
    assert report["contrastive_validation"]["queries_consumed"] == len(val_loader.dataset)
    assert report["candidate_retrieval_validation"]["queries"] == len(index["sequences"])
    assert report["candidate_retrieval_validation"]["molecules"] == len(index["mol_smiles"])
    assert report["candidate_retrieval_validation"]["metrics_suppressed"] is True
    assert report["checkpoint_reload"]["strict_load"] is True
    assert (root / "scratch" / "resource_only_graphormer_state.pt").is_file()
    assert (root / "scratch" / "resource_only_construction_config.json").is_file()
    assert (retrieval.output_dir / "a33_resource_only_epoch000.pt").is_file()
    assert val_relation_cache.stats()["max_bytes"] == 1 << 20
    assert not torch.cuda.is_initialized()


def test_complete_denominator_mismatch_is_rejected_before_model_build(tmp_path):
    context, _val_loader, _retrieval, _index, _cache = _build_synthetic_context(
        tmp_path, phase_name="count_mismatch",
    )
    actual = len(context["candidate_dataset"])
    with pytest.raises(PhaseProbeError, match="complete train-query denominator"):
        _invoke_synthetic_lifecycle(
            tmp_path,
            phase_name="count_mismatch",
            expected_train_queries=actual + 1,
        )
    assert not (tmp_path / "count_mismatch" / "scratch" / "resource_only_graphormer_state.pt").exists()


def test_checkpoint_state_hash_mismatch_fails_after_full_cpu_reload(tmp_path, monkeypatch):
    original_load = torch.load

    def corrupt_loaded_state(*args, **kwargs):
        state = original_load(*args, **kwargs)
        for value in state.values():
            if isinstance(value, torch.Tensor) and value.is_floating_point() and value.numel():
                value.view(-1)[0] += 1.0
                break
        else:
            raise AssertionError("Synthetic model state has no floating tensor to corrupt")
        return state

    monkeypatch.setattr(torch, "load", corrupt_loaded_state)
    with pytest.raises(PhaseProbeError, match="Strict scratch reload changed the full model state tensor hash"):
        _invoke_synthetic_lifecycle(tmp_path, phase_name="checkpoint_hash_mismatch")
    scratch = tmp_path / "checkpoint_hash_mismatch" / "scratch"
    assert (scratch / "resource_only_graphormer_state.pt").is_file()
    assert (scratch / "resource_only_construction_config.json").is_file()


def test_missing_positive_target_graph_is_constructed_one_at_a_time_for_lru_bound():
    target = "CCO"
    target_key = identity(target)

    class TinyDataset:
        def __init__(self):
            self.candidates = SimpleNamespace(metadata={
                "mol_smiles": ["CC"],
                "graph_policy": "rdkit_sanitized",
            })
            self.base = SimpleNamespace(
                _spectrum_indices=[(target_key, 0)],
                graph_policy="rdkit_sanitized",
                _mol_cache={},
            )

        def __len__(self):
            return 1

    context = {
        "candidate_dataset": TinyDataset(),
        "classified": {"train_data": {target_key: [{"smiles": target}]}},
    }
    report = _target_cache_coverage(
        context,
        {"max_nodes": 2, "max_edges": 2, "max_raw_tensor_bytes": 184},
    )
    assert report["all_target_smiles_in_candidate_cache"] is False
    assert report["missing_unique_target_smiles"] == 1
    assert report["missing_target_graphs_constructed_and_released"] == 1
    assert report["missing_target_graph_max_nodes"] == 3
    assert report["missing_target_graph_max_directed_edges"] == 4
    assert report["missing_target_graph_max_raw_tensor_bytes"] == 312
    assert report["combined_positive_negative_max_raw_tensor_bytes_per_graph"] == 312
    assert report["combined_positive_negative_20000_entry_raw_tensor_upper_bound_bytes"] == 6_240_000
    assert context["candidate_dataset"].base._mol_cache == {}


def test_combined_raw_graph_cache_budget_rejects_overflow_before_model_or_optimizer(tmp_path, monkeypatch):
    budget = phase_probe.POSITIVE_NEGATIVE_RAW_CACHE_BUDGET_BYTES
    accepted = phase_probe._enforce_target_cache_raw_payload_budget({
        "combined_positive_negative_20000_entry_raw_tensor_upper_bound_bytes": budget,
    })
    assert accepted["estimated_upper_bound_bytes"] == budget
    assert accepted["remaining_bytes"] == 0
    with pytest.raises(PhaseProbeError, match="exceeds.*budget"):
        phase_probe._enforce_target_cache_raw_payload_budget({
            "combined_positive_negative_20000_entry_raw_tensor_upper_bound_bytes": budget + 1,
        })

    context, val_loader, retrieval_validator, index, val_relation_cache = _build_synthetic_context(
        tmp_path, phase_name="oversized_raw_graph_cache",
    )
    per_graph_bytes = budget // 20_000 + 1
    coverage = _target_cache_coverage(
        context,
        {"max_nodes": 2, "max_edges": 2, "max_raw_tensor_bytes": per_graph_bytes},
    )
    observed_bound = coverage["combined_positive_negative_20000_entry_raw_tensor_upper_bound_bytes"]
    assert observed_bound == 20_000 * per_graph_bytes
    assert observed_bound > budget

    data_path = tmp_path / "profile_input"
    data_path.mkdir()
    (data_path / "dataset_manifest.json").write_text("{}", encoding="utf-8")
    (data_path / "train.pkl").write_bytes(b"synthetic train input")
    (data_path / "val.pkl").write_bytes(b"synthetic val input")
    candidate_metadata = tmp_path / "candidate_metadata.json"
    candidate_metadata.write_text("{}", encoding="utf-8")
    candidate_input = tmp_path / "candidate_training_input.json"
    candidate_input.write_text(
        json.dumps({"provenance": {"path": str(candidate_metadata)}}), encoding="utf-8",
    )

    relation_cache = context["relation_cache"]
    relation_config = {
        "backend": "python",
        "source_fingerprint": relation_cache.implementation_fingerprint,
        "schema_version": relation_cache.settings.schema_version,
        "cache_max_bytes": relation_cache.max_bytes,
    }
    model_config = _graphormer_model_config()
    config = {
        "model": model_config,
        "train": {"align": {
            "batch_size": 2,
            "mass_block_size": 2,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "graph_cache_size": 2,
            "graphormer_relations": relation_config,
        }},
        "retrieval_validation": {
            "mol_batch_size": 2,
            "spec_batch_size": 2,
            "num_workers": 0,
            "top_k": [1, 2],
        },
    }
    input_receipts = {"cache_bounds_files": {"synthetic_fixture": True}}
    inputs = {
        "config": config,
        "legacy": {"relation_settings": {
            "max_distance": 16,
            "max_degree": 8,
            "max_hops": 2,
            "backend": "python",
            "schema_version": relation_cache.settings.schema_version,
        }},
        "data_path": data_path,
        "input_receipts": input_receipts,
        "cache_bounds": {
            "receipt": {"max_raw_tensor_bytes": per_graph_bytes},
            "receipt_file": {"path": str(tmp_path / "synthetic_bounds.json"), "sha256": "a" * 64},
        },
        "config_binding": {"sidecar": {"run_root": str(tmp_path / "generated_run")}},
        "current_profile_sources": {"synthetic": True},
    }
    output = tmp_path / "phase_profile_output"
    output_resolved = output.resolve()
    storage_root = Path("/data1/zyl/SpecEmbedding").resolve()
    original_is_relative_to = Path.is_relative_to

    def allow_temp_output_for_path_guard(self, other):
        if self.resolve() == output_resolved and Path(other).resolve() == storage_root:
            return True
        return original_is_relative_to(self, other)

    monkeypatch.setattr(Path, "is_relative_to", allow_temp_output_for_path_guard)
    monkeypatch.setattr(phase_probe, "_phase_source_receipts", lambda *_args: {"synthetic": True})
    monkeypatch.setattr(phase_probe, "_formal_phase_inputs", lambda **_kwargs: inputs)
    monkeypatch.setattr(phase_probe, "_verify_bounds_source_files", lambda _bounds: input_receipts["cache_bounds_files"])

    from SpecEmbedding.utils import formal_alignment, graphormer_chunk_probe, graphormer_recovery_probe

    monkeypatch.setattr(graphormer_recovery_probe, "_relation_settings_for_profile", lambda legacy, _fp: legacy)
    monkeypatch.setattr(graphormer_chunk_probe, "build_candidate_context", lambda **_kwargs: context)
    monkeypatch.setattr(phase_probe, "_build_validation_runtime", lambda *_args: pytest.fail(
        "over-budget guard must run before building validation runtime",
    ))
    events = []

    def unexpected_model_construction(*_args, **_kwargs):
        events.append("model")
        raise AssertionError("over-budget phase must not construct a model")

    def unexpected_optimizer_construction(*_args, **_kwargs):
        events.append("optimizer")
        raise AssertionError("over-budget phase must not construct an optimizer")

    monkeypatch.setattr(formal_alignment, "build_formal_alignment", unexpected_model_construction)
    monkeypatch.setattr(torch.optim, "AdamW", unexpected_optimizer_construction)

    with pytest.raises(PhaseProbeError, match=str(observed_bound)):
        phase_probe.run_phase_profile(
            config_path=tmp_path / "config.yaml",
            legacy_manifest_path=tmp_path / "legacy.json",
            data_path=data_path,
            candidate_training_input_path=candidate_input,
            validation_index_path=tmp_path / "validation_index.pt",
            validation_graph_cache_path=tmp_path / "validation_graph_cache",
            train_graph_cache_path=tmp_path / "train_graph_cache",
            cache_bounds_receipt_path=tmp_path / "cache_bounds.json",
            output_root=output,
            device="cpu",
            expected_source_root=tmp_path,
            expected_source_commit="a" * 40,
            allow_test_source=True,
        )

    assert events == []
    progress = json.loads((output / "phase_progress.json").read_text(encoding="utf-8"))
    failure = json.loads((output / "phase_failure.json").read_text(encoding="utf-8"))
    assert progress["state"] == "complete_target_graph_coverage_raw_cache_budget_check_pending_nonformal"
    assert progress["formal_result"] is False
    assert progress["target_graph_cache_coverage"][
        "combined_positive_negative_20000_entry_raw_tensor_upper_bound_bytes"
    ] == observed_bound
    assert progress["raw_graph_cache_payload_budget_limit_bytes"] == budget
    assert failure["partial_output_preserved"] is True
    assert str(observed_bound) in failure["error"]
    assert str(budget) in failure["error"]


def test_checkpoint_ab_profile_skips_validation_and_writes_distinct_terminal_artifact(tmp_path, monkeypatch):
    from SpecEmbedding.utils import graphormer_chunk_probe, graphormer_recovery_probe

    context, _val_loader, _retrieval, _index, _cache = _build_synthetic_context(
        tmp_path, phase_name="checkpoint_ab_profile",
    )
    data = tmp_path / "profile_data"
    data.mkdir()
    for name, payload in (("dataset_manifest.json", b"{}"), ("train.pkl", b"synthetic-train"),
                          ("val.pkl", b"synthetic-val")):
        (data / name).write_bytes(payload)
    metadata = tmp_path / "candidate_metadata.json"
    metadata.write_text("{}", encoding="utf-8")
    candidate = tmp_path / "candidate_input.json"
    candidate.write_text(json.dumps({"provenance": {"path": str(metadata)}}), encoding="utf-8")
    config_path, legacy_path = tmp_path / "params.yaml", tmp_path / "legacy.json"
    config_path.write_text("synthetic config", encoding="utf-8")
    legacy_path.write_text("{}", encoding="utf-8")

    relation_cache = context["relation_cache"]
    relation_runtime = {
        "backend": "python",
        "source_fingerprint": relation_cache.implementation_fingerprint,
        "schema_version": relation_cache.settings.schema_version,
        "cache_max_bytes": relation_cache.max_bytes,
    }
    config = {
        "model": _graphormer_model_config(),
        "train": {"align": {
            "batch_size": 2, "mass_block_size": 2, "lr": 1e-3, "weight_decay": 0.0,
            "num_workers": 0, "graph_cache_size": 5,
            "graphormer_relations": relation_runtime,
        }},
        "retrieval_validation": {"num_workers": 0, "graphormer_relations": relation_runtime},
    }
    bounds_files = {"synthetic_fixture": {"sha256": "a" * 64}}
    inputs = {
        "config": config,
        "legacy": {"relation_settings": {
            "max_distance": 16, "max_degree": 8, "max_hops": 2,
            "backend": "python", "schema_version": relation_cache.settings.schema_version,
        }},
        "config_binding": {
            "sidecar": {"run_root": str(tmp_path / "generated_run")},
            "receipt": {"synthetic_only": True},
        },
        "cache_bounds": {
            "receipt": {
                "cache_directory": str(tmp_path / "candidate-cache"),
                "manifest_sha256": "1" * 64, "audit_sha256": "2" * 64,
                "graph_count": 6, "node_ptr_sha256": "3" * 64, "edge_ptr_sha256": "4" * 64,
                "max_nodes": 10, "max_edges": 20, "max_raw_tensor_bytes": 4096,
                "raw_tensor_cache_20000_bytes": 81_920_000,
            },
            "receipt_file": {"path": str(tmp_path / "bounds.json"), "sha256": "5" * 64},
        },
        "current_profile_sources": {"synthetic": True},
        "input_receipts": {"cache_bounds_files": bounds_files},
    }
    monkeypatch.setattr(phase_probe, "_phase_source_receipts", lambda *_args: {"synthetic": True})
    monkeypatch.setattr(phase_probe, "_formal_phase_inputs", lambda **_kwargs: inputs)
    monkeypatch.setattr(phase_probe, "_verify_bounds_source_files", lambda _bounds: bounds_files)
    monkeypatch.setattr(graphormer_recovery_probe, "_current_source_bindings", lambda **_kwargs: inputs[
        "current_profile_sources"
    ])
    case_indices = {"canonical": [0, 1], "tail350": [1, 2], "tail391": [2, 3]}
    monkeypatch.setattr(graphormer_recovery_probe, "_case_selection", lambda _context, case: (
        {"dataset_indices": case_indices[case]}, 1,
    ))
    monkeypatch.setattr(graphormer_recovery_probe, "_relation_settings_for_profile", lambda legacy, _fp: legacy)
    monkeypatch.setattr(graphormer_chunk_probe, "build_candidate_context", lambda **_kwargs: context)
    monkeypatch.setattr(phase_probe, "_build_validation_runtime", lambda *_args: pytest.fail(
        "checkpoint A/B must branch before constructing complete validation runtime",
    ))

    output = tmp_path / "checkpoint_ab_profile_output"
    output_resolved = output.resolve()
    storage_root = Path("/data1/zyl/SpecEmbedding").resolve()
    original_is_relative_to = Path.is_relative_to

    def allow_temp_output_for_path_guard(self, other):
        if self.resolve() == output_resolved and Path(other).resolve() == storage_root:
            return True
        return original_is_relative_to(self, other)

    monkeypatch.setattr(Path, "is_relative_to", allow_temp_output_for_path_guard)
    report_path = phase_probe.run_phase_profile(
        config_path=config_path, legacy_manifest_path=legacy_path, data_path=data,
        candidate_training_input_path=candidate, validation_index_path=tmp_path / "unused-index.pt",
        validation_graph_cache_path=tmp_path / "unused-validation-cache",
        train_graph_cache_path=tmp_path / "unused-train-cache",
        cache_bounds_receipt_path=tmp_path / "bounds.json", output_root=output, device="cpu",
        expected_source_root=tmp_path, expected_source_commit="a" * 40,
        allow_test_source=True, checkpoint_ab=True, allow_synthetic_for_tests=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    progress = json.loads((output / "phase_progress.json").read_text(encoding="utf-8"))
    assert report_path.name == "graphormer_checkpoint_ab_resource_manifest.json"
    assert report["state"] == phase_probe.CHECKPOINT_AB_COMPLETE_STATE
    assert report["test_used"] is False
    assert report["synthetic_only"] is True
    assert report["full_phase_ram_gate_passed"] is False
    assert report["full_validation_runtime_built"] is False
    assert report["formal_validation_denominator"] is None
    assert report["phase_elapsed_seconds"] > 0
    assert report["model_construction_config"]["base"]["graphormer_execution"][
        "activation_checkpoint"
    ] is True
    assert report["model_construction_config"]["checkpoint_on"]["activation_checkpoint"] is True
    assert report["model_construction_config"]["checkpoint_off"]["activation_checkpoint"] is False
    assert progress["state"] == phase_probe.CHECKPOINT_AB_COMPLETE_STATE
    assert progress["completed_steps"] == 18
    assert not (output / "graphormer_phase_resource_manifest.json").exists()


def test_cache_bounds_receipt_is_synthetic_only_and_fails_closed(tmp_path):
    receipt = {
        "state": "complete_train_graph_cache_bounds",
        "formal_result": False,
        "synthetic_only": True,
        "cache_directory": str((tmp_path / "cache").resolve()),
        "graph_count": 3,
        "manifest_sha256": "a" * 64,
        "audit_sha256": "b" * 64,
        "node_ptr_sha256": "c" * 64,
        "edge_ptr_sha256": "d" * 64,
        "max_nodes": 3,
        "max_edges": 4,
        "max_raw_tensor_bytes": 312,
        "raw_tensor_cache_20000_bytes": 6_240_000,
        "input_file_receipts": {
            name: {"sha256_source": "synthetic-fixture"}
            for name in ("manifest.json", "audit.json", "node_ptr.bin", "edge_ptr.bin")
        },
    }
    receipt_path = tmp_path / "bounds.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(PhaseProbeError, match="Synthetic cache bounds"):
        validate_cache_bounds_receipt(receipt_path, expected_cache_directory=tmp_path / "cache")
    checked = validate_cache_bounds_receipt(
        receipt_path,
        expected_cache_directory=tmp_path / "cache",
        allow_synthetic_for_tests=True,
    )
    assert checked["receipt"]["synthetic_only"] is True


def test_phase_entry_import_and_public_binding_api_fail_closed(tmp_path):
    from SpecEmbedding.utils import graphormer_phase_probe as phase
    from SpecEmbedding.utils.graphormer_chunk_probe import build_candidate_context
    from SpecEmbedding.utils.graphormer_recovery_probe import (
        RecoveryProbeError,
        load_verified_recovery_bindings,
    )

    assert callable(phase.run_phase_profile)
    assert callable(phase.run_phase_cli)
    assert callable(build_candidate_context)
    with pytest.raises((RecoveryProbeError, FileNotFoundError), match="manifest|legacy|No such file"):
        load_verified_recovery_bindings(
            tmp_path / "missing-config.yaml",
            tmp_path / "missing-legacy.json",
            tmp_path / "data",
            tmp_path / "candidate.json",
            allow_test_source=True,
        )


def test_gpu_invocation_requires_registered_physical_and_logical_zero():
    valid_uuid = "GPU-01234567-89ab-cdef-0123-456789abcdef"
    validate_gpu_invocation(device="cuda:0", physical_gpu=0, gpu_uuid=valid_uuid)
    with pytest.raises(PhaseProbeError, match="cuda:0"):
        validate_gpu_invocation(device="cpu", physical_gpu=0, gpu_uuid=valid_uuid)
    with pytest.raises(PhaseProbeError, match="physical GPU 0"):
        validate_gpu_invocation(device="cuda:0", physical_gpu=1, gpu_uuid=valid_uuid)
    with pytest.raises(PhaseProbeError, match="GPU UUID"):
        validate_gpu_invocation(device="cuda:0", physical_gpu=0, gpu_uuid="GPU-bad")


def test_phase_cli_has_no_synthetic_override_and_never_initializes_cuda(monkeypatch, capsys):
    from probe_graphormer_phases import build_parser

    argv = [
        "--config", "params.yaml",
        "--legacy-manifest", "legacy.json",
        "--data", "/tmp/data",
        "--candidate-training-input", "candidate.json",
        "--validation-index", "index.json",
        "--validation-graph-cache", "/tmp/val-cache",
        "--train-graph-cache", "/tmp/train-cache",
        "--cache-bounds-receipt", "/tmp/bounds.json",
        "--output-root", "/tmp/output",
        "--phase-source-root", "/tmp/source",
        "--phase-source-commit", "0" * 40,
        "--device", "cuda:0",
        "--physical-gpu", "0",
        "--gpu-uuid", "GPU-0123456789",
        "--test-synthetic",
    ]
    with pytest.raises(SystemExit) as caught:
        build_parser().parse_args(argv)
    assert caught.value.code == 2
    assert "unrecognized arguments: --test-synthetic" in capsys.readouterr().err
    assert not torch.cuda.is_initialized()


def test_phase_cli_candidate_graph_cache_flag_is_opt_in_and_passed_to_payload(tmp_path, monkeypatch):
    from probe_graphormer_phases import build_parser
    from SpecEmbedding.utils import gpu, gpu_pool, gpu_stage_claim

    gpu_uuid = "GPU-01234567-89ab-cdef-0123-456789abcdef"
    train_cache = tmp_path / "train-cache"
    base_argv = [
        "--config", str(tmp_path / "params.yaml"),
        "--legacy-manifest", str(tmp_path / "legacy.json"),
        "--data", str(tmp_path / "data"),
        "--candidate-training-input", str(tmp_path / "candidates.json"),
        "--validation-index", str(tmp_path / "index.json"),
        "--validation-graph-cache", str(tmp_path / "validation-cache"),
        "--train-graph-cache", str(train_cache),
        "--cache-bounds-receipt", str(tmp_path / "bounds.json"),
        "--phase-source-root", str(tmp_path / "source"),
        "--phase-source-commit", "0" * 40,
        "--device", "cuda:0",
        "--physical-gpu", "0",
        "--gpu-uuid", gpu_uuid,
    ]
    parser = build_parser()
    enabled_args = parser.parse_args([
        *base_argv, "--output-root", str(tmp_path / "enabled-output"),
        "--use-candidate-graph-cache",
    ])
    default_args = parser.parse_args([
        *base_argv, "--output-root", str(tmp_path / "default-output"),
    ])
    checkpoint_args = parser.parse_args([
        *base_argv, "--output-root", str(tmp_path / "checkpoint-ab-output"), "--checkpoint-ab",
    ])
    assert enabled_args.use_candidate_graph_cache is True
    assert default_args.use_candidate_graph_cache is False
    assert default_args.checkpoint_ab is False
    assert checkpoint_args.checkpoint_ab is True

    class FakeClaim:
        def release(self, _receipt):
            released.append(True)

    released = []
    fake_state = {"state": "synthetic_test_admitted"}
    monkeypatch.setattr(phase_probe, "validate_gpu_invocation", lambda **_kwargs: None)
    monkeypatch.setattr(phase_probe, "_validate_runtime_gpu_uuid_mapping", lambda **_kwargs: {})
    monkeypatch.setattr(phase_probe, "_phase_source_receipts", lambda *_args: {"synthetic": True})
    monkeypatch.setattr(gpu, "gpu_snapshot", lambda *_args, **_kwargs: pytest.fail("unexpected GPU query"))
    monkeypatch.setattr(gpu_pool, "pin_pool", lambda _indices: {"0": gpu_uuid})
    monkeypatch.setattr(gpu_pool, "pool_environment", lambda _entry: {})
    monkeypatch.setattr(
        gpu_stage_claim,
        "wait_for_stage_gpu_claim",
        lambda *_args, **_kwargs: (FakeClaim(), fake_state),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _index: SimpleNamespace(uuid=gpu_uuid),
    )
    monkeypatch.setattr(torch.cuda, "init", lambda: pytest.fail("CLI must not initialize CUDA"))

    report_paths = {
        "enabled": tmp_path / "stubbed-enabled-report.json",
        "default": tmp_path / "stubbed-default-report.json",
        "checkpoint_ab": tmp_path / "stubbed-checkpoint-ab-report.json",
    }
    payload_calls = []

    def fake_payload(**kwargs):
        payload_calls.append(kwargs)
        if kwargs["candidate_graph_cache_path"] is not None:
            return report_paths["enabled"]
        if kwargs["checkpoint_ab"]:
            return report_paths["checkpoint_ab"]
        return report_paths["default"]

    report_states = {
        report_paths["enabled"]: phase_probe.FULL_PHASE_COMPLETE_STATE,
        report_paths["default"]: phase_probe.FULL_PHASE_COMPLETE_STATE,
        report_paths["checkpoint_ab"]: phase_probe.CHECKPOINT_AB_COMPLETE_STATE,
    }

    monkeypatch.setattr(phase_probe, "run_phase_profile", fake_payload)
    monkeypatch.setattr(phase_probe, "_read_json", lambda path, *_args: {"state": report_states[path]})
    monkeypatch.setattr(phase_probe, "_replace_json", lambda *_args: None)

    assert phase_probe.run_phase_cli(enabled_args) == report_paths["enabled"]
    assert phase_probe.run_phase_cli(default_args) == report_paths["default"]
    assert phase_probe.run_phase_cli(checkpoint_args) == report_paths["checkpoint_ab"]
    assert [call["candidate_graph_cache_path"] for call in payload_calls] == [str(train_cache), None, None]
    assert [call["checkpoint_ab"] for call in payload_calls] == [False, False, True]
    assert released == [True, True, True]
    assert not torch.cuda.is_initialized()
