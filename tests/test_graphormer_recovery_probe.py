from __future__ import annotations

import copy
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from rdkit import Chem

from SpecEmbedding.config import config as default_config
from SpecEmbedding.data.datasets_align import AlignGraphDataset
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset
from SpecEmbedding.utils.graphormer_recovery_probe import (
    EXECUTION_SETTINGS,
    RELATION_CACHE_BYTES,
    RecoveryProbeError,
    _assert_generated_config_binding,
    _assert_replay_matches,
    _batch_counts,
    _capture_cpu_rng,
    _load_configuration_sources,
    _restore_cpu_rng,
    _save_batch,
    _seed_cpu_rng,
    _validate_config_against_legacy,
    batch_sha256,
    make_recovery_config,
    write_recovery_config,
)
from SpecEmbedding.utils.graphormer_relations import (
    GraphormerRelationCache,
    GraphormerRelationSettings,
)
from SpecEmbedding.utils.mass_batching import MassBlockBatchSampler
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


def _inchi2d(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)).split("-")[0]


def _source_config(root) -> dict:
    value = copy.deepcopy(default_config.to_dict())
    value["storage"]["root"] = str(root)
    value["data"].update({
        "data_path": "processed",
        "raw_path": "raw",
        "candidates_path": "candidates",
        "cid_smiles_path": "candidates/CID-SMILES",
    })
    value["model"]["type"] = "graphormer"
    value["model"]["graphormer"] = {
        "hidden_dim": 128,
        "n_layers": 4,
        "n_heads": 8,
        "ffn_dim": 512,
        "dropout_rate": 0.2,
        "size_feature_dim": 32,
        "norm_type": "layernorm",
        "norm_eps": 1e-5,
        "max_distance": 128,
        "max_degree": 128,
        "max_hops": 10,
        "initialization_seed": 33042,
        "initialization_scheme": "graphormer_v1",
        "graph_policy": "rdkit_sanitized",
    }
    value["model"].pop("graphormer_execution", None)
    align = value["train"]["align"]
    align["batch_size"] = 128
    align["batching"] = "mass_blocks"
    align["mass_block_size"] = 32
    align["num_workers"] = 4
    align["candidate_supervision"].update({
        "enabled": True,
        "negative_count": 16,
        "loss_weight": 2.0,
        "pool_cache_size": 128,
        "graph_cache_size": 10000,
    })
    align["graphormer_relations"] = {
        "backend": "python",
        "source_fingerprint": "a" * 64,
        "schema_version": "graphormer-relations-v1",
        "cache_max_bytes": 256 * 1024 * 1024,
    }
    value["retrieval_validation"]["num_workers"] = 4
    value["retrieval_validation"]["graphormer_relations"] = copy.deepcopy(align["graphormer_relations"])
    value["fulltrain"]["expected_counts"] = {"train": 194119, "val": 19429, "test": 17556}
    value["fulltrain"]["exclude_val_query_indices"] = [7686, 7687, 7688, 8464, 8465, 8466]
    value["augmentation"].update({
        "prob": 0.5,
        "node_drop_rate": 0.1,
        "edge_mask_rate": 0.1,
        "edge_mask_mode": "independent_rows",
    })
    return value


def _parent_gine_config(graphormer_config):
    parent = copy.deepcopy(graphormer_config)
    parent["model"]["type"] = "gine"
    parent["model"].pop("graphormer", None)
    parent["model"].pop("graphormer_execution", None)
    parent["train"]["align"].pop("graphormer_relations", None)
    parent["retrieval_validation"].pop("graphormer_relations", None)
    return parent


def _write_configuration_sources(root, graphormer_config, *, parent_config=None):
    root.mkdir(parents=True, exist_ok=True)
    source_path = root / "params.yaml"
    parent_path = root / "probe_params.yaml"
    graph_path = root / "graphormer.json"
    receipt_path = root / "configuration_receipt.json"
    parent_config = parent_config or _parent_gine_config(graphormer_config)
    source_path.write_text(yaml.safe_dump(graphormer_config, sort_keys=False), encoding="utf-8")
    parent_path.write_text(yaml.safe_dump(parent_config, sort_keys=False), encoding="utf-8")
    graph_path.write_text(
        json.dumps(graphormer_config["model"]["graphormer"], sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    def receipt(path):
        raw = path.read_bytes()
        return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}

    runtime = graphormer_config["train"]["align"]["graphormer_relations"]
    value = {
        "state": "prepared_configuration_only",
        "formal_dispatched": False,
        "model_results": None,
        "relation_implementation_fingerprint": runtime["source_fingerprint"],
        "artifacts": {
            "params.yaml": receipt(source_path),
            "probe_params.yaml": receipt(parent_path),
            "graphormer.json": receipt(graph_path),
        },
    }
    receipt_path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "source_path": source_path,
        "parent_path": parent_path,
        "graph_path": graph_path,
        "receipt_path": receipt_path,
    }


def _legacy_manifest_for_sources(sources, graphormer_config):
    bound = _load_configuration_sources(sources["source_path"], sources["receipt_path"])
    runtime = graphormer_config["train"]["align"]["graphormer_relations"]
    return {
        "inputs": {
            "config": {
                "path": bound["artifacts"]["probe_params.yaml"]["path"],
                "sha256": bound["artifacts"]["probe_params.yaml"]["sha256"],
            },
            "graphormer_config": {
                "path": bound["artifacts"]["graphormer.json"]["path"],
                "sha256": bound["artifacts"]["graphormer.json"]["sha256"],
            },
        },
        "graphormer_config": bound["graphormer_config"],
        "relation_binding": {
            "implementation_fingerprint": bound["relation_implementation_fingerprint"],
        },
        "relation_settings": {
            "backend": runtime["backend"],
            "max_distance": graphormer_config["model"]["graphormer"]["max_distance"],
            "max_degree": graphormer_config["model"]["graphormer"]["max_degree"],
            "max_hops": graphormer_config["model"]["graphormer"]["max_hops"],
            "schema_version": runtime["schema_version"],
        },
        "relation_cache_bytes": runtime["cache_max_bytes"],
    }


def test_recovery_config_preserves_a33_science_and_binds_new_runtime(tmp_path):
    storage_root = tmp_path / "storage"
    source = _source_config(storage_root)
    sources = _write_configuration_sources(storage_root / "source", source)

    generated, report = make_recovery_config(
        source,
        source_config_path=sources["source_path"],
        configuration_receipt_path=sources["receipt_path"],
        storage_root=storage_root,
        run_name="ram-probe-test",
        allow_test_source=True,
    )

    assert generated["model"]["graphormer_execution"] == EXECUTION_SETTINGS
    assert generated["train"]["align"]["batch_size"] == 128
    assert generated["train"]["align"]["candidate_supervision"]["negative_count"] == 16
    assert generated["train"]["align"]["candidate_supervision"]["loss_weight"] == 2.0
    assert generated["train"]["align"]["num_workers"] == 0
    assert generated["retrieval_validation"]["num_workers"] == 0
    assert generated["train"]["align"]["graphormer_relations"]["cache_max_bytes"] == RELATION_CACHE_BYTES
    assert generated["retrieval_validation"]["graphormer_relations"]["cache_max_bytes"] == RELATION_CACHE_BYTES
    assert generated["train"]["align"]["graphormer_relations"]["source_fingerprint"] != "a" * 64
    assert generated["retrieval_validation"]["graphormer_relations"]["source_fingerprint"] == generated[
        "train"]["align"]["graphormer_relations"]["source_fingerprint"]
    assert report["source_config_science_sha256"] == report["recovery_config_science_sha256"]
    assert generated["general"]["save_dir"] == str(storage_root / "graphormer_recovery" / "ram-probe-test" / "output")
    assert generated["data"]["cache_path"].startswith(str(storage_root / "graphormer_recovery" / "ram-probe-test"))


def test_checkpoint_off_config_reloads_and_binds_only_registered_execution_change(tmp_path, monkeypatch):
    storage_root = tmp_path / "storage"
    source = _source_config(storage_root)
    sources = _write_configuration_sources(storage_root / "source", source)
    report = write_recovery_config(
        sources["source_path"], configuration_receipt_path=sources["receipt_path"],
        storage_root=storage_root, run_name="checkpoint-off", activation_checkpoint=False,
        allow_test_source=True,
    )
    config_path = storage_root / "graphormer_recovery" / "checkpoint-off" / "config" / "params.yaml"
    generated = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    off_settings = {**EXECUTION_SETTINGS, "activation_checkpoint": False}

    assert generated["model"]["graphormer_execution"] == off_settings
    assert report["changes"]["model.graphormer_execution"] == off_settings
    assert report["changes"]["execution_contract"].startswith("explicit checkpoint-off")
    assert report["source_config_science_sha256"] == report["recovery_config_science_sha256"]
    assert report["production_config_loader"] == "SpecEmbedding.config.load_config:passed"
    legacy = _legacy_manifest_for_sources(sources, source)
    bound = _assert_generated_config_binding(config_path, legacy, allow_test_source=True)
    assert bound["execution_settings"] == off_settings

    parent = copy.deepcopy(source["model"])
    parent["type"] = "gine"
    parent.pop("graphormer")
    parent.pop("graphormer_execution", None)
    legacy.update({
        "parent_model_config": parent,
        "augmentation_config": source["augmentation"],
        "tokenizer_config": source["data"]["tokenizer"],
        "expected_counts": source["fulltrain"]["expected_counts"],
        "exclude_val_query_indices": source["fulltrain"]["exclude_val_query_indices"],
        "candidate_settings": source["train"]["align"]["candidate_supervision"],
    })
    _validate_config_against_legacy(generated, legacy, expected_execution_settings=off_settings)
    with pytest.raises(RecoveryProbeError, match="sidecar-bound checkpoint variant"):
        _validate_config_against_legacy(generated, legacy)
    from SpecEmbedding.utils import graphormer_recovery_probe as recovery_probe

    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    monkeypatch.setattr(recovery_probe, "_verify_legacy_bindings", lambda *_args, **_kwargs: {})
    loaded = recovery_probe.load_verified_recovery_bindings(
        config_path, legacy_path, storage_root / "data", storage_root / "candidate.json",
        allow_test_source=True,
    )
    assert loaded["config"]["model"]["graphormer_execution"] == off_settings


@pytest.mark.parametrize(("field", "changed_value"), [
    ("activation_checkpoint", True),
    ("max_graphs", 64),
])
def test_checkpoint_off_receipt_rejects_yaml_execution_drift(tmp_path, field, changed_value):
    storage_root = tmp_path / "storage"
    source = _source_config(storage_root)
    sources = _write_configuration_sources(storage_root / "source", source)
    report = write_recovery_config(
        sources["source_path"], configuration_receipt_path=sources["receipt_path"],
        storage_root=storage_root, run_name="checkpoint-off-drift", activation_checkpoint=False,
        allow_test_source=True,
    )
    config_path = Path(report["config_path"])
    sidecar_path = config_path.parent / "recovery_config_manifest.json"
    legacy = _legacy_manifest_for_sources(sources, source)
    modified = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    modified["model"]["graphormer_execution"][field] = changed_value
    serialized = yaml.safe_dump(modified, sort_keys=False, allow_unicode=True)
    config_path.write_text(serialized, encoding="utf-8")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    raw = config_path.read_bytes()
    sidecar["recovery_config"] = {
        "path": str(config_path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
    }
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(RecoveryProbeError, match="execution differs"):
        _assert_generated_config_binding(config_path, legacy, allow_test_source=True)


def test_checkpoint_override_requires_a_real_boolean(tmp_path):
    storage_root = tmp_path / "storage"
    source = _source_config(storage_root)
    sources = _write_configuration_sources(storage_root / "source", source)
    with pytest.raises(RecoveryProbeError, match="activation_checkpoint must be a boolean"):
        make_recovery_config(
            source, source_config_path=sources["source_path"],
            configuration_receipt_path=sources["receipt_path"], storage_root=storage_root,
            run_name="bad-checkpoint-type", activation_checkpoint=0, allow_test_source=True,
        )


def test_recovery_cli_checkpoint_mode_defaults_on_and_passes_off(tmp_path, monkeypatch, capsys):
    import probe_graphormer_recovery as cli

    calls = []

    def capture(source_config, **kwargs):
        calls.append((source_config, kwargs))
        return {"state": "prepared_configuration_only"}

    monkeypatch.setattr(cli, "write_recovery_config", capture)
    common = [
        "generate-config", "--source-config", str(tmp_path / "params.yaml"),
        "--configuration-receipt", str(tmp_path / "receipt.json"),
        "--storage-root", str(tmp_path / "storage"), "--run-name", "cli-test",
    ]
    assert cli.main(common) == 0
    assert calls[-1][1]["activation_checkpoint"] is True
    assert cli.main([*common, "--activation-checkpoint", "off"]) == 0
    assert calls[-1][1]["activation_checkpoint"] is False
    with pytest.raises(SystemExit):
        cli.main([*common, "--activation-checkpoint", "false"])
    assert len(calls) == 2
    capsys.readouterr()


def test_config_binds_registered_chunk_contract_when_old_source_has_no_block(tmp_path):
    storage_root = tmp_path / "storage"
    source = _source_config(storage_root)
    sources = _write_configuration_sources(storage_root / "source", source)

    generated, report = make_recovery_config(
        source,
        source_config_path=sources["source_path"],
        configuration_receipt_path=sources["receipt_path"],
        storage_root=storage_root,
        run_name="bind-prior-chunk-contract",
        allow_test_source=True,
    )

    assert generated["model"]["graphormer_execution"] == EXECUTION_SETTINGS
    assert report["changes"]["execution_contract"] == (
        "bound from the previously registered A33 chunk128/pairs1048576/checkpoint=true contract"
    )


def test_configuration_receipt_rejects_unregistered_scientific_projection_change(tmp_path):
    storage_root = tmp_path / "storage"
    source = _source_config(storage_root)
    parent = _parent_gine_config(source)
    source["augmentation"]["prob"] = 0.75
    sources = _write_configuration_sources(
        tmp_path / "configuration", source, parent_config=parent
    )

    with pytest.raises(RecoveryProbeError, match="outside the registered tower/runtime projection"):
        _load_configuration_sources(sources["source_path"], sources["receipt_path"])


def test_config_cli_writer_creates_strictly_reloadable_isolated_config(tmp_path):
    storage_root = tmp_path / "storage"
    source = _source_config(storage_root)
    sources = _write_configuration_sources(tmp_path / "configuration", source)

    report = write_recovery_config(
        sources["source_path"],
        configuration_receipt_path=sources["receipt_path"],
        storage_root=storage_root,
        run_name="write-test",
        allow_test_source=True,
    )
    generated_path = storage_root / "graphormer_recovery" / "write-test" / "config" / "params.yaml"
    generated = yaml.safe_load(generated_path.read_text(encoding="utf-8"))

    assert report["config_path"] == str(generated_path)
    assert report["recovery_config"] == {
        "path": str(generated_path),
        "bytes": generated_path.stat().st_size,
        "sha256": report["recovery_config"]["sha256"],
    }
    assert generated["train"]["align"]["num_workers"] == 0
    assert generated["retrieval_validation"]["num_workers"] == 0
    assert generated["model"]["graphormer_execution"] == EXECUTION_SETTINGS
    assert report["ram_probe_output_root"] == str(
        storage_root / "graphormer_recovery" / "write-test" / "runtime" / "recovery_ram_profile"
    )
    assert generated["rerank"]["prepare"]["save_path"] == str(
        storage_root / "graphormer_recovery" / "write-test" / "output" / "rerank_prepare"
    )
    assert generated["rerank"]["train"]["save_dir"] == str(
        storage_root / "graphormer_recovery" / "write-test" / "output" / "rerank_train"
    )
    assert generated["rerank"]["eval"]["save_dir"] == str(
        storage_root / "graphormer_recovery" / "write-test" / "output" / "rerank_eval"
    )
    legacy = _legacy_manifest_for_sources(sources, source)
    bound = _assert_generated_config_binding(
        generated_path,
        legacy,
        allow_test_source=True,
    )
    assert bound["sidecar"]["profile_source_binding"]["test_only_untrusted_source"] is True
    assert bound["receipt"] == report["recovery_config"]
    assert set(bound["sidecar"]["source_artifacts"]) == {
        "params.yaml", "probe_params.yaml", "graphormer.json"
    }
    assert report["configuration_receipt"]["sha256"] == hashlib.sha256(
        sources["receipt_path"].read_bytes()
    ).hexdigest()
    with pytest.raises(RecoveryProbeError, match="byte count"):
        _assert_generated_config_binding(
            generated_path,
            {
                **legacy,
                "inputs": {
                    **legacy["inputs"],
                    "config": {**legacy["inputs"]["config"], "bytes": 1},
                },
            },
            allow_test_source=True,
        )
    wrong_graph_hash = copy.deepcopy(legacy)
    wrong_graph_hash["inputs"]["graphormer_config"]["sha256"] = "f" * 64
    with pytest.raises(RecoveryProbeError, match="path or SHA-256"):
        _assert_generated_config_binding(generated_path, wrong_graph_hash, allow_test_source=True)


def test_configuration_receipt_rejects_artifact_hash_drift(tmp_path):
    source = _source_config(tmp_path / "storage")
    sources = _write_configuration_sources(tmp_path / "configuration", source)
    receipt = json.loads(sources["receipt_path"].read_text(encoding="utf-8"))
    receipt["artifacts"]["probe_params.yaml"]["sha256"] = "0" * 64
    sources["receipt_path"].write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(RecoveryProbeError, match="path or SHA-256"):
        _load_configuration_sources(sources["source_path"], sources["receipt_path"])


def test_cpu_rng_seed_is_explicit_repeatable_and_does_not_initialize_cuda():
    import random

    import torch

    if torch.cuda.is_initialized():
        pytest.skip("CPU RNG initialization test requires CUDA to be uninitialized")

    first_receipt = _seed_cpu_rng(42)
    first_state = _capture_cpu_rng()
    first_draws = (random.random(), np.random.random(), torch.rand(3))
    second_receipt = _seed_cpu_rng(42)
    second_state = _capture_cpu_rng()
    second_draws = (random.random(), np.random.random(), torch.rand(3))

    assert first_receipt == second_receipt
    assert first_receipt["seed"] == first_receipt["python_seed"] == first_receipt["numpy_seed"] == 42
    assert first_receipt["torch_cpu_seed"] == 42
    assert first_receipt["torch_cuda_initialized_before"] is False
    assert first_receipt["torch_cuda_initialized_after"] is False
    assert first_state["python"] == second_state["python"]
    assert np.array_equal(first_state["numpy"][1], second_state["numpy"][1])
    assert torch.equal(first_state["torch"], second_state["torch"])
    assert first_draws[:2] == second_draws[:2]
    assert torch.equal(first_draws[2], second_draws[2])
    assert torch.cuda.is_initialized() is False


@pytest.mark.parametrize("extra_stream", ("python", "numpy", "torch"))
def test_replay_rejects_extra_rng_consumption_even_when_batch_hash_matches(extra_stream):
    import random

    import torch

    if torch.cuda.is_initialized():
        pytest.skip("CPU RNG replay test requires CUDA to be uninitialized")

    _seed_cpu_rng(42)
    rng_before = _capture_cpu_rng()

    def simulated_loader_rng_draws():
        random.random()
        np.random.random()
        torch.rand(1)

    _restore_cpu_rng(rng_before)
    simulated_loader_rng_draws()
    first_post_rng = _capture_cpu_rng()

    _restore_cpu_rng(rng_before)
    simulated_loader_rng_draws()
    if extra_stream == "python":
        random.random()
    elif extra_stream == "numpy":
        np.random.random()
    else:
        torch.rand(1)
    replay_post_rng = _capture_cpu_rng()

    # The synthetic payload/hash deliberately stays unchanged while one RNG
    # stream advances further during replay.
    same_batch_sha = "a" * 64
    with pytest.raises(RecoveryProbeError, match="batch hash matches"):
        _assert_replay_matches(same_batch_sha, same_batch_sha, first_post_rng, replay_post_rng)


def _synthetic_production_candidate_dataset():
    smiles = ["C" * length for length in range(1, 18)]
    identities = [_inchi2d(value) for value in smiles]
    targets = smiles[:2]
    target_identities = identities[:2]
    candidate_rows = np.tile(np.arange(len(smiles), dtype=np.int32), (2, 1))
    positive = np.asarray([
        [identity == target_identity for identity in identities]
        for target_identity in target_identities
    ], dtype=np.bool_)
    metadata = {
        "raw_query_indices": np.arange(128, dtype=np.int64),
        "query_target_rows": np.asarray([0] * 64 + [1] * 64, dtype=np.int32),
        "target_smiles": targets,
        "target_identity_2d": target_identities,
        "mol_smiles": smiles,
        "mol_identity_2d": identities,
        "candidate_indices": candidate_rows,
        "source_positions": candidate_rows.astype(np.int16),
        "positive_mask": positive,
        "graph_policy": "rdkit_sanitized",
    }
    manifest_sha = "b" * 64
    candidate_index = TrainingCandidateIndex(
        metadata,
        {"dataset_manifest_sha256": manifest_sha},
        pool_cache_size=8,
    )
    data = {}
    for index in range(128):
        target = targets[0] if index < 64 else targets[1]
        identity = _inchi2d(target)
        data.setdefault(identity, []).append({
            "mz": np.asarray([100.0, 20.0, 0.0], dtype=np.float32),
            "intensity": np.asarray([2.0, 1.0, 0.0], dtype=np.float32),
            "mask": np.asarray([False, False, True], dtype=np.bool_),
            "smiles": target,
        })
    graph_settings = GraphormerRelationSettings(backend="python")
    relation_cache = GraphormerRelationCache(graph_settings, max_bytes=RELATION_CACHE_BYTES)
    base = AlignGraphDataset(
        data=data,
        keys=sorted(data),
        n_views=1,
        is_augment=False,
        graph_cache_size=8,
        full_spectra=True,
        graph_policy="rdkit_sanitized",
        augment_config={
            "prob": 0.0,
            "removal_max": 0.2,
            "removal_intensity": 0.3,
            "rate_intensity": 0.15,
            "node_drop_rate": 0.1,
            "edge_mask_rate": 0.1,
            "edge_mask_mode": "independent_rows",
        },
        graphormer_settings=graph_settings,
        graphormer_cache=relation_cache,
    )
    return CandidateAlignDataset(
        base,
        candidate_index,
        dataset_manifest_sha256=manifest_sha,
        negative_count=16,
        seed=42,
        graph_cache_size=32,
    )


def test_actual_workerless_production_loader_batch_releases_and_strictly_reloads(tmp_path):
    from SpecEmbedding.utils.graphormer_recovery_probe import (
        _production_loader_batch,
        _run_window,
        _strict_reload_release,
        _tensor_inventory,
    )

    dataset = _synthetic_production_candidate_dataset()
    masses = np.linspace(100.0, 400.0, 128)
    sampler = MassBlockBatchSampler(masses, batch_size=128, block_size=32, seed=42)
    indices = next(iter(sampler))
    batch = _production_loader_batch(dataset, indices, epoch=1)

    counts = _batch_counts(batch)
    digest = batch_sha256(batch)
    inventory = _tensor_inventory(batch)
    assert counts["logical_queries"] == 128
    assert counts["negative_graphs"] == 128 * 16
    assert counts["negative_count_min"] == counts["negative_count_max"] == 16
    assert inventory["graphormer_relation_tensor_bytes"] > 0
    assert dataset.base.graphormer_cache.stats()["bytes_used"] <= RELATION_CACHE_BYTES

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    saved = _save_batch(batch, output_root=scratch)
    del batch
    gc.collect()
    reloaded = _strict_reload_release(scratch / "selected_batch_cpu.pt", expected_sha=digest)
    assert saved["serialized_bytes"] > 0
    assert reloaded["strict_reload_batch_sha256"] == digest
    assert reloaded["payload_removed_after_check"] is True
    assert list(scratch.iterdir()) == []

    window = _run_window({
        "candidate_dataset": dataset,
        "masses": masses,
        "candidates": dataset.candidates,
        "relation_cache": dataset.base.graphormer_cache,
    }, batches=1, epoch=1)
    assert window["bounded_batches"] == 1
    assert window["records"][0]["counts"]["logical_queries"] == 128
    assert window["records"][0]["counts"]["negative_graphs"] == 128 * 16
    assert window["full_training_queries"] == 194119
