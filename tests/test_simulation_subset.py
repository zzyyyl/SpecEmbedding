import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

import run_simulation_subset as simulation_runner
from SpecEmbedding.config import config
from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
from SpecEmbedding.models_precursor_delta import build_spectrum_encoder
from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.utils.simulation_subset import (
    A24_PROTOCOL,
    PROFILE,
    PROFILE_SCHEMA_VERSION,
    SIMULATION_COUNTS,
    VAL_EXCLUSIONS,
    _construction_code_inventory,
    _subset_metadata,
    classify_simulation_records,
    profile_indices,
    validate_profile_manifest,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex
from train_align import _state_dict_sha256


def test_simulation_profile_preserves_original_validation_positions():
    binding = {"simulation_indices": {
        "train": list(range(SIMULATION_COUNTS["train"])),
        "val": list(range(SIMULATION_COUNTS["val"])),
        "test": list(range(SIMULATION_COUNTS["test"])),
    }}
    indices = profile_indices(binding)
    assert len(indices["train"]) == 99341
    assert len(indices["val"]) == 9728
    assert indices["val"][:3] == [0, 1, 2]
    assert indices["val"][7683:7689] == [7683, 7684, 7685, 7689, 7690, 7691]
    assert all(index not in indices["val"] for index in VAL_EXCLUSIONS)
    assert len(indices["test"]) == 9954


def test_simulation_classifier_keeps_source_query_ids():
    records = [
        {"identity_2d": "A", "identifier": "q10"},
        {"identity_2d": "B", "identifier": "q20"},
    ]

    class Tokenizer:
        @staticmethod
        def tokenize_sequence(values):
            return [{"mz": [1], "intensity": [1], "mask": [False], "smiles": value["smiles"]}
                    for value in values]

    records[0]["smiles"] = "C"
    records[1]["smiles"] = "N"
    result = classify_simulation_records(records, [10, 20], Tokenizer())
    assert result["raw_query_indices"] == [10, 20]
    assert result["data"]["A"][0]["raw_query_index"] == 10
    assert result["data"]["B"][0]["identifier"] == "q20"


def test_training_candidates_sample_original_query_id():
    metadata = {
        "query_target_rows": np.asarray([0, 1], dtype=np.int32),
        "raw_query_indices": np.asarray([10, 20], dtype=np.int64),
        "target_smiles": ["C", "N"],
        "target_identity_2d": ["A" * 14, "B" * 14],
        "mol_smiles": ["C", "N", "O"],
        "mol_identity_2d": ["A" * 14, "B" * 14, "C" * 14],
        "candidate_indices": np.asarray([[0, 2], [1, 2]], dtype=np.int32),
        "source_positions": np.asarray([[0, 1], [0, 1]], dtype=np.int16),
        "positive_mask": np.asarray([[True, False], [True, False]], dtype=np.bool_),
    }
    index = TrainingCandidateIndex(metadata, {"dataset_manifest_sha256": "a" * 64}, pool_cache_size=1)
    assert len(index) == 2
    sample = index.sample(20, negative_count=1, seed=42, epoch=1)
    assert sample.molecule_indices.tolist() == [2]
    try:
        index.sample(1, negative_count=1, seed=42, epoch=1)
    except ValueError as error:
        assert "bound source split" in str(error)
    else:
        raise AssertionError("unbound raw query ID was accepted")


def test_candidate_projection_keeps_target_axis_intact():
    metadata = {
        "query_target_rows": np.asarray([2, 0, 1, 2], dtype=np.int32),
        "raw_query_indices": np.arange(4, dtype=np.int64),
        "candidate_indices": np.arange(6, dtype=np.int32).reshape(3, 2),
        "source_positions": np.arange(6, dtype=np.int16).reshape(3, 2),
        "positive_mask": np.ones((3, 2), dtype=np.bool_),
    }
    projected = _subset_metadata(metadata, np.asarray([1, 3], dtype=np.int64))
    assert projected["query_target_rows"].tolist() == [0, 2]
    assert projected["raw_query_indices"].tolist() == [1, 3]
    assert projected["candidate_indices"].shape == (3, 2)
    assert np.array_equal(projected["candidate_indices"], metadata["candidate_indices"])


def test_candidate_trainer_position_map_is_metadata_order_not_token_group_order():
    trainer = object.__new__(CandidateTrainerAlign)
    trainer._raw_to_local_position = {10: 0, 20: 1}
    positions = trainer._local_positions(torch.tensor([20, 10], dtype=torch.long))
    assert positions.tolist() == [1, 0]


def test_partition_population_uses_metadata_positions_after_token_reordering():
    trainer = object.__new__(CandidateTrainerAlign)
    trainer._raw_to_local_position = {10: 0, 20: 1}
    trainer.partition_population = torch.tensor([30, 70], dtype=torch.long)
    positions = trainer._local_positions(torch.tensor([20, 10], dtype=torch.long))
    assert trainer.partition_population[positions].tolist() == [70, 30]


def test_initial_state_hash_is_complete_and_rng_independent():
    torch.manual_seed(42)
    model = torch.nn.Linear(3, 2)
    before = torch.random.get_rng_state().clone()
    first = _state_dict_sha256(model.state_dict())
    after = torch.random.get_rng_state()
    assert torch.equal(before, after)
    assert first == _state_dict_sha256(model.state_dict())
    with torch.no_grad():
        model.weight[0, 0].add_(1)
    assert first != _state_dict_sha256(model.state_dict())


def test_initial_state_hash_accepts_scalar_and_integer_state_entries():
    state = {
        "logit_scale": torch.tensor(0.07),
        "running_count": torch.tensor(3, dtype=torch.int64),
        "weights": torch.tensor([[1.0, 2.0]], dtype=torch.float32),
    }
    first = _state_dict_sha256(state)
    assert first == _state_dict_sha256({key: value.clone() for key, value in state.items()})
    altered = dict(state)
    altered["logit_scale"] = torch.tensor(0.08)
    assert first != _state_dict_sha256(altered)


def test_initial_state_hash_covers_actual_a24_model_without_forward():
    model_config = config.model.to_dict()
    molecule_config = {key: value for key, value in model_config["mol_encoder"].items()
                       if key != "graph_policy"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        molecule = GINEEncoder(**molecule_config)
        spectrum = build_spectrum_encoder(model_config["spec_encoder"])
        model = SpecMolAlignModel(
            spec_encoder=spectrum,
            mol_encoder=molecule,
            spec_dim=model_config["spec_encoder"]["dim_target"],
            hidden_dim=model_config["align"]["final_dim"],
            final_dim=model_config["align"]["final_dim"],
            dropout_rate=model_config["align"]["dropout_rate"],
            tau=model_config["align"]["tau"],
        )
        digest = _state_dict_sha256(model.state_dict())
    assert len(digest) == 64


def test_simulation_runner_execution_claim_is_single_use(tmp_path):
    claim = simulation_runner._claim_execution(tmp_path)
    lock = tmp_path / simulation_runner.EXECUTION_LOCK_NAME
    before = lock.read_bytes()
    assert claim["token"]
    with pytest.raises(FileExistsError, match="already been consumed"):
        simulation_runner._claim_execution(tmp_path)
    assert lock.read_bytes() == before


def test_runner_preflight_binding_rechecks_source_inputs_and_graph_cache(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    source_file = source / "train_align.py"
    source_file.write_text("fixed\n", encoding="utf-8")
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text("seed: 42\n", encoding="utf-8")
    manifest = tmp_path / "profile.json"
    manifest.write_text("{}\n", encoding="utf-8")
    candidate = tmp_path / "candidate.json"
    candidate.write_text("{}\n", encoding="utf-8")
    validation = tmp_path / "validation.pt"
    validation.write_bytes(b"validation")
    graph = tmp_path / "graph"
    graph.mkdir()
    graph_manifest = graph / "manifest.json"
    graph_audit = graph / "audit.json"
    graph_manifest.write_text("{}\n", encoding="utf-8")
    graph_audit.write_text("{}\n", encoding="utf-8")
    inputs = tmp_path / "inputs_and_commands.json"
    source_entry = {"path": str(source_file), "sha256": simulation_runner.sha256_file(source_file)}
    inputs.write_text(json.dumps({"inputs": {}, "source_files": {str(source_file): source_entry}}), encoding="utf-8")
    preflight = {
        "runtime_config": {"path": str(runtime), "sha256": simulation_runner.sha256_file(runtime)},
        "source_config": None,
        "inputs_and_commands": {"path": str(inputs), "sha256": simulation_runner.sha256_file(inputs)},
        "manifest": {"path": str(manifest), "sha256": simulation_runner.sha256_file(manifest)},
        "candidate_training_input": {"path": str(candidate), "sha256": simulation_runner.sha256_file(candidate)},
        "validation_index": {"path": str(validation), "receipt": {"sha256": simulation_runner.sha256_file(validation)}},
        "validation_graph_cache": {
            "directory": str(graph),
            "manifest_sha256": simulation_runner.sha256_file(graph_manifest),
            "audit_sha256": simulation_runner.sha256_file(graph_audit),
        },
    }
    monkeypatch.setattr(simulation_runner, "_verify_source_binding", lambda *_args: None)
    simulation_runner._verify_preflight_bindings(preflight, source)
    source_file.write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="fixed source file changed"):
        simulation_runner._verify_preflight_bindings(preflight, source)


def test_runner_prepare_schema_is_accepted_by_audit_input_helper(tmp_path, monkeypatch):
    """Exercise the runner-produced input schema before any GPU admission."""

    source = tmp_path / "fixed-source"
    source.mkdir()
    source_file = source / "train_align.py"
    source_file.write_text("fixed\n", encoding="utf-8")
    source_config = tmp_path / "a12.yaml"
    source_config.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
    source_tsv = tmp_path / "MassSpecGym1.5.tsv"
    source_tsv.write_text("source\n", encoding="utf-8")
    data_path = tmp_path / "MassSpecGym"
    data_path.mkdir()
    (data_path / "dataset_manifest.json").write_text("{\"outputs\": {}}\n", encoding="utf-8")
    candidate = tmp_path / "candidate.pkl"
    candidate.write_bytes(b"candidate")
    full_index = tmp_path / "full_validation.pt"
    full_index.write_bytes(b"index")
    graph = tmp_path / "graph-cache"
    graph.mkdir()
    (graph / "manifest.json").write_text("{\"provenance\": {}}\n", encoding="utf-8")
    (graph / "audit.json").write_text(
        "{\"state\": \"complete_full_graph_tensor_audit\", \"audited_molecules\": 0}\n",
        encoding="utf-8",
    )
    output = tmp_path / "output"
    runtime_root = tmp_path / "runtime"

    manifest = {"profile": PROFILE, "output_root": str(output),
                "eligible_counts": {"train": 99341, "val": 9728, "test_simulation": 9954}}
    validation_payload = b"validation-index"
    binding = {"full_counts": {}, "simulation_counts": {}, "eligible_counts": {}}
    monkeypatch.setattr(
        simulation_runner,
        "_source_binding",
        lambda _root: {"root": str(source), "git_commit": "f" * 40,
                       "git_status": "", "clean": True},
    )
    monkeypatch.setattr(
        simulation_runner,
        "_source_files",
        lambda _root: {str(source_file): {"path": str(source_file),
                                          "sha256": simulation_runner.sha256_file(source_file)}},
    )
    monkeypatch.setattr(simulation_runner, "_validate_a12_recipe", lambda _config: None)
    monkeypatch.setattr(simulation_runner, "bind_processed_dataset", lambda *_args: binding)
    monkeypatch.setattr(simulation_runner, "make_profile_manifest", lambda *_args, **_kwargs: manifest)
    monkeypatch.setattr(
        simulation_runner,
        "write_profile_manifest",
        lambda path, payload: path.write_text(json.dumps(payload) + "\n", encoding="utf-8"),
    )
    monkeypatch.setattr(simulation_runner, "load_simulation_training_candidates",
                        lambda *_args, **_kwargs: ([], {"state": "complete"}))
    monkeypatch.setattr(simulation_runner, "make_simulation_validation_index",
                        lambda *_args, **_kwargs: {"state": "complete"})

    def write_validation(path, _index, _manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(validation_payload)
        return {"sha256": simulation_runner.sha256_file(path)}

    monkeypatch.setattr(simulation_runner, "write_simulation_validation_index", write_validation)
    args = SimpleNamespace(
        source_root=source,
        storage_root=tmp_path,
        output_root=output,
        runtime_root=runtime_root,
        source_tsv=source_tsv,
        data_path=data_path,
        candidate_metadata=candidate,
        full_validation_index=full_index,
        a12_config=source_config,
        validation_graph_cache=graph,
        device="cuda:0",
    )

    preflight = simulation_runner.prepare(args)
    runtime_path = Path(preflight["runtime_config"]["path"])
    from SpecEmbedding.utils.simulation_audit import _audit_inputs_manifest

    audited = _audit_inputs_manifest(output, runtime_path, yaml.safe_load(runtime_path.read_text()))
    assert audited["git_commit"] == "f" * 40
    assert audited["runtime_versions"] == simulation_runner._runtime_versions()
    assert audited["inputs"]["source_tsv"]["sha256"] == simulation_runner.sha256_file(source_tsv)
    assert str(source_file) in audited["source_files"]
    assert preflight["state"] == "complete_cpu_preflight_no_training"


def test_second_execute_rejects_without_mutating_prepared_run(tmp_path, monkeypatch):
    """An already claimed execution cannot dispatch a second GPU stage."""

    output = tmp_path / "output"
    output.mkdir()
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    output_lock = output / simulation_runner.LOCK_NAME
    output_claim = {"token": "output-token", "output": str(output)}
    output_lock.write_text(json.dumps(output_claim) + "\n", encoding="utf-8")
    runtime_lock = runtime_root / simulation_runner.LOCK_NAME
    runtime_claim = {"token": "runtime-token", "runtime_root": str(runtime_root)}
    runtime_lock.write_text(json.dumps(runtime_claim) + "\n", encoding="utf-8")
    claim = {"path": str(output_lock), "token": "output-token", "output": str(output)}
    runtime_binding = {"path": str(runtime_lock), "token": "runtime-token", "runtime_root": str(runtime_root)}
    preflight = {"claim": claim, "runtime_claim": runtime_binding}
    (output / "preflight.json").write_text(json.dumps(preflight) + "\n", encoding="utf-8")
    status = {"state": "prepared", "claim": {"token": "output-token"}, "stages": []}
    simulation_runner._write_status(output, status)
    simulation_runner._claim_execution(output)
    status_before = (output / simulation_runner.STATUS_NAME).read_bytes()
    lock_before = (output / simulation_runner.EXECUTION_LOCK_NAME).read_bytes()
    calls = []
    monkeypatch.setattr(simulation_runner, "_require_execution_args", lambda _args: None)
    monkeypatch.setattr(simulation_runner, "_wait_for_stage_gpu",
                        lambda *_args, **_kwargs: calls.append("gpu") or pytest.fail("second execute dispatched GPU"))
    args = SimpleNamespace(output_root=output, runtime_root=runtime_root, device="cuda:0")

    with pytest.raises(FileExistsError, match="already been consumed"):
        simulation_runner.execute_one_shot(args, preflight)
    assert calls == []
    assert (output / simulation_runner.STATUS_NAME).read_bytes() == status_before
    assert (output / simulation_runner.EXECUTION_LOCK_NAME).read_bytes() == lock_before
    assert not (output / simulation_runner.FAILURE_NAME).exists()


def test_profile_manifest_rejects_filtered_index_remapping():
    values = {"train": list(range(99341)),
              "val": [index for index in range(9734) if index not in VAL_EXCLUSIONS],
              "test": list(range(9954))}
    manifest = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "state": "complete_simulation_subset_binding",
        "profile": PROFILE,
        "dataset_version": "1.5",
        "graph_policy": "rdkit_sanitized",
        "identity_policy": "standard_inchi_with_recorded_noncanonical_kekule_retry_v1",
        "identity_binding": {
            split: {"official_field": "inchikey", "derived_field": "identity_2d"}
            for split in ("train", "val", "test")
        },
        "original_validation_exclusions": list(VAL_EXCLUSIONS),
        "split_counts": {"train": 194119, "val": 19429, "test": 17556},
        "simulation_counts": dict(SIMULATION_COUNTS),
        "eligible_counts": {"train": 99341, "val": 9728, "test_simulation": 9954},
        "raw_query_indices": values,
        "raw_query_indices_sha256": {
            split: hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
            for split, ids in values.items()
        },
        "raw_query_identifiers": {
            split: [f"{split}-{index}" for index in ids]
            for split, ids in values.items()
        },
        "raw_query_identifier_sha256": {
            split: hashlib.sha256(json.dumps([f"{split}-{index}" for index in ids],
                                             ensure_ascii=False, sort_keys=True,
                                             separators=(",", ":")).encode()).hexdigest()
            for split, ids in values.items()
        },
        "protocol": copy.deepcopy(A24_PROTOCOL),
        "test_scope": {
            "primary_simulation_true_raw_query_count": 9954,
            "full_official_test_raw_query_count": 17556,
            "full_test_evaluator_required": True,
            "missing_ce_is_not_simulation_model_failure": True,
        },
        "source_inventory": {
            "source_tsv": {"path": "/tmp/a24-test.tsv", "sha256": "0" * 64},
            "dataset_manifest": {"path": "/tmp/a24-test-manifest.json", "sha256": "0" * 64},
            "candidate_metadata": {"path": "/tmp/a24-test-candidates.json", "sha256": "0" * 64},
            "processed": {
                split: {"path": f"/tmp/a24-test-{split}.pkl", "sha256": "0" * 64,
                        "records": count}
                for split, count in {"train": 194119, "val": 19429, "test": 17556}.items()
            },
            "construction_code": _construction_code_inventory(),
        },
        "full_validation_index": {"path": "/tmp/a24-test-index.pt", "sha256": "0" * 64},
    }
    # The synthetic fixture deliberately has no source inventory. This verifies
    # the immutable binding digest before filesystem verification is requested.
    manifest["binding_sha256"] = hashlib.sha256(
        json.dumps({key: value for key, value in manifest.items()}, ensure_ascii=False,
                   sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    altered = json.loads(json.dumps(manifest))
    altered["raw_query_indices"]["val"] = list(range(9728))
    altered["raw_query_indices_sha256"]["val"] = hashlib.sha256(
        np.asarray(altered["raw_query_indices"]["val"], dtype="<i8").tobytes()
    ).hexdigest()
    try:
        validate_profile_manifest(altered, require_sources=False)
    except ValueError as error:
        assert "binding fingerprint" in str(error) or "validation exclusions" in str(error)
    else:
        raise AssertionError("a remapped validation index was accepted")
