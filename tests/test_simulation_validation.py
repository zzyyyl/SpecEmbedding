import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from matchms import Spectrum

from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.massspecgym_v15 import identity
from SpecEmbedding.utils.retrieval_validation import (
    AlignmentRetrievalValidator,
    build_validation_index,
)
from SpecEmbedding.utils.simulation_alignment_validation import (
    PARENT_EXCLUSIONS,
    PARENT_EXPECTED_COUNTS,
    PROFILE,
    run_simulation_validation,
)


def _model_config():
    return {
        "type": "gine",
        "spec_encoder": {
            "embedding_dim": 8,
            "n_head": 2,
            "n_layer": 1,
            "dim_feedward": 8,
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
    }


def _settings():
    return {"mol_batch_size": 2, "spec_batch_size": 2, "num_workers": 1,
            "top_k": [1, 5, 10, 20]}


def _index():
    def spectrum(smiles):
        return Spectrum(
            mz=np.array([30.0, 40.0]),
            intensities=np.array([0.3, 1.0]),
            metadata={"smiles": smiles, "precursor_mz": 80.0,
                      "identity_2d": identity(smiles)},
            metadata_harmonization=False,
        )

    raw = [spectrum("CCO"), spectrum("CC")]
    result = build_validation_index(
        raw, {"CCO": ["CCO", "CC"], "CC": ["CC", "CCO"]}, [], {},
        {"max_len": 4, "show_progress_bar": False}, workers=1,
    )
    result.update(
        dataset_manifest_sha256="d" * 64,
        dataset_outputs={"train": "train-output", "val": "val-output", "test": "test-output"},
        graph_policy="rdkit_sanitized",
    )
    return result


def _fixture(tmp_path):
    index = _index()
    binding = "b" * 64
    manifest = {
        "source_inventory": {"dataset_manifest": {"sha256": "d" * 64}},
        "raw_query_indices": {"val": [100, 101]},
        "binding_sha256": binding,
    }
    index["simulation_subset"] = {
        "profile": PROFILE,
        "manifest_binding_sha256": binding,
        "original_exclusions": list(PARENT_EXCLUSIONS),
    }
    index["raw_query_indices"] = [100, 101]
    index["excluded_query_indices"] = list(PARENT_EXCLUSIONS)
    index["source_query_count"] = 19429
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(manifest), encoding="utf-8")
    index_path = tmp_path / "simulation_val.pt"
    torch.save(index, index_path)
    receipt_path = index_path.with_suffix(".json")
    receipt_path.write_text("{}", encoding="utf-8")
    full_index_path = tmp_path / "full_val.pt"
    full_index_path.write_bytes(b"synthetic full index")
    runtime_path = tmp_path / "runtime.yaml"
    runtime_path.write_text(yaml.safe_dump({"retrieval_validation": _settings()}), encoding="utf-8")
    checkpoint = tmp_path / "best_model_stage2.pth"
    checkpoint.write_bytes(b"synthetic A12 checkpoint")
    checkpoint_sha = sha256_file(checkpoint)
    config = _model_config()
    selection = {
        "checkpoint_sha256": checkpoint_sha,
        "seed": 42,
        "device": "cpu",
        "graph_policy": "rdkit_sanitized",
        "rdkit_version": "synthetic",
        "model_config": config,
        "config_snapshot": {
            "model": config,
            "data": {"tokenizer": index["tokenizer_config"]},
            "retrieval_validation": _settings(),
        },
        "exclude_val_query_indices": list(PARENT_EXCLUSIONS),
        "fulltrain_audit": {
            "formal_fulltrain": True,
            "formal_profile": False,
            "dataset_version": "1.5",
            "dataset_manifest_sha256": "d" * 64,
            "input_outputs": index["dataset_outputs"],
            "expected_epoch_counts": dict(PARENT_EXPECTED_COUNTS),
        },
    }
    (tmp_path / "alignment_selection.json").write_text(json.dumps(selection), encoding="utf-8")
    inputs = {
        "_synthetic_test": True,
        "manifest": manifest,
        "profile_path": str(profile_path),
        "profile_sha256": sha256_file(profile_path),
        "index": index,
        "index_path": str(index_path),
        "index_sha256": sha256_file(index_path),
        "index_receipt_path": str(receipt_path),
        "index_receipt_sha256": sha256_file(receipt_path),
        "full_validation_index_path": str(full_index_path),
        "full_validation_index_sha256": sha256_file(full_index_path),
    }
    return checkpoint, checkpoint_sha, selection, inputs, runtime_path


class _SyntheticModel:
    def __init__(self):
        self.molecule_calls = 0
        self.spectrum_calls = 0

    def eval(self):
        return self

    def encode_mol(self, graph, normalize=True):
        del normalize
        self.molecule_calls += int(graph.num_graphs)
        return torch.ones((int(graph.num_graphs), 8), dtype=torch.float32)

    def encode_spec(self, mz, intensity, mask, normalize=True):
        del intensity, mask, normalize
        self.spectrum_calls += len(mz)
        return torch.ones((len(mz), 8), dtype=torch.float32, device=mz.device)


def _run(tmp_path, *, inputs=None, selection=None, allow_cpu=True, model_calls=None):
    checkpoint, checkpoint_sha, original_selection, default_inputs, runtime_path = _fixture(tmp_path)
    if inputs is None:
        inputs = default_inputs
    if selection is None:
        selection = original_selection
    (checkpoint.parent / "alignment_selection.json").write_text(json.dumps(selection), encoding="utf-8")
    model = _SyntheticModel()
    calls = {"load": 0} if model_calls is None else model_calls

    def input_loader(profile_path, validation_index):
        del profile_path, validation_index
        return inputs

    def settings_loader(runtime):
        return _settings(), {"path": str(Path(runtime).resolve()), "sha256": sha256_file(runtime)}

    def model_loader(path, device, **kwargs):
        calls["load"] += 1
        assert path == checkpoint
        assert device.type == "cpu"
        assert kwargs["expected_counts"] == PARENT_EXPECTED_COUNTS
        assert kwargs["exclusions"] == PARENT_EXCLUSIONS
        receipt = {
            "model_type": "gine",
            "expected_epoch_counts": dict(PARENT_EXPECTED_COUNTS),
            "exclude_val_query_indices": list(PARENT_EXCLUSIONS),
        }
        return model, selection, receipt

    def validator_factory(index, settings, output_dir, *, graph_cache=None):
        # Keep the production settings object attribute based, while avoiding
        # a worker subprocess in this tiny CPU fixture.
        settings.num_workers = 0
        return AlignmentRetrievalValidator(index, settings, output_dir, graph_cache=graph_cache)

    output = tmp_path / "validation"
    report = run_simulation_validation(
        checkpoint, tmp_path / "profile.json", runtime_path, output,
        device="cpu", expected_checkpoint_sha256=checkpoint_sha, allow_cpu=allow_cpu,
        input_loader=input_loader, settings_loader=settings_loader,
        model_loader=model_loader, validator_factory=validator_factory,
        source_provenance=lambda: {"synthetic": "stable"},
    )
    return report, model, calls, output


def test_synthetic_parent_validation_fresh_encodes_and_binds_full_denominator(tmp_path):
    report, model, calls, output = _run(tmp_path)
    assert calls["load"] == 1
    assert model.molecule_calls == 2
    assert model.spectrum_calls == 2
    assert report["evaluated_query_scope"] == {
        "profile": PROFILE,
        "split": "val",
        "queries": 9728,
        "raw_query_indices": [100, 101],
        "raw_query_indices_sha256": hashlib.sha256(np.asarray([100, 101], dtype="<i8").tobytes()).hexdigest(),
        "original_validation_exclusions": list(PARENT_EXCLUSIONS),
        "source_query_count": 19429,
        "full_test_count": 17556,
        "test_evaluated": False,
    }
    # The fixture has two rows, while the report's production denominator stays explicit.
    assert report["metrics"]["queries"] == 2
    assert report["val_evaluated"] is True and report["test_evaluated"] is False
    snapshot = torch.load(output / "baseline_epoch000.pt", weights_only=False)
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    for key in ("queries", "top1", "top5", "top10", "top20", "mrr", "stable_top1", "stable_top5",
                "stable_top10", "stable_top20", "stable_mrr"):
        assert metrics["metrics"][key] == snapshot["metrics"][key]
    assert metrics["checkpoint_model"]["model_type"] == "gine"
    assert (output / "baseline_epoch000.pt").is_file()


def test_invalid_parent_count_rejects_before_model_and_forward(tmp_path):
    checkpoint, _, selection, inputs, runtime_path = _fixture(tmp_path)
    selection["fulltrain_audit"]["expected_epoch_counts"] = {"train": 99341, "val": 9728}
    calls = {"load": 0}
    with pytest.raises(ValueError, match="counts or exclusions"):
        _run(tmp_path, inputs=inputs, selection=selection, model_calls=calls)
    assert calls["load"] == 0


def test_wrong_query_binding_rejects_before_model_and_forward(tmp_path):
    _, _, _, inputs, _ = _fixture(tmp_path)
    inputs["manifest"]["raw_query_indices"]["val"] = [100, 102]
    calls = {"load": 0}
    with pytest.raises(ValueError, match="query IDs"):
        _run(tmp_path, inputs=inputs, model_calls=calls)
    assert calls["load"] == 0


def test_wrong_profile_binding_rejects_before_model_and_forward(tmp_path):
    _, _, _, inputs, _ = _fixture(tmp_path)
    inputs["index"]["simulation_subset"]["profile"] = "wrong-profile"
    calls = {"load": 0}
    with pytest.raises(ValueError, match="profile binding"):
        _run(tmp_path, inputs=inputs, model_calls=calls)
    assert calls["load"] == 0


def test_missing_profile_rejects_before_model_and_forward(tmp_path):
    checkpoint, checkpoint_sha, selection, inputs, runtime_path = _fixture(tmp_path)
    calls = {"load": 0}

    def missing_profile_loader(profile_path, validation_index):
        del profile_path, validation_index
        raise ValueError("missing simulation profile")

    def model_loader(*args, **kwargs):
        calls["load"] += 1
        pytest.fail("model loader was reached after a missing profile")

    with pytest.raises(ValueError, match="missing simulation profile"):
        run_simulation_validation(
            checkpoint, tmp_path / "profile.json", runtime_path, tmp_path / "validation",
            device="cpu", expected_checkpoint_sha256=checkpoint_sha, allow_cpu=True,
            input_loader=missing_profile_loader, model_loader=model_loader,
            settings_loader=lambda _: (_settings(), {"path": str(runtime_path), "sha256": sha256_file(runtime_path)}),
            source_provenance=lambda: {"synthetic": "stable"},
        )
    assert calls["load"] == 0


def test_production_cpu_request_rejects_before_model_and_forward(tmp_path, monkeypatch):
    checkpoint, checkpoint_sha, selection, inputs, runtime_path = _fixture(tmp_path)
    calls = {"load": 0}

    def model_loader(*args, **kwargs):
        calls["load"] += 1
        pytest.fail("model loader was reached for a rejected CPU production request")

    monkeypatch.delenv("SPECEMBEDDING_REQUIRE_CUDA", raising=False)
    with pytest.raises(ValueError, match="REQUIRE_CUDA"):
        _run(tmp_path, inputs=inputs, selection=selection, allow_cpu=False, model_calls=calls)
    assert calls["load"] == 0


def test_runtime_loader_invokes_the_pinned_a12_recipe_guard(tmp_path, monkeypatch):
    import SpecEmbedding.utils.simulation_alignment_validation as module

    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(yaml.safe_dump({"retrieval_validation": _settings()}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(module, "validate_a12_recipe",
                        lambda payload, profile_runtime=False: calls.append((payload, profile_runtime)))
    settings, receipt = module.load_runtime_settings(runtime)
    assert settings == _settings()
    assert receipt["path"] == str(runtime.resolve())
    assert len(calls) == 1 and calls[0][1] is False


def test_cuda_device_binding_uses_current_runner_expected_device(tmp_path, monkeypatch):
    del tmp_path
    import SpecEmbedding.utils.simulation_alignment_validation as module

    monkeypatch.setenv("SPECEMBEDDING_REQUIRE_CUDA", "1")
    monkeypatch.setenv("SPECEMBEDDING_EXPECTED_CUDA_DEVICE", "cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert str(module._validate_device("cuda:0", allow_cpu=False)) == "cuda:0"


def test_model_config_guard_rejects_conditioned_parent_before_forward(tmp_path):
    del tmp_path
    conditioned = _model_config()
    conditioned["spec_encoder"]["adduct_conditioning"] = {"num_adducts": 2}
    with pytest.raises(ValueError, match="conditioned"):
        from SpecEmbedding.utils.simulation_alignment_validation import _validate_unconditioned_gine

        _validate_unconditioned_gine(conditioned)
