"""Synthetic protocol checks for the D33 train graph-cache entry point."""

import numpy as np
import pytest

import prepare_train_graph_cache as entry
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


def small_constants(monkeypatch):
    monkeypatch.setattr(entry, "D33_EXPECTED_COUNTS", {"train": 2, "val": 3, "test": 4})
    monkeypatch.setattr(entry, "D33_MOLECULE_COUNT", 3)
    monkeypatch.setattr(entry, "D33_CANDIDATE_ENTRIES", 5)
    monkeypatch.setattr(entry, "D33_METADATA_SHA256", "a" * 64)
    monkeypatch.setattr(entry, "D33_DATASET_MANIFEST_SHA256", "b" * 64)


def fake_index(mol_smiles=None):
    candidate_indices = np.full((2, 256), -1, dtype=np.int32)
    candidate_indices[0, :2] = [0, 1]
    candidate_indices[1, :3] = [1, 2, 0]
    mol_smiles = ["CCO", "c1ccccc1", "C"] if mol_smiles is None else mol_smiles
    metadata = {
        "split": "train",
        "candidate_type": "mass",
        "forcing": False,
        "mol_smiles": mol_smiles,
        "mol_identity_2d": ["A" * 14, "B" * 14, "C" * 14],
        "target_identity_2d": ["A" * 14, "B" * 14],
        "candidate_indices": candidate_indices,
        "source_positions": np.full((2, 256), -1, dtype=np.int16),
        "positive_mask": np.zeros((2, 256), dtype=np.bool_),
        "raw_query_indices": np.arange(2, dtype=np.int64),
        "query_target_rows": np.arange(2, dtype=np.int64),
    }
    metadata["source_positions"][0, :2] = [0, 1]
    metadata["source_positions"][1, :3] = [0, 1, 2]
    metadata["positive_mask"][0, 0] = True
    metadata["positive_mask"][1, 0] = True
    provenance = {
        "sha256": "a" * 64,
        "dataset_manifest_sha256": "b" * 64,
        "observed": {"queries": 2, "candidate_strings": 3, "candidate_entries": 5},
    }
    return TrainingCandidateIndex(metadata, provenance, pool_cache_size=1)


def test_train_binding_requires_mass_without_forcing(monkeypatch):
    small_constants(monkeypatch)
    index = fake_index()
    assert index.metadata["positive_mask"][1, :3].tolist() == [True, False, False]
    binding = entry._validate_candidate_index(index, {"metadata_sha256": "a" * 64, "dataset_manifest_sha256": "b" * 64})
    assert binding["observed"] == {"queries": 2, "candidate_strings": 3, "candidate_entries": 5}
    index = fake_index()
    index.metadata["forcing"] = True
    with pytest.raises(ValueError, match="forcing=false"):
        entry._validate_candidate_index(index, {"metadata_sha256": "a" * 64, "dataset_manifest_sha256": "b" * 64})


def test_existing_or_partial_graph_cache_is_rejected(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="existing or partial"):
        entry._claim_output(existing)
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "manifest.json").write_text("partial", encoding="utf-8")
    with pytest.raises(FileExistsError, match="existing or partial"):
        entry._claim_output(partial)


def test_failure_receipt_keeps_partial_site_without_completion(tmp_path):
    output = tmp_path / "cache"
    claim = entry._claim_output(output)
    output.mkdir()
    entry._write_failure(
        output,
        claim,
        RuntimeError("synthetic graph failure"),
        {"molecules": 3},
        owned=True,
    )
    failure = (output / "failure.json").read_text(encoding="utf-8")
    assert "failed_or_interrupted_train_graph_cache_preparation" in failure
    assert "preparation.json" not in {path.name for path in output.iterdir()}


def test_prepare_sequence_uses_fixed_train_graph_settings(monkeypatch, tmp_path):
    small_constants(monkeypatch)
    metadata_path = tmp_path / "metadata.pkl"
    data_path = tmp_path / "data"
    data_path.mkdir()
    for path in (
        metadata_path,
        data_path / "dataset_manifest.json",
        data_path / "train.pkl",
        data_path / "candidates_mass.pkl",
        data_path / "invalid_graph_mass.jsonl",
    ):
        path.write_bytes(b"synthetic")
    fixed = {
        "metadata_path": str(metadata_path),
        "data_path": str(data_path),
        "metadata_sha256": "a" * 64,
        "dataset_manifest_sha256": "b" * 64,
        "input_hashes": {"bound": "c" * 64},
    }
    monkeypatch.setattr(entry, "_validate_fixed_inputs", lambda *_: fixed)
    dependency_path = tmp_path / "entry.py"
    dependency_path.write_text("entry", encoding="utf-8")
    monkeypatch.setattr(entry, "_dependency_paths", lambda: {"entry": dependency_path})

    def fake_hash(paths):
        return {"entry": "c" * 64} if "entry" in paths else {"bound": "c" * 64}

    monkeypatch.setattr(entry, "_hash_paths", fake_hash)
    calls = []
    index = fake_index()
    monkeypatch.setattr(entry, "load_training_candidates", lambda *args, **kwargs: index)
    monkeypatch.setattr(entry, "graph_cache_provenance", lambda *args, **kwargs: {"molecules": 3})

    def build(smiles, output, provenance, **settings):
        calls.append(("build", smiles, provenance, settings))
        output.mkdir()
        (output / "manifest.json").write_text('{"build_seconds": 0.1}', encoding="utf-8")

    def audit(smiles, output, provenance, **settings):
        calls.append(("audit", smiles, provenance, settings))
        return {"state": "complete_full_graph_tensor_audit", "audited_molecules": 3, "audit_seconds": 0.2}

    def load(smiles, output, provenance):
        calls.append(("load", smiles, provenance))
        return object(), {
            "directory": str(output),
            "manifest_sha256": "d" * 64,
            "files": {"x": {"bytes": 12}},
        }

    monkeypatch.setattr(entry, "build_graph_cache", build)
    monkeypatch.setattr(entry, "audit_graph_cache", audit)
    monkeypatch.setattr(entry, "load_graph_cache", load)
    report = entry.prepare_train_graph_cache(metadata_path, data_path, tmp_path / "output")
    assert report["state"] == "complete_train_graph_cache_preparation"
    assert [call[0] for call in calls] == ["build", "audit", "load"]
    assert calls[0][3] == {"workers": 4, "chunk_size": 256}
    assert calls[1][3] == {"workers": 4, "chunk_size": 256}
    assert (tmp_path / "output" / "preparation.json").exists()


def test_real_build_audit_load_roundtrip_with_training_index(monkeypatch, tmp_path):
    small_constants(monkeypatch)
    metadata_path = tmp_path / "metadata.pkl"
    data_path = tmp_path / "data"
    data_path.mkdir()
    fixed = {
        "metadata_path": str(metadata_path),
        "data_path": str(data_path),
        "metadata_sha256": "a" * 64,
        "dataset_manifest_sha256": "b" * 64,
        "input_hashes": {"bound": "c" * 64},
    }
    monkeypatch.setattr(entry, "_validate_fixed_inputs", lambda *_: fixed)
    dependency_path = tmp_path / "entry.py"
    dependency_path.write_text("entry", encoding="utf-8")
    monkeypatch.setattr(entry, "_dependency_paths", lambda: {"entry": dependency_path})
    monkeypatch.setattr(entry, "_dependency_versions", lambda: {"python": "synthetic"})

    def fake_hash(paths):
        return {"entry": "c" * 64} if "entry" in paths else {"bound": "c" * 64}

    monkeypatch.setattr(entry, "_hash_paths", fake_hash)
    monkeypatch.setattr(entry, "load_training_candidates", lambda *args, **kwargs: fake_index())
    report = entry.prepare_train_graph_cache(metadata_path, data_path, tmp_path / "output")
    output = tmp_path / "output"
    assert report["state"] == "complete_train_graph_cache_preparation"
    assert report["audit"]["state"] == "complete_full_graph_tensor_audit"
    assert report["graph_cache_payload_bytes"] > 0
    assert report["graph_cache_load_seconds"] >= 0
    assert report["execution_binding"]["sources"]["entry"]["path"] == str(dependency_path)
    assert any("Validation/test sources are used only" in value for value in report["source_limits"])
    assert (output / "preparation.json").exists()
    assert not (output / "failure.json").exists()


def test_real_bad_graph_keeps_owned_partial_cache_and_failure_receipt(monkeypatch, tmp_path):
    small_constants(monkeypatch)
    monkeypatch.setattr(entry, "D33_WORKERS", 1)
    metadata_path = tmp_path / "metadata.pkl"
    data_path = tmp_path / "data"
    data_path.mkdir()
    fixed = {
        "metadata_path": str(metadata_path),
        "data_path": str(data_path),
        "metadata_sha256": "a" * 64,
        "dataset_manifest_sha256": "b" * 64,
        "input_hashes": {"bound": "c" * 64},
    }
    monkeypatch.setattr(entry, "_validate_fixed_inputs", lambda *_: fixed)
    dependency_path = tmp_path / "entry.py"
    dependency_path.write_text("entry", encoding="utf-8")
    monkeypatch.setattr(entry, "_dependency_paths", lambda: {"entry": dependency_path})
    monkeypatch.setattr(entry, "_dependency_versions", lambda: {"python": "synthetic"})

    def fake_hash(paths):
        return {"entry": "c" * 64} if "entry" in paths else {"bound": "c" * 64}

    monkeypatch.setattr(entry, "_hash_paths", fake_hash)
    monkeypatch.setattr(
        entry,
        "load_training_candidates",
        lambda *args, **kwargs: fake_index(["CCO", "c1ccccc1", "not-a-smiles"]),
    )
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Invalid molecule"):
        entry.prepare_train_graph_cache(metadata_path, data_path, output)
    assert (output / "inputs.json").exists()
    assert (output / "failure.json").exists()
    assert "failed_or_interrupted_train_graph_cache_preparation" in (output / "failure.json").read_text()
    assert not (output / "manifest.json").exists()
    assert not (output / "preparation.json").exists()


def test_input_change_is_rejected_before_output_claim(monkeypatch, tmp_path):
    metadata_path = tmp_path / "metadata.pkl"
    data_path = tmp_path / "data"
    data_path.mkdir()
    metadata_path.write_bytes(b"original")
    for path in entry._source_paths(metadata_path, data_path).values():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(b"source")
    monkeypatch.setattr(entry, "D33_METADATA_SHA256", entry._sha256(metadata_path))
    monkeypatch.setattr(
        entry,
        "D33_DATASET_MANIFEST_SHA256",
        entry._sha256(data_path / "dataset_manifest.json"),
    )
    entry._validate_fixed_inputs(metadata_path, data_path)
    metadata_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="metadata SHA mismatch"):
        entry._validate_fixed_inputs(metadata_path, data_path)


@pytest.mark.parametrize("changed", ["input", "dependency"])
def test_preparation_rejects_after_build_mutation_and_keeps_failure_receipt(
    monkeypatch, tmp_path, changed
):
    small_constants(monkeypatch)
    metadata_path = tmp_path / "metadata.pkl"
    data_path = tmp_path / "data"
    data_path.mkdir()
    dependency_path = tmp_path / "graph_utils.py"
    dependency_path.write_text("stable", encoding="utf-8")
    source_paths = entry._source_paths(metadata_path, data_path)
    fixed = {
        "metadata_path": str(metadata_path),
        "data_path": str(data_path),
        "metadata_sha256": "a" * 64,
        "dataset_manifest_sha256": "b" * 64,
        "input_hashes": {name: "c" * 64 for name in source_paths},
    }
    monkeypatch.setattr(entry, "_validate_fixed_inputs", lambda *_: fixed)
    monkeypatch.setattr(entry, "_dependency_paths", lambda: {"graph_utils": dependency_path})
    monkeypatch.setattr(entry, "_dependency_versions", lambda: {"python": "synthetic"})
    source_changed = {"value": False}

    def fake_hash(paths):
        if "graph_utils" in paths:
            return {
                "graph_utils": "d" * 64
                if source_changed["value"] and changed == "dependency"
                else "c" * 64
            }
        return {
            name: "d" * 64
            if source_changed["value"] and changed == "input" and name == "train"
            else "c" * 64
            for name in paths
        }

    monkeypatch.setattr(entry, "_hash_paths", fake_hash)
    monkeypatch.setattr(entry, "load_training_candidates", lambda *args, **kwargs: fake_index())
    monkeypatch.setattr(entry, "graph_cache_provenance", lambda *args, **kwargs: {"molecules": 3})

    def build(smiles, output, provenance, **settings):
        output.mkdir()
        (output / "manifest.json").write_text('{"build_seconds": 0.1}', encoding="utf-8")
        source_changed["value"] = True

    def audit(smiles, output, provenance, **settings):
        return {"state": "complete_full_graph_tensor_audit", "audited_molecules": 3, "audit_seconds": 0.2}

    def load(smiles, output, provenance):
        return object(), {"directory": str(output), "manifest_sha256": "e" * 64, "files": {}}

    monkeypatch.setattr(entry, "build_graph_cache", build)
    monkeypatch.setattr(entry, "audit_graph_cache", audit)
    monkeypatch.setattr(entry, "load_graph_cache", load)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="input or execution dependency changed"):
        entry.prepare_train_graph_cache(metadata_path, data_path, output)
    assert (output / "failure.json").exists()
    assert not (output / "preparation.json").exists()


def test_build_conflict_does_not_write_failure_to_competing_output(monkeypatch, tmp_path):
    small_constants(monkeypatch)
    metadata_path = tmp_path / "metadata.pkl"
    data_path = tmp_path / "data"
    data_path.mkdir()
    fixed = {
        "metadata_path": str(metadata_path),
        "data_path": str(data_path),
        "metadata_sha256": "a" * 64,
        "dataset_manifest_sha256": "b" * 64,
        "input_hashes": {"bound": "c" * 64},
    }
    monkeypatch.setattr(entry, "_validate_fixed_inputs", lambda *_: fixed)
    monkeypatch.setattr(entry, "_dependency_paths", lambda: {})
    monkeypatch.setattr(entry, "_dependency_versions", lambda: {"python": "synthetic"})
    monkeypatch.setattr(entry, "_hash_paths", lambda paths: {"bound": "c" * 64})
    monkeypatch.setattr(entry, "load_training_candidates", lambda *args, **kwargs: fake_index())
    monkeypatch.setattr(entry, "graph_cache_provenance", lambda *args, **kwargs: {"molecules": 3})
    output = tmp_path / "output"

    def competing_build(smiles, destination, provenance, **settings):
        destination.mkdir()
        (destination / "foreign.txt").write_text("foreign", encoding="utf-8")
        raise FileExistsError("synthetic competitor")

    monkeypatch.setattr(entry, "build_graph_cache", competing_build)
    with pytest.raises(FileExistsError, match="synthetic competitor"):
        entry.prepare_train_graph_cache(metadata_path, data_path, output)
    assert (output / "foreign.txt").read_text(encoding="utf-8") == "foreign"
    assert not (output / "failure.json").exists()
    assert (tmp_path / "output.d33.claim.json").exists()
