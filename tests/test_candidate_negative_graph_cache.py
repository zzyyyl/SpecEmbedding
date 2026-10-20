from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem
from torch.utils.data import DataLoader

from SpecEmbedding.config import config
from SpecEmbedding.data import datasets_candidates as candidate_data
from SpecEmbedding.data.datasets_align import AlignGraphDataset
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset, candidate_align_collate_fn
from SpecEmbedding.utils import candidate_training as candidate_training_audit
from SpecEmbedding.utils.candidate_graph_cache import (
    CandidateGraphCacheError,
    load_candidate_graph_cache,
    verify_candidate_graph_cache_stable,
)
from SpecEmbedding.utils.molecule_graph_cache import (
    audit_graph_cache,
    build_graph_cache,
    graph_cache_provenance,
    load_graph_cache,
)
from SpecEmbedding.utils.training_candidates import (
    TrainingCandidateIndex,
    validate_training_candidate_metadata,
)

DATASET_MANIFEST_SHA256 = "a" * 64
CANDIDATE_INDEX_SHA256 = hashlib.sha256(b"tiny verified candidate index").hexdigest()
_OMIT_CACHE = object()


def _identity(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)).split("-")[0]


@pytest.fixture
def audited_cache(tmp_path):
    candidates = _candidate_index()
    smiles = candidates.metadata["mol_smiles"]
    provenance = graph_cache_provenance(
        smiles,
        index_sha256=candidates.provenance["sha256"],
        dataset_manifest_sha256=DATASET_MANIFEST_SHA256,
    )
    root = tmp_path / "audited_graph_cache"
    build_graph_cache(smiles, root, provenance, workers=1, chunk_size=2)
    audit = audit_graph_cache(smiles, root, provenance, workers=1, chunk_size=2)
    store, binding = load_candidate_graph_cache(candidates, root)

    assert audit["state"] == "complete_full_graph_tensor_audit"
    assert audit["audited_molecules"] == len(smiles)
    assert binding["provenance"] == provenance
    assert len(binding["manifest"]["sha256"]) == len(binding["audit"]["sha256"]) == 64
    return store, candidates, smiles, root, provenance, binding


def _candidate_index() -> TrainingCandidateIndex:
    smiles = ["CCO", "OCC", "CC", "C(C)", "CCC"]
    targets = ["CCO", "CC"]
    raw = [
        {"smiles": value, "identity_2d": _identity(value)}
        for value in ("CCO", "CC", "CCO")
    ]
    source = {
        "CCO": ["CCO", "OCC", "CC", "C(C)", "CCC"],
        "CC": ["CC", "C(C)"],
    }
    metadata = {
        "schema_version": 1,
        "kind": "diagnostic_candidate_metadata",
        "split": "train",
        "candidate_type": "mass",
        "forcing": False,
        "graph_policy": "rdkit_sanitized",
        "target_smiles": targets,
        "target_identity_2d": [_identity(value) for value in targets],
        "mol_smiles": smiles,
        "mol_identity_2d": [_identity(value) for value in smiles],
        "candidate_indices": np.array([[0, 1, 2, 3, 4], [2, 3, -1, -1, -1]], dtype=np.int32),
        "source_positions": np.array([[0, 1, 2, 3, 4], [0, 1, -1, -1, -1]], dtype=np.int16),
        "positive_mask": np.array(
            [[True, True, False, False, False], [True, True, False, False, False]]
        ),
        "query_target_rows": np.array([0, 1, 0], dtype=np.int32),
        "raw_query_indices": np.arange(3, dtype=np.int32),
        "graph_rejections": [],
    }
    observed = validate_training_candidate_metadata(metadata, raw, source, {}, 3)
    candidates = TrainingCandidateIndex(
        metadata,
        {
            "dataset_manifest_sha256": DATASET_MANIFEST_SHA256,
            "observed": observed,
            "sha256": CANDIDATE_INDEX_SHA256,
        },
        pool_cache_size=1,
    )
    return candidates


def _candidate_dataset(
    monkeypatch,
    *,
    candidates: TrainingCandidateIndex | None = None,
    negative_graph_cache=_OMIT_CACHE,
    graph_cache_size: int = 2,
    augment: bool = False,
) -> CandidateAlignDataset:
    monkeypatch.setattr(config.model.mol_encoder, "graph_policy", "rdkit_sanitized")
    raw = [
        {"smiles": value, "identity_2d": _identity(value)}
        for value in ("CCO", "CC", "CCO")
    ]
    candidates = _candidate_index() if candidates is None else candidates

    data = {}
    for index, record in enumerate(raw):
        data.setdefault(record["identity_2d"], []).append({
            "mz": np.array([100 + index, 20, 30, 0], dtype=np.float32),
            "intensity": np.array([2, 1, 0.5, 0], dtype=np.float32),
            "mask": np.array([False, False, False, True]),
            "smiles": record["smiles"],
        })
    augment_config = {
        "prob": 1.0,
        "node_drop_rate": 1.0 if augment else 0.1,
        "edge_mask_rate": 0.1,
        "removal_max": 0.2,
        "removal_intensity": 0.3,
        "rate_intensity": 0.15,
    }
    base = AlignGraphDataset(
        data=data,
        keys=[_identity("CC"), _identity("CCO")],
        full_spectra=True,
        n_views=1,
        is_augment=augment,
        graph_cache_size=2,
        graph_policy="rdkit_sanitized",
        augment_config=augment_config,
    )
    kwargs = {}
    if negative_graph_cache is not _OMIT_CACHE:
        kwargs["negative_graph_cache"] = negative_graph_cache
    return CandidateAlignDataset(
        base,
        candidates,
        dataset_manifest_sha256=DATASET_MANIFEST_SHA256,
        negative_count=16,
        seed=42,
        graph_cache_size=graph_cache_size,
        **kwargs,
    )


def _seed_random_streams(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _capture_random_streams():
    return (
        random.getstate(),
        copy.deepcopy(np.random.get_state()),
        torch.get_rng_state().clone(),
    )


def _assert_random_streams_equal(left, right) -> None:
    assert left[0] == right[0]
    assert left[1][0] == right[1][0]
    np.testing.assert_array_equal(left[1][1], right[1][1])
    assert left[1][2:] == right[1][2:]
    assert torch.equal(left[2], right[2])


def _sampled_bindings(dataset: CandidateAlignDataset):
    return [
        (
            tuple(int(value) for value in sample.molecule_indices),
            tuple(int(value) for value in sample.source_positions),
            sample.identity_2d,
        )
        for raw_query in dataset.raw_query_indices
        for sample in [dataset.candidates.sample(
            int(raw_query),
            negative_count=dataset.negative_count,
            seed=dataset.seed,
            epoch=dataset.epoch,
        )]
    ]


def _load_one_candidate_batch(dataset: CandidateAlignDataset, seed: int):
    dataset.set_epoch(1)
    _seed_random_streams(seed)
    loader = DataLoader(
        dataset,
        batch_size=len(dataset),
        shuffle=False,
        num_workers=0,
        collate_fn=candidate_align_collate_fn,
    )
    batch = next(iter(loader))
    random_streams_after = _capture_random_streams()
    sampled = _sampled_bindings(dataset)
    return batch, sampled, random_streams_after


def _assert_value_equal(left, right) -> None:
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
        return
    if isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
        return
    if isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for left_value, right_value in zip(left, right, strict=True):
            _assert_value_equal(left_value, right_value)
        return
    if callable(getattr(left, "keys", None)) and callable(getattr(right, "keys", None)):
        left_keys, right_keys = set(left.keys()), set(right.keys())
        assert left_keys == right_keys
        for key in sorted(left_keys):
            _assert_value_equal(left[key], right[key])
        return
    assert left == right


def _assert_candidate_batches_equal(left, right) -> None:
    for name in (
        "anchor",
        "negative_graphs",
        "negative_ptr",
        "raw_query_indices",
        "candidate_indices",
        "source_positions",
        "adduct_ids",
        "collision_energy",
        "collision_energy_known",
    ):
        _assert_value_equal(getattr(left, name), getattr(right, name))

    assert left.negative_graphs is not None
    for name in ("x", "edge_index", "edge_attr", "graph_size_features"):
        assert torch.equal(
            getattr(left.negative_graphs, name),
            getattr(right.negative_graphs, name),
        )


def _store_reader_spy(monkeypatch, store):
    calls = []
    original_getitem = type(store).__getitem__

    def counted_getitem(self, index):
        calls.append(int(index))
        return original_getitem(self, index)

    monkeypatch.setattr(type(store), "__getitem__", counted_getitem)
    return calls


def _assert_graph_equal(left, right) -> None:
    for name in ("x", "edge_index", "edge_attr", "graph_size_features"):
        assert torch.equal(getattr(left, name), getattr(right, name))


def test_cache_on_off_preserves_full_batch_sampling_and_rng(audited_cache, monkeypatch):
    store, candidates, _smiles, _root, _provenance, binding = audited_cache
    uncached_default = _candidate_dataset(monkeypatch, candidates=_candidate_index())
    uncached_none = _candidate_dataset(monkeypatch, candidates=_candidate_index(), negative_graph_cache=None)
    cached = _candidate_dataset(monkeypatch, candidates=candidates, negative_graph_cache=store)

    default_batch, default_samples, default_rng = _load_one_candidate_batch(uncached_default, 31337)
    none_batch, none_samples, none_rng = _load_one_candidate_batch(uncached_none, 31337)
    cached_batch, cached_samples, cached_rng = _load_one_candidate_batch(cached, 31337)

    _assert_candidate_batches_equal(default_batch, none_batch)
    _assert_candidate_batches_equal(default_batch, cached_batch)
    assert default_samples == none_samples == cached_samples
    assert default_samples[0][0] == ()
    assert default_samples[1][0]
    _assert_random_streams_equal(default_rng, none_rng)
    _assert_random_streams_equal(default_rng, cached_rng)
    assert uncached_default.provenance == uncached_none.provenance
    cached_provenance = dict(cached.provenance)
    cache_binding = cached_provenance.pop("negative_graph_cache")
    assert cached_provenance == uncached_default.provenance
    assert cache_binding["enabled"] is True
    assert cache_binding == binding
    assert cache_binding["provenance"] == store.manifest["provenance"]


def test_negative_cache_miss_uses_store_lru_hit_skips_reader_and_eviction_reloads(
    audited_cache, monkeypatch
):
    store, candidates, _smiles, _root, _provenance, _binding = audited_cache
    dataset = _candidate_dataset(
        monkeypatch, candidates=candidates, negative_graph_cache=store, graph_cache_size=2
    )
    calls = _store_reader_spy(monkeypatch, store)
    monkeypatch.setattr(
        candidate_data,
        "smiles_to_graph",
        lambda *_args, **_kwargs: pytest.fail("cache-backed negative graph miss fell back to RDKit"),
    )

    assert calls == []
    first = dataset._graph(0)
    assert calls == [0]
    assert dataset._graph(0) is first
    assert calls == [0]

    dataset._graph(1)
    dataset._graph(2)
    assert calls == [0, 1, 2]
    assert list(dataset._graphs) == [1, 2]

    dataset._graph(0)
    assert calls == [0, 1, 2, 0]
    assert list(dataset._graphs) == [2, 0]


def test_negative_augmentation_does_not_mutate_lru_or_audited_cache_graphs(
    audited_cache, monkeypatch
):
    store, candidates, _smiles, _root, _provenance, _binding = audited_cache
    dataset = _candidate_dataset(
        monkeypatch, candidates=candidates, negative_graph_cache=store, graph_cache_size=4, augment=True
    )
    before = {index: store[index] for index in range(5)}
    dataset.set_epoch(1)

    example = dataset[1]

    assert len(example.sample.molecule_indices) == 2
    assert any(graph.x.shape[0] == 1 for graph in example.negative_graphs)
    for index, raw_graph in dataset._graphs.items():
        _assert_graph_equal(raw_graph, store[index])
    for index, raw_graph in before.items():
        _assert_graph_equal(raw_graph, store[index])


def test_positive_base_graph_path_does_not_read_negative_cache(audited_cache, monkeypatch):
    store, candidates, _smiles, _root, _provenance, _binding = audited_cache
    calls = _store_reader_spy(monkeypatch, store)
    dataset = _candidate_dataset(monkeypatch, candidates=candidates, negative_graph_cache=store)
    dataset.set_epoch(1)

    example = dataset[0]

    assert len(example.sample.molecule_indices) == 0
    assert calls == []
    assert example.anchor[3]


def test_graph_cache_rejects_mismatched_provenance(audited_cache):
    _store, _candidates, smiles, root, provenance, _binding = audited_cache
    mismatched = graph_cache_provenance(
        smiles,
        index_sha256=provenance["index_sha256"],
        dataset_manifest_sha256="b" * 64,
    )

    with pytest.raises(ValueError, match="Missing, stale or incomplete molecule graph audit"):
        load_graph_cache(smiles, root, mismatched)


def test_candidate_dataset_rejects_unbound_raw_graph_cache(audited_cache, monkeypatch):
    _store, candidates, smiles, root, provenance, _binding = audited_cache
    unbound_store, _receipt = load_graph_cache(smiles, root, provenance)

    with pytest.raises(ValueError, match="loaded through its candidate-bound verifier"):
        _candidate_dataset(monkeypatch, candidates=candidates, negative_graph_cache=unbound_store)


def test_candidate_dataset_rejects_cache_bound_to_different_candidate_source(audited_cache, monkeypatch):
    store, candidates, _smiles, _root, _provenance, _binding = audited_cache
    wrong_candidates = TrainingCandidateIndex(
        candidates.metadata,
        {**candidates.provenance, "sha256": "b" * 64},
        pool_cache_size=1,
    )

    with pytest.raises(ValueError, match="source/order binding differs"):
        _candidate_dataset(monkeypatch, candidates=wrong_candidates, negative_graph_cache=store)


def test_candidate_graph_cache_stability_rejects_payload_stat_change(audited_cache):
    _store, _candidates, _smiles, root, _provenance, binding = audited_cache
    payload_name = next(iter(binding["files"]))
    payload_path = root / binding["files"][payload_name]["filename"]
    before = payload_path.stat()
    os.utime(payload_path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))

    with pytest.raises(CandidateGraphCacheError, match="payload files changed"):
        verify_candidate_graph_cache_stable(binding)


def test_candidate_graph_cache_stability_rejects_manifest_change(audited_cache):
    _store, _candidates, _smiles, root, _provenance, binding = audited_cache
    manifest_path = root / "manifest.json"
    manifest_path.write_bytes(manifest_path.read_bytes() + b" ")

    with pytest.raises(CandidateGraphCacheError, match="manifest or audit changed"):
        verify_candidate_graph_cache_stable(binding)


def _cache_audit_bundle(tmp_path, monkeypatch, store, candidates, binding, *, model_type="graphormer"):
    settings = {
        "enabled": True, "negative_count": 16, "loss_weight": 2.0,
        "pool_cache_size": 1, "graph_cache_size": 2,
    }
    cached = model_type == "graphormer"
    dataset = _candidate_dataset(
        monkeypatch, candidates=candidates, negative_graph_cache=store if cached else None,
    )
    input_path = tmp_path / "candidate_training_input.json"
    input_path.write_text("synthetic candidate input\n", encoding="utf-8")
    input_receipt = {
        "settings": settings,
        "provenance": candidates.provenance,
        "dataset_to_raw_query_sha256": dataset.provenance["dataset_to_raw_query_sha256"],
    }
    input_fingerprint = {"path": str(input_path.resolve()),
                         "sha256": candidate_training_audit.sha256_file(input_path)}
    monkeypatch.setattr(
        candidate_training_audit, "read_candidate_training_input",
        lambda *_args, **_kwargs: (candidates, input_receipt, input_fingerprint),
    )
    monkeypatch.setattr(candidate_training_audit, "candidate_source_inputs", lambda _receipt: {})

    order = np.arange(len(candidates), dtype=np.int64)
    observed = hashlib.sha256()
    negative_counts = np.zeros(len(candidates), dtype=np.int64)
    pointers = [0]
    molecules, positions = [], []
    batch_sizes = []
    for start in range(0, len(order), len(order)):
        queries = order[start:start + len(order)]
        batch_sizes.append(len(queries))
        for query in queries:
            sample = candidates.sample(int(query), negative_count=16, seed=42, epoch=1)
            negative_counts[query] = len(sample.molecule_indices)
            molecules.extend(sample.molecule_indices)
            positions.extend(sample.source_positions)
            pointers.append(len(molecules))
        for values in (queries, pointers, molecules, positions):
            observed.update(len(values).to_bytes(8, "little"))
            observed.update(np.asarray(values, dtype="<i8").tobytes())

    stage_directory = tmp_path / "alignment42_topk256"
    epoch_directory = stage_directory / "candidate_training"
    epoch_directory.mkdir(parents=True)
    order_path = epoch_directory / "stage2_epoch001.npy"
    np.save(order_path, order, allow_pickle=False)
    epoch = {
        "stage": "stage2", "epoch": 1, "seed": 42,
        "queries": len(candidates), "unique_queries": len(candidates),
        "negative_samples": int(negative_counts.sum()),
        "minimum_negatives": int(negative_counts.min()),
        "maximum_negatives": int(negative_counts.max()),
        "queries_without_negatives": int((negative_counts == 0).sum()),
        "candidate_loss_query_mean": 0.25,
        "observed_query_sample_order_sha256": observed.hexdigest(),
        "batch_sizes": batch_sizes,
        "query_order_file": order_path.name,
        "query_order_sha256": candidate_training_audit.sha256_file(order_path),
    }
    (epoch_directory / "stage2_epoch001.json").write_text(
        json.dumps(epoch, sort_keys=True) + "\n", encoding="utf-8",
    )
    stage = {
        "stop_epoch": 1,
        "candidate_training": {
            "loss": candidate_training_audit.LOSS_NAME,
            "candidate_loss_weight": 2.0,
            "data": dataset.provenance,
            "epochs": [epoch],
        },
    }
    model_config = {"type": model_type}
    manifest = {
        "runtime_config": {
            "model": model_config,
            "train": {"align": {"num_workers": 0, "candidate_supervision": settings}},
        },
        "inputs": {},
        "stages": [{
            "name": "alignment42",
            "command": ["python", "train_align.py", "--candidate-graph-cache", binding["directory"]]
            if cached else ["python", "train_align.py"],
        }],
    }
    selection = {"model_config": model_config}
    if cached:
        manifest["candidate_graph_cache"] = binding
        selection["candidate_negative_graph_cache"] = binding
        names = {
            "candidate_graph_cache_manifest": binding["manifest"],
            "candidate_graph_cache_audit": binding["audit"],
        }
        root = Path(binding["directory"])
        for name, entry in binding["files"].items():
            names[f"candidate_graph_cache_payload_{name}"] = {
                "path": str(root / entry["filename"]),
                "bytes": entry["bytes"],
                "sha256": entry["sha256"],
            }
        manifest["inputs"] = names
        receipt_path = stage_directory / "candidate_negative_graph_cache_receipt.json"
        receipt_path.write_text(json.dumps({
            "state": "candidate_negative_graph_cache_stable_after_training",
            "binding": binding,
            "after": verify_candidate_graph_cache_stable(binding),
        }, sort_keys=True) + "\n", encoding="utf-8")
    return settings, stage_directory, input_path, stage, selection, manifest


def _run_candidate_cache_audit(bundle, candidates, *, selection=None):
    settings, stage_directory, input_path, stage, original_selection, manifest = bundle
    return candidate_training_audit.audit_candidate_training(
        stage_directory, stage, input_path, settings, 42, len(candidates), Path("."),
        {"train": len(candidates)}, [], selection=original_selection if selection is None else selection,
        manifest=manifest,
    )


def test_candidate_graph_cache_binding_round_trips_through_full_candidate_audit(
    audited_cache, tmp_path, monkeypatch,
):
    store, candidates, _smiles, _root, _provenance, binding = audited_cache
    bundle = _cache_audit_bundle(tmp_path, monkeypatch, store, candidates, binding)

    report, hashes = _run_candidate_cache_audit(bundle, candidates)

    assert report["state"] == "verified_full_candidate_replay"
    assert report["input_provenance"]["negative_graph_cache"] == binding
    assert str(Path(binding["manifest"]["path"]).resolve()) in hashes
    assert str(Path(binding["audit"]["path"]).resolve()) in hashes
    for entry in binding["files"].values():
        assert str((Path(binding["directory"]) / entry["filename"]).resolve()) in hashes
    receipt_path = bundle[1] / "candidate_negative_graph_cache_receipt.json"
    assert str(receipt_path.resolve()) in hashes

    receipt_bytes = receipt_path.read_bytes()
    changed_receipt = json.loads(receipt_bytes)
    changed_receipt["after"]["payload_stats"]["x"]["mtime_ns"] += 1
    receipt_path.write_text(json.dumps(changed_receipt) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="post-training inputs"):
        _run_candidate_cache_audit(bundle, candidates)
    receipt_path.write_bytes(receipt_bytes)

    _settings, _directory, _input_path, _stage, selection, _manifest = bundle
    selection.pop("candidate_negative_graph_cache")
    with pytest.raises(ValueError, match="binding is missing"):
        _run_candidate_cache_audit(bundle, candidates, selection=selection)


def test_candidate_graph_cache_audit_rejects_payload_order_and_postreceipt_changes(
    audited_cache, tmp_path, monkeypatch,
):
    store, candidates, _smiles, root, _provenance, binding = audited_cache
    bundle = _cache_audit_bundle(tmp_path, monkeypatch, store, candidates, binding)

    payload_path = root / binding["files"]["x"]["filename"]
    original_bytes = payload_path.read_bytes()
    original_stat = payload_path.stat()
    payload_path.write_bytes(original_bytes + b"x")
    with pytest.raises(ValueError, match="(Cannot load candidate-bound|graph cache)"):
        _run_candidate_cache_audit(bundle, candidates)
    payload_path.write_bytes(original_bytes)
    os.utime(payload_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    reordered_metadata = copy.deepcopy(candidates.metadata)
    reordered_metadata["mol_smiles"][0], reordered_metadata["mol_smiles"][1] = (
        reordered_metadata["mol_smiles"][1], reordered_metadata["mol_smiles"][0],
    )
    reordered = TrainingCandidateIndex(
        reordered_metadata, candidates.provenance, pool_cache_size=1,
    )
    monkeypatch.setattr(
        candidate_training_audit, "read_candidate_training_input",
        lambda *_args, **_kwargs: (
            reordered,
            {"settings": bundle[0], "provenance": reordered.provenance,
             "dataset_to_raw_query_sha256": bundle[3]["candidate_training"]["data"]["dataset_to_raw_query_sha256"]},
            {"path": str(bundle[2].resolve()), "sha256": candidate_training_audit.sha256_file(bundle[2])},
        ),
    )
    with pytest.raises(ValueError, match="(Cannot load candidate-bound|graph cache)"):
        _run_candidate_cache_audit(bundle, candidates)


def test_legacy_gine_candidate_audit_does_not_invent_graph_cache_provenance(
    tmp_path, monkeypatch,
):
    candidates = _candidate_index()
    bundle = _cache_audit_bundle(tmp_path, monkeypatch, None, candidates, {}, model_type="gine")

    report, _hashes = _run_candidate_cache_audit(bundle, candidates)

    assert report["state"] == "verified_full_candidate_replay"
    assert "negative_graph_cache" not in report["input_provenance"]
