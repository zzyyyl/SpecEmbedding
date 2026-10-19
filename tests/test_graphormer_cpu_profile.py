from __future__ import annotations

import gc
import hashlib
import pstats
import random
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from SpecEmbedding.utils import graphormer_recovery_probe as recovery
from SpecEmbedding.utils.graphormer_cpu_profile import (
    GraphormerCPUProfileError,
    _require_absent,
    _source_binding,
    profile_data_loader_window,
    pstats_summary,
)


@dataclass
class SyntheticBatch:
    raw_query_indices: torch.Tensor
    negative_ptr: torch.Tensor
    random_values: torch.Tensor


class RandomSyntheticDataset(Dataset):
    def __init__(self, *, size: int = 16, fail_after: int | None = None) -> None:
        self.size = size
        self.fail_after = fail_after
        self.items_seen = 0

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        if self.fail_after is not None and index >= self.fail_after:
            raise RuntimeError("synthetic dataset sentinel failure")
        self.items_seen += 1
        return {
            "index": index,
            "python_random": random.random(),
            "numpy_random": float(np.random.random()),
            "torch_random": torch.rand(2),
        }


def _collate(items) -> SyntheticBatch:
    raw = torch.tensor([item["index"] for item in items], dtype=torch.long)
    values = torch.tensor(
        [
            [item["python_random"], item["numpy_random"], *item["torch_random"].tolist()]
            for item in items
        ],
        dtype=torch.float64,
    )
    return SyntheticBatch(
        raw_query_indices=raw,
        negative_ptr=torch.arange(len(items) + 1, dtype=torch.long),
        random_values=values,
    )


def _post_batch_hash_sentinel(batch: SyntheticBatch) -> str:
    payload = batch.random_values.numpy().tobytes() + batch.raw_query_indices.numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def _post_batch_gc_sentinel() -> int:
    return gc.collect()


def _synthetic_window(dataset: RandomSyntheticDataset, *, batches: int = 8):
    from torch.utils.data import DataLoader as ActiveDataLoader

    loader = ActiveDataLoader(dataset, batch_size=2, shuffle=False, num_workers=0, collate_fn=_collate)
    iterator = iter(loader)
    records = []
    for position in range(batches):
        batch = next(iterator)
        records.append({
            "position": position,
            "raw_query_indices": batch.raw_query_indices.tolist(),
            "post_window_hash": _post_batch_hash_sentinel(batch),
            "gc_sentinel": _post_batch_gc_sentinel(),
        })
    return {"bounded_batches": len(records), "records": records}


def _seed_cpu_rngs(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rng_states_equal(left, right) -> bool:
    return (
        left[0] == right[0]
        and left[1][0] == right[1][0]
        and np.array_equal(left[1][1], right[1][1])
        and left[1][2:] == right[1][2:]
        and torch.equal(left[2], right[2])
    )


def _rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def _raw_hashes(window) -> list[str]:
    return [
        hashlib.sha256(np.asarray(row["raw_query_indices"], dtype="<i8").tobytes()).hexdigest()
        for row in window["records"]
    ]


def test_cprofile_is_scoped_to_eight_real_dataloader_next_calls_and_preserves_rng(tmp_path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    original_loader = torch.utils.data.DataLoader
    profiled_dataset = RandomSyntheticDataset()
    _seed_cpu_rngs(17)
    profiled_window, capture = profile_data_loader_window(
        _synthetic_window,
        profiled_dataset,
        batches=8,
        expected_batches=8,
        profile_path=tmp_path / "profiled.prof",
    )
    profiled_state = _rng_state()

    assert torch.utils.data.DataLoader is original_loader
    assert capture.loader_count == 1
    assert len(capture.batches) == 8
    assert [item["position"] for item in capture.batches] == list(range(8))
    assert all(item["state"] == "complete" for item in capture.batches)
    assert all(item["queries"] == 2 for item in capture.batches)
    assert profiled_dataset.items_seen == 16
    assert capture.profile_path.is_file()
    assert _raw_hashes(profiled_window) == [item["raw_query_indices_sha256"] for item in capture.batches]

    summary = pstats_summary(capture.profiler)
    function_rows = summary["top_by_cumulative_seconds"] + summary["top_by_self_seconds"]
    observed_names = {row["function"] for row in function_rows}
    assert "__getitem__" in observed_names
    assert "_post_batch_hash_sentinel" not in observed_names
    assert "_post_batch_gc_sentinel" not in observed_names
    all_profiled_names = {key[2] for key in pstats.Stats(capture.profiler).stats}
    assert "_post_batch_hash_sentinel" not in all_profiled_names
    assert "_post_batch_gc_sentinel" not in all_profiled_names

    reference_dataset = RandomSyntheticDataset()
    _seed_cpu_rngs(17)
    reference_window = _synthetic_window(reference_dataset, batches=8)
    reference_state = _rng_state()
    assert reference_dataset.items_seen == 16
    assert [row["raw_query_indices"] for row in profiled_window["records"]] == [
        row["raw_query_indices"] for row in reference_window["records"]
    ]
    assert [row["post_window_hash"] for row in profiled_window["records"]] == [
        row["post_window_hash"] for row in reference_window["records"]
    ]
    assert _rng_states_equal(profiled_state, reference_state)


def test_profiled_loader_patch_is_restored_after_exception_and_reusable(tmp_path):
    original_loader = torch.utils.data.DataLoader
    failing_dataset = RandomSyntheticDataset(fail_after=2)

    with pytest.raises(RuntimeError, match="synthetic dataset sentinel failure"):
        profile_data_loader_window(
            _synthetic_window,
            failing_dataset,
            batches=8,
            expected_batches=8,
            profile_path=tmp_path / "partial.prof",
        )

    assert torch.utils.data.DataLoader is original_loader
    assert (tmp_path / "partial.prof").is_file()

    second_dataset = RandomSyntheticDataset()
    _, second_capture = profile_data_loader_window(
        _synthetic_window,
        second_dataset,
        batches=8,
        expected_batches=8,
        profile_path=tmp_path / "second.prof",
    )
    assert torch.utils.data.DataLoader is original_loader
    assert second_capture.loader_count == 1
    assert len(second_capture.batches) == 8


def test_profile_refuses_more_than_registered_next_calls_without_consuming_extra_batch(tmp_path):
    dataset = RandomSyntheticDataset(size=20)

    def overlong_window(dataset, *, batches=9):
        return _synthetic_window(dataset, batches=batches)

    with pytest.raises(GraphormerCPUProfileError, match="more next calls"):
        profile_data_loader_window(
            overlong_window,
            dataset,
            batches=9,
            expected_batches=8,
            profile_path=tmp_path / "overlong.prof",
        )

    assert dataset.items_seen == 16
    assert torch.utils.data.DataLoader is DataLoader
    assert (tmp_path / "overlong.prof").is_file()


def test_source_and_existing_output_are_rejected_without_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(
        recovery,
        "_current_source_bindings",
        lambda: {"working_tree_clean": False, "repository": "/data1/zyl/SpecEmbedding", "files": {}},
    )
    with pytest.raises(GraphormerCPUProfileError, match="clean"):
        _source_binding(recovery)

    existing = tmp_path / "already-used.prof"
    existing.write_bytes(b"keep")
    with pytest.raises(GraphormerCPUProfileError, match="Refusing existing"):
        _require_absent(existing, label="profile output")
    assert existing.read_bytes() == b"keep"


def test_source_binding_reuses_recovery_receipts_and_adds_wrapper_hashes(monkeypatch):
    monkeypatch.setattr(
        recovery,
        "_current_source_bindings",
        lambda: {
            "repository": "/data1/zyl/SpecEmbedding",
            "git_commit": "b" * 40,
            "working_tree_clean": True,
            "status_porcelain": "",
            "files": {"recovery_module": {"sha256": "c" * 64}},
        },
    )
    monkeypatch.setattr(
        recovery,
        "file_receipt",
        lambda path: {"path": str(path), "bytes": 1, "sha256": "d" * 64},
    )

    binding = _source_binding(recovery)

    assert binding["git_commit"] == "b" * 40
    assert binding["working_tree_clean"] is True
    assert binding["files"]["recovery_module"]["sha256"] == "c" * 64
    assert binding["files"]["cpu_profile_module"]["sha256"] == "d" * 64
    assert binding["files"]["cpu_profile_entry"]["sha256"] == "d" * 64


def test_profile_output_stays_new_and_refuses_replacement(tmp_path):
    existing = tmp_path / "existing.prof"
    existing.write_bytes(b"preserve-me")
    dataset = RandomSyntheticDataset()
    with pytest.raises(GraphormerCPUProfileError, match="Refusing to overwrite profile output"):
        profile_data_loader_window(
            _synthetic_window,
            dataset,
            batches=8,
            expected_batches=8,
            profile_path=existing,
        )
    assert existing.read_bytes() == b"preserve-me"
    assert dataset.items_seen == 0
