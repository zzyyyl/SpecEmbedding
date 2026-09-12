"""Generic full-train model-score pool refresh callback.

The callback deliberately owns only the inference-side data path.  It accepts
explicit molecule and spectrum datasets, collators, and source fingerprints;
it does not know the fixed A12 measurement tree and does not import a
measurement entry point.  The trainer wraps it in the no-grad/state-restoring
boundary and installs the returned immutable pool only after revalidation.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from SpecEmbedding.utils.model_score_sampling import build_model_score_pool
from SpecEmbedding.utils.score_pool_training import (
    ScorePoolRefreshResult,
    read_score_pool,
    write_score_pool,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_map(values: Mapping[str, str], name: str) -> dict[str, str]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError(f"{name} must be a non-empty path-to-SHA mapping")
    result: dict[str, str] = {}
    for raw_path, digest in values.items():
        if not isinstance(raw_path, str):
            raise ValueError(f"{name} contains a non-string path")
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{name} source is missing: {path}")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"{name} contains an invalid SHA for {path}")
        if _sha256_file(path) != digest:
            raise ValueError(f"{name} source SHA differs before refresh: {path}")
        result[str(path)] = digest
    return result


def _file_record(
    path: Path,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: np.dtype[Any] | None = None,
    order: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }
    if shape is not None:
        record["shape"] = [int(value) for value in shape]
    if dtype is not None:
        record["dtype"] = np.dtype(dtype).str
    if order is not None:
        record["order"] = order
    return record


def _timed_file_record(
    path: Path,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: np.dtype[Any] | None = None,
    order: str | None = None,
) -> tuple[dict[str, Any], float]:
    """Return an artifact binding and account for its complete SHA pass."""

    started = time.perf_counter()
    record = _file_record(path, shape=shape, dtype=dtype, order=order)
    return record, time.perf_counter() - started


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return _file_record(path)


def _batch_value(batch: Any, *names: str, required: bool = True) -> Any:
    for name in names:
        if isinstance(batch, Mapping) and name in batch:
            return batch[name]
        if hasattr(batch, name):
            return getattr(batch, name)
    if required:
        raise ValueError(f"Refresh batch is missing required field: {'/'.join(names)}")
    return None


def _as_cpu_numpy(value: Any, *, name: str, dtype: np.dtype[Any] | None = None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().to(device="cpu").numpy()
    array = np.asarray(value)
    if dtype is not None:
        array = np.asarray(array, dtype=dtype)
    return array


def _as_index_array(value: Any, name: str) -> np.ndarray:
    array = _as_cpu_numpy(value, name=name)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return array.astype(np.int64, copy=False)


def _model_scale(model: torch.nn.Module) -> float:
    getter = getattr(model, "get_logit_scale", None)
    if not callable(getter):
        raise ValueError("Refresh model must expose get_logit_scale()")
    raw = getter()
    if not isinstance(raw, torch.Tensor) or raw.numel() != 1:
        raise ValueError("Refresh model returned an invalid logit scale")
    result = float(raw.detach().to(device="cpu").item())
    if not np.isfinite(result) or result <= 0:
        raise ValueError("Refresh model scale must be finite and positive")
    return result


def _canonical_model_state_tensor_sha256(model: torch.nn.Module) -> str:
    """Return the canonical digest used to bind a refresh to model tensors."""

    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        if isinstance(value, torch.Tensor):
            tensor = value.detach().to(device="cpu").contiguous()
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(b"\0")
            digest.update(repr(tuple(tensor.shape)).encode("ascii"))
            digest.update(b"\0")
            digest.update(tensor.numpy().tobytes(order="C"))
        else:
            digest.update(repr(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _check_device(device: torch.device | str, *, strict_cuda: bool) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        raise RuntimeError("Full-train score refresh requires an explicit cuda:N device")
    if strict_cuda and (resolved.type != "cuda" or not torch.cuda.is_available()):
        raise RuntimeError("Full-train score refresh requires an available explicit CUDA device")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    return resolved


def _timed_call(function: Callable[[], Any], device: torch.device) -> tuple[Any, float, float | None]:
    """Match the frozen D33 wall/GPU timing contract for one CUDA operation.

    The generic callback cannot call D33's fixed-input core: this path accepts
    an arbitrary verified training index, dataset, and collator.  It therefore
    keeps the same low-level contract locally: synchronize before the call,
    record on the current stream, synchronize after it, and use
    ``start.elapsed_time(end)`` for device time.
    """

    if device.type != "cuda":
        started = time.perf_counter()
        result = function()
        return result, time.perf_counter() - started, None
    torch.cuda.synchronize(device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    wall_started = time.perf_counter()
    stream = torch.cuda.current_stream(device)
    start_event.record(stream)
    result = function()
    end_event.record(stream)
    torch.cuda.synchronize(device)
    return result, time.perf_counter() - wall_started, start_event.elapsed_time(end_event) / 1000.0


def _check_finite_normalized(array: np.memmap, *, chunk_rows: int = 8192) -> None:
    """Check a large embedding bank without materializing a boolean mask."""

    for start in range(0, len(array), chunk_rows):
        block = np.asarray(array[start:start + chunk_rows], dtype=np.float32)
        # Keep the temporary bounded by one chunk.  The complete bank is too
        # large for a bank-wide boolean mask in the formal run.
        if not np.isfinite(block).all():
            raise ValueError(f"Embedding bank has a non-finite row in [{start}, {start + len(block)})")
        norms = np.linalg.norm(block, axis=1)
        if not np.allclose(norms, 1.0, rtol=2e-3, atol=2e-3):
            raise ValueError(f"Embedding bank is not normalized in [{start}, {start + len(block)})")


class FullTrainScorePoolRefresher:
    """Encode a complete natural training split and build one bound pool.

    The molecule dataset must expose the complete deduplicated candidate
    registry in index order and return an ``indices`` field with each batch.
    The spectrum dataset must expose the complete raw query order and return
    ``raw_query_index`` and ``query_target_row`` alongside the three spectrum
    tensors.  These explicit fields prevent a DataLoader reorder or a repeated
    target row from silently producing a valid-looking score matrix.
    """

    def __init__(
        self,
        index: TrainingCandidateIndex,
        molecule_dataset: Any,
        spectrum_dataset: Any,
        molecule_collate_fn: Callable[[list[Any]], Any] | None,
        spectrum_collate_fn: Callable[[list[Any]], Any] | None,
        *,
        metadata_sha256: str,
        source_files_sha256: Mapping[str, str],
        input_files_sha256: Mapping[str, str],
        config_path: str | Path,
        config_sha256: str,
        mol_batch_size: int = 1024,
        spec_batch_size: int = 128,
        num_workers: int = 4,
        negative_count: int = 16,
        top_pool_size: int = 32,
        hard_count: int = 8,
        strict_cuda: bool = True,
    ) -> None:
        if not isinstance(index, TrainingCandidateIndex):
            raise ValueError("Full-train score refresh requires a verified TrainingCandidateIndex")
        self.index = index
        self.molecule_dataset = molecule_dataset
        self.spectrum_dataset = spectrum_dataset
        self.molecule_collate_fn = molecule_collate_fn
        self.spectrum_collate_fn = spectrum_collate_fn
        self.metadata_sha256 = metadata_sha256
        if index.provenance.get("sha256") != metadata_sha256:
            raise ValueError("metadata_sha256 differs from the verified candidate index")
        self.source_files_sha256 = _sha256_map(source_files_sha256, "source_files_sha256")
        self.input_files_sha256 = _sha256_map(input_files_sha256, "input_files_sha256")
        self.config_path = Path(config_path).expanduser().resolve()
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Refresh config is missing: {self.config_path}")
        if _sha256_file(self.config_path) != config_sha256:
            raise ValueError("config_sha256 differs from the current config file")
        self.config_sha256 = config_sha256
        for value, name, minimum in (
            (mol_batch_size, "mol_batch_size", 1),
            (spec_batch_size, "spec_batch_size", 1),
            (num_workers, "num_workers", 0),
            (negative_count, "negative_count", 1),
            (top_pool_size, "top_pool_size", 1),
            (hard_count, "hard_count", 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if negative_count > 255 or top_pool_size > 255 or hard_count > top_pool_size or hard_count > negative_count:
            raise ValueError("Score-pool budgets exceed the 255-identity protocol")
        if not isinstance(strict_cuda, bool):
            raise ValueError("strict_cuda must be boolean")
        self.mol_batch_size = mol_batch_size
        self.spec_batch_size = spec_batch_size
        self.num_workers = num_workers
        self.negative_count = negative_count
        self.top_pool_size = top_pool_size
        self.hard_count = hard_count
        self.strict_cuda = strict_cuda
        metadata = index.metadata
        self.candidate_indices = np.asarray(metadata["candidate_indices"])
        self.query_target_rows = np.asarray(metadata["query_target_rows"], dtype=np.int64)
        self.raw_query_indices = np.asarray(metadata["raw_query_indices"], dtype=np.int64)
        if len(self.molecule_dataset) != len(metadata["mol_smiles"]):
            raise ValueError("Molecule dataset length differs from the verified registry")
        if len(self.spectrum_dataset) != len(index):
            raise ValueError("Spectrum dataset length differs from the complete raw query split")

    def _loader(self, dataset: Any, batch_size: int, collate_fn: Callable[[list[Any]], Any] | None) -> DataLoader:
        kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "shuffle": False,
            "drop_last": False,
            "num_workers": self.num_workers,
            "collate_fn": collate_fn,
            "persistent_workers": False,
            "generator": torch.Generator(device="cpu").manual_seed(0),
        }
        if self.num_workers:
            kwargs["multiprocessing_context"] = "spawn"
        return DataLoader(dataset, **kwargs)

    def _recheck_inputs(self) -> None:
        for name, expected in (("source_files_sha256", self.source_files_sha256),
                               ("input_files_sha256", self.input_files_sha256)):
            for raw_path, digest in expected.items():
                path = Path(raw_path)
                if not path.is_file() or _sha256_file(path) != digest:
                    raise RuntimeError(f"{name} source changed during score refresh: {path}")
        if not self.config_path.is_file() or _sha256_file(self.config_path) != self.config_sha256:
            raise RuntimeError("Refresh config changed during score refresh")

    def _encode_molecules(
        self,
        model: torch.nn.Module,
        device: torch.device,
        bank_path: Path,
    ) -> tuple[np.memmap, int, int, dict[str, Any]]:
        loader = self._loader(self.molecule_dataset, self.mol_batch_size, self.molecule_collate_fn)
        bank: np.memmap | None = None
        dimension: int | None = None
        expected = 0
        started = time.perf_counter()
        loader_seconds = encode_seconds = graph_h2d_seconds = d2h_seconds = write_seconds = 0.0
        bank_initialize_seconds = bank_flush_seconds = bank_check_seconds = 0.0
        gpu_seconds: dict[str, float] = {}
        last_batch_time = started
        for batch in loader:
            batch_received = time.perf_counter()
            loader_seconds += batch_received - last_batch_time
            indices = _as_index_array(_batch_value(batch, "indices", "molecule_indices"), "molecule indices")
            expected_indices = np.arange(expected, expected + len(indices), dtype=np.int64)
            if not np.array_equal(indices, expected_indices):
                raise ValueError("Molecule loader indices are not unique and complete source order")
            graph = _batch_value(batch, "mol_graph", "graphs", "molecule_graph")
            graph, graph_h2d_wall, graph_h2d_gpu = _timed_call(
                lambda: graph.to(device), device
            )
            graph_h2d_seconds += graph_h2d_wall
            if graph_h2d_gpu is not None:
                gpu_seconds["molecule_graph_h2d_seconds"] = (
                    gpu_seconds.get("molecule_graph_h2d_seconds", 0.0) + graph_h2d_gpu
                )
            encoded, encode_wall, encode_gpu = _timed_call(
                lambda: model.encode_mol(graph, normalize=True), device
            )
            encode_seconds += encode_wall
            if encode_gpu is not None:
                gpu_seconds["molecule_encode_seconds"] = gpu_seconds.get("molecule_encode_seconds", 0.0) + encode_gpu
            if not isinstance(encoded, torch.Tensor) or encoded.ndim != 2 or len(encoded) != len(indices):
                raise ValueError("Molecule encoder returned an invalid batch")
            if not torch.isfinite(encoded).all():
                raise ValueError("Molecule encoder returned a non-finite embedding")
            values, d2h_wall, d2h_gpu = _timed_call(
                lambda: encoded.detach().to(device="cpu", dtype=torch.float32).numpy(), device
            )
            d2h_seconds += d2h_wall
            if d2h_gpu is not None:
                gpu_seconds["molecule_d2h_seconds"] = gpu_seconds.get("molecule_d2h_seconds", 0.0) + d2h_gpu
            if dimension is None:
                dimension = int(values.shape[1])
                bank_started = time.perf_counter()
                bank = np.memmap(bank_path, mode="w+", dtype=np.float32,
                                 shape=(len(self.molecule_dataset), dimension))
                bank[:] = np.nan
                bank_initialize_seconds += time.perf_counter() - bank_started
            if values.shape[1] != dimension:
                raise ValueError("Molecule embedding dimension changed between batches")
            assert bank is not None
            write_started = time.perf_counter()
            bank[expected:expected + len(indices)] = values
            write_seconds += time.perf_counter() - write_started
            expected += len(indices)
            last_batch_time = time.perf_counter()
        if bank is None or expected != len(self.molecule_dataset):
            raise ValueError("Molecule loader did not cover the complete registry")
        flush_started = time.perf_counter()
        bank.flush()
        bank_flush_seconds = time.perf_counter() - flush_started
        check_started = time.perf_counter()
        _check_finite_normalized(bank)
        bank_check_seconds = time.perf_counter() - check_started
        total_seconds = time.perf_counter() - started
        return bank, dimension, expected, {
            "molecule_loader_seconds": loader_seconds,
            "molecule_graph_h2d_seconds": graph_h2d_seconds,
            "molecule_encode_seconds": encode_seconds,
            "molecule_d2h_seconds": d2h_seconds,
            "molecule_bank_write_seconds": write_seconds,
            "molecule_bank_initialize_seconds": bank_initialize_seconds,
            "molecule_bank_flush_seconds": bank_flush_seconds,
            "molecule_bank_finite_check_seconds": bank_check_seconds,
            "molecule_total_seconds": total_seconds,
            "gpu_event_seconds": gpu_seconds,
        }

    def _encode_spectra(
        self,
        model: torch.nn.Module,
        device: torch.device,
        bank: np.memmap,
        scores_path: Path,
        mask_path: Path,
        query_binding_path: Path,
    ) -> tuple[np.memmap, np.memmap, int, dict[str, Any]]:
        query_count = len(self.index)
        width = int(self.candidate_indices.shape[1])
        scores = np.memmap(scores_path, mode="w+", dtype=np.float32, shape=(query_count, width))
        scores[:] = np.nan
        predicted = np.memmap(mask_path, mode="w+", dtype=np.bool_, shape=(query_count, width))
        predicted[:] = False
        query_binding = np.empty((query_count, 2), dtype=np.int64)
        loader = self._loader(self.spectrum_dataset, self.spec_batch_size, self.spectrum_collate_fn)
        expected = 0
        started = time.perf_counter()
        loader_seconds = input_h2d_seconds = encode_seconds = gather_h2d_seconds = 0.0
        candidate_gather_seconds = score_seconds = d2h_seconds = write_seconds = 0.0
        gpu_seconds: dict[str, float] = {}
        last_batch_time = started
        for batch in loader:
            batch_received = time.perf_counter()
            loader_seconds += batch_received - last_batch_time
            raw = _as_index_array(_batch_value(batch, "raw_query_index", "raw_query_indices"), "raw_query_index")
            rows = _as_index_array(_batch_value(batch, "query_target_row", "query_target_rows"), "query_target_row")
            expected_raw = np.arange(expected, expected + len(raw), dtype=np.int64)
            expected_rows = self.query_target_rows[expected:expected + len(raw)]
            if not np.array_equal(raw, expected_raw) or not np.array_equal(rows, expected_rows):
                raise ValueError("Spectrum loader query order or target-row binding changed")
            smiles = _batch_value(batch, "smiles", "target_smiles", required=False)
            expected_smiles = self.index.metadata.get("target_smiles")
            if smiles is not None and expected_smiles is not None:
                observed_smiles = list(smiles)
                if observed_smiles != [expected_smiles[int(row)] for row in rows.tolist()]:
                    raise ValueError("Spectrum loader target SMILES binding changed")
            mz = _batch_value(batch, "spec_mz", "mz")
            intensity = _batch_value(batch, "spec_intensity", "intensity")
            spec_mask = _batch_value(batch, "spec_mask", "mask")
            adduct_ids = _batch_value(batch, "adduct_ids", "adduct_id", required=False)
            (mz, intensity, spec_mask, adduct_ids), input_h2d_wall, input_h2d_gpu = _timed_call(
                lambda: (
                    mz.to(device), intensity.to(device), spec_mask.to(device),
                    None if adduct_ids is None else adduct_ids.to(device),
                ),
                device,
            )
            input_h2d_seconds += input_h2d_wall
            if input_h2d_gpu is not None:
                gpu_seconds["spectrum_input_h2d_seconds"] = (
                    gpu_seconds.get("spectrum_input_h2d_seconds", 0.0) + input_h2d_gpu
                )
            if adduct_ids is None:
                encoded, encode_wall, encode_gpu = _timed_call(
                    lambda: model.encode_spec(mz, intensity, spec_mask, normalize=True), device
                )
            else:
                encoded, encode_wall, encode_gpu = _timed_call(
                    lambda: model.encode_spec(
                        mz, intensity, spec_mask, normalize=True, adduct_ids=adduct_ids
                    ),
                    device,
                )
            encode_seconds += encode_wall
            if encode_gpu is not None:
                gpu_seconds["spectrum_encode_seconds"] = gpu_seconds.get("spectrum_encode_seconds", 0.0) + encode_gpu
            if not isinstance(encoded, torch.Tensor) or encoded.ndim != 2 or len(encoded) != len(raw):
                raise ValueError("Spectrum encoder returned an invalid batch")
            if not torch.isfinite(encoded).all():
                raise ValueError("Spectrum encoder returned a non-finite embedding")
            rows_array = rows.astype(np.int64, copy=False)
            valid = self.candidate_indices[rows_array] >= 0
            safe_ids = np.where(valid, self.candidate_indices[rows_array], 0).astype(np.int64, copy=False)
            candidate_gather_started = time.perf_counter()
            candidate_cpu = torch.from_numpy(np.asarray(bank[safe_ids], dtype=np.float32))
            candidate_gather_seconds += time.perf_counter() - candidate_gather_started
            candidate_bank, gather_h2d_wall, gather_h2d_gpu = _timed_call(
                lambda: candidate_cpu.to(device), device
            )
            gather_h2d_seconds += gather_h2d_wall
            if gather_h2d_gpu is not None:
                gpu_seconds["candidate_bank_h2d_seconds"] = (
                    gpu_seconds.get("candidate_bank_h2d_seconds", 0.0) + gather_h2d_gpu
                )
            values, score_wall, score_gpu = _timed_call(
                lambda: torch.einsum("bd,bkd->bk", encoded, candidate_bank), device
            )
            score_seconds += score_wall
            if score_gpu is not None:
                gpu_seconds["candidate_score_seconds"] = gpu_seconds.get("candidate_score_seconds", 0.0) + score_gpu
            values, d2h_wall, d2h_gpu = _timed_call(
                lambda: values.float().to(device="cpu"), device
            )
            d2h_seconds += d2h_wall
            if d2h_gpu is not None:
                gpu_seconds["score_d2h_seconds"] = gpu_seconds.get("score_d2h_seconds", 0.0) + d2h_gpu
            values = values.numpy()
            for offset, row_value in enumerate(rows.tolist()):
                query = expected + offset
                row = int(row_value)
                valid_row = valid[offset]
                if not np.isfinite(values[offset, valid_row]).all():
                    raise ValueError(f"Non-finite candidate scores for query {query}")
                write_started = time.perf_counter()
                scores[query, valid_row] = values[offset, valid_row]
                predicted[query, valid_row] = True
                write_seconds += time.perf_counter() - write_started
                query_binding[query] = (int(raw[offset]), row)
            expected += len(raw)
            last_batch_time = time.perf_counter()
        if expected != query_count:
            raise ValueError("Spectrum loader did not cover every raw training query")
        if not np.array_equal(query_binding[:, 0], self.raw_query_indices):
            raise ValueError("Saved query binding does not cover raw query order")
        if not np.array_equal(query_binding[:, 1], self.query_target_rows):
            raise ValueError("Saved query binding does not cover target-row order")
        with query_binding_path.open("xb") as handle:
            np.save(handle, query_binding, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        flush_started = time.perf_counter()
        scores.flush()
        predicted.flush()
        score_flush_seconds = time.perf_counter() - flush_started
        if not np.array_equal(predicted.sum(axis=1), (self.candidate_indices[self.query_target_rows] >= 0).sum(axis=1)):
            raise ValueError("Prediction coverage differs from natural candidate counts")
        total_seconds = time.perf_counter() - started
        return scores, predicted, expected, {
            "spectrum_loader_seconds": loader_seconds,
            "spectrum_input_h2d_seconds": input_h2d_seconds,
            "spectrum_encode_seconds": encode_seconds,
            "candidate_bank_gather_seconds": candidate_gather_seconds,
            "candidate_gather_h2d_seconds": gather_h2d_seconds,
            "candidate_score_seconds": score_seconds,
            "score_d2h_seconds": d2h_seconds,
            "score_write_seconds": write_seconds,
            "score_output_flush_seconds": score_flush_seconds,
            "spectrum_total_seconds": total_seconds,
            "gpu_event_seconds": gpu_seconds,
        }

    def refresh(
        self,
        *,
        model: torch.nn.Module,
        device: torch.device | str,
        output_dir: str | Path,
        source_epoch: int,
        applicable_epoch_start: int,
        applicable_epoch_end: int,
        model_state_tensor_sha256: str,
        metadata_sha256: str,
        score_scale: float,
    ) -> ScorePoolRefreshResult:
        # This clock covers the refresh entry, including the initial source
        # checks and final artifact SHA passes.  Trainer snapshot/install work
        # is recorded separately by the epoch boundary.
        total_started = time.perf_counter()
        resolved_device = _check_device(device, strict_cuda=self.strict_cuda)
        output = Path(output_dir).expanduser().resolve()
        if not output.is_dir():
            raise FileNotFoundError(f"Refresh output directory is missing: {output}")
        if source_epoch < 0 or not source_epoch < applicable_epoch_start <= applicable_epoch_end:
            raise ValueError("Refresh source epoch and applicable interval are invalid")
        if metadata_sha256 != self.metadata_sha256:
            raise ValueError("Refresh metadata SHA differs from the constructor binding")
        if not isinstance(model_state_tensor_sha256, str) or len(model_state_tensor_sha256) != 64:
            raise ValueError("model_state_tensor_sha256 must be a full SHA-256 digest")
        if any(character not in "0123456789abcdef" for character in model_state_tensor_sha256):
            raise ValueError("model_state_tensor_sha256 must be lowercase hexadecimal")
        if model_state_tensor_sha256 != _canonical_model_state_tensor_sha256(model):
            raise ValueError("model_state_tensor_sha256 differs from the current model tensors")
        if not np.isfinite(float(score_scale)) or float(score_scale) <= 0:
            raise ValueError("score_scale must be finite and positive")
        actual_scale = _model_scale(model)
        if actual_scale != float(score_scale):
            raise ValueError("score_scale differs from the current model")
        self._recheck_inputs()
        for name in ("molecule_embeddings.float32.bin", "scores.float32.bin", "prediction_mask.bool.bin",
                     "query_binding.npy", "score_pool.pkl", "forward_receipt.json"):
            if (output / name).exists():
                raise FileExistsError(f"Refusing to reuse existing refresh artifact: {output / name}")
        if resolved_device.type == "cuda":
            # This peak belongs to this refresh only.  The trainer records it
            # separately from the surrounding epoch resources.
            torch.cuda.reset_peak_memory_stats(resolved_device)
            torch.cuda.synchronize(resolved_device)
        stage_started = time.perf_counter()
        bank, dimension, molecule_count, mol_seconds = self._encode_molecules(
            model, resolved_device, output / "molecule_embeddings.float32.bin")
        scores, predicted, query_count, spec_seconds = self._encode_spectra(
            model, resolved_device, bank, output / "scores.float32.bin",
            output / "prediction_mask.bool.bin", output / "query_binding.npy")
        core_seconds = time.perf_counter() - stage_started
        self._recheck_inputs()
        pool_started = time.perf_counter()
        pool = build_model_score_pool(
            self.index,
            scores,
            predicted,
            self.raw_query_indices.astype(np.int32, copy=False),
            self.query_target_rows.astype(np.int32, copy=False),
            score_scale=float(score_scale),
            source_epoch=source_epoch,
            applicable_epoch_start=applicable_epoch_start,
            applicable_epoch_end=applicable_epoch_end,
            checkpoint_sha256=model_state_tensor_sha256,
            metadata_sha256=metadata_sha256,
            negative_count=self.negative_count,
            top_pool_size=self.top_pool_size,
            hard_count=self.hard_count,
        )
        pool_file = write_score_pool(pool, output / "score_pool.pkl")
        loaded = read_score_pool(
            pool_file["path"], expected_file_sha256=pool_file["sha256"], expected_file_bytes=pool_file["bytes"],
            expected_metadata_sha256=metadata_sha256, expected_checkpoint_sha256=model_state_tensor_sha256,
            expected_source_epoch=source_epoch, expected_applicable_epoch_start=applicable_epoch_start,
            expected_applicable_epoch_end=applicable_epoch_end,
        )
        pool_seconds = time.perf_counter() - pool_started
        self._recheck_inputs()
        if resolved_device.type == "cuda":
            torch.cuda.synchronize(resolved_device)
            peak = {
                "max_allocated_bytes": int(torch.cuda.max_memory_allocated(resolved_device)),
                "max_reserved_bytes": int(torch.cuda.max_memory_reserved(resolved_device)),
            }
        else:
            peak = {"max_allocated_bytes": 0, "max_reserved_bytes": 0}
        gpu_event_seconds = {
            **mol_seconds.get("gpu_event_seconds", {}),
            **spec_seconds.get("gpu_event_seconds", {}),
        }
        timing = {
            **{key: value for key, value in mol_seconds.items() if key != "gpu_event_seconds"},
            **{key: value for key, value in spec_seconds.items() if key != "gpu_event_seconds"},
            "pool_build_and_write_seconds": pool_seconds,
            "core_seconds": core_seconds,
        }
        # Artifact checksums are intentionally computed before this timestamp:
        # the large bank hash is part of the reported refresh wall time.
        bank_record, bank_hash_seconds = _timed_file_record(
            output / "molecule_embeddings.float32.bin",
            shape=tuple(bank.shape), dtype=bank.dtype, order="C",
        )
        scores_record, scores_hash_seconds = _timed_file_record(
            output / "scores.float32.bin",
            shape=tuple(scores.shape), dtype=scores.dtype, order="C",
        )
        mask_record, mask_hash_seconds = _timed_file_record(
            output / "prediction_mask.bool.bin",
            shape=tuple(predicted.shape), dtype=predicted.dtype, order="C",
        )
        query_binding_record, query_binding_hash_seconds = _timed_file_record(
            output / "query_binding.npy",
            shape=(query_count, 2), dtype=np.dtype("<i8"), order="C",
        )
        timing.update({
            "molecule_bank_sha256_seconds": bank_hash_seconds,
            "candidate_scores_sha256_seconds": scores_hash_seconds,
            "prediction_mask_sha256_seconds": mask_hash_seconds,
            "query_binding_sha256_seconds": query_binding_hash_seconds,
        })
        timing["total_seconds"] = time.perf_counter() - total_started
        receipt: dict[str, Any] = {
            "schema_version": 1,
            "state": "complete",
            "artifact_kind": "full_train_model_score_pool_refresh",
            "binding_kind": "canonical_model_state_tensor_sha256",
            "source_epoch": source_epoch,
            "applicable_epoch_start": applicable_epoch_start,
            "applicable_epoch_end": applicable_epoch_end,
            "model_state_tensor_sha256": model_state_tensor_sha256,
            "metadata_sha256": metadata_sha256,
            "pool_version": loaded.pool_version,
            "score_scale": float(score_scale),
            "negative_count": self.negative_count,
            "top_pool_size": self.top_pool_size,
            "hard_count": self.hard_count,
            "device": str(resolved_device),
            "source_files_sha256": dict(self.source_files_sha256),
            "input_files_sha256": dict(self.input_files_sha256),
            "config_path": str(self.config_path),
            "config_sha256": self.config_sha256,
            "pool_file": pool_file,
            "bank_file": bank_record,
            "scores_file": scores_record,
            "prediction_mask_file": mask_record,
            "query_binding_file": query_binding_record,
            "timing": timing,
            "gpu_event_seconds": gpu_event_seconds,
            "peak_memory": peak,
            "peak_memory_scope": "score_pool_refresh_only",
            "total_wall_scope": "refresh_entry_to_final_artifact_sha256",
            "counts": {
                "molecules": molecule_count,
                "queries": query_count,
                "candidate_width": int(self.candidate_indices.shape[1]),
                "candidate_entries": int((self.candidate_indices[self.query_target_rows] >= 0).sum()),
                "predicted_entries": int(predicted.sum()),
                "embedding_dimension": dimension,
            },
            "score_source_note": "Current model forward on explicit complete train inputs; no optimizer or retrieval metrics",
        }
        receipt_file = _write_json_exclusive(output / "forward_receipt.json", receipt)
        receipt["receipt_file"] = receipt_file
        return ScorePoolRefreshResult(pool=loaded, receipt=receipt)


model_state_tensor_sha256 = _canonical_model_state_tensor_sha256


__all__ = ["FullTrainScorePoolRefresher", "ScorePoolRefreshResult", "model_state_tensor_sha256"]
