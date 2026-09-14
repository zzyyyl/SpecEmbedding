"""Fixed-weight spectrum-transfer representation diagnostics.

The module intentionally has three small, explicit stages:

* :func:`prepare_inputs` tokenizes complete MassSpecGym v1.5 train/effective-val
  splits in source order and stores only diagnostic inputs and metadata.
* :func:`encode_prepared` loads one audited spectrum checkpoint and captures the
  mean-pooled vector immediately before ``SiameseModel._decoder`` together with
  the unchanged model output.
* :func:`summarize_encoded` computes CPU-only descriptive statistics and fixed
  same-split pairing margins.

This is a spectrum representation diagnostic.  It does not implement molecule
retrieval, candidate scoring, training, probe fitting, or test evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import resource
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from torch import nn

SCHEMA_VERSION = 1
EXPECTED_COUNTS = {"train": 194119, "val": 19429}
VAL_EXCLUSIONS = [7686, 7687, 7688, 8464, 8465, 8466]
# Match the audited v1.5 tokenizer receipt exactly.  The progress flag only
# controls presentation; it does not alter token values or ordering.
TOKENIZER_CONFIG = {"max_len": 100, "show_progress_bar": True}
EXPECTED_SPECTRUM_FIELDS = {
    "embedding_dim": 512,
    "n_head": 16,
    "n_layer": 4,
    "dim_feedward": 512,
    "dim_target": 512,
    "feedward_activation": "selu",
}
SPECTRUM_DEFAULTS = {
    "lambda_params": (0.001, 1000.0),
    "dropout": 0.1,
    "dropout_last_layer": False,
    "norm_first": True,
}
LEGACY_SELECTION_SPECTRUM_KEYS = frozenset(EXPECTED_SPECTRUM_FIELDS)
LEGACY_SELECTION_ADAPTER = "historical_selection_spec_encoder_v1"
MODEL_SOURCE_FILES = (
    "SpecEmbedding/models.py",
    "SpecEmbedding/data/tokenizer.py",
    "SpecEmbedding/utils/spectrum_pretraining.py",
)


class DiagnosticError(ValueError):
    """Raised when an input, provenance binding, or diagnostic invariant fails."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DiagnosticError(message)


def _sha256_file(path: Path) -> str:
    _require(path.is_file() and path.stat().st_size > 0, f"Missing or empty file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"Missing JSON file: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiagnosticError(f"Invalid JSON file: {path}: {exc}") from exc
    _require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _new_directory(path: Path) -> None:
    path = path.expanduser().resolve()
    _require(not path.exists(), f"Refusing to reuse existing output directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()


def _validate_runtime_contract(runtime_root: Path, output_dir: Path) -> dict[str, Any]:
    """Require the explicit external-storage environment installed by run_with_storage."""
    storage_value = os.environ.get("SPECEMBEDDING_STORAGE_ROOT")
    runtime_value = os.environ.get("SPECEMBEDDING_RUNTIME_ROOT")
    _require(storage_value and runtime_value,
             "Diagnostic stages must be launched through run_with_storage.py with --runtime-root")
    try:
        from SpecEmbedding.utils.storage import external_storage_root, storage_environment, storage_path

        storage_root = external_storage_root(storage_value)
        expected = storage_environment(storage_root, runtime_root)
        observed = {key: os.environ.get(key) for key in expected}
        _require(observed == expected, "Storage environment does not match the requested runtime root")
        resolved_runtime = storage_path(runtime_root, storage_root)
    except (OSError, ValueError) as exc:
        raise DiagnosticError(f"Invalid external storage/runtime contract: {exc}") from exc
    _require(resolved_runtime == runtime_root.resolve(), "runtime_root is outside the configured storage root")
    _require(output_dir.resolve().is_relative_to(storage_root),
             "Diagnostic output must be under the configured external storage root")
    _require(runtime_root.resolve().is_relative_to(storage_root),
             "Diagnostic runtime root must be under the configured external storage root")
    return {"storage_root": str(storage_root), "runtime_root": str(resolved_runtime), "environment": expected}


def _cpu_max_rss_bytes() -> int:
    # Linux reports ru_maxrss in KiB; this project runs the diagnostic on Linux.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _stage_timing(started: float, *, device: torch.device | None = None) -> dict[str, Any]:
    # CUDA work is asynchronous.  Synchronize before taking the wall-clock
    # reading so this value includes the completed forward and device writes.
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = float(time.monotonic() - started)
    max_rss_bytes = _cpu_max_rss_bytes()
    timing: dict[str, Any] = {
        "wall_seconds": wall_seconds,
        "process_max_rss_bytes": max_rss_bytes,
        # Keep the earlier field names as exact aliases for readers of the
        # initial synthetic receipts; they are synchronized wall time and the
        # peak RSS of this main process over its lifetime.
        "cpu_wall_seconds": wall_seconds,
        "cpu_max_rss_bytes": max_rss_bytes,
    }
    if device is not None and device.type == "cuda":
        timing["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        timing["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
    return timing


def _source_code_hashes(root: Path | None = None) -> dict[str, str]:
    repo_root = (root or Path(__file__).resolve().parents[2]).resolve()
    paths = [repo_root / name for name in MODEL_SOURCE_FILES]
    paths += [repo_root / "SpecEmbedding/utils/spectrum_transfer_diagnostic.py",
              repo_root / "diagnose_spectrum_transfer.py"]
    return {str(path): _sha256_file(path) for path in paths}


def _validate_source_code_hashes(recorded: Mapping[str, str]) -> None:
    current = _source_code_hashes()
    _require(dict(recorded) == current, "Diagnostic source code changed after input preparation")


def _hash_split_file(path: Path) -> str:
    return _sha256_file(path)


def _read_non_test_dataset_manifest(data_dir: Path) -> tuple[dict[str, Any], str]:
    """Validate only audited train/val inputs; never opens ``test.pkl``."""
    manifest_path = data_dir / "dataset_manifest.json"
    manifest_sha = _sha256_file(manifest_path)
    manifest = _load_json(manifest_path)
    _require(manifest.get("state") == "complete", "Prepared dataset is not complete")
    _require(manifest.get("dataset_version") == "1.5", "Expected MassSpecGym v1.5")
    _require(manifest.get("graph_policy") == "rdkit_sanitized", "Unexpected graph policy")
    _require(manifest.get("target_audit", {}).get("split_counts", {}).get("train") == EXPECTED_COUNTS["train"],
             "Unexpected audited train count")
    _require(manifest.get("target_audit", {}).get("split_counts", {}).get("val") == EXPECTED_COUNTS["val"],
             "Unexpected audited val count")
    _require(manifest.get("target_audit", {}).get("excluded_val_query_indices") == VAL_EXCLUSIONS,
             "Validation exclusions differ from the frozen v1.5 protocol")
    outputs = manifest.get("outputs", {})
    for split in ("train", "val"):
        entry = outputs.get(f"{split}.pkl")
        _require(isinstance(entry, dict) and entry.get("records") == EXPECTED_COUNTS[split],
                 f"Missing or invalid audited {split}.pkl manifest entry")
        split_path = data_dir / f"{split}.pkl"
        _require(_sha256_file(split_path) == entry.get("sha256"),
                 f"Audited {split}.pkl changed")
    return manifest, manifest_sha


def _python_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _finite_or_missing(value: Any, field: str) -> tuple[float | None, bool, str]:
    value = _python_scalar(value)
    raw_repr = repr(value)
    if value is None or (isinstance(value, (float, np.floating)) and math.isnan(float(value))):
        return None, False, raw_repr
    if isinstance(value, (int, float, np.integer, np.floating)):
        value_float = float(value)
        _require(math.isfinite(value_float), f"{field} must be finite or explicitly missing")
        return value_float, True, raw_repr
    raise DiagnosticError(f"{field} must be numeric or explicitly missing; found {type(value).__name__}")


def _sequence_digest(sequence: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name, dtype in (("mz", "<f4"), ("intensity", "<f4"), ("mask", "?")):
        value = np.asarray(sequence[name])
        _require(value.ndim == 1 and value.size > 0, f"Invalid token vector {name}")
        if name == "mask":
            _require(value.dtype == np.bool_, "Token mask must be boolean")
        else:
            _require(np.isfinite(value).all(), f"Token vector {name} contains non-finite values")
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(np.ascontiguousarray(value, dtype=dtype).tobytes())
    return digest.hexdigest()


def _row_binding_digest(rows: Iterable[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        payload = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def _token_arrays_and_rows(raw: list[Any], split: str, exclusions: list[int]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    # Import lazily so synthetic CPU tests do not require matchms/numba startup.
    from SpecEmbedding.data.tokenizer import Tokenizer

    _require(split in ("train", "val"), "Only train and val are supported")
    _require(len(raw) == EXPECTED_COUNTS[split], f"Unexpected raw {split} count")
    excluded = set(exclusions)
    _require(not excluded if split == "train" else True, "Training split cannot have exclusions")
    tokenizer = Tokenizer(**TOKENIZER_CONFIG)
    effective_indices = [i for i in range(len(raw)) if i not in excluded]
    rows: list[dict[str, Any]] = []
    max_len = int(TOKENIZER_CONFIG["max_len"])
    mz = np.empty((len(effective_indices), max_len), dtype=np.float32)
    intensity = np.empty_like(mz)
    mask = np.empty((len(effective_indices), max_len), dtype=np.bool_)
    for output_index, raw_index in enumerate(effective_indices):
        spectrum = raw[raw_index]
        identifier = spectrum.get("identifier")
        identity = spectrum.get("identity_2d")
        smiles = spectrum.get("smiles")
        _require(all(isinstance(value, str) and value for value in (identifier, identity, smiles)),
                 f"Missing query identifier/identity/smiles at {split}:{raw_index}")
        precursor, precursor_known, precursor_repr = _finite_or_missing(spectrum.get("precursor_mz"), "precursor_mz")
        _require(precursor_known, f"Missing precursor_mz at {split}:{raw_index}")
        ce, ce_known, ce_repr = _finite_or_missing(spectrum.get("collision_energy"), "collision_energy")
        adduct = spectrum.get("adduct")
        _require(adduct is None or isinstance(adduct, str), f"Adduct must be string or missing at {split}:{raw_index}")
        sequence = tokenizer.tokenize(spectrum)
        _require(sequence["smiles"] == smiles, f"Tokenization changed target binding at {split}:{raw_index}")
        mz[output_index] = np.asarray(sequence["mz"], dtype=np.float32)
        intensity[output_index] = np.asarray(sequence["intensity"], dtype=np.float32)
        mask[output_index] = np.asarray(sequence["mask"], dtype=np.bool_)
        _require(mz[output_index].shape == (max_len,) and intensity[output_index].shape == (max_len,),
                 f"Unexpected token length at {split}:{raw_index}")
        rows.append({
            "query_index": output_index,
            "raw_query_index": raw_index,
            "identifier": identifier,
            "identity_2d": identity,
            "smiles": smiles,
            "adduct_raw": adduct,
            "collision_energy_raw": ce,
            "collision_energy_raw_repr": ce_repr,
            "collision_energy_known": ce_known,
            "precursor_mz": precursor,
            "precursor_mz_raw_repr": precursor_repr,
            "sequence_sha256": _sequence_digest(sequence),
        })
    return {"mz": mz, "intensity": intensity, "mask": mask}, rows


def _write_npy(path: Path, array: np.ndarray) -> dict[str, Any]:
    np.save(path, array, allow_pickle=False)
    return {"path": str(path.name), "sha256": _sha256_file(path), "shape": list(array.shape), "dtype": str(array.dtype)}


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    return {"path": str(path.name), "sha256": _sha256_file(path), "rows": len(rows), "order_sha256": _row_binding_digest(rows)}


def _load_rows(path: Path, expected_count: int) -> list[dict[str, Any]]:
    _require(path.is_file(), f"Missing metadata rows: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    _require(len(rows) == expected_count, f"Metadata row count mismatch in {path}")
    _require([row.get("query_index") for row in rows] == list(range(expected_count)),
             f"Metadata query order mismatch in {path}")
    _validate_metadata_rows(rows)
    return rows


def _validate_metadata_rows(rows: list[Mapping[str, Any]]) -> None:
    required = {
        "query_index", "raw_query_index", "identifier", "identity_2d", "smiles",
        "adduct_raw", "collision_energy_raw", "collision_energy_known", "precursor_mz",
        "sequence_sha256",
    }
    raw_indices: list[int] = []
    for index, row in enumerate(rows):
        _require(required <= set(row), f"Metadata row {index} is missing required fields")
        _require(row.get("query_index") == index and type(row.get("raw_query_index")) is int,
                 f"Metadata row {index} has invalid query indices")
        _require(all(isinstance(row.get(key), str) and row.get(key) for key in ("identifier", "identity_2d", "smiles")),
                 f"Metadata row {index} has invalid identity fields")
        _require(row.get("adduct_raw") is None or isinstance(row.get("adduct_raw"), str),
                 f"Metadata row {index} has invalid adduct")
        _require(type(row.get("collision_energy_known")) is bool,
                 f"Metadata row {index} has invalid CE mask")
        ce = row.get("collision_energy_raw")
        _require((row["collision_energy_known"] and isinstance(ce, (int, float)) and math.isfinite(float(ce)))
                 or (not row["collision_energy_known"] and ce is None),
                 f"Metadata row {index} has inconsistent CE value/mask")
        _require(isinstance(row.get("precursor_mz"), (int, float)) and math.isfinite(float(row["precursor_mz"])),
                 f"Metadata row {index} has invalid precursor_mz")
        _require(isinstance(row.get("sequence_sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", row["sequence_sha256"]),
                 f"Metadata row {index} has invalid token binding")
        raw_indices.append(row["raw_query_index"])
    _require(len(raw_indices) == len(set(raw_indices)), "Metadata contains duplicate raw query indices")


def prepare_inputs(*, data_dir: str | Path, output_dir: str | Path, runtime_root: str | Path) -> dict[str, Any]:
    """Prepare complete train/effective-val token arrays and bound metadata."""
    started = time.monotonic()
    data_dir = Path(data_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    runtime_root = Path(runtime_root).expanduser().resolve()
    _require(runtime_root.is_absolute(), "runtime_root must be absolute")
    runtime_receipt = _validate_runtime_contract(runtime_root, output_dir)
    _new_directory(output_dir)
    source_code_before = _source_code_hashes()
    manifest, dataset_manifest_sha = _read_non_test_dataset_manifest(data_dir)
    source_files = {
        split: {"path": str(data_dir / f"{split}.pkl"), "sha256": _hash_split_file(data_dir / f"{split}.pkl"),
                "records": EXPECTED_COUNTS[split]}
        for split in ("train", "val")
    }
    split_files: dict[str, Any] = {}
    try:
        for split in ("train", "val"):
            import pickle

            with (data_dir / f"{split}.pkl").open("rb") as handle:
                raw = pickle.load(handle)
            arrays, rows = _token_arrays_and_rows(raw, split, VAL_EXCLUSIONS if split == "val" else [])
            split_dir = output_dir / split
            split_dir.mkdir()
            file_records = {
                "mz": _write_npy(split_dir / "mz.npy", arrays["mz"]),
                "intensity": _write_npy(split_dir / "intensity.npy", arrays["intensity"]),
                "mask": _write_npy(split_dir / "mask.npy", arrays["mask"]),
                "rows": _write_rows(split_dir / "rows.jsonl", rows),
            }
            split_files[split] = {
                "source_records": EXPECTED_COUNTS[split],
                "excluded_query_indices": VAL_EXCLUSIONS if split == "val" else [],
                "queries": len(rows),
                "files": file_records,
                "row_order_sha256": file_records["rows"]["order_sha256"],
                "sequence_order_sha256": _row_binding_digest(
                    {"raw_query_index": row["raw_query_index"], "sequence_sha256": row["sequence_sha256"]}
                    for row in rows
                ),
            }
            del raw, arrays, rows
    except BaseException:
        raise
    post_manifest, post_manifest_sha = _read_non_test_dataset_manifest(data_dir)
    _require(post_manifest_sha == dataset_manifest_sha,
             "Dataset manifest changed during diagnostic preparation")
    for split in ("train", "val"):
        _require(_sha256_file(Path(source_files[split]["path"])) == source_files[split]["sha256"],
                 f"Source {split} changed during diagnostic preparation")
    source_code_after = _source_code_hashes()
    _require(source_code_after == source_code_before,
             "Diagnostic source code changed during diagnostic preparation")
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "state": "prepared",
        "diagnostic_scope": "fixed-spectrum representation diagnostic; no molecule retrieval and no test split",
        "runtime_root": str(runtime_root),
        "storage_contract": runtime_receipt,
        "data_dir": str(data_dir),
        "dataset_version": "1.5",
        "dataset_manifest_sha256": dataset_manifest_sha,
        "dataset_manifest_state": manifest.get("state"),
        "source_files": source_files,
        "split_counts": EXPECTED_COUNTS,
        "effective_counts": {"train": EXPECTED_COUNTS["train"], "val": EXPECTED_COUNTS["val"] - len(VAL_EXCLUSIONS)},
        "exclude_val_query_indices": VAL_EXCLUSIONS,
        "tokenizer_config": TOKENIZER_CONFIG,
        "source_code_sha256_before": source_code_before,
        "source_code_sha256": source_code_after,
        "splits": split_files,
        "test_used": False,
        "post_prepare_source_recheck": {
            "dataset_manifest_sha256": post_manifest_sha,
            "dataset_manifest_state": post_manifest.get("state"),
            "source_files_unchanged": True,
        },
        "timing": _stage_timing(started),
    }
    _write_json(output_dir / "prepare_manifest.json", receipt)
    return receipt


def _load_prepare_manifest(prepared_dir: Path, *, validate_source: bool = True) -> dict[str, Any]:
    manifest = _load_json(prepared_dir / "prepare_manifest.json")
    _require(manifest.get("schema_version") == SCHEMA_VERSION and manifest.get("state") == "prepared",
             "Invalid or incomplete diagnostic prepare manifest")
    _require(manifest.get("test_used") is False, "Diagnostic prepare manifest must exclude test")
    _require(manifest.get("split_counts") == EXPECTED_COUNTS and manifest.get("exclude_val_query_indices") == VAL_EXCLUSIONS,
             "Prepare split protocol mismatch")
    _require(manifest.get("tokenizer_config") == TOKENIZER_CONFIG, "Tokenizer configuration mismatch")
    _require(manifest.get("source_code_sha256_before") == manifest.get("source_code_sha256"),
             "Prepare source-code before/after binding is incomplete")
    _validate_source_code_hashes(manifest.get("source_code_sha256", {}))
    data_dir = Path(manifest["data_dir"])
    if validate_source:
        current_manifest, current_sha = _read_non_test_dataset_manifest(data_dir)
        del current_manifest
        _require(current_sha == manifest.get("dataset_manifest_sha256"), "Dataset manifest changed after preparation")
        for split in ("train", "val"):
            entry = manifest["source_files"][split]
            _require(_sha256_file(Path(entry["path"])) == entry["sha256"], f"Prepared source {split} changed")
    for split in ("train", "val"):
        info = manifest["splits"][split]
        split_dir = prepared_dir / split
        for name, record in info["files"].items():
            path = split_dir / Path(record["path"]).name
            _require(_sha256_file(path) == record["sha256"], f"Prepared token artifact changed: {path}")
        rows = _load_rows(split_dir / "rows.jsonl", info["queries"])
        _require(_row_binding_digest(rows) == info["row_order_sha256"], f"Prepared metadata order changed: {split}")
    return manifest


def _validate_model_dataset_binding(model_receipt: Mapping[str, Any], prepare_manifest: Mapping[str, Any]) -> None:
    binding = model_receipt.get("dataset_binding")
    _require(isinstance(binding, Mapping), "Model receipt lacks dataset/tokenizer provenance")
    _require(binding.get("dataset_manifest_sha256") == prepare_manifest.get("dataset_manifest_sha256"),
             "Model and prepared input use different dataset manifests")
    _require(binding.get("tokenizer_config") == prepare_manifest.get("tokenizer_config"),
             "Model and prepared input use different tokenizer configurations")
    binding_counts = binding.get("split_counts")
    prepare_counts = prepare_manifest.get("split_counts")
    _require(isinstance(binding_counts, Mapping) and isinstance(prepare_counts, Mapping)
             and {key: binding_counts.get(key) for key in ("train", "val")}
             == {key: prepare_counts.get(key) for key in ("train", "val")},
             "Model and prepared input use different train/val source counts")
    _require(binding.get("exclude_val_query_indices") == prepare_manifest.get("exclude_val_query_indices"),
             "Model and prepared input use different validation exclusions")


def _model_spec_config(config: Mapping[str, Any], *, legacy_snapshot: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve a complete config or an explicitly bound historical six-field selection."""
    _require(isinstance(config, Mapping), "Missing spectrum model configuration")
    core = {key: config.get(key) for key in EXPECTED_SPECTRUM_FIELDS}
    _require(core == EXPECTED_SPECTRUM_FIELDS, f"Spectrum model configuration mismatch: {core}")
    full_keys = LEGACY_SELECTION_SPECTRUM_KEYS | set(SPECTRUM_DEFAULTS)
    config_keys = set(config)
    if full_keys <= config_keys:
        _require(config_keys == full_keys, f"Unexpected spectrum model configuration keys: {sorted(config_keys)}")
        return {
            **core,
            "lambda_params": tuple(config["lambda_params"]),
            "dropout": float(config["dropout"]),
            "dropout_last_layer": bool(config["dropout_last_layer"]),
            "norm_first": bool(config["norm_first"]),
        }
    _require(config_keys == LEGACY_SELECTION_SPECTRUM_KEYS,
             "Incomplete spectrum model configuration; historical adapter is only allowed for the exact six-field schema")
    _require(legacy_snapshot is not None,
             "Historical six-field spectrum config requires a bound config_snapshot.model.spec_encoder")
    _require(dict(legacy_snapshot) == dict(config),
             "Historical six-field spectrum config is not bound to config_snapshot.model.spec_encoder")
    model_source = Path(__file__).resolve().parents[2] / "SpecEmbedding/models.py"
    return {
        **core,
        "lambda_params": tuple(SPECTRUM_DEFAULTS["lambda_params"]),
        "dropout": float(SPECTRUM_DEFAULTS["dropout"]),
        "dropout_last_layer": bool(SPECTRUM_DEFAULTS["dropout_last_layer"]),
        "norm_first": bool(SPECTRUM_DEFAULTS["norm_first"]),
        "_legacy_adapter": {
            "name": LEGACY_SELECTION_ADAPTER,
            "source": str(model_source),
            "source_sha256": _sha256_file(model_source),
            "defaults": {
                "lambda_params": list(SPECTRUM_DEFAULTS["lambda_params"]),
                "dropout": SPECTRUM_DEFAULTS["dropout"],
                "dropout_last_layer": SPECTRUM_DEFAULTS["dropout_last_layer"],
                "norm_first": SPECTRUM_DEFAULTS["norm_first"],
            },
        },
    }


def _build_siamese(config: Mapping[str, Any], *, legacy_snapshot: Mapping[str, Any] | None = None) -> nn.Module:
    from SpecEmbedding.models import SiameseModel

    resolved = _model_spec_config(config, legacy_snapshot=legacy_snapshot)
    resolved.pop("_legacy_adapter", None)
    return SiameseModel(**resolved)


def _tensor_state_digest(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode() + b"\n")
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def _preserve_rng_state():
    cpu_state = torch.get_rng_state()
    cuda_states = None
    # ``is_available`` may be true while no CUDA context has been created.
    # Calling get_rng_state_all in that state initializes every visible device,
    # which would make a CPU-only strict loader touch CUDA as a side effect.
    if torch.cuda.is_initialized():
        cuda_states = torch.cuda.get_rng_state_all()
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None and torch.cuda.is_initialized():
            torch.cuda.set_rng_state_all(cuda_states)


def _absolute_hash_map(mapping: Mapping[str, Any], *, base_dir: Path | None = None,
                       label: str) -> dict[str, str]:
    _require(isinstance(mapping, Mapping) and mapping, f"Missing {label} hash inventory")
    observed: dict[str, str] = {}
    for raw_path, expected in mapping.items():
        _require(isinstance(raw_path, str) and isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
                 f"Invalid {label} hash inventory entry")
        path = Path(raw_path)
        if not path.is_absolute():
            _require(base_dir is not None, f"Relative {label} path has no base directory")
            path = base_dir / path
        path = path.resolve()
        observed[str(path)] = _sha256_file(path)
        _require(observed[str(path)] == expected, f"{label} changed: {path}")
    return observed


def _require_hash_map_unchanged(mapping: Mapping[str, str], *, label: str) -> None:
    for raw_path, expected in mapping.items():
        path = Path(raw_path)
        _require(_sha256_file(path) == expected, f"{label} changed: {path}")


def _bundle_hash_inventory(receipt: Mapping[str, Any], directory: Path) -> dict[str, str]:
    raw = receipt.get("sha256")
    _require(isinstance(raw, Mapping), "Audited pretraining receipt lacks bundle file hashes")
    return _absolute_hash_map(raw, base_dir=directory, label="audited pretraining bundle")


def _load_pretrained50(pretraining_dir: Path) -> tuple[nn.Module, dict[str, Any], str]:
    pretraining_dir = pretraining_dir.resolve()
    complete = _load_json(pretraining_dir / "training_complete.json")
    inputs = complete.get("inputs")
    _require(isinstance(inputs, Mapping), "Pretraining bundle lacks audited input metadata")
    exclusions = inputs.get("exclude_val_query_indices")
    split_counts = inputs.get("split_counts")
    _require(isinstance(exclusions, list) and isinstance(split_counts, Mapping),
             "Pretraining bundle lacks audited split protocol")
    _require(type(split_counts.get("train")) is int and type(split_counts.get("val")) is int,
             "Pretraining split counts are missing or invalid")
    # This delegates source/artifact/runtime/checkpoint validation to the same
    # audited loader used by clean pretraining initialization.  In particular,
    # audit.json historically has no tensor_state_sha256 field; the loader
    # computes the digest from the verified state instead.
    from SpecEmbedding.utils.spectrum_pretraining import read_pretraining_bundle

    with _preserve_rng_state():
        state, audited = read_pretraining_bundle(
            pretraining_dir,
            spectrum_config=complete.get("spectrum_config"),
            tokenizer_config=inputs.get("tokenizer_config"),
            dataset_manifest_sha256=inputs.get("dataset_manifest_sha256"),
            dataset_outputs=inputs.get("input_outputs"),
            expected_counts={"train": split_counts.get("train"), "val": split_counts.get("val") - len(exclusions)},
            exclusions=exclusions,
            expected_settings=complete.get("settings"),
            expected_augmentation=inputs.get("augmentation"),
            require_formal=True,
        )
        model = _build_siamese(complete.get("spectrum_config"))
        model.load_state_dict(state, strict=True)
        loaded_digest = _tensor_state_digest(state)
        model_digest = _tensor_state_digest(model.state_dict())
    _require(loaded_digest == audited.get("tensor_state_sha256") == model_digest,
             "Pretraining tensor-state digest differs after strict load")
    bundle_files = _bundle_hash_inventory(audited, pretraining_dir)
    model_sha = bundle_files[str((pretraining_dir / "model.pth").resolve())]
    _require(audited.get("selected_epoch") == 50 and audited.get("settings", {}).get("epochs") == 50,
             "pretrained50 requires the audited 50-epoch bundle")
    receipt = {
        "kind": "pretrained50",
        "pretraining_directory": str(pretraining_dir),
        "training_complete_sha256": bundle_files[str((pretraining_dir / "training_complete.json").resolve())],
        "audit_sha256": bundle_files[str((pretraining_dir / "audit.json").resolve())],
        "model_sha256": model_sha,
        "tensor_state_sha256": model_digest,
        "audited_tensor_state_sha256": audited.get("tensor_state_sha256"),
        "selected_epoch": audited.get("selected_epoch"),
        "spectrum_config": audited.get("spectrum_config"),
        "bundle_file_sha256": bundle_files,
        "audited_bundle_receipt": audited,
        "dataset_binding": {
            "dataset_manifest_sha256": audited["inputs"]["dataset_manifest_sha256"],
            "tokenizer_config": audited["inputs"]["tokenizer_config"],
            "split_counts": audited["inputs"]["split_counts"],
            "exclude_val_query_indices": audited["inputs"]["exclude_val_query_indices"],
        },
    }
    _require_hash_map_unchanged(bundle_files, label="Pretraining bundle")
    return model, receipt, model_sha


def _validate_spectrum_initialization(selection: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    initialization = selection.get("spectrum_initialization")
    _require(isinstance(initialization, Mapping), "A complete downstream selection lacks spectrum initialization receipt")
    directory = Path(initialization.get("directory", "")).expanduser().resolve()
    _require(directory.is_dir(), f"Missing audited spectrum initialization directory: {directory}")
    complete = _load_json(directory / "training_complete.json")
    inputs = complete.get("inputs")
    split_counts = inputs.get("split_counts") if isinstance(inputs, Mapping) else None
    exclusions = inputs.get("exclude_val_query_indices") if isinstance(inputs, Mapping) else None
    _require(isinstance(inputs, Mapping) and isinstance(split_counts, Mapping) and isinstance(exclusions, list),
             "Spectrum initialization receipt lacks complete input binding")
    _require(type(split_counts.get("train")) is int and type(split_counts.get("val")) is int,
             "Spectrum initialization split counts are missing or invalid")
    from SpecEmbedding.utils.spectrum_pretraining import read_pretraining_bundle

    before = _absolute_hash_map(initialization.get("sha256", {}), base_dir=directory,
                                label="selection spectrum initialization")
    with _preserve_rng_state():
        _state, audited = read_pretraining_bundle(
            directory,
            spectrum_config=initialization.get("spectrum_config"),
            tokenizer_config=inputs.get("tokenizer_config"),
            dataset_manifest_sha256=inputs.get("dataset_manifest_sha256"),
            dataset_outputs=inputs.get("input_outputs"),
            expected_counts={"train": split_counts.get("train"), "val": split_counts.get("val") - len(exclusions)},
            exclusions=exclusions,
            expected_settings=inputs.get("settings", complete.get("settings")),
            expected_augmentation=inputs.get("augmentation"),
            require_formal=True,
        )
    _require(dict(initialization.get("sha256", {})) == {
        name: before[str((directory / name).resolve())] for name in initialization["sha256"]
    }, "Selection spectrum initialization file binding changed")
    for key in ("selected_epoch", "settings", "spectrum_config", "inputs", "formal_training", "tensor_state_sha256"):
        _require(initialization.get(key) == audited.get(key),
                 f"Selection spectrum initialization {key} differs from audited bundle")
    _require_hash_map_unchanged(before, label="Selection spectrum initialization")
    return dict(initialization), before


def _load_audit_inventory(audit_receipt_path: Path, checkpoint: Path) -> tuple[dict[str, Any], dict[str, str]]:
    audit_receipt_path = audit_receipt_path.resolve()
    receipt = _load_json(audit_receipt_path)
    _require(receipt.get("state") == "complete_validation_audit"
             and receipt.get("test_evaluated_by_this_audit") is False,
             "Candidate checkpoint requires state=complete_validation_audit with test evaluation disabled")
    run = receipt.get("run")
    _require(isinstance(run, str) and Path(run).expanduser().resolve() == checkpoint.parent.parent.resolve(),
             "Candidate audit receipt is bound to a different run")
    inventory = receipt.get("artifact_sha256")
    _require(isinstance(inventory, Mapping), "Candidate audit receipt lacks artifact_sha256 inventory")
    checkpoint_key = str(checkpoint.resolve())
    expected = inventory.get(checkpoint_key)
    _require(isinstance(expected, str),
             "Candidate checkpoint is absent from the completed audit artifact_sha256 inventory")
    hashes = _absolute_hash_map(inventory, label="candidate audit artifact")
    _require(hashes[checkpoint_key] == expected, "Candidate checkpoint audit hash mismatch")
    audit_hash = _sha256_file(audit_receipt_path)
    binding = {str(audit_receipt_path): audit_hash, **hashes}
    _require_hash_map_unchanged(binding, label="Candidate audit binding")
    return receipt, binding


def _load_downstream_checkpoint(checkpoint: Path, selection_path: Path | None = None,
                                audit_receipt: Path | None = None) -> tuple[nn.Module, dict[str, Any], str]:
    checkpoint = checkpoint.resolve()
    if selection_path is None:
        selection_path = checkpoint.parent / "alignment_selection.json"
    selection_path = selection_path.resolve()
    selection = _load_json(selection_path)
    _require(selection_path.parent == checkpoint.parent, "Checkpoint and alignment selection directories differ")
    selected_checkpoint = Path(selection.get("checkpoint", "")).expanduser().resolve()
    selected = checkpoint == selected_checkpoint
    selection_sha_before = _sha256_file(selection_path)
    checkpoint_sha_before = _sha256_file(checkpoint)
    model_config = selection.get("model_config", {}).get("spec_encoder")
    _require(isinstance(model_config, Mapping), "Alignment selection has no spectrum model config")
    initialization = None
    initialization_files: dict[str, str] = {}
    dataset_binding: dict[str, Any]
    if isinstance(selection.get("spectrum_initialization"), Mapping):
        initialization, initialization_files = _validate_spectrum_initialization(selection)
        full_config = initialization.get("spectrum_config")
        _require(isinstance(full_config, Mapping), "Spectrum initialization lacks complete spectrum config")
        _model_spec_config(full_config)
        _require(all(full_config.get(key) == model_config.get(key) for key in LEGACY_SELECTION_SPECTRUM_KEYS),
                 "Downstream model config does not match audited spectrum initialization core fields")
        model_config = full_config
        legacy_snapshot = None
        config_adapter = {"name": "audited_spectrum_initialization_config",
                          "provenance": "selection.spectrum_initialization"}
        dataset_binding = {
            "dataset_manifest_sha256": initialization["inputs"]["dataset_manifest_sha256"],
            "tokenizer_config": initialization["inputs"]["tokenizer_config"],
            "split_counts": initialization["inputs"]["split_counts"],
            "exclude_val_query_indices": initialization["inputs"]["exclude_val_query_indices"],
        }
    else:
        snapshot_model = selection.get("config_snapshot", {}).get("model", {})
        legacy_snapshot = snapshot_model.get("spec_encoder") if isinstance(snapshot_model, Mapping) else None
        resolved = _model_spec_config(model_config, legacy_snapshot=legacy_snapshot)
        config_adapter = resolved.get("_legacy_adapter", {"name": "complete_selection_spectrum_config"})
        fulltrain_audit = selection.get("fulltrain_audit")
        snapshot_data = selection.get("config_snapshot", {}).get("data", {})
        _require(isinstance(fulltrain_audit, Mapping) and isinstance(snapshot_data, Mapping),
                 "Historical downstream selection lacks fulltrain/data provenance")
        dataset_binding = {
            "dataset_manifest_sha256": fulltrain_audit.get("dataset_manifest_sha256"),
            "tokenizer_config": snapshot_data.get("tokenizer"),
            "split_counts": {
                "train": fulltrain_audit.get("expected_epoch_counts", {}).get("train"),
                "val": fulltrain_audit.get("expected_epoch_counts", {}).get("val") + len(selection.get("exclude_val_query_indices", [])),
            },
            "exclude_val_query_indices": selection.get("exclude_val_query_indices"),
        }
        _require(isinstance(dataset_binding["dataset_manifest_sha256"], str)
                 and isinstance(dataset_binding["tokenizer_config"], Mapping)
                 and type(dataset_binding["split_counts"]["train"]) is int
                 and type(dataset_binding["split_counts"]["val"]) is int
                 and isinstance(dataset_binding["exclude_val_query_indices"], list),
                 "Historical downstream selection has incomplete dataset provenance")
    audit_receipt_record = None
    audit_files: dict[str, str] = {}
    if not selected:
        _require(audit_receipt is not None,
                 "Non-selected checkpoint requires explicit completed audit receipt; same-directory is not a binding")
        audit_receipt_record, audit_files = _load_audit_inventory(Path(audit_receipt), checkpoint)
    checkpoint_sha = checkpoint_sha_before
    recorded_checkpoint = selection.get("checkpoint_sha256")
    if selected:
        _require(checkpoint_sha == recorded_checkpoint, "Selected checkpoint SHA mismatch")
    with _preserve_rng_state():
        model = _build_siamese(model_config, legacy_snapshot=legacy_snapshot)
        full_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        _require(isinstance(full_state, Mapping), "Downstream checkpoint is not a mapping")
        spec_state = _extract_spectrum_state(full_state)
        _require(len(spec_state) == 60 and set(spec_state) == set(model.state_dict()),
                 "Downstream checkpoint does not contain exactly the complete 60-tensor spectrum tower")
        _require(all(isinstance(value, torch.Tensor) for value in spec_state.values()),
                 "Downstream spectrum state contains non-tensor values")
        for key, value in spec_state.items():
            _require(tuple(value.shape) == tuple(model.state_dict()[key].shape)
                     and value.dtype == model.state_dict()[key].dtype,
                     f"Spectrum state shape/dtype mismatch: {key}")
        loaded_digest = _tensor_state_digest(spec_state)
        model.load_state_dict(spec_state, strict=True)
        model_digest = _tensor_state_digest(model.state_dict())
    _require(loaded_digest == model_digest, "Downstream spectrum state changed during strict load")
    _require(_sha256_file(checkpoint) == checkpoint_sha_before, "Downstream checkpoint changed while loading")
    _require(_sha256_file(selection_path) == selection_sha_before, "Alignment selection changed while loading")
    _require_hash_map_unchanged(initialization_files, label="Spectrum initialization")
    _require_hash_map_unchanged(audit_files, label="Candidate audit binding")
    config_source = config_adapter.get("source")
    config_source_sha = config_adapter.get("source_sha256")
    if config_source is not None:
        _require(isinstance(config_source_sha, str), "Config adapter source lacks a SHA binding")
        _require(_sha256_file(Path(config_source)) == config_source_sha,
                 "Config adapter source changed while loading")
    receipt = {
        "kind": "downstream",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "alignment_selection": str(selection_path),
        "alignment_selection_sha256": _sha256_file(selection_path),
        "selection_checkpoint": selection.get("checkpoint"),
        "selection_checkpoint_sha256": recorded_checkpoint,
        "model_config": model_config,
        "spectrum_tensor_count": len(spec_state),
        "model_state_sha256": model_digest,
        "config_adapter": config_adapter,
        "dataset_binding": dataset_binding,
        "binding_files": {
            str(selection_path): selection_sha_before,
            str(checkpoint): checkpoint_sha_before,
            **initialization_files,
            **audit_files,
            **({str(Path(config_source).resolve()): config_source_sha} if config_source is not None else {}),
        },
        "audit_receipt": audit_receipt_record,
    }
    return model, receipt, checkpoint_sha


def _extract_spectrum_state(full_state: Mapping[str, Any]) -> dict[str, Any]:
    _require(isinstance(full_state, Mapping), "Downstream checkpoint is not a mapping")
    prefix = "spec_encoder."
    spec_state = {key[len(prefix):]: value for key, value in full_state.items() if isinstance(key, str) and key.startswith(prefix)}
    _require(len(spec_state) == 60, "Downstream checkpoint does not contain exactly 60 spectrum tensors")
    _require(all(isinstance(value, torch.Tensor) for value in spec_state.values()),
             "Downstream spectrum state contains non-tensor values")
    return spec_state


def load_diagnostic_model(*, kind: str, checkpoint: str | Path | None = None,
                          pretraining_dir: str | Path | None = None,
                          selection: str | Path | None = None,
                          audit_receipt: str | Path | None = None) -> tuple[nn.Module, dict[str, Any], str]:
    """Strictly load one spectrum tower while preserving process RNG state."""
    if kind == "pretrained50":
        _require(pretraining_dir is not None, "pretraining_dir is required for pretrained50")
        return _load_pretrained50(Path(pretraining_dir).expanduser().resolve())
    if kind == "downstream":
        _require(checkpoint is not None, "checkpoint is required for downstream")
        return _load_downstream_checkpoint(Path(checkpoint).expanduser(),
                                           None if selection is None else Path(selection).expanduser(),
                                           None if audit_receipt is None else Path(audit_receipt).expanduser())
    raise DiagnosticError(f"Unknown model kind: {kind}")


def _validate_input_batch(mz: torch.Tensor, intensity: torch.Tensor, mask: torch.Tensor) -> None:
    _require(isinstance(mz, torch.Tensor) and isinstance(intensity, torch.Tensor) and isinstance(mask, torch.Tensor),
             "Spectrum inputs must be tensors")
    _require(mz.ndim == 2 and intensity.shape == mz.shape and mask.shape == mz.shape,
             "Spectrum inputs must be equally shaped [batch, sequence]")
    _require(mask.dtype == torch.bool and mz.is_floating_point() and intensity.is_floating_point(),
             "Spectrum inputs have invalid dtype")
    _require(mz.shape[0] > 0 and mz.shape[1] > 0, "Spectrum input batch cannot be empty")
    _require(bool(torch.isfinite(mz).all()) and bool(torch.isfinite(intensity).all()),
             "Spectrum input contains non-finite values")
    _require(bool((~mask).any(dim=1).all()), "Every spectrum requires at least one unmasked token")


def capture_spectrum_batch(model: nn.Module, mz: torch.Tensor, intensity: torch.Tensor,
                           mask: torch.Tensor, *, require_cuda: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture ``h`` before ``_decoder`` and the unchanged final ``z`` in one forward.

    The hook is removed in ``finally`` even if the forward or hook fails.  The model's
    parameter tensors, RNG states, and per-module training flags are restored.
    """
    _validate_input_batch(mz, intensity, mask)
    if require_cuda:
        _require(mz.device.type == "cuda", "Encoding requires an explicit CUDA device")
    decoder = getattr(model, "_decoder", None)
    _require(isinstance(decoder, nn.Module), "Diagnostic model must expose SiameseModel._decoder")
    module_training = {module: module.training for module in model.modules()}
    rng_cpu = torch.get_rng_state()
    # Do not turn a CPU diagnostic into CUDA initialization merely to snapshot
    # a device RNG.  A CUDA forward already has an initialized context.
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    captured: list[torch.Tensor] = []

    def before_decoder(_module: nn.Module, args: tuple[Any, ...]) -> None:
        _require(len(args) == 1 and isinstance(args[0], torch.Tensor),
                 "Unexpected _decoder input while capturing mean pool")
        captured.append(args[0].detach().cpu().clone())

    hook = decoder.register_forward_pre_hook(before_decoder)
    try:
        model.eval()
        with torch.inference_mode():
            output = model(mz, intensity, mask)
        _require(isinstance(output, torch.Tensor), "SiameseModel output must be a tensor")
        _require(len(captured) == 1 and captured[0].shape == output.shape,
                 "_decoder hook did not capture one mean-pooled vector per batch")
        h, z = captured[0], output.detach().cpu().clone()
        _require(bool(torch.isfinite(h).all()) and bool(torch.isfinite(z).all()),
                 "Non-finite h or z output")
        return h, z
    finally:
        hook.remove()
        for module, training in module_training.items():
            module.training = training
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None and torch.cuda.is_initialized():
            torch.cuda.set_rng_state_all(rng_cuda)


def _validate_prepared_arrays(prepared_dir: Path, manifest: Mapping[str, Any], split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    info = manifest["splits"][split]
    split_dir = prepared_dir / split
    rows = _load_rows(split_dir / "rows.jsonl", info["queries"])
    arrays = []
    for name, dtype in (("mz", np.float32), ("intensity", np.float32), ("mask", np.bool_)):
        path = split_dir / f"{name}.npy"
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        _require(array.shape == (info["queries"], TOKENIZER_CONFIG["max_len"]) and array.dtype == dtype,
                 f"Prepared {split} {name} shape/dtype mismatch")
        arrays.append(array)
    return arrays[0], arrays[1], arrays[2], rows


def _initialize_encode_device(model: nn.Module, target_device: torch.device) -> nn.Module:
    """Move the model before resetting CUDA peak-memory accounting.

    ``Module.to`` may create the CUDA context and allocator for a previously
    untouched device.  Resetting peak statistics before that move can therefore
    fail with ``Invalid device argument`` on a fresh process.
    """
    model = model.to(target_device)
    torch.cuda.reset_peak_memory_stats(target_device)
    return model


def encode_prepared(*, prepared_dir: str | Path, output_dir: str | Path, runtime_root: str | Path,
                    kind: str, checkpoint: str | Path | None = None,
                    pretraining_dir: str | Path | None = None,
                    selection: str | Path | None = None,
                    audit_receipt: str | Path | None = None,
                    device: str, batch_size: int = 128) -> dict[str, Any]:
    """Encode all prepared train/effective-val rows on one explicit CUDA device."""
    started = time.monotonic()
    prepared_dir = Path(prepared_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    runtime_root = Path(runtime_root).expanduser().resolve()
    _require(re.fullmatch(r"cuda:\d+", device) is not None, "encode requires an explicit device cuda:N")
    _require(torch.cuda.is_available(), "CUDA is unavailable for encode")
    _require(batch_size > 0, "batch_size must be positive")
    runtime_receipt = _validate_runtime_contract(runtime_root, output_dir)
    _new_directory(output_dir)
    prepare_manifest = _load_prepare_manifest(prepared_dir)
    model, model_receipt, checkpoint_sha = load_diagnostic_model(
        kind=kind, checkpoint=checkpoint, pretraining_dir=pretraining_dir, selection=selection,
        audit_receipt=audit_receipt,
    )
    _validate_model_dataset_binding(model_receipt, prepare_manifest)
    target_device = torch.device(device)
    model = _initialize_encode_device(model, target_device)
    model_state_before = _tensor_state_digest(model.state_dict())
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "state": "running",
        "diagnostic_scope": "fixed-spectrum representation diagnostic; no molecule retrieval and no test split",
        "runtime_root": str(runtime_root),
        "storage_contract": runtime_receipt,
        "device": device,
        "batch_size": int(batch_size),
        "prepared_dir": str(prepared_dir),
        "prepared_manifest_sha256": _sha256_file(prepared_dir / "prepare_manifest.json"),
        "model": model_receipt,
        "checkpoint_sha256": checkpoint_sha,
        "source_code_sha256": _source_code_hashes(),
        "test_used": False,
        "splits": {},
    }
    try:
        for split in ("train", "val"):
            mz, intensity, mask, rows = _validate_prepared_arrays(prepared_dir, prepare_manifest, split)
            count = len(rows)
            split_dir = output_dir / split
            split_dir.mkdir()
            h_out = np.lib.format.open_memmap(split_dir / "h.npy", mode="w+", dtype=np.float32,
                                              shape=(count, EXPECTED_SPECTRUM_FIELDS["dim_target"]))
            z_out = np.lib.format.open_memmap(split_dir / "z.npy", mode="w+", dtype=np.float32,
                                              shape=(count, EXPECTED_SPECTRUM_FIELDS["dim_target"]))
            zero_h = zero_z = 0
            for start in range(0, count, batch_size):
                end = min(start + batch_size, count)
                batch_mz = torch.from_numpy(np.array(mz[start:end], copy=True)).to(target_device)
                batch_intensity = torch.from_numpy(np.array(intensity[start:end], copy=True)).to(target_device)
                batch_mask = torch.from_numpy(np.array(mask[start:end], copy=True)).to(target_device)
                h, z = capture_spectrum_batch(model, batch_mz, batch_intensity, batch_mask, require_cuda=True)
                _require(h.shape[0] == end - start and z.shape == h.shape, "Encoded batch shape mismatch")
                h_np, z_np = h.numpy(), z.numpy()
                _require(np.isfinite(h_np).all() and np.isfinite(z_np).all(), "Non-finite encoded output")
                h_out[start:end] = h_np
                z_out[start:end] = z_np
                zero_h += int((np.linalg.norm(h_np, axis=1) == 0).sum())
                zero_z += int((np.linalg.norm(z_np, axis=1) == 0).sum())
            h_out.flush()
            z_out.flush()
            h_path, z_path = split_dir / "h.npy", split_dir / "z.npy"
            result["splits"][split] = {
                "queries": count,
                "raw_query_index_first": rows[0]["raw_query_index"] if rows else None,
                "raw_query_index_last": rows[-1]["raw_query_index"] if rows else None,
                "files": {
                    "h": {"path": "h.npy", "sha256": _sha256_file(h_path), "shape": [count, 512], "dtype": "float32"},
                    "z": {"path": "z.npy", "sha256": _sha256_file(z_path), "shape": [count, 512], "dtype": "float32"},
                },
                "finite": True,
                "zero_norm_rows": {"h": zero_h, "z": zero_z},
            }
            del mz, intensity, mask, rows, h_out, z_out
        model_state_after = _tensor_state_digest(model.state_dict())
        _require(model_state_after == model_state_before,
                 "Spectrum model state changed during diagnostic encoding")
        _load_prepare_manifest(prepared_dir)
        _require_hash_map_unchanged(model_receipt.get("binding_files", model_receipt.get("bundle_file_sha256", {})),
                                    label="Diagnostic model binding")
        _require(_sha256_file(prepared_dir / "prepare_manifest.json") == result["prepared_manifest_sha256"],
                 "Prepared manifest changed during diagnostic encoding")
        result["state"] = "complete"
        result["model_state_sha256_before"] = model_state_before
        result["model_state_sha256_after"] = model_state_after
        result["timing"] = _stage_timing(started, device=target_device)
        _write_json(output_dir / "encode_manifest.json", result)
    except BaseException:
        result["state"] = "failed_or_interrupted"
        result["timing"] = _stage_timing(started, device=target_device)
        _write_json(output_dir / "encode_manifest.json", result)
        raise
    return result


def _load_encode_manifest(encoded_dir: Path) -> dict[str, Any]:
    manifest = _load_json(encoded_dir / "encode_manifest.json")
    _require(manifest.get("schema_version") == SCHEMA_VERSION and manifest.get("state") == "complete",
             "Encoding output is incomplete")
    _require(manifest.get("test_used") is False, "Encoding output must exclude test")
    _validate_source_code_hashes(manifest.get("source_code_sha256", {}))
    model_receipt = manifest.get("model", {})
    if model_receipt.get("kind") == "pretrained50":
        _require_hash_map_unchanged(model_receipt.get("bundle_file_sha256", {}),
                                     label="Pretraining bundle")
    elif model_receipt.get("kind") == "downstream":
        _require_hash_map_unchanged(model_receipt.get("binding_files", {}),
                                     label="Downstream model binding")
    else:
        raise DiagnosticError("Unknown model receipt kind in encoding manifest")
    prepared_dir = Path(manifest["prepared_dir"])
    prepare_manifest = _load_prepare_manifest(prepared_dir)
    _require(_sha256_file(prepared_dir / "prepare_manifest.json") == manifest.get("prepared_manifest_sha256"),
             "Prepared input changed after encoding")
    for split in ("train", "val"):
        info = manifest["splits"][split]
        for name in ("h", "z"):
            record = info["files"][name]
            path = encoded_dir / split / Path(record["path"]).name
            _require(_sha256_file(path) == record["sha256"], f"Encoded representation changed: {path}")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            _require(array.shape == tuple(record["shape"]) and str(array.dtype) == record["dtype"],
                     f"Encoded representation shape/dtype changed: {path}")
    return {"encode": manifest, "prepare": prepare_manifest}


def _fixed_pairs(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    _validate_metadata_rows(rows)
    count = len(rows)
    positives = np.full(count, -1, dtype=np.int64)
    negatives = np.full(count, -1, dtype=np.int64)
    groups: dict[str, list[int]] = defaultdict(list)
    adduct_groups: dict[str | None, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["identity_2d"])].append(index)
        adduct_groups[row.get("adduct_raw")].append(index)
    for indices in groups.values():
        if len(indices) > 1:
            for position, index in enumerate(indices):
                positives[index] = indices[(position + 1) % len(indices)]

    # Each adduct is sorted once by precursor mass.  A mass group stores the
    # two lowest raw-query candidates from distinct identities.  If the query
    # identity is the first one, the second one is the best tie candidate.
    # Otherwise the first one is already valid.  A mass group containing only
    # the query identity is skipped by a precomputed contiguous run boundary;
    # therefore the nearest eligible lower/upper mass group is found in O(1)
    # after sorting, with no all-pairs scan.
    for indices in adduct_groups.values():
        ordered = sorted(indices, key=lambda index: (float(rows[index]["precursor_mz"]),
                                                       int(rows[index]["raw_query_index"])))
        mass_groups: list[dict[str, Any]] = []
        for index in ordered:
            precursor = float(rows[index]["precursor_mz"])
            if mass_groups and precursor == mass_groups[-1]["precursor"]:
                mass_groups[-1]["indices"].append(index)
            else:
                mass_groups.append({"precursor": precursor, "indices": [index]})

        for group in mass_groups:
            by_identity: dict[str, tuple[int, int]] = {}
            for index in sorted(group["indices"], key=lambda item: int(rows[item]["raw_query_index"])):
                identity = str(rows[index]["identity_2d"])
                by_identity.setdefault(identity, (int(rows[index]["raw_query_index"]), index))
            ranked = sorted((raw, index, identity) for identity, (raw, index) in by_identity.items())
            group["singleton_identity"] = ranked[0][2] if len(ranked) == 1 else None
            group["top_distinct"] = ranked[:2]

        run_start = [0] * len(mass_groups)
        for position, group in enumerate(mass_groups):
            identity = group["singleton_identity"]
            if position and identity is not None and identity == mass_groups[position - 1]["singleton_identity"]:
                run_start[position] = run_start[position - 1]
            else:
                run_start[position] = position
        run_end = [len(mass_groups) - 1] * len(mass_groups)
        for position in range(len(mass_groups) - 2, -1, -1):
            identity = mass_groups[position]["singleton_identity"]
            if identity is not None and identity == mass_groups[position + 1]["singleton_identity"]:
                run_end[position] = run_end[position + 1]
            else:
                run_end[position] = position

        def candidate_in_group(group: Mapping[str, Any], identity: str) -> int | None:
            ranked = group["top_distinct"]
            if not ranked:
                return None
            if ranked[0][2] != identity:
                return int(ranked[0][1])
            return int(ranked[1][1]) if len(ranked) > 1 else None

        for position, group in enumerate(mass_groups):
            own_indices = group["indices"]
            for index in own_indices:
                identity = str(rows[index]["identity_2d"])
                candidate = candidate_in_group(group, identity)
                if candidate is not None:
                    negatives[index] = candidate
                    continue
                candidates: list[int] = []
                left = position - 1
                if left >= 0 and mass_groups[left]["singleton_identity"] == identity:
                    left = run_start[left] - 1
                if left >= 0:
                    candidate = candidate_in_group(mass_groups[left], identity)
                    if candidate is not None:
                        candidates.append(candidate)
                right = position + 1
                if right < len(mass_groups) and mass_groups[right]["singleton_identity"] == identity:
                    right = run_end[right] + 1
                if right < len(mass_groups):
                    candidate = candidate_in_group(mass_groups[right], identity)
                    if candidate is not None:
                        candidates.append(candidate)
                if candidates:
                    current_mass = float(rows[index]["precursor_mz"])
                    negatives[index] = min(
                        candidates,
                        key=lambda candidate: (abs(float(rows[candidate]["precursor_mz"]) - current_mass),
                                               int(rows[candidate]["raw_query_index"])),
                    )
    return {
        "positive": positives,
        "negative": negatives,
        "singleton_queries": int(sum(len(indices) == 1 for indices in groups.values() for _ in indices)),
        "queries_without_positive": int((positives < 0).sum()),
        "queries_without_negative": int((negatives < 0).sum()),
        "same_split": True,
        "order_sha256": hashlib.sha256(positives.tobytes() + negatives.tobytes()).hexdigest(),
    }


def _safe_cosine(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    valid = np.isfinite(left_norm) & np.isfinite(right_norm) & (left_norm > 0) & (right_norm > 0)
    values = np.full(left.shape[0], np.nan, dtype=np.float64)
    if valid.any():
        values[valid] = np.sum(left[valid] * right[valid], axis=1) / (left_norm[valid] * right_norm[valid])
    return values, valid


def _matrix_stats(array: np.ndarray, indices: np.ndarray, *, chunk_size: int = 8192) -> dict[str, Any]:
    dimension = int(array.shape[1])
    count = int(len(indices))
    if count == 0:
        return {"queries": 0}
    total = np.zeros(dimension, dtype=np.float64)
    cross = np.zeros((dimension, dimension), dtype=np.float64)
    norm_values: list[np.ndarray] = []
    finite_count = zero_count = 0
    for start in range(0, count, chunk_size):
        chunk = np.asarray(array[indices[start:start + chunk_size]], dtype=np.float64)
        finite = np.isfinite(chunk).all(axis=1)
        finite_count += int(finite.sum())
        if finite.any():
            finite_chunk = chunk[finite]
            total += finite_chunk.sum(axis=0)
            cross += finite_chunk.T @ finite_chunk
            norms = np.linalg.norm(finite_chunk, axis=1)
            norm_values.append(norms)
            zero_count += int((norms == 0).sum())
    if finite_count == 0:
        return {"queries": count, "finite_rows": 0, "nonfinite_rows": count,
                "zero_norm_rows": 0, "mean_feature_variance": None, "effective_rank": None}
    mean = total / finite_count
    covariance = cross / finite_count - np.outer(mean, mean)
    covariance = (covariance + covariance.T) / 2
    eigenvalues = np.clip(np.linalg.eigvalsh(covariance), 0, None)
    positive = eigenvalues[eigenvalues > max(float(eigenvalues.max()) * 1e-8, 1e-12)] if eigenvalues.size else eigenvalues
    total_eigen = float(eigenvalues.sum())
    if total_eigen > 0:
        probabilities = eigenvalues[eigenvalues > 0] / total_eigen
        entropy_rank = float(np.exp(-(probabilities * np.log(probabilities)).sum()))
        participation_rank = float(total_eigen**2 / np.square(eigenvalues).sum())
        numerical_rank = int(len(positive))
    else:
        entropy_rank = participation_rank = 0.0
        numerical_rank = 0
    norms = np.concatenate(norm_values)
    diagonal = np.diag(covariance)
    return {
        "queries": count,
        "finite_rows": finite_count,
        "nonfinite_rows": count - finite_count,
        "zero_norm_rows": zero_count,
        "mean_norm": float(norms.mean()),
        "median_norm": float(np.median(norms)),
        "min_norm": float(norms.min()),
        "max_norm": float(norms.max()),
        "mean_feature_variance": float(diagonal.mean()),
        "median_feature_variance": float(np.median(diagonal)),
        "numerical_rank_threshold_1e-8": numerical_rank,
        "effective_rank_entropy": entropy_rank,
        "effective_rank_participation": participation_rank,
    }


def _margin_stats(array: np.ndarray, pairs: Mapping[str, Any], indices: np.ndarray) -> dict[str, Any]:
    positive = pairs["positive"]
    negative = pairs["negative"]
    candidate = indices[(positive[indices] >= 0) & (negative[indices] >= 0)]
    if len(candidate) == 0:
        return {
            "pairable_queries": 0,
            "finite_margin_queries": 0,
            "zero_norm_anchor": 0,
            "zero_norm_positive": 0,
            "zero_norm_negative": 0,
            "margin_mean": None,
            "margin_median": None,
        }
    anchor = np.asarray(array[candidate], dtype=np.float64)
    pos = np.asarray(array[positive[candidate]], dtype=np.float64)
    neg = np.asarray(array[negative[candidate]], dtype=np.float64)
    anchor_norm = np.linalg.norm(anchor, axis=1)
    pos_norm = np.linalg.norm(pos, axis=1)
    neg_norm = np.linalg.norm(neg, axis=1)
    zero_anchor = int((anchor_norm == 0).sum())
    zero_pos = int((pos_norm == 0).sum())
    zero_neg = int((neg_norm == 0).sum())
    pos_cos, pos_valid = _safe_cosine(anchor, pos)
    neg_cos, neg_valid = _safe_cosine(anchor, neg)
    valid = pos_valid & neg_valid & np.isfinite(pos_cos) & np.isfinite(neg_cos)
    margins = pos_cos[valid] - neg_cos[valid]
    return {
        "pairable_queries": int(len(candidate)),
        "finite_margin_queries": int(valid.sum()),
        "zero_norm_anchor": zero_anchor,
        "zero_norm_positive": zero_pos,
        "zero_norm_negative": zero_neg,
        "margin_mean": float(margins.mean()) if len(margins) else None,
        "margin_median": float(np.median(margins)) if len(margins) else None,
        "margin_min": float(margins.min()) if len(margins) else None,
        "margin_max": float(margins.max()) if len(margins) else None,
    }


def _group_key(row: Mapping[str, Any]) -> str:
    ce = "known" if row.get("collision_energy_known") else "missing"
    adduct = row.get("adduct_raw")
    return f"ce_{ce}|adduct_{adduct if adduct is not None else '<missing>'}"


def summarize_encoded(*, encoded_dir: str | Path, output_dir: str | Path,
                      runtime_root: str | Path) -> dict[str, Any]:
    """Compute CPU-only descriptive representation and fixed-pair summaries."""
    started = time.monotonic()
    encoded_dir = Path(encoded_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    runtime_root = Path(runtime_root).expanduser().resolve()
    runtime_receipt = _validate_runtime_contract(runtime_root, output_dir)
    _new_directory(output_dir)
    loaded = _load_encode_manifest(encoded_dir)
    encode_manifest, prepare_manifest = loaded["encode"], loaded["prepare"]
    prepare_root = Path(encode_manifest["prepared_dir"])
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "state": "running",
        "diagnostic_scope": "spectrum repeated-measurement representation diagnostic",
        "not_official_molecule_retrieval": True,
        "not_candidate_pool_evaluation": True,
        "runtime_root": str(runtime_root),
        "storage_contract": runtime_receipt,
        "encoded_dir": str(encoded_dir),
        "encode_manifest_sha256": _sha256_file(encoded_dir / "encode_manifest.json"),
        "model": encode_manifest["model"],
        "source_code_sha256": _source_code_hashes(),
        "test_used": False,
        "splits": {},
    }
    for split in ("train", "val"):
        info = prepare_manifest["splits"][split]
        rows = _load_rows(prepare_root / split / "rows.jsonl", info["queries"])
        h = np.load(encoded_dir / split / "h.npy", mmap_mode="r", allow_pickle=False)
        z = np.load(encoded_dir / split / "z.npy", mmap_mode="r", allow_pickle=False)
        pairs = _fixed_pairs(rows)
        all_indices = np.arange(len(rows), dtype=np.int64)
        group_indices: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            group_indices[_group_key(row)].append(index)
        groups: dict[str, Any] = {}
        for key in sorted(group_indices):
            indices = np.asarray(group_indices[key], dtype=np.int64)
            groups[key] = {
                "queries": int(len(indices)),
                "h": _matrix_stats(h, indices),
                "z": _matrix_stats(z, indices),
                "h_pair_margin": _margin_stats(h, pairs, indices),
                "z_pair_margin": _margin_stats(z, pairs, indices),
            }
        result["splits"][split] = {
            "queries": len(rows),
            "pairing": {
                "positive_rule": "next different raw query with the same 2D identity, cyclic in this split's original query order",
                "negative_rule": "same adduct, different 2D identity, nearest precursor_mz; ties use raw query order",
                "cross_split": False,
                "test_used": False,
                "positive_available": int((pairs["positive"] >= 0).sum()),
                "negative_available": int((pairs["negative"] >= 0).sum()),
                "pairable_queries": int(((pairs["positive"] >= 0) & (pairs["negative"] >= 0)).sum()),
                "singleton_queries": pairs["singleton_queries"],
                "queries_without_positive": pairs["queries_without_positive"],
                "queries_without_negative": pairs["queries_without_negative"],
                "order_sha256": pairs["order_sha256"],
            },
            "all_queries_in_representation_statistics": True,
            "h": _matrix_stats(h, all_indices),
            "z": _matrix_stats(z, all_indices),
            "h_pair_margin": _margin_stats(h, pairs, all_indices),
            "z_pair_margin": _margin_stats(z, pairs, all_indices),
            "groups": groups,
        }
    # Re-run the complete encode loader after statistics.  It re-hashes every
    # h/z array and revalidates the model binding, so a representation or
    # checkpoint mutation during the CPU summary cannot be hidden by an
    # unchanged encode_manifest.json alone.
    post_encode = _load_encode_manifest(encoded_dir)
    post_prepare = _load_prepare_manifest(prepare_root)
    _require(_sha256_file(prepare_root / "prepare_manifest.json") == encode_manifest["prepared_manifest_sha256"],
             "Prepared input changed during summary")
    _validate_source_code_hashes(encode_manifest.get("source_code_sha256", {}))
    _require(_sha256_file(encoded_dir / "encode_manifest.json") == result["encode_manifest_sha256"],
             "Encoding manifest changed during summary")
    _require(post_encode["encode"] == encode_manifest,
             "Encoding manifest contents changed during summary")
    _require(post_prepare["dataset_manifest_sha256"] == prepare_manifest["dataset_manifest_sha256"],
             "Prepared dataset provenance changed during summary")
    result["state"] = "complete"
    result["post_summary_source_recheck"] = {
        "prepare_manifest_unchanged": True,
        "source_code_unchanged": True,
        "encode_manifest_unchanged": True,
        "representation_files_unchanged": True,
        "model_binding_rechecked": True,
    }
    result["timing"] = _stage_timing(started)
    _write_json(output_dir / "summary.json", result)
    return result


__all__ = [
    "DiagnosticError",
    "EXPECTED_COUNTS",
    "VAL_EXCLUSIONS",
    "TOKENIZER_CONFIG",
    "capture_spectrum_batch",
    "encode_prepared",
    "load_diagnostic_model",
    "prepare_inputs",
    "summarize_encoded",
    "_fixed_pairs",
]
