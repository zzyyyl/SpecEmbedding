"""Verified inputs for the opt-in A22 model-score-pool alignment run.

The score-pool sampler is a training policy layered on top of the existing
natural candidate metadata.  This module binds that policy to the complete
candidate receipt, the MassSpecGym dataset manifest, and the independently
audited read-only molecule graph cache used by the refresh scorer.  It does
not construct model scores or score pools; those are produced by the refresh
callback at an epoch boundary.

The input receipt deliberately lives beside (and separately from) the legacy
``candidate_training_input.json`` receipt.  This keeps the old candidate
schema stable and makes an A22 run fail closed when its additional source
binding is absent or stale.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from SpecEmbedding.config import DEFAULT_CONFIG_PATH
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.molecule_graph_cache import graph_cache_provenance, load_graph_cache
from SpecEmbedding.utils.score_pool_training import ScorePoolTrainingIndex
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

SCORE_POOL_INPUT_SCHEMA_VERSION = 1
SCORE_POOL_INPUT_STATE = "verified_score_pool_alignment_inputs"
SCORE_SCALE_POLICY = "model_logit_scale"

# Keep these defaults in one place for callers that construct a fresh runtime
# configuration.  The canonical values are also recorded in params.yaml.
DEFAULT_SCORE_POOL_SETTINGS: dict[str, Any] = {
    "enabled": False,
    "warmup_end": 5,
    "refresh_period": 5,
    "negative_count": 16,
    "candidate_loss_weight": 2.0,
    "top_pool_size": 32,
    "hard_count": 8,
    "score_scale": SCORE_SCALE_POLICY,
    "spec_batch_size": 128,
    "mol_batch_size": 1024,
    "num_workers": 4,
    "require_forward_receipt": True,
}
_SCORE_POOL_SETTINGS_KEYS = frozenset(DEFAULT_SCORE_POOL_SETTINGS)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _positive_integer(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _sha256(value: Any, name: str) -> str:
    _require(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value),
        f"{name} must be a lowercase SHA-256 hexadecimal string",
    )
    return value


def _absolute_path(value: Any, name: str) -> Path:
    _require(isinstance(value, str) and value, f"{name} must be a nonempty path")
    path = Path(value).expanduser()
    _require(path.is_absolute(), f"{name} must be absolute")
    return path.resolve()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _tokenizer_binding(tokenizer_config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(tokenizer_config, Mapping) or set(tokenizer_config) != {"max_len", "show_progress_bar"}:
        raise ValueError("Score-pool input requires the pinned tokenizer configuration")
    max_len = tokenizer_config["max_len"]
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("Score-pool tokenizer max_len must be a positive integer")
    if not isinstance(tokenizer_config["show_progress_bar"], bool):
        raise ValueError("Score-pool tokenizer show_progress_bar must be boolean")
    implementation = Path(__file__).resolve().parents[1] / "data" / "tokenizer.py"
    return {
        "config": copy.deepcopy(dict(tokenizer_config)),
        "config_sha256": _canonical_sha256(dict(tokenizer_config)),
        "implementation": {"path": str(implementation), "sha256": sha256_file(implementation)},
    }


def _data_binding(data_path: Path, manifest_sha: str, tokenizer_config: Mapping[str, Any]) -> dict[str, Any]:
    """Bind the raw train payload and tokenizer used to make the in-memory sequences."""

    try:
        manifest = json.loads((data_path / "dataset_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Score-pool input requires a readable dataset manifest") from error
    outputs = manifest.get("outputs")
    if not isinstance(outputs, Mapping) or "train.pkl" not in outputs:
        raise ValueError("Score-pool dataset manifest has no complete train.pkl output")
    source_files: dict[str, dict[str, Any]] = {}
    # Keep every prepared output in the receipt.  The refresher rechecks these
    # files while the long refresh is running, so a changed raw source cannot
    # be hidden behind an unchanged manifest.
    for name, entry in outputs.items():
        if not isinstance(name, str) or not isinstance(entry, Mapping) or not isinstance(entry.get("sha256"), str):
            raise ValueError("Score-pool dataset output inventory is malformed")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Score-pool dataset output path escapes the prepared data root: {name}")
        path = (data_path / relative).resolve()
        digest = _sha256(entry["sha256"], f"dataset output {name} SHA")
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Score-pool dataset output changed or is missing: {path}")
        source_files[name] = {"path": str(path), "sha256": digest}
    for candidate in ("mass",):
        audit = manifest.get("candidate_audits", {}).get(candidate, {})
        if not isinstance(audit, Mapping):
            raise ValueError(f"Score-pool dataset candidate audit is missing: {candidate}")
        for kind in ("graph_rejections", "identity_retries"):
            item = audit.get(kind)
            if not isinstance(item, Mapping) or not isinstance(item.get("file"), str):
                raise ValueError(f"Score-pool dataset candidate audit is missing: {candidate}/{kind}")
            relative = Path(item["file"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Score-pool dataset audit path escapes the prepared data root: {item['file']}")
            path = (data_path / relative).resolve()
            digest = _sha256(item.get("sha256"), f"dataset audit {item['file']} SHA")
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"Score-pool dataset audit changed or is missing: {path}")
            source_files[item["file"]] = {"path": str(path), "sha256": digest}
    return {
        "path": str(data_path),
        "dataset_manifest_sha256": manifest_sha,
        "source_files": source_files,
        "tokenizer": _tokenizer_binding(tokenizer_config),
    }


def _data_binding_matches_runtime(
    recorded: Mapping[str, Any],
    runtime_path: Path,
    tokenizer_config: Mapping[str, Any],
) -> None:
    """Check an imported run copy against the immutable preparation receipt.

    The runner copies the prepared MassSpecGym tree into each run directory.
    The receipt intentionally retains the original source paths so refresh
    callbacks bind ``train.pkl`` and the tokenizer to their audited sources.
    Runtime loading therefore compares the complete relative-file inventory and
    manifest digest while allowing only the data-root prefix to differ.
    """

    manifest_sha = recorded.get("dataset_manifest_sha256")
    expected_runtime = _data_binding(runtime_path, manifest_sha, tokenizer_config)
    recorded_files = recorded.get("source_files")
    runtime_files = expected_runtime.get("source_files")
    if not isinstance(recorded_files, Mapping) or not isinstance(runtime_files, Mapping):
        raise ValueError("Score-pool data source inventory is incomplete")
    recorded_digests = {
        str(name): item.get("sha256") for name, item in recorded_files.items()
        if isinstance(item, Mapping)
    }
    runtime_digests = {
        str(name): item.get("sha256") for name, item in runtime_files.items()
        if isinstance(item, Mapping)
    }
    if recorded_digests != runtime_digests:
        raise ValueError("Imported score-pool data files differ from the prepared source inventory")
    if recorded.get("dataset_manifest_sha256") != expected_runtime.get("dataset_manifest_sha256"):
        raise ValueError("Imported score-pool dataset manifest differs from the prepared source")
    if recorded.get("tokenizer") != expected_runtime.get("tokenizer"):
        raise ValueError("Imported score-pool tokenizer binding differs from the prepared source")


def validate_score_pool_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and copy the explicit A22 model-score sampling preset.

    The exact key set is intentional.  A missing field is a configuration
    error instead of silently selecting an implementation default, while the
    disabled default remains harmless for legacy configurations that do not
    opt into A22.
    """

    if not isinstance(settings, Mapping) or set(settings) != _SCORE_POOL_SETTINGS_KEYS:
        raise ValueError(
            "Incomplete score-pool training configuration; expected exactly: "
            + ", ".join(sorted(_SCORE_POOL_SETTINGS_KEYS))
        )
    result = copy.deepcopy(dict(settings))
    if not isinstance(result["enabled"], bool):
        raise ValueError("score-pool training enabled must be boolean")
    for name in ("warmup_end", "refresh_period", "negative_count", "top_pool_size", "hard_count",
                 "spec_batch_size", "mol_batch_size"):
        _positive_integer(result[name], f"score-pool {name}", allow_zero=name == "warmup_end")
    if (result["hard_count"] > result["negative_count"]
            or result["hard_count"] > result["top_pool_size"] or result["top_pool_size"] > 255):
        raise ValueError("score-pool hard_count/top_pool_size exceed the natural identity budget")
    if result["negative_count"] != 16:
        raise ValueError("A22 score-pool negative_count is pinned to 16")
    if (isinstance(result["candidate_loss_weight"], bool)
            or not isinstance(result["candidate_loss_weight"], (int, float))
            or not np.isfinite(result["candidate_loss_weight"])
            or result["candidate_loss_weight"] != 2.0):
        raise ValueError("A22 score-pool candidate_loss_weight is pinned to 2.0")
    if result["score_scale"] != SCORE_SCALE_POLICY:
        raise ValueError(f"Unsupported score-pool score_scale: {result['score_scale']!r}")
    if not isinstance(result["num_workers"], int) or isinstance(result["num_workers"], bool) or result["num_workers"] < 0:
        raise ValueError("score-pool num_workers must be a non-negative integer")
    if not isinstance(result["require_forward_receipt"], bool):
        raise ValueError("score-pool require_forward_receipt must be boolean")
    return result


def _candidate_binding(candidate_receipt: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(candidate_receipt, Mapping):
        raise ValueError("Score-pool input requires the verified candidate receipt")
    required = {"settings", "provenance", "dataset_to_raw_query_sha256"}
    if not required <= set(candidate_receipt):
        raise ValueError("Score-pool input candidate receipt is incomplete")
    provenance = candidate_receipt["provenance"]
    if not isinstance(provenance, Mapping):
        raise ValueError("Score-pool candidate provenance must be a mapping")
    _sha256(provenance.get("sha256"), "candidate metadata SHA")
    _sha256(provenance.get("dataset_manifest_sha256"), "candidate dataset manifest SHA")
    _sha256(candidate_receipt["dataset_to_raw_query_sha256"], "candidate query-order SHA")
    return {
        "settings": copy.deepcopy(candidate_receipt["settings"]),
        "provenance": copy.deepcopy(dict(provenance)),
        "dataset_to_raw_query_sha256": candidate_receipt["dataset_to_raw_query_sha256"],
    }


def _candidate_order_sha256(index: TrainingCandidateIndex) -> str:
    metadata = index.metadata
    keys = np.asarray([metadata["target_identity_2d"][int(row)] for row in metadata["query_target_rows"]])
    order = np.argsort(keys, kind="stable").astype(np.int64)
    return hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest()


def _graph_cache_binding(graph_receipt: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(graph_receipt, Mapping):
        raise ValueError("Score-pool input requires a verified graph-cache receipt")
    required = {"directory", "manifest_sha256", "audit_sha256", "provenance", "files"}
    if not required <= set(graph_receipt):
        raise ValueError("Score-pool graph-cache receipt is incomplete")
    directory = _absolute_path(graph_receipt["directory"], "graph cache directory")
    _sha256(graph_receipt["manifest_sha256"], "graph cache manifest SHA")
    _sha256(graph_receipt["audit_sha256"], "graph cache audit SHA")
    provenance = graph_receipt["provenance"]
    if not isinstance(provenance, Mapping):
        raise ValueError("Score-pool graph-cache provenance must be a mapping")
    for name in ("index_sha256", "dataset_manifest_sha256", "graph_source_sha256", "molecule_order_sha256"):
        _sha256(provenance.get(name), f"graph cache provenance {name}")
    if provenance.get("graph_policy") != "rdkit_sanitized":
        raise ValueError("Score-pool graph cache must use rdkit_sanitized graphs")
    files = graph_receipt["files"]
    if not isinstance(files, Mapping) or not files:
        raise ValueError("Score-pool graph-cache file receipt is empty")
    for name, item in files.items():
        if not isinstance(item, Mapping) or not isinstance(item.get("filename"), str):
            raise ValueError(f"Invalid graph-cache file receipt for {name}")
        filename = Path(item["filename"])
        if filename.is_absolute() or ".." in filename.parts:
            raise ValueError(f"Graph-cache file path escapes its declared directory: {item['filename']}")
        _sha256(item.get("sha256"), f"graph cache file {name} SHA")
    return {
        "directory": str(directory),
        "manifest_sha256": graph_receipt["manifest_sha256"],
        "audit_sha256": graph_receipt["audit_sha256"],
        "provenance": copy.deepcopy(dict(provenance)),
        "files": copy.deepcopy(dict(files)),
    }


@dataclass(frozen=True)
class ScorePoolAlignmentInputs:
    """Verified A22 inputs passed to the epoch-boundary refresh callback."""

    training_candidates: ScorePoolTrainingIndex
    base_candidates: TrainingCandidateIndex
    receipt: Mapping[str, Any]
    settings: Mapping[str, Any]
    data_path: Path
    graph_cache_path: Path
    graph_cache_receipt: Mapping[str, Any]
    graph_cache: Any
    receipt_path: Path | None = None

    @property
    def index(self) -> ScorePoolTrainingIndex:
        """Short alias used by refresh implementations."""

        return self.training_candidates

    @property
    def metadata(self) -> Mapping[str, Any]:
        return self.training_candidates.metadata

    @property
    def provenance(self) -> Mapping[str, Any]:
        return self.receipt

    @property
    def source_files(self) -> dict[str, dict[str, str]]:
        return score_pool_source_inputs(self.receipt)


class _GraphMoleculeDataset(Dataset):
    """Complete candidate registry backed by the verified read-only graph cache."""

    def __init__(self, graph_cache: Any):
        self.graph_cache = graph_cache

    def __len__(self) -> int:
        return len(self.graph_cache)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"indices": int(index), "mol_graph": self.graph_cache[int(index)]}


def _molecule_score_collate(batch: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty molecule score batch")
    return {
        "indices": torch.tensor([item["indices"] for item in batch], dtype=torch.long),
        "mol_graph": Batch.from_data_list([item["mol_graph"] for item in batch]),
    }


class _SpectrumScoreDataset(Dataset):
    """Raw, unaugmented train spectra bound to candidate raw query order."""

    def __init__(self, train_dataset: Any, index: TrainingCandidateIndex):
        if not hasattr(train_dataset, "_spectrum_indices") or not hasattr(train_dataset, "_data"):
            raise ValueError("Score-pool refresh requires the complete alignment spectrum dataset")
        spectrum_indices = list(train_dataset._spectrum_indices)
        if len(spectrum_indices) != len(index):
            raise ValueError("Score-pool spectrum input does not cover every training query")
        metadata = index.metadata
        raw_indices = np.asarray(metadata.get("raw_query_indices"), dtype=np.int64)
        query_rows = np.asarray(metadata.get("query_target_rows"), dtype=np.int64)
        target_keys = metadata.get("target_identity_2d")
        target_smiles = metadata.get("target_smiles")
        if (not np.array_equal(raw_indices, np.arange(len(index), dtype=np.int64))
                or query_rows.shape != (len(index),) or target_keys is None or target_smiles is None):
            raise ValueError("Score-pool candidates do not expose complete raw query identity metadata")
        by_identity: dict[str, list[int]] = {}
        for raw, row in enumerate(query_rows):
            by_identity.setdefault(target_keys[int(row)], []).append(raw)
        locations: list[tuple[str, int] | None] = [None] * len(index)
        mapping: list[int] = []
        for key, offset in spectrum_indices:
            values = by_identity.get(key)
            if values is None or offset >= len(values):
                raise ValueError("Score-pool spectrum order differs from candidate target identities")
            raw = values[offset]
            sequence = train_dataset._data[key][offset]
            row = int(query_rows[raw])
            if sequence.get("smiles") != target_smiles[row]:
                raise ValueError("Score-pool tokenized spectrum SMILES differs from candidate target metadata")
            if locations[raw] is not None:
                raise ValueError("Score-pool spectrum order duplicates a raw query")
            locations[raw] = (key, offset)
            mapping.append(raw)
        if any(location is None for location in locations) or not np.array_equal(np.sort(mapping), raw_indices):
            raise ValueError("Score-pool spectrum order loses or duplicates raw queries")
        # The alignment dataset is grouped by identity.  The scorer must
        # explicitly reorder locations into the audited raw-query order before
        # it writes rows into the score matrix.
        ordered_locations = [location for location in locations if location is not None]
        self._data = train_dataset._data
        self._spectrum_indices = ordered_locations
        self.raw_query_indices = raw_indices.copy()
        self.query_target_rows = query_rows.copy()
        self.target_smiles = tuple(target_smiles[int(row)] for row in query_rows)
        self.target_identity_2d = tuple(target_keys[int(row)] for row in query_rows)

    def __len__(self) -> int:
        return len(self._spectrum_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        key, offset = self._spectrum_indices[int(index)]
        sequence = self._data[key][offset]
        raw_query = int(self.raw_query_indices[int(index)])
        return {
            "raw_query_index": raw_query,
            "query_target_row": int(self.query_target_rows[raw_query]),
            "smiles": self.target_smiles[raw_query],
            "identity_2d": self.target_identity_2d[raw_query],
            "spec_mz": torch.as_tensor(sequence["mz"], dtype=torch.float32),
            "spec_intensity": torch.as_tensor(sequence["intensity"], dtype=torch.float32),
            "spec_mask": torch.as_tensor(sequence["mask"], dtype=torch.bool),
        }


def _spectrum_score_collate(batch: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty spectrum score batch")
    return {
        "raw_query_index": torch.tensor([item["raw_query_index"] for item in batch], dtype=torch.long),
        "query_target_row": torch.tensor([item["query_target_row"] for item in batch], dtype=torch.long),
        "smiles": [item["smiles"] for item in batch],
        "identity_2d": [item["identity_2d"] for item in batch],
        "spec_mz": torch.stack([item["spec_mz"] for item in batch]),
        "spec_intensity": torch.stack([item["spec_intensity"] for item in batch]),
        "spec_mask": torch.stack([item["spec_mask"] for item in batch]),
    }


def build_score_pool_spectrum_dataset(train_dataset: Any, score_pool_inputs: ScorePoolAlignmentInputs) -> tuple[Dataset, Callable]:
    """Build the no-augmentation, query-bound spectrum input for refreshes."""

    if not isinstance(score_pool_inputs, ScorePoolAlignmentInputs):
        raise ValueError("Score-pool spectrum preparation requires verified inputs")
    dataset = _SpectrumScoreDataset(train_dataset, score_pool_inputs.base_candidates)
    return dataset, _spectrum_score_collate


def build_score_pool_refresher(
    score_pool_inputs: ScorePoolAlignmentInputs,
    *,
    spectrum_dataset: Dataset,
    config_path: str | Path | None = None,
    strict_cuda: bool = True,
):
    """Construct the concrete full-train scorer used by the trainer boundary."""

    if not isinstance(score_pool_inputs, ScorePoolAlignmentInputs):
        raise ValueError("Score-pool refresher requires verified A22 inputs")
    # Resolve the implementation module through its import metadata instead of
    # relying on the caller's working directory.
    import importlib

    from SpecEmbedding.utils.score_pool_refresh import FullTrainScorePoolRefresher

    refresh_module = importlib.import_module("SpecEmbedding.utils.score_pool_refresh")
    source_modules = (Path(__file__), Path(refresh_module.__file__).resolve())
    sampling_module = importlib.import_module("SpecEmbedding.utils.model_score_sampling")
    training_module = importlib.import_module("SpecEmbedding.utils.score_pool_training")
    trainer_module = importlib.import_module("SpecEmbedding.trainer.trainer_score_pool")
    graph_module = importlib.import_module("SpecEmbedding.data.graph_utils")
    cache_module = importlib.import_module("SpecEmbedding.utils.molecule_graph_cache")
    align_module = importlib.import_module("SpecEmbedding.models_align")
    spectrum_module = importlib.import_module("SpecEmbedding.models")
    source_modules += (
        Path(sampling_module.__file__).resolve(), Path(training_module.__file__).resolve(),
        Path(trainer_module.__file__).resolve(),
        Path(graph_module.__file__).resolve(), Path(cache_module.__file__).resolve(),
        Path(align_module.__file__).resolve(), Path(spectrum_module.__file__).resolve(),
    )
    source_files = {str(path.resolve()): sha256_file(path) for path in source_modules}
    input_files = score_pool_inputs.source_files
    if score_pool_inputs.receipt_path is not None:
        input_files = {
            **input_files,
            "score_pool_training_input": {
                "path": str(score_pool_inputs.receipt_path.resolve()),
                "sha256": sha256_file(score_pool_inputs.receipt_path),
            },
        }
    # ``source_files`` is the computation implementation contract.  Raw data,
    # graph-cache, tokenizer, and receipt files belong only to the separately
    # labelled ``input_files`` contract; duplicating them here made a refresh
    # receipt report the same large input inventory twice as source code.
    config_path = Path(config_path or os.environ.get("SPECEMBEDDING_CONFIG", DEFAULT_CONFIG_PATH)).expanduser().resolve()
    settings = dict(score_pool_inputs.settings)
    return FullTrainScorePoolRefresher(
        score_pool_inputs.base_candidates,
        _GraphMoleculeDataset(score_pool_inputs.graph_cache),
        spectrum_dataset,
        _molecule_score_collate,
        _spectrum_score_collate,
        metadata_sha256=score_pool_inputs.base_candidates.provenance["sha256"],
        source_files_sha256=source_files,
        input_files_sha256={item["path"]: item["sha256"] for item in input_files.values()},
        config_path=config_path,
        config_sha256=sha256_file(config_path),
        mol_batch_size=settings["mol_batch_size"],
        spec_batch_size=settings["spec_batch_size"],
        num_workers=settings["num_workers"],
        negative_count=score_pool_inputs.training_candidates.negative_count,
        top_pool_size=settings["top_pool_size"],
        hard_count=settings["hard_count"],
        strict_cuda=strict_cuda,
    )


def _expected_graph_receipt(index: TrainingCandidateIndex, graph_cache_path: Path) -> tuple[Any, dict[str, Any]]:
    metadata = index.metadata
    provenance = graph_cache_provenance(
        metadata["mol_smiles"],
        index_sha256=index.provenance["sha256"],
        dataset_manifest_sha256=index.provenance["dataset_manifest_sha256"],
    )
    graph_cache, receipt = load_graph_cache(metadata["mol_smiles"], graph_cache_path, provenance)
    return graph_cache, receipt


def build_score_pool_alignment_input(
    base_candidates: TrainingCandidateIndex,
    candidate_receipt: Mapping[str, Any],
    *,
    data_path: str | Path,
    graph_cache_path: str | Path,
    settings: Mapping[str, Any],
    tokenizer_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Construct a complete score-pool input receipt without writing files."""

    if not isinstance(base_candidates, TrainingCandidateIndex):
        raise ValueError("Score-pool input requires a verified TrainingCandidateIndex")
    settings = validate_score_pool_settings(settings)
    if not settings["enabled"]:
        raise ValueError("Score-pool input preparation requires explicit enabled configuration")
    candidate = _candidate_binding(candidate_receipt)
    if candidate["dataset_to_raw_query_sha256"] != _candidate_order_sha256(base_candidates):
        raise ValueError("Score-pool candidate query-order binding differs from the verified index")
    if (candidate["settings"].get("negative_count") != settings["negative_count"]
            or candidate["settings"].get("loss_weight") != settings["candidate_loss_weight"]):
        raise ValueError("Score-pool candidate budget or loss weight differs from the pinned A22 preset")
    if candidate["provenance"] != base_candidates.provenance:
        raise ValueError("Score-pool candidate receipt differs from the verified candidate index")
    data_path = _absolute_path(str(data_path), "score-pool data path")
    graph_cache_path = _absolute_path(str(graph_cache_path), "graph cache path")
    manifest = data_path / "dataset_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"MassSpecGym dataset manifest is missing: {manifest}")
    manifest_sha = sha256_file(manifest)
    if manifest_sha != base_candidates.provenance.get("dataset_manifest_sha256"):
        raise ValueError("Score-pool data manifest differs from candidate provenance")
    _, graph = _expected_graph_receipt(base_candidates, graph_cache_path)
    receipt = {
        "schema_version": SCORE_POOL_INPUT_SCHEMA_VERSION,
        "state": SCORE_POOL_INPUT_STATE,
        "settings": settings,
        "candidate_training": candidate,
        "data": _data_binding(data_path, manifest_sha, tokenizer_config),
        "graph_cache": graph,
        "queries": len(base_candidates),
        "candidate_strings": len(base_candidates.metadata["mol_smiles"]),
        "candidate_width": int(base_candidates.metadata["candidate_indices"].shape[1]),
        "forcing": False,
    }
    return receipt


def _validate_receipt_structure(receipt: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(receipt, Mapping):
        raise ValueError("Score-pool input receipt must be a mapping")
    if receipt.get("schema_version") != SCORE_POOL_INPUT_SCHEMA_VERSION or receipt.get("state") != SCORE_POOL_INPUT_STATE:
        raise ValueError("Unsupported or incomplete score-pool input receipt")
    expected_settings = validate_score_pool_settings(settings)
    if receipt.get("settings") != expected_settings:
        raise ValueError("Score-pool input settings differ from the pinned runtime configuration")
    if receipt.get("forcing") is not False:
        raise ValueError("Score-pool training forbids forced positives")
    return dict(receipt)


def read_score_pool_alignment_input(
    path: str | Path,
    base_candidates: TrainingCandidateIndex,
    candidate_receipt: Mapping[str, Any],
    *,
    data_path: str | Path,
    candidate_settings: Mapping[str, Any],
    settings: Mapping[str, Any],
    tokenizer_config: Mapping[str, Any],
) -> tuple[ScorePoolAlignmentInputs, dict[str, str]]:
    """Read and fully recheck one score-pool input receipt.

    ``candidate_settings`` is kept separate from the score-pool preset because
    the legacy candidate receipt owns the negative budget and graph cache size.
    The score-pool adapter must use exactly that already-audited budget.
    """

    from SpecEmbedding.utils.candidate_training import validate_candidate_settings

    if not isinstance(base_candidates, TrainingCandidateIndex):
        raise ValueError("Score-pool input requires a verified TrainingCandidateIndex")
    if not isinstance(candidate_receipt, Mapping) or not isinstance(candidate_settings, Mapping):
        raise ValueError("Score-pool input requires the verified candidate receipt and settings")
    validate_candidate_settings(dict(candidate_settings))
    if "sampling" in candidate_settings or "partition_correction" in candidate_settings:
        raise ValueError("Score-pool training cannot combine structural or partition candidate sampling")
    if candidate_receipt.get("settings") != dict(candidate_settings):
        raise ValueError("Candidate receipt settings differ from the score-pool training binding")
    score_settings = validate_score_pool_settings(settings)
    if not score_settings["enabled"]:
        raise ValueError("Score-pool input was supplied while score-pool training is disabled")
    if (score_settings["negative_count"] != candidate_settings["negative_count"]
            or score_settings["candidate_loss_weight"] != candidate_settings["loss_weight"]):
        raise ValueError("Score-pool candidate budget or loss weight differs from the pinned A22 preset")
    path = _absolute_path(str(path), "score-pool input receipt")
    before = sha256_file(path)
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read score-pool input receipt: {path}") from error
    receipt = _validate_receipt_structure(receipt, score_settings)
    candidate = _candidate_binding(candidate_receipt)
    if candidate["dataset_to_raw_query_sha256"] != _candidate_order_sha256(base_candidates):
        raise ValueError("Score-pool candidate query-order binding differs from the verified index")
    if receipt.get("candidate_training") != candidate:
        raise ValueError("Score-pool input is bound to a different candidate training receipt")
    data = receipt.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("Score-pool input data binding is missing")
    data_path = _absolute_path(str(data_path), "score-pool data path")
    recorded_data_path = _absolute_path(data.get("path"), "score-pool prepared data path")
    manifest_sha = sha256_file(data_path / "dataset_manifest.json")
    if data.get("dataset_manifest_sha256") != manifest_sha or manifest_sha != base_candidates.provenance.get("dataset_manifest_sha256"):
        raise ValueError("Score-pool input dataset manifest changed or differs from candidates")
    # Revalidate both the original prepared source paths and the imported
    # per-run copy.  Only the data-root prefix may differ between them.
    expected_data = _data_binding(recorded_data_path, manifest_sha, tokenizer_config)
    if dict(data) != expected_data:
        raise ValueError("Score-pool raw train/tokenizer source binding changed")
    _data_binding_matches_runtime(data, data_path, tokenizer_config)
    if receipt.get("queries") != len(base_candidates) or receipt.get("candidate_strings") != len(base_candidates.metadata["mol_smiles"]):
        raise ValueError("Score-pool input query or molecule count differs from candidates")
    if receipt.get("candidate_width") != int(base_candidates.metadata["candidate_indices"].shape[1]):
        raise ValueError("Score-pool input candidate width differs from candidates")
    graph_binding = _graph_cache_binding(receipt.get("graph_cache"))
    if graph_binding["provenance"]["index_sha256"] != base_candidates.provenance.get("sha256"):
        raise ValueError("Score-pool graph cache is bound to a different candidate metadata source")
    if graph_binding["provenance"]["dataset_manifest_sha256"] != manifest_sha:
        raise ValueError("Score-pool graph cache is bound to a different dataset manifest")
    graph_cache_path = Path(graph_binding["directory"])
    graph_cache, observed_graph = _expected_graph_receipt(base_candidates, graph_cache_path)
    if observed_graph != graph_binding:
        raise ValueError("Score-pool graph-cache receipt changed during loading")
    if sha256_file(path) != before:
        raise ValueError("Score-pool input receipt changed during loading")
    adapter = ScorePoolTrainingIndex(
        base_candidates,
        warmup_end=score_settings["warmup_end"],
        refresh_period=score_settings["refresh_period"],
        negative_count=score_settings["negative_count"],
        top_pool_size=score_settings["top_pool_size"],
        hard_count=score_settings["hard_count"],
    )
    return ScorePoolAlignmentInputs(
        training_candidates=adapter,
        base_candidates=base_candidates,
        receipt=receipt,
        settings=score_settings,
        data_path=data_path,
        graph_cache_path=graph_cache_path,
        graph_cache_receipt=graph_binding,
        graph_cache=graph_cache,
        receipt_path=path,
    ), {"path": str(path), "sha256": before}


def score_pool_source_inputs(receipt: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Return every fixed source file needed for a manifest binding."""

    if not isinstance(receipt, Mapping):
        raise ValueError("Score-pool receipt must be a mapping")
    candidate = receipt.get("candidate_training")
    result = {}
    if isinstance(candidate, Mapping):
        # Reconstruct the source subset used by the legacy candidate receipt.
        provenance = candidate.get("provenance", {})
        metadata_path = provenance.get("path")
        if isinstance(metadata_path, str):
            metadata = Path(metadata_path).expanduser().resolve()
            result["training_candidates"] = {"path": str(metadata), "sha256": _sha256(provenance.get("sha256"), "candidate metadata SHA")}
            for key, name in (("receipt_sha256", "training_candidate_preparation"),
                              ("verification_sha256", "training_candidate_verification")):
                result[name] = {"path": str(metadata.parent / ("receipt.json" if key == "receipt_sha256" else "verification.json")),
                                "sha256": _sha256(provenance.get(key), f"candidate {key}")}
    data = receipt.get("data", {})
    if isinstance(data, Mapping) and isinstance(data.get("path"), str):
        result["score_pool_dataset_manifest"] = {
            "path": str(Path(data["path"]).expanduser().resolve() / "dataset_manifest.json"),
            "sha256": _sha256(data.get("dataset_manifest_sha256"), "score-pool dataset manifest SHA"),
        }
        source_files = data.get("source_files", {})
        if not isinstance(source_files, Mapping) or "train.pkl" not in source_files:
            raise ValueError("Score-pool receipt lacks the original train.pkl source binding")
        for name, item in source_files.items():
            if not isinstance(name, str) or not isinstance(item, Mapping):
                raise ValueError("Score-pool raw source file binding is malformed")
            result[f"score_pool_source_{name}"] = {
                "path": str(_absolute_path(item.get("path"), f"score-pool source {name}")),
                "sha256": _sha256(item.get("sha256"), f"score-pool source {name} SHA"),
            }
        tokenizer = data.get("tokenizer")
        if not isinstance(tokenizer, Mapping):
            raise ValueError("Score-pool receipt lacks tokenizer source binding")
        implementation = tokenizer.get("implementation")
        if not isinstance(implementation, Mapping):
            raise ValueError("Score-pool receipt lacks tokenizer implementation binding")
        result["score_pool_tokenizer"] = {
            "path": str(_absolute_path(implementation.get("path"), "tokenizer implementation")),
            "sha256": _sha256(implementation.get("sha256"), "tokenizer implementation SHA"),
        }
    graph = receipt.get("graph_cache", {})
    if isinstance(graph, Mapping) and isinstance(graph.get("directory"), str):
        directory = Path(graph["directory"]).expanduser().resolve()
        result["score_pool_graph_manifest"] = {"path": str(directory / "manifest.json"), "sha256": _sha256(graph.get("manifest_sha256"), "graph manifest SHA")}
        result["score_pool_graph_audit"] = {"path": str(directory / "audit.json"), "sha256": _sha256(graph.get("audit_sha256"), "graph audit SHA")}
        for name, item in graph.get("files", {}).items():
            result[f"score_pool_graph_{name}"] = {"path": str(directory / item["filename"]), "sha256": _sha256(item.get("sha256"), f"graph file {name} SHA")}
    return result


__all__ = [
    "DEFAULT_SCORE_POOL_SETTINGS",
    "SCORE_POOL_INPUT_SCHEMA_VERSION",
    "SCORE_POOL_INPUT_STATE",
    "ScorePoolAlignmentInputs",
    "build_score_pool_alignment_input",
    "build_score_pool_refresher",
    "build_score_pool_spectrum_dataset",
    "read_score_pool_alignment_input",
    "score_pool_source_inputs",
    "validate_score_pool_settings",
]
