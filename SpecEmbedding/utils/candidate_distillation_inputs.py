"""Strict CPU input binding for A31/A32 candidate distillation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from SpecEmbedding.trainer.trainer_candidates import CandidateDistillation
from SpecEmbedding.utils.candidate_distillation import (
    TeacherMatrixBinding,
    TeacherScoreLookup,
    tensor_sha256,
)
from SpecEmbedding.utils.fulltrain import sha256_file


def _digest(value: Any, name: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _file_binding(value: Any, name: str) -> tuple[Path, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a file binding")
    path_value = value.get("path")
    if not isinstance(path_value, str) or not Path(path_value).is_absolute():
        raise ValueError(f"{name}.path must be absolute")
    digest = _digest(value.get("sha256"), f"{name}.sha256")
    path = Path(path_value).resolve()
    if not path.is_file():
        raise ValueError(f"{name} does not exist: {path}")
    if sha256_file(path) != digest:
        raise ValueError(f"{name} changed: {path}")
    return path, digest


def _selection_binding(entry: dict[str, Any], checkpoint: Path, checkpoint_sha: str, name: str) -> None:
    selection_path, selection_sha = _file_binding(entry.get("selection"), f"{name}.selection")
    expected_selection_sha = _digest(entry.get("expected_selection_sha256"), f"{name}.expected_selection_sha256")
    if selection_sha != expected_selection_sha:
        raise ValueError(f"{name} selection SHA-256 differs from its expected binding")
    try:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read {name} selection receipt") from error
    selected = selection.get("checkpoint") if isinstance(selection, dict) else None
    if not isinstance(selected, str) or not selected.strip():
        raise ValueError(f"{name} selection receipt lacks checkpoint")
    selected_path = Path(selected).expanduser()
    if not selected_path.is_absolute():
        selected_path = selection_path.parent / selected_path
    if selected_path.resolve() != checkpoint or selection.get("checkpoint_sha256") != checkpoint_sha:
        raise ValueError(f"{name} selection does not bind its expected checkpoint")


def _load_matrix(entry: dict[str, Any], binding: TeacherMatrixBinding, name: str) -> torch.Tensor:
    matrix_record = entry.get("matrix")
    if not isinstance(matrix_record, dict) or set(matrix_record) != {"path", "sha256", "format"}:
        raise ValueError(f"{name}.matrix is incomplete")
    matrix_path, matrix_sha = _file_binding(matrix_record, f"{name}.matrix")
    if binding.matrix_file_sha256 != matrix_sha:
        raise ValueError(f"{name} matrix file SHA-256 differs from its binding")
    if binding.matrix_path is None or Path(binding.matrix_path).expanduser().resolve() != matrix_path:
        raise ValueError(f"{name} binding matrix path mismatch")
    matrix_format = matrix_record["format"]
    if matrix_format == "npy":
        try:
            array = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read {name} NumPy teacher matrix") from error
    elif matrix_format == "raw_float32_le":
        try:
            array = np.memmap(matrix_path, mode="r", dtype="<f4", shape=binding.shape)
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read {name} raw teacher matrix") from error
    else:
        raise ValueError(f"{name} matrix format must be npy or raw_float32_le")
    if (not isinstance(array, np.ndarray) or array.shape != binding.shape
            or array.dtype != np.dtype("float32")):
        raise ValueError(f"{name} teacher matrix shape/dtype differs from its binding")
    scores = torch.from_numpy(np.asarray(array))
    if tensor_sha256(scores) != binding.matrix_sha256:
        raise ValueError(f"{name} teacher matrix logical SHA-256 mismatch")
    return scores


def _load_teacher(name: str, entry: Any, *, raw: torch.Tensor, target_rows: torch.Tensor,
                  candidates: torch.Tensor, sources: torch.Tensor, mask: torch.Tensor,
                  query_binding: torch.Tensor, expected_metadata_sha: str) -> tuple[TeacherScoreLookup, dict[str, Any]]:
    if not isinstance(entry, dict):
        raise ValueError(f"{name} teacher manifest entry is incomplete")
    required = {
        "binding", "matrix", "checkpoint", "selection", "measurement",
        "expected_checkpoint_sha256", "expected_selection_sha256", "expected_source_commit",
    }
    if not required.issubset(entry) or set(entry) - required:
        raise ValueError(f"{name} teacher manifest entry has incomplete or unknown fields")
    binding = TeacherMatrixBinding.from_mapping(entry["binding"])
    expected_checkpoint_sha = _digest(entry["expected_checkpoint_sha256"], f"{name}.expected_checkpoint_sha256")
    if binding.checkpoint_sha256 != expected_checkpoint_sha:
        raise ValueError(f"{name} checkpoint SHA-256 differs from its expected binding")
    source_commit = entry["expected_source_commit"]
    if not isinstance(source_commit, str) or not source_commit.strip() or binding.source_commit != source_commit:
        raise ValueError(f"{name} source commit differs from its expected binding")
    checkpoint_path, checkpoint_sha = _file_binding(entry["checkpoint"], f"{name}.checkpoint")
    if checkpoint_sha != expected_checkpoint_sha:
        raise ValueError(f"{name} checkpoint file differs from its expected SHA-256")
    _selection_binding(entry, checkpoint_path, checkpoint_sha, name)
    measurement_path, measurement_sha = _file_binding(entry["measurement"], f"{name}.measurement")
    scores = _load_matrix(entry, binding, name)
    lookup = TeacherScoreLookup(
        scores=scores,
        raw_query_indices=raw,
        candidate_indices=candidates,
        source_positions=sources,
        candidate_mask=mask,
        binding=binding,
        query_target_rows=target_rows,
        query_binding=query_binding,
        expected_candidate_metadata_sha256=expected_metadata_sha,
        expected_checkpoint_sha256=expected_checkpoint_sha,
        expected_source_commit=source_commit,
        expected_matrix_file_sha256=sha256_file(Path(entry["matrix"]["path"]).resolve()),
    )
    return lookup, {
        "checkpoint": {"path": str(checkpoint_path), "sha256": checkpoint_sha},
        "selection": {"path": str(Path(entry["selection"]["path"]).resolve()),
                      "sha256": _digest(entry["selection"]["sha256"], f"{name}.selection.sha256")},
        "measurement": {"path": str(measurement_path), "sha256": measurement_sha},
        "source_commit": source_commit,
        "expected_checkpoint_sha256": expected_checkpoint_sha,
    }


def read_candidate_distillation_manifest(
    path: str | Path,
    training_candidates,
    *,
    expected_manifest_sha256: str | None = None,
) -> CandidateDistillation:
    """Read and verify the two teacher matrices against candidate metadata."""

    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise ValueError(f"Candidate-distillation manifest does not exist: {manifest_path}")
    if expected_manifest_sha256 is not None:
        expected_manifest_sha256 = _digest(
            expected_manifest_sha256, "candidate_distillation.manifest_sha256"
        )
        observed_manifest_sha256 = sha256_file(manifest_path)
        if observed_manifest_sha256 != expected_manifest_sha256:
            raise ValueError(
                "Candidate-distillation manifest SHA-256 mismatch before loading: "
                f"expected {expected_manifest_sha256}, observed {observed_manifest_sha256}"
            )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read candidate-distillation manifest: {manifest_path}") from error
    if not isinstance(manifest, dict) or manifest.get("state") != "complete_candidate_distillation_manifest":
        raise ValueError("Candidate-distillation manifest is incomplete")
    required = {"state", "candidate_metadata_sha256", "provenance", "teacher_a12", "teacher_a22"}
    if not required.issubset(manifest) or set(manifest) - required:
        raise ValueError("Candidate-distillation manifest has incomplete or unknown fields")
    metadata = getattr(training_candidates, "metadata", None)
    provenance = getattr(training_candidates, "provenance", None)
    if not isinstance(metadata, dict) or not isinstance(provenance, dict):
        raise ValueError("Candidate-distillation requires verified candidate metadata")
    expected_metadata_sha = provenance.get("sha256")
    if not isinstance(expected_metadata_sha, str) or len(expected_metadata_sha) != 64:
        raise ValueError("Verified candidate metadata has no SHA-256 binding")
    if manifest["candidate_metadata_sha256"] != expected_metadata_sha:
        raise ValueError("Candidate-distillation metadata differs from training candidates")
    manifest_provenance = manifest["provenance"]
    required_provenance = {
        "candidate_metadata_sha256", "dataset_manifest_sha256", "graph_manifest_sha256",
        "query_binding_sha256", "source_positions_sha256",
    }
    if not isinstance(manifest_provenance, dict) or not required_provenance.issubset(manifest_provenance):
        raise ValueError("Candidate-distillation provenance is incomplete")
    if manifest_provenance["candidate_metadata_sha256"] != expected_metadata_sha:
        raise ValueError("Candidate-distillation provenance has the wrong candidate metadata")
    for name in required_provenance:
        _digest(manifest_provenance[name], f"candidate_distillation.provenance.{name}")
    if provenance.get("dataset_manifest_sha256") is not None and (
            provenance["dataset_manifest_sha256"] != manifest_provenance["dataset_manifest_sha256"]):
        raise ValueError("Candidate-distillation dataset manifest differs from candidate metadata")

    required_metadata = {"raw_query_indices", "query_target_rows", "candidate_indices", "source_positions"}
    if not required_metadata.issubset(metadata):
        raise ValueError("Candidate metadata lacks the complete raw/source mapping")
    raw = torch.as_tensor(np.asarray(metadata["raw_query_indices"], dtype=np.int64), dtype=torch.long)
    target_rows = torch.as_tensor(np.asarray(metadata["query_target_rows"], dtype=np.int64), dtype=torch.long)
    candidates = torch.as_tensor(np.asarray(metadata["candidate_indices"], dtype=np.int64), dtype=torch.long)
    sources = torch.as_tensor(np.asarray(metadata["source_positions"], dtype=np.int64), dtype=torch.long)
    if (raw.ndim != 1 or target_rows.ndim != 1 or len(raw) != len(target_rows)
            or len(torch.unique(raw)) != len(raw) or candidates.ndim != 2
            or sources.shape != candidates.shape):
        raise ValueError("Candidate metadata has inconsistent query/source shapes")
    if not bool(((target_rows >= 0) & (target_rows < len(candidates))).all()):
        raise ValueError("Candidate metadata has an invalid query_target_rows mapping")
    mask = (candidates >= 0) & (sources >= 0)
    if not bool(((candidates < 0) == (sources < 0)).all()):
        raise ValueError("Candidate metadata has mismatched candidate/source padding")
    query_binding = torch.stack((raw, target_rows), dim=1)
    if tensor_sha256(query_binding) != manifest_provenance["query_binding_sha256"]:
        raise ValueError("Candidate-distillation query binding differs from candidate metadata")
    if tensor_sha256(sources) != manifest_provenance["source_positions_sha256"]:
        raise ValueError("Candidate-distillation source positions differ from candidate metadata")

    teacher_a12, teacher_a12_provenance = _load_teacher(
        "teacher_a12", manifest["teacher_a12"], raw=raw, target_rows=target_rows,
        candidates=candidates, sources=sources, mask=mask, query_binding=query_binding,
        expected_metadata_sha=expected_metadata_sha,
    )
    teacher_a22, teacher_a22_provenance = _load_teacher(
        "teacher_a22", manifest["teacher_a22"], raw=raw, target_rows=target_rows,
        candidates=candidates, sources=sources, mask=mask, query_binding=query_binding,
        expected_metadata_sha=expected_metadata_sha,
    )
    if teacher_a12.binding.checkpoint_sha256 == teacher_a22.binding.checkpoint_sha256:
        raise ValueError("A12 and A22 teacher checkpoints must be distinct")
    receipt_provenance = {
        **manifest_provenance,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "teacher_a12": teacher_a12_provenance,
        "teacher_a22": teacher_a22_provenance,
    }
    return CandidateDistillation(teacher_a12, teacher_a22, provenance=receipt_provenance)


__all__ = ["read_candidate_distillation_manifest"]
