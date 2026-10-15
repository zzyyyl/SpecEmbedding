"""Offline paired score-margin export for a fixed validation candidate index.

This module consumes only saved retrieval snapshots. It does not load a model,
encode molecules or spectra, train, or select a checkpoint. Rank replay is
delegated to :func:`audit_rank_migration` so padding and ``torch.argsort`` tie
behavior stay aligned with the existing validation audit.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from SpecEmbedding.utils.moe_routeability import identity_margins
from SpecEmbedding.utils.retrieval_validation import PROTOCOL, tensor_sha256
from SpecEmbedding.utils.score_pool_diagnostics import audit_rank_migration

DEFAULT_VALIDATION_QUERIES = 19423
DEFAULT_SEED = 42
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_STAGE2_SNAPSHOT = re.compile(r"^stage2_epoch(?P<epoch>\d+)\.pt$")
_PADDING = -1


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    _require(not isinstance(value, (bool, np.bool_)), f"{name} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be an integer") from error
    _require(result == value and result >= minimum, f"{name} must be at least {minimum}")
    return result


def _to_numpy(value: Any, *, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().to(device="cpu").numpy()
    return np.asarray(value)


def _artifact_record(binding: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = binding.get(name)
    _require(isinstance(value, Mapping), f"Missing {name} artifact binding")
    path_value = value.get("path")
    expected = value.get("sha256")
    _require(isinstance(path_value, str) and bool(path_value), f"Malformed {name} artifact path")
    _require(isinstance(expected, str) and _SHA256.fullmatch(expected) is not None,
             f"Malformed {name} artifact SHA-256")
    path = Path(path_value).expanduser().resolve()
    _require(path.is_file(), f"Missing bound {name} artifact: {path}")
    observed = _sha256_file(path)
    _require(observed == expected, f"{name} artifact fingerprint changed: {path}")
    record: dict[str, Any] = {"path": str(path), "sha256": observed, "bytes": path.stat().st_size}
    for key in ("epoch", "checkpoint_sha256", "state_tensor_sha256", "kind"):
        if key in value:
            record[key] = value[key]
    return record


def _validate_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    _require(isinstance(binding, Mapping), "Paired retrieval diagnostic requires source bindings")
    normalized = dict(binding)
    artifact_names = (
        "validation_index", "fresh_snapshot", "selected_snapshot",
        "parent_checkpoint", "selected_checkpoint",
    )
    for name in artifact_names:
        normalized[name] = _artifact_record(binding, name)

    selected_epoch = _integer(binding.get("selected_epoch"), "selected_epoch", minimum=1)
    seed = _integer(binding.get("seed", DEFAULT_SEED), "seed")
    _require(seed == DEFAULT_SEED, "Paired retrieval diagnostic is fixed to the seed-42 run")

    fresh = normalized["fresh_snapshot"]
    selected = normalized["selected_snapshot"]
    parent_checkpoint = normalized["parent_checkpoint"]
    selected_checkpoint = normalized["selected_checkpoint"]
    _require(fresh["path"] != selected["path"],
             "Fresh parent and selected validation snapshots must be different artifacts")
    _require(Path(fresh["path"]).name == "baseline_epoch000.pt",
             "Fresh parent must be the same-run baseline_epoch000.pt snapshot")
    selected_match = _STAGE2_SNAPSHOT.fullmatch(Path(selected["path"]).name)
    _require(selected_match is not None,
             "Selected validation snapshot must be a stage2_epochNNN.pt artifact")
    _require(int(selected_match.group("epoch")) == selected_epoch,
             "Selected validation snapshot filename disagrees with selected_epoch")
    if "epoch" in fresh:
        _require(fresh["epoch"] == 0, "Fresh parent snapshot receipt must have epoch zero")
    if "epoch" in selected:
        _require(selected["epoch"] == selected_epoch,
                 "Selected validation snapshot receipt has the wrong epoch")

    fresh_checkpoint_sha = binding["fresh_snapshot"].get("checkpoint_sha256")
    selected_checkpoint_sha = binding["selected_snapshot"].get("checkpoint_sha256")
    _require(fresh_checkpoint_sha == parent_checkpoint["sha256"],
             "Fresh snapshot is not bound to the supplied parent checkpoint SHA-256")
    _require(selected_checkpoint_sha == selected_checkpoint["sha256"],
             "Selected snapshot is not bound to the supplied selected checkpoint SHA-256")

    for snapshot_name, checkpoint_name, expected_epoch in (
        ("fresh_snapshot", "parent_checkpoint", 0),
        ("selected_snapshot", "selected_checkpoint", selected_epoch),
    ):
        snapshot = binding[snapshot_name]
        model_state = snapshot.get("model_state_binding")
        checkpoint = binding[checkpoint_name]
        if model_state is not None:
            _require(isinstance(model_state, Mapping), f"{snapshot_name} model-state binding is malformed")
            state_sha = model_state.get("state_tensor_sha256")
            _require(isinstance(state_sha, str) and _SHA256.fullmatch(state_sha) is not None,
                     f"{snapshot_name} model-state SHA-256 is malformed")
            _require(_integer(model_state.get("epoch"), f"{snapshot_name} model-state epoch") == expected_epoch,
                     f"{snapshot_name} model-state epoch differs from its checkpoint")
            declared_state_sha = checkpoint.get("state_tensor_sha256")
            if declared_state_sha is not None:
                _require(state_sha == declared_state_sha,
                         f"{snapshot_name} model-state binding differs from its checkpoint record")

    normalized["selected_epoch"] = selected_epoch
    normalized["seed"] = seed
    return normalized


def _validate_index(validation_index: Mapping[str, Any]) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...], np.ndarray
]:
    _require(isinstance(validation_index, Mapping), "Validation index must be a mapping")
    required = {
        "candidate_indices", "source_positions", "positive_mask", "raw_query_indices",
        "mol_smiles", "mol_identity_2d", "protocol",
    }
    _require(required <= set(validation_index), "Validation index lacks required candidate/identity bindings")
    _require(validation_index.get("protocol") == PROTOCOL,
             "Validation index protocol differs from the fixed mass/2D-identity protocol")

    candidate_indices = _to_numpy(validation_index["candidate_indices"], name="candidate_indices")
    source_positions = _to_numpy(validation_index["source_positions"], name="source_positions")
    positive_mask = _to_numpy(validation_index["positive_mask"], name="positive_mask")
    raw = _to_numpy(validation_index["raw_query_indices"], name="raw_query_indices")
    _require(candidate_indices.ndim == 2 and candidate_indices.dtype.kind == "i",
             "candidate_indices must be a signed integer matrix")
    _require(candidate_indices.shape[1] > 0, "Validation candidate matrix must have at least one column")
    _require(source_positions.shape == candidate_indices.shape and source_positions.dtype.kind == "i",
             "source_positions must be a signed integer matrix matching candidate_indices")
    _require(positive_mask.shape == candidate_indices.shape and positive_mask.dtype == np.dtype(bool),
             "positive_mask must be a boolean matrix matching candidate_indices")
    _require(raw.ndim == 1 and raw.dtype.kind in "iu" and len(raw) == len(candidate_indices),
             "raw_query_indices must be an integer vector matching the candidate rows")
    _require(np.unique(raw).size == len(raw), "Validation raw query indices contain duplicates")
    _require(candidate_indices.shape[1] <= 256, "Validation index exceeds the fixed 256-candidate protocol")
    _require(np.all(candidate_indices >= _PADDING), "candidate_indices contains an unsupported negative padding value")
    _require(np.all(source_positions >= _PADDING), "source_positions contains an unsupported negative padding value")

    smiles_value = validation_index["mol_smiles"]
    identities_value = validation_index["mol_identity_2d"]
    _require(isinstance(smiles_value, (list, tuple)) and isinstance(identities_value, (list, tuple)),
             "Validation molecule and identity inventories must be sequences")
    _require(len(smiles_value) == len(identities_value), "Molecule and 2D identity inventories differ in length")
    mol_smiles = tuple(str(value) if isinstance(value, str) else "" for value in smiles_value)
    mol_identities = tuple(str(value) if isinstance(value, str) else "" for value in identities_value)
    _require(all(mol_smiles) and all(mol_identities), "Validation molecule inventory contains missing values")
    query_identities = validation_index.get("query_target_identity_2d")
    if query_identities is not None:
        _require(isinstance(query_identities, (list, tuple, np.ndarray))
                 and len(query_identities) == len(candidate_indices),
                 "query_target_identity_2d must have one entry per query")

    valid = candidate_indices >= 0
    _require(np.array_equal(valid, source_positions >= 0),
             "candidate_indices and source_positions disagree about padding")
    _require(not np.logical_and(positive_mask, ~valid).any(), "Positive identity mask marks a padding candidate")
    if candidate_indices.size:
        valid_indices = candidate_indices[valid]
        _require((valid_indices < len(mol_smiles)).all(), "Candidate index is outside the molecule inventory")
    for row in range(len(candidate_indices)):
        row_valid = valid[row]
        count = int(row_valid.sum())
        row_indices = candidate_indices[row]
        _require(np.all(row_indices[row_valid] >= 0), f"Validation row {row} has an invalid candidate index")
        _require(np.all(candidate_indices[row, count:] == _PADDING)
                 and np.all(source_positions[row, count:] == _PADDING),
                 f"Validation row {row} has non-trailing candidate padding")
        positions = source_positions[row, :count]
        _require(np.all(positions >= 0), f"Validation row {row} has a negative valid source position")
        _require(len(np.unique(positions)) == count and np.all(np.diff(positions) > 0),
                 f"Validation row {row} source positions are not in natural source order")

        labels = positive_mask[row, :count]
        if labels.any():
            identities = [mol_identities[int(index)] for index in candidate_indices[row, :count]]
            positive_ids = {identities[position] for position in np.flatnonzero(labels)}
            _require(len(positive_ids) == 1, f"Validation row {row} merges different 2D target identities")
            target_identity = next(iter(positive_ids))
            expected = np.asarray([identity == target_identity for identity in identities], dtype=bool)
            _require(np.array_equal(labels, expected),
                     f"Validation row {row} positive mask does not include every target-identity alias")
        if query_identities is not None:
            query_identity = query_identities[row]
            if query_identity is not None and query_identity != "":
                _require(isinstance(query_identity, str),
                         f"Validation row {row} target identity must be a string or missing")
                identities = [mol_identities[int(index)] for index in candidate_indices[row, :count]]
                expected = np.asarray([identity == query_identity for identity in identities], dtype=bool)
                _require(np.array_equal(positive_mask[row, :count], expected),
                         f"Validation row {row} positive mask differs from its query target identity")

    return (
        candidate_indices.astype(np.int64, copy=False),
        source_positions.astype(np.int64, copy=False),
        positive_mask,
        raw.astype(np.int64, copy=False),
        mol_smiles,
        mol_identities,
        valid,
    )


def _validate_snapshot_metadata(
    snapshot: Mapping[str, Any], *,
    name: str,
    index_sha256: str,
    candidate_indices: np.ndarray,
    positive_mask: np.ndarray,
    raw_query_indices: np.ndarray,
) -> None:
    _require(isinstance(snapshot, Mapping), f"{name} snapshot must be a mapping")
    _require(snapshot.get("protocol") == PROTOCOL, f"{name} snapshot has a missing or different protocol")
    index_binding = snapshot.get("validation_index_binding")
    if index_binding is not None:
        _require(isinstance(index_binding, Mapping), f"{name} validation-index binding is malformed")
        _require(index_binding.get("sha256") == index_sha256,
                 f"{name} snapshot uses a different validation index SHA-256")
    retrieval_binding = snapshot.get("retrieval_binding")
    if retrieval_binding is not None:
        _require(isinstance(retrieval_binding, Mapping), f"{name} retrieval binding is malformed")
        scores = _to_numpy(snapshot.get("scores"), name=f"{name} scores")
        ranks = _to_numpy(snapshot.get("ranks"), name=f"{name} ranks")
        snapshot_raw = _to_numpy(snapshot.get("raw_query_indices"), name=f"{name} raw_query_indices")
        _require(snapshot_raw.ndim == 1, f"{name} raw query binding must be one-dimensional")
        expected = {
            "queries": len(snapshot_raw),
            "raw_query_indices_sha256": tensor_sha256(snapshot_raw),
            "candidate_indices_sha256": tensor_sha256(candidate_indices),
            "positive_mask_sha256": tensor_sha256(positive_mask),
            "scores_sha256": tensor_sha256(scores),
            "ranks_sha256": tensor_sha256(ranks),
        }
        for key, value in expected.items():
            _require(retrieval_binding.get(key) == value,
                     f"{name} retrieval binding differs for {key}")


def _margin_arrays(
    scores: np.ndarray,
    positive_mask: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # identity_margins uses NaN as its explicit padding sentinel. Saved retrieval
    # snapshots may contain arbitrary finite padding scores, so mask those first.
    padded_scores = np.where(valid_mask, scores, np.nan).astype(np.float32, copy=False)
    margins, target_missing, negative_missing = identity_margins(
        padded_scores, positive_mask, valid_mask
    )
    positive_scores = np.where(valid_mask & positive_mask, scores, -np.inf)
    negative_scores = np.where(valid_mask & ~positive_mask, scores, -np.inf)
    target_max = positive_scores.max(axis=1)
    wrong_max = negative_scores.max(axis=1)
    target_max = np.where(np.isfinite(target_max), target_max, np.nan)
    wrong_max = np.where(np.isfinite(wrong_max), wrong_max, np.nan)
    return margins, target_max, wrong_max, target_missing, negative_missing


def _optional_query_identity(validation_index: Mapping[str, Any], query: int, count: int) -> str | None:
    values = validation_index.get("query_target_identity_2d")
    if values is None:
        return None
    _require(isinstance(values, (list, tuple, np.ndarray)) and len(values) == count,
             "query_target_identity_2d must have one identity per query")
    value = values[query]
    return value if isinstance(value, str) and value else None


def _exact_target_score(
    validation_index: Mapping[str, Any],
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    valid_mask: np.ndarray,
    mol_smiles: tuple[str, ...],
    query: int,
) -> float | None:
    sequences = validation_index.get("sequences")
    if not isinstance(sequences, (list, tuple)) or len(sequences) != len(scores):
        return None
    sequence = sequences[query]
    target_smiles = sequence.get("smiles") if isinstance(sequence, Mapping) else getattr(sequence, "smiles", None)
    if not isinstance(target_smiles, str) or not target_smiles:
        return None
    matches = [
        scores[query, column]
        for column in np.flatnonzero(valid_mask[query])
        if mol_smiles[int(candidate_indices[query, column])] == target_smiles
    ]
    return float(max(matches)) if matches else None


def _json_number(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _margin_undefined_reason(target_missing: bool, negative_missing: bool) -> str | None:
    if target_missing:
        return "target_identity_missing_from_candidate_pool"
    if negative_missing:
        return "no_wrong_identity_candidate"
    return None


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(np.asarray(values, dtype=np.float64))) if values else None


def _margin_comparability(binding: Mapping[str, Any]) -> dict[str, Any]:
    scale_config = binding.get("score_scale_config")
    parent_config = scale_config.get("parent") if isinstance(scale_config, Mapping) else None
    selected_config = scale_config.get("selected") if isinstance(scale_config, Mapping) else None
    configs_are_mappings = isinstance(parent_config, Mapping) and isinstance(selected_config, Mapping)

    def config_digest(config: Any) -> str | None:
        if not isinstance(config, Mapping):
            return None
        try:
            encoded = json.dumps(
                config, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError):
            return None
        return hashlib.sha256(encoded).hexdigest()

    parent_digest = config_digest(parent_config)
    selected_digest = config_digest(selected_config)
    configs_match = (
        configs_are_mappings
        and parent_digest is not None
        and parent_digest == selected_digest
    )
    scales_controlled = (
        configs_are_mappings
        and parent_config.get("scale_controlled") is True
        and selected_config.get("scale_controlled") is True
    )
    return {
        "parent_score_scale_config_sha256": parent_digest,
        "selected_score_scale_config_sha256": selected_digest,
        "declared_score_scale_configs_match": configs_match,
        "declared_scale_controlled": scales_controlled,
        "raw_margin_delta_comparable": configs_match and scales_controlled,
        "interpretation": (
            "Cross-checkpoint raw margins are meaningful only when temperature, normalization, "
            "score transformation, and score scale are identical and controlled. Positive global "
            "rescaling can preserve ranks while proportionally scaling margins. Uncalibrated absolute "
            "margins are not retrieval gains; Top-1 and MRR remain determined by rank replay. "
            "Interpret A34 margin direction only under the same score-scale configuration."
        ),
    }


def audit_paired_retrieval_margins(
    validation_index: Mapping[str, Any],
    fresh_snapshot: Mapping[str, Any],
    selected_snapshot: Mapping[str, Any],
    *,
    binding: Mapping[str, Any],
    expected_queries: int | None = DEFAULT_VALIDATION_QUERIES,
) -> dict[str, Any]:
    """Audit paired saved scores and return one JSON-safe row per query.

    ``binding`` must contain SHA-256-verified records named ``validation_index``,
    ``fresh_snapshot``, ``selected_snapshot``, ``parent_checkpoint``, and
    ``selected_checkpoint``. The snapshot records also declare their associated
    ``checkpoint_sha256``; this function checks that declaration against the
    re-hashed checkpoint file, but does not independently prove that those
    weights produced the supplied snapshot payload. A completed external audit
    must establish that association before interpreting this diagnostic.
    ``expected_queries=None`` is intended only for synthetic tests or explicitly
    scoped non-formal diagnostics.
    """

    source_binding = _validate_binding(binding)
    (
        candidate_indices,
        source_positions,
        positive_mask,
        raw_query_indices,
        mol_smiles,
        mol_identities,
        valid_mask,
    ) = _validate_index(validation_index)
    _require(candidate_indices.shape[0] > 0, "Validation index has no queries")
    if expected_queries is not None:
        _require(len(candidate_indices) == int(expected_queries),
                 "Validation index does not cover the expected complete validation split")

    index_sha = source_binding["validation_index"]["sha256"]
    _validate_snapshot_metadata(
        fresh_snapshot, name="fresh parent", index_sha256=index_sha,
        candidate_indices=candidate_indices, positive_mask=positive_mask,
        raw_query_indices=raw_query_indices,
    )
    _validate_snapshot_metadata(
        selected_snapshot, name="selected", index_sha256=index_sha,
        candidate_indices=candidate_indices, positive_mask=positive_mask,
        raw_query_indices=raw_query_indices,
    )

    # This established replay checks raw query order, candidate dimensions,
    # snapshot protocols, stored ranks, and the official unstable argsort rank.
    rank_result = audit_rank_migration(
        validation_index,
        fresh_snapshot,
        selected_snapshot,
        expected_queries=expected_queries,
        expected_protocol=PROTOCOL,
    )
    per_query_ranks = rank_result["per_query"]
    parent_scores = _to_numpy(fresh_snapshot["scores"], name="fresh parent scores")
    selected_scores = _to_numpy(selected_snapshot["scores"], name="selected scores")
    parent_margin, parent_target, parent_wrong, parent_target_missing, parent_negative_missing = _margin_arrays(
        parent_scores, positive_mask, valid_mask
    )
    selected_margin, selected_target, selected_wrong, selected_target_missing, selected_negative_missing = _margin_arrays(
        selected_scores, positive_mask, valid_mask
    )

    rows: list[dict[str, Any]] = []
    paired_margin_delta: list[float] = []
    top1_counts = {"gained": 0, "lost": 0, "retained": 0, "neither": 0}
    margin_counts = {
        "parent_defined": int(np.isfinite(parent_margin).sum()),
        "selected_defined": int(np.isfinite(selected_margin).sum()),
        "paired_defined": 0,
    }
    target_positive_missing = 0

    for query in range(len(raw_query_indices)):
        target_ids = {
            mol_identities[int(candidate_indices[query, column])]
            for column in np.flatnonzero(positive_mask[query])
        }
        target_identity = next(iter(target_ids)) if target_ids else _optional_query_identity(
            validation_index, query, len(raw_query_indices)
        )
        if len(target_ids) > 1:
            raise ValueError(f"Validation row {query} has multiple target identities")
        if not target_ids:
            target_positive_missing += 1

        # If the query's identity is known independently but absent from the
        # natural pool, retain the maximum wrong-identity score. With no bound
        # target identity, that quantity is undefined as well.
        parent_target_value = parent_target[query]
        selected_target_value = selected_target[query]
        parent_wrong_value = parent_wrong[query]
        selected_wrong_value = selected_wrong[query]
        if not np.isfinite(parent_target_value) and target_identity is None:
            parent_wrong_value = np.nan
        if not np.isfinite(selected_target_value) and target_identity is None:
            selected_wrong_value = np.nan

        parent_reason = _margin_undefined_reason(
            bool(parent_target_missing[query]), bool(parent_negative_missing[query])
        )
        selected_reason = _margin_undefined_reason(
            bool(selected_target_missing[query]), bool(selected_negative_missing[query])
        )
        if target_identity is None and parent_reason is not None:
            parent_reason = "target_identity_unavailable_and_no_positive_candidate"
        if target_identity is None and selected_reason is not None:
            selected_reason = "target_identity_unavailable_and_no_positive_candidate"

        parent_rank = int(per_query_ranks["baseline_rank"][query])
        selected_rank = int(per_query_ranks["selected_rank"][query])
        parent_top1, selected_top1 = parent_rank == 1, selected_rank == 1
        if selected_top1 and not parent_top1:
            transition = "gained"
        elif parent_top1 and not selected_top1:
            transition = "lost"
        elif parent_top1:
            transition = "retained"
        else:
            transition = "neither"
        top1_counts[transition] += 1

        paired_delta = None
        if np.isfinite(parent_margin[query]) and np.isfinite(selected_margin[query]):
            paired_delta = float(selected_margin[query] - parent_margin[query])
            paired_margin_delta.append(paired_delta)
            margin_counts["paired_defined"] += 1

        candidate_count = int(valid_mask[query].sum())
        rows.append({
            "query_position": query,
            "raw_query_index": int(raw_query_indices[query]),
            "candidate_count": candidate_count,
            "target_identity_2d": target_identity,
            "parent_target_identity_max_score": _json_number(parent_target_value),
            "parent_max_wrong_identity_score": _json_number(parent_wrong_value),
            "parent_margin": _json_number(parent_margin[query]),
            "parent_margin_undefined_reason": parent_reason,
            "selected_target_identity_max_score": _json_number(selected_target_value),
            "selected_max_wrong_identity_score": _json_number(selected_wrong_value),
            "selected_margin": _json_number(selected_margin[query]),
            "selected_margin_undefined_reason": selected_reason,
            "paired_margin_delta": paired_delta,
            "parent_rank": parent_rank,
            "selected_rank": selected_rank,
            "rank_delta_selected_minus_parent": (
                selected_rank - parent_rank if parent_rank > 0 and selected_rank > 0 else None
            ),
            "parent_top1": parent_top1,
            "selected_top1": selected_top1,
            "top1_transition": transition,
            "exact_target_smiles_score_parent": _exact_target_score(
                validation_index, parent_scores, candidate_indices, valid_mask, mol_smiles, query
            ),
            "exact_target_smiles_score_selected": _exact_target_score(
                validation_index, selected_scores, candidate_indices, valid_mask, mol_smiles, query
            ),
            "source_positions_sha256": tensor_sha256(source_positions[query]),
        })

    _require(len(rows) == len(raw_query_indices), "Per-query export failed to conserve all validation rows")
    margin_delta_array = np.asarray(paired_margin_delta, dtype=np.float64)
    summary = {
        "schema_version": 1,
        "state": "complete_paired_retrieval_margin_diagnostic",
        "interpretation": "descriptive paired saved-score diagnostic; not causal and not a selection criterion",
        "validation_only": True,
        "test_data_read": False,
        "model_inference": False,
        "training": False,
        "selection_or_promotion": False,
        "requires_completed_independent_audit": True,
        "checkpoint_association_independently_proven_here": False,
        "checkpoint_association_note": (
            "Artifact SHA-256 values are re-hashed and declared snapshot/checkpoint SHA links are compared, "
            "but those caller-supplied links do not independently prove that the checkpoint weights generated "
            "the supplied snapshot payload. Interpret only alongside the completed external audit that "
            "verifies checkpoint-to-snapshot model-state binding and the selected epoch. This diagnostic "
            "is not a checkpoint selection or promotion gate."
        ),
        "queries": len(rows),
        "seed": source_binding["seed"],
        "selected_epoch": source_binding["selected_epoch"],
        "protocol": PROTOCOL,
        "rank_semantics": "audit_rank_migration stable=False CPU replay after trimming padding; ties retain actual torch.argsort rank",
        "candidate_policy": "natural mass candidate source order with audited graph exclusions; max 256 per query",
        "candidate_count_min": int(valid_mask.sum(axis=1).min()),
        "candidate_count_max": int(valid_mask.sum(axis=1).max(initial=0)),
        "target_positive_missing_queries": target_positive_missing,
        "margin_counts": margin_counts,
        "margin_comparability": _margin_comparability(source_binding),
        "paired_margin_delta": {
            "queries": len(paired_margin_delta),
            "mean_selected_minus_parent": _mean(paired_margin_delta),
            "median_selected_minus_parent": (
                float(np.median(margin_delta_array)) if len(margin_delta_array) else None
            ),
            "positive_fraction": (
                float(np.mean(margin_delta_array > 0)) if len(margin_delta_array) else None
            ),
        },
        "top1_transition_counts": top1_counts,
        "source_content_sha256": {
            "raw_query_indices": tensor_sha256(raw_query_indices),
            "candidate_indices": tensor_sha256(candidate_indices),
            "source_positions": tensor_sha256(source_positions),
            "positive_mask": tensor_sha256(positive_mask),
            "mol_identity_2d": hashlib.sha256(
                json.dumps(mol_identities, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        },
        "input_bindings": source_binding,
        "rank_replay_summary": rank_result["summary"],
    }
    return {"summary": summary, "per_query": rows}


def _write_bytes_exclusive(path: Path, value: bytes) -> dict[str, Any]:
    with path.open("xb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": path.name, "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}


def write_paired_retrieval_diagnostic(
    result: Mapping[str, Any], output_dir: str | Path
) -> dict[str, Any]:
    """Write a new JSONL export, summary, and SHA receipt without overwriting."""

    _require(isinstance(result, Mapping), "Paired retrieval diagnostic result must be a mapping")
    summary = result.get("summary")
    rows = result.get("per_query")
    _require(isinstance(summary, Mapping) and isinstance(rows, list),
             "Paired retrieval diagnostic result lacks summary/per_query rows")
    _require(len(rows) == summary.get("queries"), "Summary query count differs from per-query row count")

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    jsonl = b"".join(
        (json.dumps(dict(row), sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        for row in rows
    )
    query_record = _write_bytes_exclusive(output / "per_query.jsonl", jsonl)
    query_record["rows"] = len(rows)
    summary_payload = {**dict(summary), "per_query_file": query_record}
    summary_bytes = (json.dumps(summary_payload, indent=2, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n").encode("utf-8")
    summary_record = _write_bytes_exclusive(output / "summary.json", summary_bytes)
    receipt_payload = {
        "schema_version": 1,
        "state": "complete_paired_retrieval_margin_diagnostic",
        "queries": len(rows),
        "per_query_file": query_record,
        "summary_file": summary_record,
        "input_sha256": {
            name: value["sha256"]
            for name, value in summary_payload["input_bindings"].items()
            if isinstance(value, Mapping) and "sha256" in value
        },
    }
    receipt_bytes = (json.dumps(receipt_payload, indent=2, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n").encode("utf-8")
    receipt_record = _write_bytes_exclusive(output / "receipt.json", receipt_bytes)
    return {
        **receipt_payload,
        "output_dir": str(output),
        "receipt_file": receipt_record,
    }
