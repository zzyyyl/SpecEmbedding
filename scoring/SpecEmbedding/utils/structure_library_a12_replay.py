"""Digest-bound A12 scoring over paired official and library candidates.

This module connects the bounded coverage replay, raw validation-spectrum
reader, frozen encoder, vector bank, and shortlist mass-consistency scorer. It
does not load artifacts or infer scores outside those injected interfaces.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from SpecEmbedding.utils.a12_mass_consistency import score_mass_consistent_shortlist
from SpecEmbedding.utils.structure_library_paired_scoring import (
    PairedScoringResult,
    ScoringQueryContext,
    iter_paired_scoring_results,
)
from SpecEmbedding.utils.structure_library_replay_inputs import (
    ReplayCandidate,
    ReplayCandidateKey,
)

if TYPE_CHECKING:
    from SpecEmbedding.utils.structure_library_a12 import A12FrozenEncoder
    from SpecEmbedding.utils.structure_library_replay_inputs import StructureLibraryReplayInputs
    from SpecEmbedding.utils.structure_library_validation_spectra import ValidationSpectrumInputs
    from SpecEmbedding.utils.structure_library_vector_bank import StructureLibraryVectorBank

_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")


class A12ReplayBindingError(ValueError):
    """The supplied readers, frozen encoder, and vector bank do not bind."""


class A12ReplayStreamError(RuntimeError):
    """The paired replay and raw validation-spectrum streams disagree."""


def _require_digest(value: object, *, label: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise A12ReplayBindingError(f"{label} must be a 64-character SHA-256 digest")
    return value.lower()


def _verify_bindings(
    replay: Any,
    spectra: Any,
    encoder: Any,
    library_bank: Any,
    *,
    expected_encoder_spec_sha256: str,
) -> None:
    expected_spec = _require_digest(
        expected_encoder_spec_sha256,
        label="expected_encoder_spec_sha256",
    )
    try:
        binding = replay.manifest_binding
        index_sha256 = _require_digest(
            binding.artifact_sha256["structure_library_index"],
            label="replay structure-library-index SHA-256",
        )
        raw_validation_sha256 = _require_digest(
            binding.input_sha256["raw_validation_tsv"],
            label="replay raw-validation-TSV SHA-256",
        )
        checkpoint_sha256 = _require_digest(
            encoder.binding_receipt["checkpoint_sha256"],
            label="encoder checkpoint SHA-256",
        )
        spectra_sha256 = _require_digest(
            spectra.expected_sha256,
            label="spectra expected SHA-256",
        )
        bank_model_sha256 = _require_digest(
            library_bank.expected_model_sha256,
            label="vector-bank model SHA-256",
        )
        bank_source_sha256 = _require_digest(
            library_bank.expected_source_sha256,
            label="vector-bank source SHA-256",
        )
        bank_spec_sha256 = _require_digest(
            library_bank.expected_encoder_spec_sha256,
            label="vector-bank encoder-spec SHA-256",
        )
        manifest_spec_sha256 = _require_digest(
            library_bank.manifest["encoder_spec_sha256"],
            label="vector-bank manifest encoder-spec SHA-256",
        )
    except (AttributeError, KeyError, TypeError) as error:
        raise A12ReplayBindingError(f"could not read required A12 replay binding: {error}") from error

    if bank_model_sha256 != checkpoint_sha256:
        raise A12ReplayBindingError(
            "vector-bank model SHA-256 differs from the frozen encoder checkpoint"
        )
    if bank_source_sha256 != index_sha256:
        raise A12ReplayBindingError(
            "vector-bank source SHA-256 differs from the replayed structure-library index"
        )
    if bank_spec_sha256 != expected_spec or manifest_spec_sha256 != expected_spec:
        raise A12ReplayBindingError(
            "vector-bank encoder-spec SHA-256 differs from the explicitly expected specification"
        )
    if spectra_sha256 != raw_validation_sha256:
        raise A12ReplayBindingError(
            "validation-spectrum SHA-256 differs from the replayed raw validation TSV"
        )


def _validate_limits(encoder: Any, library_bank: Any, *, chunk_size: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    try:
        max_graphs = encoder.limits.max_graphs_per_batch
        max_read_rows = library_bank.max_read_rows
        device = encoder.device
    except AttributeError as error:
        raise A12ReplayBindingError(f"encoder or vector bank is missing a required limit: {error}") from error
    if isinstance(max_graphs, bool) or not isinstance(max_graphs, int) or max_graphs < 1:
        raise A12ReplayBindingError("encoder max_graphs_per_batch must be a positive integer")
    if isinstance(max_read_rows, bool) or not isinstance(max_read_rows, int) or max_read_rows < 1:
        raise A12ReplayBindingError("vector-bank max_read_rows must be a positive integer")
    if chunk_size > max_graphs:
        raise ValueError(
            f"chunk_size={chunk_size} exceeds encoder max_graphs_per_batch={max_graphs}"
        )
    if chunk_size > max_read_rows:
        raise ValueError(f"chunk_size={chunk_size} exceeds vector-bank max_read_rows={max_read_rows}")
    if device is None:
        raise A12ReplayBindingError("frozen encoder must carry an explicit device")
    if getattr(device, "type", None) == "cuda" and getattr(device, "index", None) is None:
        raise A12ReplayBindingError("CUDA encoder device must name an explicit index")


def _score_values(values: Any, *, expected_count: int) -> tuple[float, ...]:
    if hasattr(values, "detach"):
        values = values.detach().cpu()
    if hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, (tuple, list)) or len(values) != expected_count:
        raise A12ReplayStreamError(
            f"encoder returned an invalid score count; expected {expected_count}"
        )
    if any(isinstance(value, (tuple, list)) for value in values):
        raise A12ReplayStreamError("encoder returned a non-vector score result")
    scores: list[float] = []
    for index, value in enumerate(values):
        try:
            score = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise A12ReplayStreamError(f"encoder score {index} is not numeric") from error
        if not math.isfinite(score):
            raise A12ReplayStreamError(f"encoder score {index} is not finite")
        scores.append(score)
    return tuple(scores)


def iter_a12_mass_replay(
    replay: StructureLibraryReplayInputs,
    spectra: ValidationSpectrumInputs,
    encoder: A12FrozenEncoder,
    library_bank: StructureLibraryVectorBank,
    *,
    expected_encoder_spec_sha256: str,
    spool_directory: str | os.PathLike[str],
    max_spool_bytes: int,
    chunk_size: int,
    shortlist_k: int = 256,
) -> Iterator[PairedScoringResult]:
    """Yield paired ranks after exact A12 and input-artifact binding checks.

    ``replay`` and ``spectra`` are configured, not-yet-entered instances of
    the context-managed coverage and validation readers. This iterator owns
    their contexts and exhausts both before normal completion. ``encoder``
    and ``library_bank`` remain caller-owned active resources.

    The official arm is encoded from each exact ordered source-SMILES chunk.
    The library arm gathers normalized FP32 vectors by original source row.
    Both arms receive the same frozen spectrum embedding and are reranked only
    inside their own fixed base top-K shortlist.
    """
    _verify_bindings(
        replay,
        spectra,
        encoder,
        library_bank,
        expected_encoder_spec_sha256=expected_encoder_spec_sha256,
    )
    _validate_limits(encoder, library_bank, chunk_size=chunk_size)
    return _iter_bound_replay(
        replay,
        spectra,
        encoder,
        library_bank,
        spool_directory=spool_directory,
        max_spool_bytes=max_spool_bytes,
        chunk_size=chunk_size,
        shortlist_k=shortlist_k,
    )


def _iter_bound_replay(
    replay: Any,
    spectra: Any,
    encoder: Any,
    library_bank: Any,
    *,
    spool_directory: str,
    max_spool_bytes: int,
    chunk_size: int,
    shortlist_k: int,
) -> Iterator[PairedScoringResult]:
    with replay:
        with spectra:
            spectrum_iterator = iter(spectra.iter_spectra())

            def prepare_query(context: ScoringQueryContext):
                try:
                    record = next(spectrum_iterator)
                except StopIteration as error:
                    raise A12ReplayStreamError(
                        f"validation spectrum stream ended before query {context.query_id!r}"
                    ) from error
                if getattr(record, "query", None) != context:
                    raise A12ReplayStreamError(
                        f"validation spectrum context differs from paired query {context.query_id!r}"
                    )
                if context.neutral_mass is None:
                    raise A12ReplayStreamError(
                        f"query {context.query_id!r} has no observed neutral mass for mass reranking"
                    )
                try:
                    encoded = encoder.encode_spectra((record.to_matchms(),))
                    shape = tuple(encoded.shape)
                except Exception as error:
                    raise A12ReplayStreamError(
                        f"spectrum encoding failed for query {context.query_id!r}: {error}"
                    ) from error
                if len(shape) != 2 or shape[0] != 1:
                    raise A12ReplayStreamError(
                        f"spectrum encoder returned shape {shape} for one query"
                    )
                spectrum_embedding = encoded[0]

                def score_chunk(arm: str, candidates: tuple[object, ...]):
                    if not candidates or len(candidates) > chunk_size:
                        raise A12ReplayStreamError(
                            f"query {context.query_id!r} {arm} chunk violates chunk_size={chunk_size}"
                        )
                    if arm == "official":
                        if any(not isinstance(candidate, ReplayCandidate) for candidate in candidates):
                            raise A12ReplayStreamError(
                                f"query {context.query_id!r} official scorer did not receive source SMILES"
                            )
                        smiles = tuple(candidate.smiles for candidate in candidates)
                        molecules = encoder.encode_molecule_chunk(smiles)
                    elif arm == "library":
                        if any(not isinstance(candidate, ReplayCandidateKey) for candidate in candidates):
                            raise A12ReplayStreamError(
                                f"query {context.query_id!r} library scorer did not receive keys only"
                            )
                        source_rows = tuple(candidate.source_position for candidate in candidates)
                        molecules = library_bank.read_rows(source_rows)
                        if (
                            not isinstance(molecules, np.ndarray)
                            or molecules.dtype != np.dtype("float32")
                            or molecules.shape[0] != len(candidates)
                            or molecules.ndim != 2
                            or not molecules.flags.c_contiguous
                            or not np.isfinite(molecules).all()
                        ):
                            raise A12ReplayStreamError(
                                f"query {context.query_id!r} vector-bank gather violated FP32 chunk shape"
                            )
                    else:
                        raise A12ReplayStreamError(f"unknown paired candidate arm {arm!r}")
                    scores = encoder.score_embeddings(spectrum_embedding, molecules)
                    return _score_values(scores, expected_count=len(candidates))

                return score_chunk

            def resolve_shortlist_smiles(query: Any, arm: str, keys):
                return query.resolve_shortlist_smiles(arm, keys)

            def rerank_shortlist(context: ScoringQueryContext, arm: str, records, smiles):
                if context.neutral_mass is None:
                    raise A12ReplayStreamError(
                        f"query {context.query_id!r} has no observed neutral mass for mass reranking"
                    )
                ordered_cosines = tuple(
                    (candidate_id, base_score)
                    for candidate_id, _source_position, base_score in records
                )
                return score_mass_consistent_shortlist(
                    context.neutral_mass,
                    ordered_cosines,
                    smiles,
                )

            paired_results = iter_paired_scoring_results(
                replay.iter_queries(),
                prepare_query=prepare_query,
                resolve_shortlist_smiles=resolve_shortlist_smiles,
                rerank_shortlist=rerank_shortlist,
                spool_directory=spool_directory,
                max_spool_bytes=max_spool_bytes,
                chunk_size=chunk_size,
                shortlist_k=shortlist_k,
                library_candidate_mode="keys_only",
            )
            yield from paired_results

            try:
                next(spectrum_iterator)
            except StopIteration:
                return
            raise A12ReplayStreamError(
                "validation spectrum stream yielded an extra retained row after paired replay"
            )


__all__ = [
    "A12ReplayBindingError",
    "A12ReplayStreamError",
    "iter_a12_mass_replay",
]
