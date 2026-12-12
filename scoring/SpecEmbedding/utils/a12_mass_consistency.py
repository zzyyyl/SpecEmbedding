"""Frozen A36 mass-consistency feature math and positional shortlist scoring."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

import numpy as np

HASH_PPM_WIDTH = 10.0
HASH_OFFSETS = np.arange(8, dtype=np.float64) / 8.0
LOGIT_SCALE = 20.204153060913086

_I14_PATTERN = re.compile(r"[A-Z]{14}\Z")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def mass_bin_positions(mass_da: float) -> np.ndarray:
    """Encode one positive neutral mass into the eight fixed shifted 10 ppm bins."""
    mass = float(mass_da)
    _require(math.isfinite(mass) and mass > 0.0, "Mass must be finite and positive")
    # Mass is expressed in Da, so log(m / 1 Da) is log(mass) numerically.
    values = 1_000_000.0 * math.log(mass) / HASH_PPM_WIDTH + HASH_OFFSETS
    return np.floor(values).astype(np.int64)


def mass_bin_positions_many(masses_da: np.ndarray) -> np.ndarray:
    """Vectorized form of the fixed eight-offset mass encoding."""
    masses = np.asarray(masses_da, dtype=np.float64)
    _require(masses.ndim == 1, "Mass batch must be one-dimensional")
    _require(np.isfinite(masses).all() and (masses > 0.0).all(), "Masses must be finite and positive")
    values = 1_000_000.0 * np.log(masses[:, None]) / HASH_PPM_WIDTH + HASH_OFFSETS[None, :]
    return np.floor(values).astype(np.int64)


def same_bin_fraction(observed_mass_da: float, candidate_mass_da: float) -> float:
    observed = mass_bin_positions(observed_mass_da)
    candidate = mass_bin_positions(candidate_mass_da)
    return float(np.count_nonzero(observed == candidate) / len(HASH_OFFSETS))


def apply_mass_consistency_bonus(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    valid_mask: np.ndarray,
    observed_masses_da: np.ndarray,
    molecule_mass_bins: np.ndarray,
    *,
    query_chunk_size: int = 128,
) -> tuple[np.ndarray, dict[str, int]]:
    """Add the fixed feature to every valid candidate, independent of labels/scores."""
    scores = np.asarray(scores)
    candidate_indices = np.asarray(candidate_indices)
    valid_mask = np.asarray(valid_mask, dtype=np.bool_)
    observed_masses_da = np.asarray(observed_masses_da, dtype=np.float64)
    molecule_mass_bins = np.asarray(molecule_mass_bins, dtype=np.int64)
    _require(scores.ndim == 2, "Scores must be a two-dimensional query-by-candidate matrix")
    _require(candidate_indices.shape == valid_mask.shape == scores.shape,
             "Candidate indices, mask, and scores must have the same shape")
    _require(observed_masses_da.shape == (scores.shape[0],), "One observed mass is required per query")
    _require(np.issubdtype(scores.dtype, np.floating), "Scores must have a floating dtype")
    _require(np.isfinite(scores[valid_mask]).all(), "Valid candidate scores must be finite")
    _require((candidate_indices[valid_mask] >= 0).all(), "A valid candidate has a negative molecule index")
    _require(molecule_mass_bins.ndim == 2 and molecule_mass_bins.shape[1] == len(HASH_OFFSETS),
             "Molecule mass bins must have shape (molecules, 8)")
    _require((candidate_indices[valid_mask] < len(molecule_mass_bins)).all(),
             "A valid candidate points beyond the molecule mass axis")
    _require(np.isfinite(observed_masses_da).all() and (observed_masses_da > 0).all(),
             "Observed neutral masses must be finite and positive")
    _require(query_chunk_size > 0, "Query chunk size must be positive")

    output = scores.astype(np.float32, copy=True)
    denominator = np.float32(LOGIT_SCALE)
    valid_appearances = int(valid_mask.sum())
    for start in range(0, scores.shape[0], query_chunk_size):
        stop = min(start + query_chunk_size, scores.shape[0])
        block_indices = candidate_indices[start:stop]
        block_valid = valid_mask[start:stop]
        safe_indices = np.where(block_valid, block_indices, 0)
        observed_bins = mass_bin_positions_many(observed_masses_da[start:stop])
        candidate_bins = molecule_mass_bins[safe_indices]
        matches = np.count_nonzero(candidate_bins == observed_bins[:, None, :], axis=-1)
        fractions = matches.astype(np.float32) / np.float32(len(HASH_OFFSETS))
        bonuses = fractions / denominator
        output[start:stop][block_valid] += bonuses[block_valid]

    return output, {
        "valid_candidate_appearances": valid_appearances,
        "unique_candidate_molecules": int(np.unique(candidate_indices[valid_mask]).size),
        "target_or_score_pruning": 0,
    }


def _finite_positive_mass(value: object, *, field: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field} must be a finite positive number")
    mass = float(value)
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"{field} must be a finite positive number")
    return mass


def _exact_mass_for_i14(i14: str, source_smiles: object) -> float:
    if not isinstance(source_smiles, str) or not source_smiles.strip():
        raise ValueError(f"Missing exact source SMILES for I14 {i14}")

    from rdkit import Chem
    from rdkit.Chem import Descriptors

    molecule = Chem.MolFromSmiles(source_smiles, sanitize=True)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid sanitized source SMILES for I14 {i14}")

    from SpecEmbedding.utils.massspecgym_v15 import molecule_identity

    try:
        observed_i14 = molecule_identity(molecule)[0].upper()
    except Exception as error:
        raise ValueError(f"Could not determine source I14 for retained SMILES {i14}") from error
    if observed_i14 != i14:
        raise ValueError(f"Source SMILES identity mismatch: expected I14 {i14}, got {observed_i14}")
    try:
        exact_mass = float(Descriptors.ExactMolWt(molecule))
    except Exception as error:
        raise ValueError(f"Could not calculate exact mass for source I14 {i14}") from error
    if not math.isfinite(exact_mass) or exact_mass <= 0.0:
        raise ValueError(f"Invalid exact mass for source I14 {i14}")
    return exact_mass


def score_mass_consistent_shortlist(
    observed_neutral_mass_da: float,
    shortlist: Sequence[tuple[str, float]],
    source_smiles_by_i14: Mapping[str, str],
) -> tuple[float, ...]:
    """Return A36 base-plus-mass replacement scores in the input shortlist order.

    Each entry is ``(I14, cosine_score)``. The corresponding retained source
    SMILES is taken verbatim from ``source_smiles_by_i14`` and checked against
    its I14. This helper has no target-identity input, inserts no candidates,
    and never prunes or reorders the supplied shortlist.
    """
    observed_mass = _finite_positive_mass(observed_neutral_mass_da, field="Observed neutral mass")
    if (not isinstance(shortlist, Sequence) or isinstance(shortlist, (str, bytes))
            or len(shortlist) == 0):
        raise ValueError("Shortlist must be a nonempty ordered sequence of (I14, cosine) pairs")
    if not isinstance(source_smiles_by_i14, Mapping):
        raise ValueError("source_smiles_by_i14 must be a mapping of retained I14 values to exact SMILES")

    identities: list[str] = []
    base_scores: list[float] = []
    exact_masses: list[float] = []
    seen: set[str] = set()
    for position, entry in enumerate(shortlist):
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Shortlist row {position} must be exactly an (I14, cosine) tuple")
        i14, cosine = entry
        if not isinstance(i14, str) or _I14_PATTERN.fullmatch(i14) is None:
            raise ValueError(f"Shortlist row {position} has an invalid uppercase I14 identity")
        if i14 in seen:
            raise ValueError(f"Shortlist repeats I14 identity {i14}")
        seen.add(i14)
        if i14 not in source_smiles_by_i14:
            raise ValueError(f"Retained source SMILES mapping is missing I14 {i14}")
        if (isinstance(cosine, (bool, np.bool_))
                or not isinstance(cosine, (int, float, np.integer, np.floating))):
            raise ValueError(f"Shortlist row {position} cosine score must be finite and numeric")
        cosine_value = float(cosine)
        if not math.isfinite(cosine_value):
            raise ValueError(f"Shortlist row {position} cosine score must be finite and numeric")
        identities.append(i14)
        base_scores.append(cosine_value)
        exact_masses.append(_exact_mass_for_i14(i14, source_smiles_by_i14[i14]))

    with np.errstate(over="ignore", invalid="ignore"):
        score_matrix = np.asarray(base_scores, dtype=np.float32).reshape(1, -1)
    _require(np.isfinite(score_matrix).all(), "Shortlist cosine scores are outside float32 range")
    candidate_indices = np.arange(len(identities), dtype=np.int64).reshape(1, -1)
    valid_mask = np.ones(candidate_indices.shape, dtype=np.bool_)
    candidate_mass_bins = mass_bin_positions_many(np.asarray(exact_masses, dtype=np.float64))
    adjusted, _ = apply_mass_consistency_bonus(
        score_matrix,
        candidate_indices,
        valid_mask,
        np.asarray([observed_mass], dtype=np.float64),
        candidate_mass_bins,
        query_chunk_size=1,
    )
    if adjusted.shape != (1, len(shortlist)):
        raise ValueError("Mass-consistency kernel changed shortlist score count or order")
    return tuple(float(score) for score in adjusted[0])


__all__ = [
    "HASH_PPM_WIDTH",
    "HASH_OFFSETS",
    "LOGIT_SCALE",
    "mass_bin_positions",
    "mass_bin_positions_many",
    "same_bin_fraction",
    "apply_mass_consistency_bonus",
    "score_mass_consistent_shortlist",
]
