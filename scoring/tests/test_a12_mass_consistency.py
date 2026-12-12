from __future__ import annotations

import math
import unittest

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from SpecEmbedding.utils.a12_mass_consistency import (
    HASH_OFFSETS,
    LOGIT_SCALE,
    apply_mass_consistency_bonus,
    mass_bin_positions,
    mass_bin_positions_many,
    same_bin_fraction,
    score_mass_consistent_shortlist,
)
from SpecEmbedding.utils.massspecgym_v15 import identity


class A12MassConsistencyTests(unittest.TestCase):
    @staticmethod
    def _mass_for_log_bin(value: float) -> float:
        return math.exp(value * 10.0 / 1_000_000.0)

    @staticmethod
    def _i14(smiles: str) -> str:
        return identity(smiles)

    def test_eight_offset_bins_match_float64_log_and_floor_boundaries(self):
        scaled_values = [
            123.0 + offset + delta
            for offset in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)
            for delta in (-1e-7, 1e-7)
        ]
        masses = np.asarray([self._mass_for_log_bin(value) for value in scaled_values], dtype=np.float64)
        batched = mass_bin_positions_many(masses)

        for mass, positions in zip(masses, batched, strict=True):
            reconstructed = 1_000_000.0 * np.log(mass) / 10.0
            expected = np.floor(reconstructed + HASH_OFFSETS).astype(np.int64)
            np.testing.assert_array_equal(positions, expected)
            np.testing.assert_array_equal(mass_bin_positions(float(mass)), expected)

        for first, second in zip(masses[::2], masses[1::2], strict=True):
            first_scaled = 1_000_000.0 * np.log(first) / 10.0
            second_scaled = 1_000_000.0 * np.log(second) / 10.0
            expected = max(0, 8 - abs(math.floor(8 * first_scaled) - math.floor(8 * second_scaled))) / 8.0
            self.assertEqual(same_bin_fraction(float(first), float(second)), expected)

    def test_bonus_keeps_a36_float32_cast_and_add_order(self):
        observed_masses = np.asarray([100.0, 200.0], dtype=np.float64)
        molecule_masses = np.asarray([100.0, 100.1, 200.0], dtype=np.float64)
        molecule_bins = mass_bin_positions_many(molecule_masses)
        candidate_indices = np.asarray([[0, 1, -1], [2, 1, 0]], dtype=np.int64)
        valid = candidate_indices >= 0
        scores = np.asarray([[0.2, -0.7, -np.inf], [-0.4, 0.8, 0.1]], dtype=np.float32)

        adjusted, stats = apply_mass_consistency_bonus(
            scores,
            candidate_indices,
            valid,
            observed_masses,
            molecule_bins,
            query_chunk_size=1,
        )

        expected = scores.copy()
        denominator = np.float32(LOGIT_SCALE)
        for row in range(len(scores)):
            for column in np.flatnonzero(valid[row]):
                fraction = np.float32(
                    np.count_nonzero(
                        mass_bin_positions(observed_masses[row])
                        == molecule_bins[candidate_indices[row, column]]
                    )
                    / len(HASH_OFFSETS)
                )
                expected[row, column] += fraction / denominator
        np.testing.assert_array_equal(adjusted[valid], expected[valid])
        self.assertEqual(adjusted[0, 2], scores[0, 2])
        self.assertEqual(stats["target_or_score_pruning"], 0)

    def test_positional_shortlist_preserves_order_and_uses_verified_exact_smiles(self):
        source_smiles = ("CCO", "C")
        identities = tuple(self._i14(smiles) for smiles in source_smiles)
        identity_to_smiles = dict(zip(identities, source_smiles, strict=True))
        shortlist = ((identities[0], 0.25), (identities[1], -0.5))
        observed_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("C", sanitize=True)))

        result = score_mass_consistent_shortlist(observed_mass, shortlist, identity_to_smiles)

        exact_masses = np.asarray([
            Descriptors.ExactMolWt(Chem.MolFromSmiles(identity_to_smiles[i14], sanitize=True))
            for i14, _ in shortlist
        ], dtype=np.float64)
        bins = mass_bin_positions_many(exact_masses)
        observed_bins = mass_bin_positions(observed_mass)
        scores = np.asarray([score for _, score in shortlist], dtype=np.float32)
        fractions = np.count_nonzero(bins == observed_bins[None, :], axis=1).astype(np.float32)
        bonuses = (fractions / np.float32(len(HASH_OFFSETS))) / np.float32(LOGIT_SCALE)
        expected = scores.copy()
        expected += bonuses
        self.assertEqual(len(result), len(shortlist))
        np.testing.assert_array_equal(np.asarray(result, dtype=np.float32), expected)

    def test_positional_shortlist_rejects_invalid_mass_identity_mapping_and_scores(self):
        i14 = self._i14("C")
        valid_mapping = {i14: "C"}
        valid_shortlist = ((i14, 0.25),)
        for invalid_mass in (None, True, 0.0, float("nan"), float("inf")):
            with self.subTest(invalid_mass=invalid_mass), self.assertRaises(ValueError):
                score_mass_consistent_shortlist(invalid_mass, valid_shortlist, valid_mapping)
        with self.assertRaisesRegex(ValueError, "missing I14"):
            score_mass_consistent_shortlist(12.0, valid_shortlist, {})
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            score_mass_consistent_shortlist(12.0, valid_shortlist, {i14: "O"})
        with self.assertRaisesRegex(ValueError, "invalid uppercase I14"):
            score_mass_consistent_shortlist(12.0, (("not-an-i14", 0.25),), {})
        with self.assertRaisesRegex(ValueError, "repeats I14"):
            score_mass_consistent_shortlist(12.0, ((i14, 0.1), (i14, 0.2)), valid_mapping)
        with self.assertRaisesRegex(ValueError, "cosine score"):
            score_mass_consistent_shortlist(12.0, ((i14, float("nan")),), valid_mapping)
        with self.assertRaisesRegex(ValueError, "sanitized source SMILES"):
            score_mass_consistent_shortlist(12.0, ((i14, 0.1),), {i14: "not-smiles("})


if __name__ == "__main__":
    unittest.main()
