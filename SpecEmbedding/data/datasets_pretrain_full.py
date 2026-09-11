"""Full-query spectrum pairs for a future audited pretraining stage.

This component does not relax the formal alignment entry's weight restrictions.
Every raw training query is an anchor; additional positive views do not replace
anchors or add held-out spectra. Pair choices are independent of worker order.
"""

from collections import defaultdict
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
import torch

from SpecEmbedding.data.datasets import TrainDataset


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


class SpectrumPair(NamedTuple):
    mz: torch.Tensor
    intensity: torch.Tensor
    mask: torch.Tensor
    label: int
    raw_query: int
    partner_query: int
    augmented: bool


class SpectrumPairBatch(NamedTuple):
    mz: torch.Tensor
    intensity: torch.Tensor
    mask: torch.Tensor
    labels: torch.Tensor
    raw_queries: torch.Tensor
    partner_queries: torch.Tensor
    augmented: torch.Tensor


class FullSpectrumPairDataset(TrainDataset):
    """Preserve every anchor while choosing augmentation or a replicate positive.

    Explicit raw identity/SMILES lists bind tokenized identity groups back to raw
    training order. The caller must verify their provenance against raw inputs;
    this class verifies the complete mapping, not external file provenance.
    With ``prob`` probability, two independent legacy spectral augmentations of
    the anchor are used. Otherwise pair the unchanged anchor with an unchanged
    distinct replicate of the same 2D identity; a singleton pairs with itself.
    The two views always represent one anchor visit, including singleton pairs.
    Set the epoch before creating an iterator and use non-persistent workers so
    each worker receives it. Pair choices, not augmented peak values, are order
    independent; the original augmentation uses each worker's NumPy RNG.
    """

    def __init__(self, *, data, keys, raw_identities, raw_smiles, expected_queries,
                 forbidden_identities, seed, augment_config):
        count = _integer(expected_queries, 'expected_queries', 1)
        self.seed = _integer(seed, 'seed', 0)
        self.epoch = None
        keys = list(keys)
        if len(set(keys)) != len(keys) or set(keys) != set(data) or not keys:
            raise ValueError('Pretraining keys must cover every training identity exactly once')
        if len(raw_identities) != count or len(raw_smiles) != count:
            raise ValueError('Pretraining raw metadata does not match the full query count')
        if set(keys) & set(forbidden_identities):
            raise ValueError('Held-out identity in pretraining inputs')
        probability = augment_config['prob']
        if (isinstance(probability, bool) or not isinstance(probability, Real)
                or not np.isfinite(probability) or not 0 <= probability <= 1):
            raise ValueError('Spectral augmentation probability must be in [0, 1]')
        super().__init__(data=data, keys=keys, n_views=2, is_augment=True, augment_config=dict(augment_config))
        self.identities = tuple(raw_identities)
        label_ids = {key: i for i, key in enumerate(keys)}
        positions = defaultdict(list)
        self._locations = []
        for raw_query, (identity, smiles) in enumerate(zip(raw_identities, raw_smiles, strict=True)):
            if not isinstance(identity, str) or not identity or identity not in data:
                raise ValueError('Missing or unbound raw training identity')
            offset = len(positions[identity])
            if offset >= len(data[identity]) or data[identity][offset]['smiles'] != smiles:
                raise ValueError('Tokenized spectrum differs from raw identity/SMILES order')
            positions[identity].append(raw_query)
            self._locations.append((identity, offset, label_ids[identity]))
        if set(positions) != set(data) or any(len(positions[key]) != len(data[key]) for key in keys):
            raise ValueError('Pretraining mapping duplicated or lost training spectra')
        self._locations = tuple(self._locations)
        self._positions = {k: tuple(v) for k, v in positions.items()}

    @property
    def length(self):
        return len(self._locations)

    def set_epoch(self, epoch):
        self.epoch = _integer(epoch, 'epoch', 1)

    def pair_indices(self, index):
        if self.epoch is None:
            raise RuntimeError('Set the pretraining epoch before iterating')
        index = _integer(index, 'raw_query', 0)
        if index >= len(self):
            raise IndexError(index)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        augmented = bool(rng.random() < self.augment_config['prob'])
        identity, offset, _ = self._locations[index]
        replicas = self._positions[identity]
        partner = index
        if not augmented and len(replicas) > 1:
            slot = int(rng.integers(len(replicas) - 1))
            partner = replicas[slot + (slot >= offset)]
        return index, partner, augmented

    def __getitem__(self, index):
        raw_query, partner_query, augmented = self.pair_indices(index)
        identity, offset, label = self._locations[raw_query]
        sequence = self._data[identity][offset]
        if augmented:
            views = (self.aug(sequence), self.aug(sequence))
        else:
            other_identity, other_offset, _ = self._locations[partner_query]
            if other_identity != identity:
                raise RuntimeError('Pretraining positive crossed identities')
            views = (sequence, self._data[other_identity][other_offset])
        return SpectrumPair(
            torch.stack([torch.tensor(v['mz'], dtype=torch.float32) for v in views]),
            torch.stack([torch.tensor(v['intensity'], dtype=torch.float32) for v in views]),
            torch.stack([torch.tensor(v['mask'], dtype=torch.bool) for v in views]),
            label, raw_query, partner_query, augmented)


def spectrum_pair_collate(examples):
    if not examples:
        raise ValueError('Empty pretraining batch')
    return SpectrumPairBatch(
        *(torch.stack([item[k] for item in examples]) for k in range(3)),
        *(torch.tensor([item[k] for item in examples], dtype=torch.long) for k in range(3, 6)),
        torch.tensor([item.augmented for item in examples], dtype=torch.bool))
