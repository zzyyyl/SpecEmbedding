"""Attach observed adducts without changing peak/graph augmentation or candidate sampling."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from SpecEmbedding.utils.adduct_metadata import SpectrumMetadata, require


@dataclass
class AdductAlignmentBatch:
    anchor: tuple
    raw_query_indices: torch.Tensor
    adduct_ids: torch.Tensor


@dataclass
class SpectrumConditionAlignmentBatch:
    anchor: tuple
    raw_query_indices: torch.Tensor
    adduct_ids: torch.Tensor
    collision_energy: torch.Tensor
    collision_energy_known: torch.Tensor


def bind_candidate_adducts(dataset, metadata):
    from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset

    require(isinstance(dataset, CandidateAlignDataset) and isinstance(metadata, SpectrumMetadata)
            and metadata.payload['split'] == 'train', 'Adduct candidate binding requires full training metadata')
    require(not hasattr(dataset, 'spectrum_metadata'), 'Candidate adduct inputs are already bound')
    require(metadata.provenance['source']['dataset_manifest_sha256'] == dataset.provenance['dataset_manifest_sha256'],
            'Candidate/adduct dataset manifests differ')
    mapping, ids = metadata.bind_dataset(dataset.base)
    require(np.array_equal(mapping, dataset.raw_query_indices), 'Candidate/adduct raw query mappings differ')
    ids.setflags(write=False)
    dataset.spectrum_metadata, dataset.adduct_ids_by_dataset = metadata, ids
    dataset.provenance['spectrum_metadata'] = metadata.provenance


class AdductAlignmentDataset(Dataset):
    """The ordinary full validation loss path, preserving the parent's item construction."""

    def __init__(self, base, metadata):
        require(isinstance(metadata, SpectrumMetadata) and metadata.payload['split'] == 'val',
                'Adduct validation requires explicitly bound validation metadata')
        self.base, self.spectrum_metadata = base, metadata
        self.raw_query_indices, self.adduct_ids = metadata.bind_dataset(base)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return self.base[index], int(self.raw_query_indices[index]), int(self.adduct_ids[index])


def adduct_align_collate_fn(items):
    from SpecEmbedding.data.datasets_align import align_collate_fn
    require(bool(items), 'Empty adduct validation batch')
    anchors, raw, ids = zip(*items, strict=True)
    require(all(item[0].shape[0] == 1 for item in anchors), 'Adduct binding requires exactly one view per query')
    return AdductAlignmentBatch(align_collate_fn(anchors), torch.tensor(raw, dtype=torch.long),
                                torch.tensor(ids, dtype=torch.long))


def bind_candidate_spectrum_conditions(dataset, metadata):
    """Bind the complete A26 condition row order to a candidate dataset."""
    from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset
    from SpecEmbedding.utils.spectrum_condition_metadata import SpectrumConditionMetadata

    require(isinstance(dataset, CandidateAlignDataset) and isinstance(metadata, SpectrumConditionMetadata)
            and metadata.payload['split'] == 'train',
            'Spectrum condition candidate binding requires full training metadata')
    require(not hasattr(dataset, 'spectrum_condition_metadata'),
            'Spectrum condition inputs are already bound')
    require(metadata.provenance['source']['dataset_manifest_sha256'] == dataset.provenance['dataset_manifest_sha256'],
            'Candidate/condition dataset manifests differ')
    mapping, adducts, ces, known = metadata.bind_dataset(dataset.base)
    require(np.array_equal(mapping, dataset.raw_query_indices),
            'Candidate/condition raw query mappings differ')
    adducts.setflags(write=False)
    ces.setflags(write=False)
    known.setflags(write=False)
    dataset.spectrum_condition_metadata = metadata
    dataset.adduct_ids_by_dataset = adducts
    dataset.collision_energy_by_dataset = ces
    dataset.collision_energy_known_by_dataset = known
    dataset.provenance['spectrum_condition_metadata'] = metadata.provenance


class SpectrumConditionAlignmentDataset(Dataset):
    """Full validation loss dataset with explicit adduct and CE inputs."""

    def __init__(self, base, metadata):
        from SpecEmbedding.utils.spectrum_condition_metadata import SpectrumConditionMetadata
        require(isinstance(metadata, SpectrumConditionMetadata) and metadata.payload['split'] == 'val',
                'Spectrum condition validation requires explicitly bound validation metadata')
        self.base, self.spectrum_condition_metadata = base, metadata
        (self.raw_query_indices, self.adduct_ids, self.collision_energy,
         self.collision_energy_known) = metadata.bind_dataset(base)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return (self.base[index], int(self.raw_query_indices[index]), int(self.adduct_ids[index]),
                float(self.collision_energy[index]), bool(self.collision_energy_known[index]))


def spectrum_condition_align_collate_fn(items):
    from SpecEmbedding.data.datasets_align import align_collate_fn
    require(bool(items), 'Empty spectrum condition validation batch')
    anchors, raw, adducts, ces, known = zip(*items, strict=True)
    require(all(item[0].shape[0] == 1 for item in anchors),
            'Spectrum condition binding requires exactly one view per query')
    return SpectrumConditionAlignmentBatch(
        align_collate_fn(anchors), torch.tensor(raw, dtype=torch.long),
        torch.tensor(adducts, dtype=torch.long), torch.tensor(ces, dtype=torch.float32),
        torch.tensor(known, dtype=torch.bool))


def validate_bound_adducts(metadata, raw, ids):
    require(isinstance(metadata, SpectrumMetadata) and isinstance(raw, torch.Tensor) and isinstance(ids, torch.Tensor)
            and raw.dtype == ids.dtype == torch.long and raw.device.type == ids.device.type == 'cpu'
            and raw.ndim == ids.ndim == 1 and raw.shape == ids.shape, 'Missing or malformed bound adduct batch')
    positions = np.searchsorted(metadata.raw_query_indices, raw.numpy())
    require(np.all(positions < len(metadata.rows)), 'Adduct batch raw query is outside the bound split')
    require(np.array_equal(metadata.raw_query_indices[positions], raw.numpy())
            and np.array_equal(metadata.adduct_ids[positions], ids.numpy()), 'Adduct batch query/ID binding mismatch')


def validate_bound_spectrum_conditions(metadata, raw, adducts, ces, known):
    from SpecEmbedding.utils.spectrum_condition_metadata import SpectrumConditionMetadata
    require(isinstance(metadata, SpectrumConditionMetadata) and isinstance(raw, torch.Tensor)
            and isinstance(adducts, torch.Tensor) and isinstance(ces, torch.Tensor)
            and isinstance(known, torch.Tensor) and raw.dtype == adducts.dtype == torch.long
            and ces.dtype == torch.float32 and known.dtype == torch.bool
            and all(value.device.type == 'cpu' for value in (raw, adducts, ces, known))
            and raw.ndim == adducts.ndim == ces.ndim == known.ndim == 1
            and raw.shape == adducts.shape == ces.shape == known.shape,
            'Missing or malformed spectrum condition batch')
    positions = np.searchsorted(metadata.raw_query_indices, raw.numpy())
    require(np.all(positions < len(metadata.rows)), 'Spectrum condition raw query is outside the bound split')
    expected_ce = metadata.collision_energy[positions]
    actual_known = metadata.collision_energy_known[positions]
    require(np.array_equal(metadata.raw_query_indices[positions], raw.numpy())
            and np.array_equal(metadata.adduct_ids[positions], adducts.numpy())
            and np.array_equal(actual_known, known.numpy())
            and np.array_equal(np.isnan(expected_ce), np.isnan(ces.numpy()))
            and np.array_equal(np.nan_to_num(expected_ce), np.nan_to_num(ces.numpy())),
            'Spectrum condition query/adduct/CE binding mismatch')


def forward_alignment_batch(model, batch, device, *, adduct_ids=None, collision_energy=None,
                            collision_energy_known=None):
    if isinstance(batch, SpectrumConditionAlignmentBatch):
        require(adduct_ids is None and collision_energy is None and collision_energy_known is None,
                'Duplicate spectrum condition batch input')
        adduct_ids, collision_energy, collision_energy_known = (
            batch.adduct_ids, batch.collision_energy, batch.collision_energy_known)
        batch = batch.anchor
    if isinstance(batch, AdductAlignmentBatch):
        require(adduct_ids is None and collision_energy is None and collision_energy_known is None,
                'Duplicate adduct batch input')
        adduct_ids, batch = batch.adduct_ids, batch.anchor
    mz, intensity, mask, molecules, labels = batch
    conditioner = getattr(model, 'spectrum_conditioning', None)
    ce_only = getattr(conditioner, 'mode', None) == 'ce_only'
    # Candidate/validation batches retain observed adducts for binding and
    # provenance, but CE-only must never expose them as model inputs.
    kwargs = {} if adduct_ids is None or ce_only else {'adduct_ids': adduct_ids.to(device)}
    if collision_energy is not None:
        require(collision_energy_known is not None, 'Collision-energy mask is required with condition values')
        kwargs['collision_energy'] = collision_energy.to(device)
        kwargs['collision_energy_known'] = collision_energy_known.to(device)
    if ce_only:
        require(collision_energy is not None and collision_energy_known is not None,
                'CE-only model batches require raw CE and an explicit known mask')
    result = model(mz.to(device), intensity.to(device), mask.to(device), molecules.to(device), **kwargs)
    return result, labels, mz.shape[0]


class AdductValidationSpectra(Dataset):
    def __init__(self, base, index, metadata):
        require(isinstance(metadata, SpectrumMetadata), 'Validation adduct metadata has not been verified')
        self.base = base
        self.adduct_ids = metadata.bind_index(index)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return {**self.base[index], 'adduct_id': int(self.adduct_ids[index])}


class SpectrumConditionValidationSpectra(Dataset):
    def __init__(self, base, index, metadata):
        from SpecEmbedding.utils.spectrum_condition_metadata import SpectrumConditionMetadata
        require(isinstance(metadata, SpectrumConditionMetadata),
                'Validation spectrum condition metadata has not been verified')
        self.base = base
        self.adduct_ids, self.collision_energy, self.collision_energy_known = metadata.bind_index(index)
        from SpecEmbedding.models_spectrum_conditioning import spectrum_conditioning_kind
        self.conditioning_kind = spectrum_conditioning_kind(metadata.provenance['source']['settings'])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = {
            **self.base[index],
            'collision_energy': float(self.collision_energy[index]),
            'collision_energy_known': bool(self.collision_energy_known[index]),
        }
        if self.conditioning_kind != 'ce_only':
            item['adduct_id'] = int(self.adduct_ids[index])
        return item
