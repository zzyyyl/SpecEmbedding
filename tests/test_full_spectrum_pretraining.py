import copy

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from SpecEmbedding.data.datasets_pretrain_full import FullSpectrumPairDataset, spectrum_pair_collate
from SpecEmbedding.loss import SupConLoss


def inputs(prob=0.5):
    identities = ['a', 'b', 'a', 'a', 'c']
    smiles = ['CCO', 'CC', 'OCC', 'CCO', 'CCC']
    data = {}
    for i, (identity, smile) in enumerate(zip(identities, smiles)):
        data.setdefault(identity, []).append({
            'mz': np.array([100+i, 30, 50, 0], dtype=np.float32),
            'intensity': np.array([2, 1, .2, 0], dtype=np.float32),
            'mask': np.array([False, False, False, True]), 'smiles': smile})
    return dict(data=data, keys=['b', 'a', 'c'], raw_identities=identities,
                raw_smiles=smiles, expected_queries=5, forbidden_identities=['held-out'], seed=42,
                augment_config={'prob': prob, 'removal_max': .2, 'removal_intensity': .3,
                                'rate_intensity': .15, 'node_drop_rate': .1, 'edge_mask_rate': .1})


def test_raw_anchors_complete_even_for_reordered_identity_groups_and_final_batch():
    dataset = FullSpectrumPairDataset(**inputs(prob=0))
    assert dataset.length == len(dataset) == 5
    dataset.set_epoch(1)
    loader = DataLoader(dataset, batch_size=2, collate_fn=spectrum_pair_collate, shuffle=False)
    batches = list(loader)
    assert [len(b.raw_queries) for b in batches] == [2, 2, 1]
    assert torch.cat([b.raw_queries for b in batches]).tolist() == list(range(5))
    assert torch.cat([b.mz[:, 0, 0] for b in batches]).tolist() == [100, 101, 102, 103, 104]
    assert torch.cat([b.labels for b in batches]).tolist() == [1, 0, 1, 1, 2]
    for b in batches:
        for anchor, partner in zip(b.raw_queries.tolist(), b.partner_queries.tolist()):
            assert dataset.identities[anchor] == dataset.identities[partner]
            assert (anchor == partner) == (anchor in (1, 4))


def test_choices_reproducible_across_access_order_and_do_not_consume_global_rng():
    dataset = FullSpectrumPairDataset(**inputs())
    dataset.set_epoch(7)
    np.random.seed(2)
    before = np.random.get_state()
    sequential = [dataset.pair_indices(i) for i in range(5)]
    reversed_order = {i: dataset.pair_indices(i) for i in reversed(range(5))}
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert sequential == [reversed_order[i] for i in range(5)]
    epochs = []
    for epoch in range(1, 5):
        dataset.set_epoch(epoch)
        epochs.append([dataset.pair_indices(i) for i in range(5)])
    assert any(value != epochs[0] for value in epochs[1:])


def test_spawn_workers_receive_new_epoch_without_dropping_or_replacing_anchors():
    dataset = FullSpectrumPairDataset(**inputs())
    loader = DataLoader(dataset, batch_size=2, collate_fn=spectrum_pair_collate,
                        num_workers=2, multiprocessing_context='spawn', persistent_workers=False,
                        shuffle=True, generator=torch.Generator().manual_seed(42), timeout=30)
    observed = []
    for epoch in (1, 2):
        dataset.set_epoch(epoch)
        pairs = {}
        for batch in loader:
            for anchor, partner, augmented in zip(batch.raw_queries.tolist(), batch.partner_queries.tolist(),
                                                   batch.augmented.tolist(), strict=True):
                assert anchor not in pairs
                pairs[anchor] = (anchor, partner, augmented)
        assert sorted(pairs) == list(range(len(dataset)))
        assert pairs == {i: dataset.pair_indices(i) for i in range(len(dataset))}
        observed.append(pairs)
    assert observed[0] != observed[1]


def test_augmentation_keeps_precursor_and_never_mutates_fixed_tokens():
    settings = inputs(prob=1)
    original = copy.deepcopy(settings['data'])
    dataset = FullSpectrumPairDataset(**settings)
    dataset.set_epoch(1)
    for i in range(5):
        item = dataset[i]
        assert item.augmented and item.partner_query == i
        assert item.mz[:, 0].tolist() == [100+i, 100+i]
        assert item.intensity[:, 0].tolist() == [2, 2]
        item.mz.zero_()
    for key in original:
        for before, after in zip(original[key], settings['data'][key]):
            for field in ['mz', 'intensity', 'mask']:
                assert np.array_equal(before[field], after[field])


def test_original_supcon_handles_full_batch_multi_positive_and_singleton_tail():
    dataset = FullSpectrumPairDataset(**inputs(prob=0))
    dataset.set_epoch(1)
    criterion = SupConLoss(torch.device('cpu'), temperature=.05, base_temperature=.05)
    for indices in ([0, 2, 3, 1], [4]):
        batch = spectrum_pair_collate([dataset[i] for i in indices])
        features = torch.randn(len(indices), 2, 16, requires_grad=True)
        loss = criterion(features, batch.labels)
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(features.grad).all()


@pytest.mark.parametrize('change,match', [
    ({'keys': ['a', 'a', 'c']}, 'keys'),
    ({'expected_queries': 4}, 'full query count'),
    ({'forbidden_identities': ['b']}, 'Held-out'),
    ({'raw_identities': ['a', 'b', 'x', 'a', 'c']}, 'unbound'),
    ({'raw_smiles': ['wrong', 'CC', 'OCC', 'CCO', 'CCC']}, 'SMILES order'),
    ({'raw_identities': ['a', 'b', 'a', 'c', 'c']}, 'SMILES order'),
    ({'seed': True}, 'seed'),
])
def test_reject_incomplete_or_cross_split_mapping(change, match):
    settings = inputs()
    settings.update(change)
    with pytest.raises(ValueError, match=match):
        FullSpectrumPairDataset(**settings)


@pytest.mark.parametrize('prob', [True, '0.5', None, float('nan'), float('inf'), -0.1, 1.1])
def test_invalid_augmentation_probability_fails_before_iteration(prob):
    with pytest.raises(ValueError, match='probability'):
        FullSpectrumPairDataset(**inputs(prob=prob))


def test_epoch_and_index_bounds_fail_early():
    dataset = FullSpectrumPairDataset(**inputs())
    with pytest.raises(RuntimeError, match='epoch'):
        dataset[0]
    for epoch in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):
            dataset.set_epoch(epoch)
    dataset.set_epoch(1)
    with pytest.raises(ValueError):
        dataset[-1]
    with pytest.raises(IndexError):
        dataset[5]
