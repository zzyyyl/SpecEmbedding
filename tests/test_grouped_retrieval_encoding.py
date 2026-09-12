import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from SpecEmbedding.utils.grouped_retrieval_encoding import encode_test_scores


class Molecules(Dataset):
    def __init__(self, order):
        self.order = order

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        value = self.order[index]
        return {'mol_graph': torch.tensor([float(value + 1), 0.]), 'indices': value}


class DummyModel(torch.nn.Module):
    def __init__(self, *, fail_spectrum=False, fail_spectrum_at=None):
        super().__init__()
        self.fail_spectrum = fail_spectrum
        self.fail_spectrum_at = fail_spectrum_at
        self.spectrum_calls = 0
        self.adduct_ids = []

    def encode_mol(self, values, normalize=True):
        return torch.nn.functional.pad(values, (0, 1))

    def encode_spec(self, mz, intensity, mask, normalize=True, *, adduct_ids=None):
        self.spectrum_calls += 1
        if self.fail_spectrum or self.spectrum_calls == self.fail_spectrum_at:
            raise RuntimeError('synthetic spectrum failure')
        if adduct_ids is not None:
            self.adduct_ids.extend(adduct_ids.detach().cpu().tolist())
        return torch.ones((len(mz), 3), dtype=torch.float32, device=mz.device)


def index_and_manifest():
    def sequence(smile):
        return {'mz': np.array([1., 0.], dtype=np.float32),
                'intensity': np.array([1., 0.], dtype=np.float32),
                'mask': np.array([False, True]), 'smiles': smile}
    index = {
        'candidate_indices': torch.tensor([[0, 1, -1], [2, -1, -1]], dtype=torch.long),
        'mol_smiles': ['mol0', 'mol1', 'mol2'],
        'sequences': [sequence('query0'), sequence('query1')],
    }
    manifest = {'queries': [{'smiles': 'query0', 'adduct': '[M+H]+'},
                           {'smiles': 'query1', 'adduct': '[M+Na]+'}]}
    return index, manifest


def settings():
    return {'mol_batch_size': 2, 'spec_batch_size': 1, 'num_workers': 0}


def test_molecule_loader_rejects_batch_duplicate_and_preserves_full_query_failure_rows():
    index, manifest = index_and_manifest()
    result = encode_test_scores(
        DummyModel(), torch.device('cpu'), index, settings(), molecules=Molecules([0, 0, 2]),
        model_kind='fingerprint', final_dim=3, manifest=manifest)
    assert result['execution_error']['stage'] == 'molecule_encoding'
    assert result['candidate_predicted'].sum().item() == 0
    assert result['failure_reasons'] == ['molecule_encoding_aborted:ValueError'] * 2


def test_spectrum_failure_keeps_previous_scores_and_marks_remaining_queries():
    index, manifest = index_and_manifest()
    result = encode_test_scores(
        DummyModel(fail_spectrum_at=2), torch.device('cpu'), index, settings(), molecules=Molecules([0, 1, 2]),
        model_kind='fingerprint', final_dim=3, manifest=manifest)
    assert result['execution_error']['stage'] == 'spectrum_encoding_and_scoring'
    assert result['query_encoded'].tolist() == [True, False]
    assert result['candidate_predicted'][0].tolist() == [True, True, False]
    assert torch.isfinite(result['scores'][0, :2]).all()
    assert result['candidate_predicted'][1].tolist() == [False, False, False]
    assert result['failure_reasons'] == [None, 'spectrum_encoding_and_scoring_aborted:RuntimeError']
    assert result['scores'].shape[0] == len(manifest['queries']) == 2


def test_observed_adduct_ids_are_the_only_conditioning_input():
    index, manifest = index_and_manifest()
    model = DummyModel()
    result = encode_test_scores(
        model, torch.device('cpu'), index, settings(), molecules=Molecules([0, 1, 2]),
        model_kind='fingerprint', final_dim=3, manifest=manifest,
        adduct_settings={'adducts': ['[M+H]+', '[M+Na]+'], 'unknown_id': 2, 'unknown_policy': 'identity'})
    assert result['execution_error'] is None
    assert model.adduct_ids == [0, 1]


@pytest.mark.parametrize('kind', ['unknown', 'gine'])
def test_model_input_kind_must_match_fixed_loader(kind):
    index, manifest = index_and_manifest()
    if kind == 'unknown':
        with pytest.raises(ValueError, match='Unknown formal'):
            from SpecEmbedding.utils.grouped_retrieval_encoding import test_molecules
            test_molecules(index, kind)
    else:
        with pytest.raises(ValueError, match='fixed fingerprint'):
            from SpecEmbedding.utils.grouped_retrieval_encoding import test_molecules
            test_molecules(index, kind, graph_cache=None, fingerprint_cache=object())
