import os

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

import SpecEmbedding.utils.grouped_retrieval_encoding as grouped_encoding
from SpecEmbedding.utils.grouped_retrieval import grouped_metrics
from SpecEmbedding.utils.grouped_retrieval_encoding import encode_test_scores
from SpecEmbedding.utils.grouped_retrieval_inputs import candidate_query_metadata
from SpecEmbedding.utils.grouped_retrieval_prediction import prediction_conditions, records_from_scores
from SpecEmbedding.utils.retrieval_validation import PROTOCOL, build_validation_index, retrieval_metrics
from tests.test_grouped_retrieval import manifest as grouped_manifest
from tests.test_grouped_retrieval_inputs import pools, raw_queries


class Molecules(Dataset):
    def __init__(self, order, access_log=None):
        self.order = order
        self.access_log = access_log

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        value = self.order[index]
        if self.access_log is not None:
            self.access_log.append((os.getpid(), index))
        return {'mol_graph': torch.tensor([float(value + 1), 0.]), 'indices': value}


class DummyModel(torch.nn.Module):
    def __init__(self, *, fail_spectrum=False, fail_spectrum_at=None):
        super().__init__()
        self.fail_spectrum = fail_spectrum
        self.fail_spectrum_at = fail_spectrum_at
        self.molecule_calls = 0
        self.spectrum_calls = 0
        self.adduct_ids = []

    def encode_mol(self, values, normalize=True):
        self.molecule_calls += 1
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
        'query_metadata': [
            {'query_id': 'query0', 'target_smiles': 'query0', 'target_identity_2d': 'identity0'},
            {'query_id': 'query1', 'target_smiles': 'query1', 'target_identity_2d': 'identity1'},
        ],
    }
    manifest = {'queries': [{'query_id': 'query0', 'adduct': '[M+H]+'},
                           {'query_id': 'query1', 'adduct': '[M+Na]+'}]}
    return index, manifest


def settings():
    return {'mol_batch_size': 2, 'spec_batch_size': 1, 'num_workers': 0}


def test_zero_worker_grouped_encoding_matches_serial_scores_and_ranks_without_worker_loader(monkeypatch):
    index, manifest = index_and_manifest()
    access_log = []
    original_loader = grouped_encoding.DataLoader
    loader_calls = []

    def serial_loader(*args, **kwargs):
        assert kwargs.get('num_workers') == 0
        assert 'multiprocessing_context' not in kwargs
        loader_calls.append(kwargs)
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(grouped_encoding, 'DataLoader', serial_loader)
    result = encode_test_scores(
        DummyModel(), torch.device('cpu'), index, settings(),
        molecules=Molecules([0, 1, 2], access_log=access_log),
        model_kind='fingerprint', final_dim=3, manifest=manifest)

    assert result['execution_error'] is None
    assert result['molecule_visited'].tolist() == [True, True, True]
    assert [index for pid, index in access_log] == [0, 1, 2]
    assert {pid for pid, _ in access_log} == {os.getpid()}
    assert len(loader_calls) == 2

    # Independent serial reference for the same synthetic embeddings and fixed candidate rows.
    reference_molecules = torch.tensor([[1., 0., 0.], [2., 0., 0.], [3., 0., 0.]])
    reference_spectra = torch.ones((2, 3))
    candidate_ids = index['candidate_indices']
    reference_scores = torch.einsum(
        'bd,bkd->bk', reference_spectra,
        reference_molecules[candidate_ids.clamp_min(0)])
    valid = candidate_ids >= 0
    reference_scores = reference_scores.masked_fill(~valid, float('nan'))
    torch.testing.assert_close(result['scores'], reference_scores, equal_nan=True)
    assert torch.equal(result['candidate_predicted'], valid)

    positives = torch.tensor([[True, False, False], [True, False, False]])
    actual_metrics, actual_ranks = retrieval_metrics(result['scores'], positives, valid)
    reference_metrics, reference_ranks = retrieval_metrics(reference_scores, positives, valid)
    assert actual_ranks.tolist() == reference_ranks.tolist() == [2, 1]
    assert actual_metrics == reference_metrics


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
    assert all('smiles' not in query for query in manifest['queries'])
    model = DummyModel()
    result = encode_test_scores(
        model, torch.device('cpu'), index, settings(), molecules=Molecules([0, 1, 2]),
        model_kind='fingerprint', final_dim=3, manifest=manifest,
        adduct_settings={'adducts': ['[M+H]+', '[M+Na]+'], 'unknown_id': 2, 'unknown_policy': 'identity'})
    assert result['execution_error'] is None
    assert model.adduct_ids == [0, 1]


def test_ce_only_grouped_encoder_passes_raw_float32_ce_without_adduct():
    class CEOnlyDummyModel(DummyModel):
        def __init__(self):
            super().__init__()
            self.collision_energy = []
            self.collision_energy_known = []

        def encode_spec(self, mz, intensity, mask, normalize=True, *, adduct_ids=None,
                        collision_energy=None, collision_energy_known=None):
            if adduct_ids is not None:
                raise AssertionError('CE-only grouped inference passed adduct IDs to the model')
            self.spectrum_calls += 1
            self.collision_energy.extend(collision_energy.detach().cpu().tolist())
            self.collision_energy_known.extend(collision_energy_known.detach().cpu().tolist())
            return torch.ones((len(mz), 3), dtype=torch.float32, device=mz.device)

    manifest = grouped_manifest()
    raw = raw_queries(manifest)
    candidates = pools()
    index = build_validation_index(
        raw, candidates, [], {}, {'max_len': 8, 'show_progress_bar': False})
    index.update(candidate_type='mass', query_metadata=candidate_query_metadata(raw, candidates, index))
    model = CEOnlyDummyModel()
    ce_only_settings = {
        'schema': 'msalign_v2_ce_only_v1', 'collision_energy_dim': 64,
        'collision_energy_encoding': 'sinusoidal',
        'collision_energy_input': 'raw_reported_float32',
        'collision_energy_scale_divisor': 100.0,
        'collision_energy_unknown_policy': 'learned',
        'collision_energy_unknown_std': 0.02, 'initialization_seed': 3500042,
    }
    result = encode_test_scores(
        model, torch.device('cpu'), index, settings(),
        molecules=Molecules(range(len(index['mol_smiles']))), model_kind='fingerprint',
        final_dim=3, manifest=manifest,
        spectrum_conditioning=ce_only_settings,
    )
    expected = [
        float(torch.tensor(float(query['collision_energy_raw']), dtype=torch.float32).item())
        if query['collision_energy_raw'] is not None else float('nan')
        for query in manifest['queries']
    ]
    assert result['execution_error'] is None
    assert model.adduct_ids == []
    assert model.collision_energy_known == [value is not None for value in
                                             (query['collision_energy_raw'] for query in manifest['queries'])]
    assert all((torch.isnan(torch.tensor(actual)) and torch.isnan(torch.tensor(wanted)))
               or actual == wanted for actual, wanted in zip(model.collision_energy, expected, strict=True))
    conditions = prediction_conditions(manifest, spectrum_conditioning=ce_only_settings)
    records = records_from_scores(
        result['scores'], result['candidate_predicted'], result['query_encoded'], result['failure_reasons'],
        index, manifest, checkpoint_sha256='a' * 64,
        evaluator={'protocol': PROTOCOL, 'sha256': 'b' * 64}, conditions=conditions)
    assert records[0]['adduct'] == manifest['queries'][0]['adduct']
    assert records[0]['adduct_actual'] is None and records[0]['adduct_used'] is None
    assert records[0]['collision_energy_model_input_raw_float32'] == expected[0]
    assert records[0]['collision_energy_encoding_argument_float32'] == float(
        (torch.tensor(expected[0], dtype=torch.float32) / 100.0).item())
    assert records[0]['collision_energy_encoding_transform'] == (
        'raw_reported_float32_divided_by_100_numeric_scale_only')


@pytest.mark.parametrize('mutation, message', [
    ('missing_target', 'canonical target fields are incomplete'),
    ('missing_identity', 'canonical target fields are incomplete'),
    ('metadata_count', 'complete manifest, sequence, and metadata rows'),
    ('smiles_mismatch', 'canonical target SMILES differ'),
    ('sequence_order', 'canonical target SMILES differ'),
    ('query_id_mismatch', 'identity/order differs'),
])
def test_canonical_query_binding_fails_before_any_model_forward(mutation, message):
    index, manifest = index_and_manifest()
    if mutation == 'missing_target':
        del index['query_metadata'][0]['target_smiles']
    elif mutation == 'missing_identity':
        del index['query_metadata'][0]['target_identity_2d']
    elif mutation == 'metadata_count':
        index['query_metadata'].pop()
    elif mutation == 'smiles_mismatch':
        index['sequences'][0]['smiles'] = 'different-target'
    elif mutation == 'sequence_order':
        index['sequences'][0], index['sequences'][1] = index['sequences'][1], index['sequences'][0]
    else:
        index['query_metadata'][0]['query_id'] = 'different-query'
    model = DummyModel()
    with pytest.raises(ValueError, match=message):
        encode_test_scores(
            model, torch.device('cpu'), index, settings(), molecules=Molecules([0, 1, 2]),
            model_kind='fingerprint', final_dim=3, manifest=manifest)
    assert model.molecule_calls == 0
    assert model.spectrum_calls == 0


def test_condition_only_manifest_runs_through_grouped_output_with_full_denominator():
    manifest = grouped_manifest()
    raw = raw_queries(manifest)
    candidates = pools()
    index = build_validation_index(raw, candidates, [], {}, {'max_len': 8, 'show_progress_bar': False})
    index.update(candidate_type='mass', query_metadata=candidate_query_metadata(raw, candidates, index))
    model = DummyModel()
    result = encode_test_scores(
        model, torch.device('cpu'), index, {'mol_batch_size': 2, 'spec_batch_size': 2, 'num_workers': 0},
        molecules=Molecules(range(len(index['mol_smiles']))), model_kind='fingerprint', final_dim=3,
        manifest=manifest,
        adduct_settings={'adducts': ['[M+H]+', '[M+Na]+'], 'unknown_id': 2, 'unknown_policy': 'identity'},
    )
    assert result['execution_error'] is None
    assert result['query_encoded'].tolist() == [True] * len(manifest['queries'])
    assert result['candidate_predicted'].sum().item() == int((index['candidate_indices'] >= 0).sum())
    assert model.adduct_ids == [0, 0, 1, 1, 0]

    records = records_from_scores(
        result['scores'], result['candidate_predicted'], result['query_encoded'], result['failure_reasons'],
        index, manifest, checkpoint_sha256='a' * 64,
        evaluator={'protocol': PROTOCOL, 'sha256': 'b' * 64},
        conditions=prediction_conditions(
            manifest,
            adduct_settings={'adducts': ['[M+H]+', '[M+Na]+'], 'unknown_id': 2, 'unknown_policy': 'identity'},
        ),
    )
    full = grouped_metrics(records, manifest)[0]['metrics']
    assert len(records) == len(manifest['queries']) == full['queries'] == 5
    assert full['failed_queries'] == 1
    assert records[0]['adduct_actual'] == manifest['queries'][0]['adduct']
    assert records[0]['adduct_source'] == 'observed_manifest'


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
