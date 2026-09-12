import copy
import json
import math
import pickle

import pytest

import SpecEmbedding.utils.grouped_retrieval_inputs as inputs
from SpecEmbedding.utils.grouped_retrieval_io import file_sha256, write_json_exclusive
from SpecEmbedding.utils.retrieval_validation import build_validation_index
from tests.test_grouped_retrieval import manifest
from tests.test_retrieval_validation import spectrum


def raw_queries(m):
    rows = []
    for q, smiles in zip(m['queries'], ('CCO', 'CCN', 'CCC', 'CCO', 'CC'), strict=True):
        row = spectrum(smiles)
        for key, value in {'identifier': q['query_id'], 'fold': q['official_fold'], 'adduct': q['adduct'],
                           'simulation_challenge': q['simulation_challenge'], 'collision_energy': q['collision_energy_raw'],
                           'instrument_type': q['instrument_raw']}.items():
            row.set(key, value)
        rows.append(row)
    return rows


def pools():
    return {'CCO': ['CCC', 'OCC', 'CCO', 'CC'], 'CCN': ['CCC'], 'CCC': ['CCC'], 'CC': []}


def test_source_aliases_rejections_no_target_and_empty_pool_keep_all_queries():
    m = manifest()
    raw = raw_queries(m)
    inputs.bind_raw_queries(raw, m)
    rejected = {'CCO': [{'candidate_index': 3, 'smiles': 'CC'}]}
    index = build_validation_index(raw, pools(), [], rejected, {'max_len': 8, 'show_progress_bar': False})
    records = inputs.candidate_query_metadata(raw, pools(), index)
    assert len(records) == 5
    assert records[0]['candidate_count'] == 4 and records[0]['eligible_candidate_count'] == 3
    assert index['source_positions'][0].tolist() == [0, 1, 2]
    assert index['positive_mask'][0].tolist() == [False, True, True]  # both 2D aliases remain
    assert records[1]['target_present_source'] is False
    assert records[4]['candidate_count'] == records[4]['eligible_candidate_count'] == 0
    assert records[0]['candidate_pool_sha256'] == records[3]['candidate_pool_sha256']
    assert records[0]['positive_mask_sha256'] == records[3]['positive_mask_sha256']
    changed = pools()
    changed['CCO'] = ['OCC', 'CCC', 'CCO', 'CC']
    altered = build_validation_index(raw, changed, [], rejected, {'max_len': 8, 'show_progress_bar': False})
    assert inputs.candidate_query_metadata(raw, changed, altered)[0]['candidate_pool_sha256'] != records[0]['candidate_pool_sha256']


@pytest.mark.parametrize('change', ['order', 'ce_imputation', 'instrument', 'fold', 'simulation', 'adduct', 'missing'])
def test_processed_metadata_drift_rejected_before_candidate_preparation(change):
    m = manifest()
    rows = raw_queries(m)
    if change == 'order':
        rows.reverse()
    elif change == 'missing':
        rows.pop()
    else:
        field, value = {'ce_imputation': ('collision_energy', 20), 'instrument': ('instrument_type', 'QTOF'),
                        'fold': ('fold', 'val'), 'simulation': ('simulation_challenge', False),
                        'adduct': ('adduct', '[M+Na]+')}[change]
        rows[0].set(field, value)
    with pytest.raises(ValueError):
        inputs.bind_raw_queries(rows, m)


def test_prepare_load_exact_source_binding_and_immutable_outputs(tmp_path, monkeypatch):
    m = manifest()
    m['source'] = {'sha256': 'official_source'}
    data = tmp_path / 'data'
    data.mkdir()
    query_file = tmp_path / 'queries.json'
    write_json_exclusive(query_file, m)
    for name, value in [('test.pkl', raw_queries(m)), ('candidates_mass.pkl', pools())]:
        with (data / name).open('wb') as stream:
            pickle.dump(value, stream)
    (data / 'invalid_graph_mass.jsonl').write_text('')
    report = {'outputs': {'fixture': 'synthetic'}, 'sources': {'MassSpecGym1.5.tsv': {'sha256': 'official_source'}},
              'candidate_audits': {'mass': {'graph_rejections': {'sha256': file_sha256(data / 'invalid_graph_mass.jsonl')}}}}
    (data / 'dataset_manifest.json').write_text(json.dumps(report))
    monkeypatch.setattr(inputs, 'OFFICIAL_COUNTS', m['split_counts'])
    monkeypatch.setattr(inputs, 'verify_dataset', lambda *args: copy.deepcopy(report))
    output = tmp_path / 'test_input'
    receipt = inputs.prepare_test_inputs(data, query_file, 'mass', {'max_len': 8, 'show_progress_bar': False}, output, workers=1)
    index, loaded, loaded_receipt = inputs.load_test_inputs(output, query_file)
    assert loaded == m and loaded_receipt == receipt
    assert receipt['queries'] == 5 and receipt['excluded_test_queries'] == []
    assert index['raw_query_indices'] == [0, 1, 2, 3, 4]
    assert receipt['forcing'] is False and receipt['limit'] == 0
    with pytest.raises(FileExistsError):
        inputs.prepare_test_inputs(data, query_file, 'mass', {'max_len': 8}, output, workers=1)
    (data / 'invalid_graph_mass.jsonl').write_text('{}')
    with pytest.raises(ValueError, match='fingerprint changed'):
        inputs.load_test_inputs(output, query_file)


def test_validation_exclusion_list_cannot_be_applied_to_test():
    m = manifest()
    raw = raw_queries(m)
    index = build_validation_index(raw, pools(), [1], {}, {'max_len': 8, 'show_progress_bar': False})
    with pytest.raises(ValueError, match='cannot apply validation exclusions'):
        inputs.candidate_query_metadata(raw, pools(), index)


def test_pickle_nan_represents_original_missing_instrument_without_changing_raw_data():
    m = manifest()
    raw = raw_queries(m)
    raw[4].set('instrument_type', float('nan'))
    raw[1].set('collision_energy', float('nan'))
    inputs.bind_raw_queries(raw, m)
    assert math.isnan(raw[4].get('instrument_type'))
    assert math.isnan(raw[1].get('collision_energy'))
    # Missing is never allowed to replace a known official condition.
    raw[0].set('instrument_type', float('nan'))
    with pytest.raises(ValueError, match='q0'):
        inputs.bind_raw_queries(raw, m)


def test_audited_invalid_graph_keeps_source_position_and_explicit_unavailable_identity():
    raw = raw_queries(manifest())
    candidates = pools()
    candidates['CCO'] = ['CCC', 'OCC', 'CCO', 'not-a-molecule']
    rejected = {'CCO': [{'candidate_index': 3, 'smiles': 'not-a-molecule'}]}
    index = build_validation_index(raw, candidates, [], rejected, {'max_len': 8, 'show_progress_bar': False})
    records = inputs.candidate_query_metadata(raw, candidates, index)
    assert records[0]['candidate_count'] == 4 and records[0]['eligible_candidate_count'] == 3
    assert records[0]['source_identity_unavailable_count'] == 1
    assert records[0]['target_present_source'] is True
    assert index['source_positions'][0].tolist() == [0, 1, 2]
    assert index['positive_mask'][0].tolist() == [False, True, True]
