"""Hand-calculated failure denominators, raw-condition grouping and fair pairing."""

import copy
import json

import pytest

from SpecEmbedding.utils.grouped_retrieval import (
    build_query_manifest,
    grouped_metrics,
    original_collision_energy,
    paired_group_changes,
    unused_conditions,
    validate_results,
)
from SpecEmbedding.utils.grouped_retrieval_io import (
    compare_reports,
    load_report,
    summarize_files,
    write_json_exclusive,
    write_jsonl_exclusive,
)


def official_rows():
    conditions = [
        ('0', '[M+H]+', 'Orbitrap', 'True'),
        ('', '[M+H]+', 'QTOF', 'False'),
        ('40', '[M+Na]+', 'QTOF', 'False'),
        ('nan', '[M+Na]+', 'Orbitrap', 'False'),
        ('20', '[M+H]+', '', 'False'),
    ]
    rows = [{'identifier': f'q{i}', 'fold': 'test', 'collision_energy': ce, 'adduct': adduct,
             'instrument_type': instrument, 'simulation_challenge': flag}
            for i, (ce, adduct, instrument, flag) in enumerate(conditions)]
    return [rows[0] | {'identifier': 'train0', 'fold': 'train'},
            rows[0] | {'identifier': 'val0', 'fold': 'val'}, *rows]


def manifest(rows=None):
    return build_query_manifest(
        official_rows() if rows is None else rows, expected_counts={'train': 1, 'val': 1, 'test': 5},
        expected_simulation_test=1, expected_missing_ce_test=2,
    )


def predictions(m, kind='mass', checkpoint='a'):
    records = []
    # 1, 2, absent target, 20, execution failure: full R@1=1/5, MRR=(1+.5+.05)/5.
    for i, (q, rank) in enumerate(zip(m['queries'], (1, 2, 0, 20, 0), strict=True)):
        failure = i == 4
        records.append(q | unused_conditions() | {
            'candidate_type': kind, 'checkpoint_sha256': checkpoint * 64,
            'candidate_pool_sha256': f'{i:064x}', 'positive_mask_sha256': 'b' * 64,
            'evaluator_sha256': 'c' * 64, 'evaluator_protocol': 'synthetic_source_order_2d_argsort',
            'candidate_count': 24, 'eligible_candidate_count': 20,
            'predicted_candidate_count': 19 if failure else 20, 'query_encoded': True,
            'target_present_source': i != 2, 'target_present_eligible': i != 2,
            'rank': rank, 'evaluable': not failure,
            'failure_reason': 'nonfinite_candidate_score' if failure else None,
            **{f'hit_at_{k}': 0 < rank <= k for k in (1, 5, 10, 20)},
        })
    return records


def test_original_conditions_define_complete_disjoint_groups_even_when_imputed():
    m = manifest()
    p = predictions(m)
    p[1].update(collision_energy_actual=30.0, collision_energy_source='synthetic_imputation')
    p[3].update(collision_energy_actual=25.0, collision_energy_source='synthetic_imputation')
    groups = {g['name']: g for g in grouped_metrics(p, m)}
    assert [groups[f'ce_{ce}|{adduct}']['queries'] for ce in ('known', 'missing')
            for adduct in ('[M+H]+', '[M+Na]+')] == [2, 1, 1, 1]
    assert groups['simulation_true']['queries'] == 1
    assert groups['simulation_false']['queries'] == 4
    assert groups['instrument_missing']['queries'] == 1
    assert groups['instrument_Orbitrap']['queries'] == 2
    assert groups['instrument_Orbitrap']['metrics'] is None  # fixed min 30
    assert p[1]['collision_energy_raw_missing'] is True
    assert p[0]['collision_energy_raw'] == 0
    for family in ('simulation_partition', 'ce_adduct_partition', 'instrument_view'):
        assert sum(g['queries'] for g in groups.values() if g['family'] == family) == 5


def test_all_queries_count_failures_and_missing_targets_separately():
    m = manifest()
    metric = grouped_metrics(predictions(m), m)[0]['metrics']
    assert metric['queries'] == 5
    assert [metric[f'recall_at_{k}'] for k in (1, 5, 10, 20)] == [0.2, 0.4, 0.4, 0.6]
    assert metric['mrr'] == pytest.approx(0.31)
    assert metric['target_coverage_source'] == 0.8
    assert metric['candidate_prediction_coverage_source'] == pytest.approx(99 / 120)
    assert metric['candidate_prediction_coverage_eligible'] == 0.99
    assert metric['failed_queries'] == 1
    assert metric['failure_reasons'] == {'nonfinite_candidate_score': 1}
    assert metric['supplement_evaluable_only']['queries'] == 4
    assert metric['supplement_evaluable_only']['recall_at_1'] == 0.25
    assert metric['supplement_evaluable_only']['mrr'] == pytest.approx(0.3875)


@pytest.mark.parametrize('bad', ['Inf', '-inf', 'abc'])
def test_invalid_raw_ce_is_not_silently_missing(bad):
    with pytest.raises(ValueError):
        original_collision_energy(bad)


@pytest.mark.parametrize('change', [
    {'identifier': 'q0'}, {'fold': 'validation'}, {'simulation_challenge': 'True'},
    {'adduct': '[M-H]-'}, {'collision_energy': 'unknown'},
])
def test_official_source_drift_refused(change):
    rows = official_rows()
    rows[-1].update(change)
    with pytest.raises(ValueError):
        manifest(rows)


@pytest.mark.parametrize('change', [
    {'rank': 21}, {'rank': 0}, {'hit_at_1': False}, {'hit_at_1': 1},
    {'predicted_candidate_count': 21}, {'evaluable': False}, {'query_encoded': False},
    {'candidate_type': 'random'}, {'checkpoint_sha256': 'd' * 64},
    {'evaluator_sha256': 'e' * 64}, {'evaluator_protocol': 'different_ties'},
    {'collision_energy_actual': 20.0}, {'collision_energy_actual': float('nan'), 'collision_energy_source': 'imputed'},
    {'instrument_actual': 7, 'instrument_source': 'model'},
    {'collision_energy_actual': 10, 'collision_energy_source': 'original'},
])
def test_inconsistent_prediction_cannot_be_reported(change):
    m = manifest()
    rows = predictions(m)
    rows[0].update(change)
    with pytest.raises(ValueError):
        grouped_metrics(rows, m)


def test_failure_requires_reason_and_missing_ce_does_not_require_failure():
    m = manifest()
    rows = predictions(m)
    validate_results(rows, m)  # both missing CE rows have valid ranks
    rows[4]['failure_reason'] = None
    with pytest.raises(ValueError, match='requires an explicit failure reason'):
        validate_results(rows, m)


@pytest.mark.parametrize('mutation', ['drop', 'duplicate', 'reorder', 'group', 'raw', 'count', 'selection'])
def test_manifest_and_prediction_coverage_cannot_change(mutation):
    m = manifest()
    rows = predictions(m)
    if mutation == 'drop':
        rows.pop()
    elif mutation == 'duplicate':
        rows[1] = rows[0]
    elif mutation == 'reorder':
        rows.reverse()
    elif mutation == 'group':
        m['groups'][0]['query_indices'].pop()
    elif mutation == 'raw':
        m['queries'][1]['collision_energy_raw'] = 25
    elif mutation == 'count':
        m['split_counts']['test'] = 4
    else:
        m['test_used_for_selection'] = True
    with pytest.raises(ValueError):
        validate_results(rows, m)


def test_paired_changes_report_gains_losses_on_identical_queries():
    m = manifest()
    a, b = predictions(m), predictions(m, checkpoint='d')
    # Swap first two rankings: zero overall gain, one gain and one loss, differing groups.
    b[0]['rank'], b[1]['rank'] = 2, 1
    b[0]['hit_at_1'], b[1]['hit_at_1'] = False, True
    result = {g['name']: g for g in paired_group_changes(a, b, m)}
    assert result['full_test']['changes']['delta_recall_at_1'] == 0
    assert result['full_test']['changes']['gained_at_1'] == 1
    assert result['full_test']['changes']['lost_at_1'] == 1
    assert result['simulation_true']['changes']['delta_recall_at_1'] == -1
    assert result['simulation_false']['changes']['delta_recall_at_1'] == 0.25


@pytest.mark.parametrize('key', ['candidate_pool_sha256', 'positive_mask_sha256', 'evaluator_sha256', 'evaluator_protocol'])
def test_different_pool_identity_or_ties_not_fair_comparison(key):
    m = manifest()
    a, b = predictions(m), predictions(m, checkpoint='d')
    for row in b:
        row[key] = 'e' * 64
    with pytest.raises(ValueError, match='Cannot pair different'):
        paired_group_changes(a, b, m)


def test_complete_artifacts_roundtrip_no_overwrite_and_tamper_rejection(tmp_path):
    m = manifest()
    manifest_path = tmp_path / 'manifest.json'
    write_json_exclusive(manifest_path, m)
    source = {}
    for kind in ('mass', 'formula'):
        source[kind] = tmp_path / f'{kind}.jsonl'
        write_jsonl_exclusive(source[kind], predictions(m, kind))
    report = summarize_files(manifest_path, source, tmp_path / 'report')
    loaded, records = load_report(report)
    assert loaded == m
    assert records['mass'] == predictions(m)
    with pytest.raises(FileExistsError):
        summarize_files(manifest_path, source, report)
    changes = compare_reports(report, report, tmp_path / 'comparison')
    assert changes['formula'][0]['changes']['delta_mrr'] == 0
    old = copy.deepcopy(records['mass'])
    records['mass'][0]['rank'] = 3
    (report / 'mass_queries.jsonl').write_text(json.dumps(records['mass']))
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        load_report(report)
    assert old[0]['rank'] == 1
