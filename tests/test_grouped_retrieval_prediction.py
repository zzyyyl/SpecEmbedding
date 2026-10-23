import json

import pytest
import torch

from SpecEmbedding.utils.grouped_retrieval import grouped_metrics
from SpecEmbedding.utils.grouped_retrieval_inputs import candidate_query_metadata, construction_provenance
from SpecEmbedding.utils.grouped_retrieval_io import file_sha256, write_json_exclusive
from SpecEmbedding.utils.grouped_retrieval_prediction import (
    audit_prediction_artifacts,
    evaluator_provenance,
    prediction_conditions,
    records_from_scores,
    write_prediction_artifacts,
)
from SpecEmbedding.utils.retrieval_validation import PROTOCOL, build_validation_index, retrieval_metrics
from tests.test_grouped_retrieval import manifest
from tests.test_grouped_retrieval_inputs import pools, raw_queries


def fixture():
    m = manifest()
    raw = raw_queries(m)
    index = build_validation_index(raw, pools(), [], {}, {'max_len': 8, 'show_progress_bar': False})
    index.update(candidate_type='mass', query_metadata=candidate_query_metadata(raw, pools(), index))
    scores = torch.tensor([[.9, .8, .8, .7], [.1, 999, 999, 999], [.2, 999, 999, 999],
                           [.1, .3, .2, .0], [999, 999, 999, 999]], dtype=torch.float32)
    valid = index['candidate_indices'] >= 0
    return m, index, scores, valid


def replay(m, index, scores, mask, encoded=None, failures=None):
    return records_from_scores(scores, mask, torch.ones(5, dtype=torch.bool) if encoded is None else encoded,
        [None] * 5 if failures is None else failures, index, m, checkpoint_sha256='a' * 64,
        evaluator={'protocol': PROTOCOL, 'sha256': 'b' * 64})


def input_artifacts(tmp_path, m, index):
    manifest_path = tmp_path / 'manifest.json'
    write_json_exclusive(manifest_path, m)
    index.update(split='test', query_manifest_sha256=file_sha256(manifest_path),
                 construction=construction_provenance(), dataset_manifest_sha256='a' * 64,
                 dataset_outputs={}, graph_policy='rdkit_sanitized', source_query_count=5,
                 input_sha256={})
    input_dir = tmp_path / 'input'
    input_dir.mkdir()
    index_path = input_dir / 'index.pt'
    torch.save(index, index_path)
    receipt = {
        'state': 'complete_test_index_no_model_predictions', 'split': 'test', 'candidate_type': 'mass',
        'queries': 5, 'molecules': len(index['mol_smiles']), 'protocol': index['protocol'],
        'index_sha256': file_sha256(index_path), 'query_manifest_sha256': file_sha256(manifest_path),
        'input_sha256': {}, 'tokenizer_config': index['tokenizer_config'],
        'construction': construction_provenance(), 'excluded_test_queries': [], 'forcing': False, 'limit': 0,
        'source_candidates': 0, 'eligible_candidates': 0, 'source_identity_unavailable_candidates': 0,
        'target_queries_source': 0, 'target_queries_eligible': 0, 'test_used_for_selection': False,
    }
    write_json_exclusive(input_dir / 'receipt.json', receipt)
    return manifest_path, input_dir, index_path, receipt


def test_rank_replay_matches_existing_protocol_and_keeps_empty_and_absent_target_queries():
    m, index, scores, valid = fixture()
    records = replay(m, index, scores, valid)
    _, ranks = retrieval_metrics(scores, index['positive_mask'], valid)
    assert [r['rank'] for r in records] == ranks.tolist() == [2, 0, 1, 1, 0]
    assert records[1]['evaluable'] is True and records[1]['target_present_source'] is False
    assert records[4]['failure_reason'] == 'no_eligible_candidates'
    metric = grouped_metrics(records, m)[0]['metrics']
    assert metric['queries'] == 5 and metric['recall_at_1'] == .4 and metric['mrr'] == .5


def test_partial_negative_prediction_and_query_failure_still_count_as_misses():
    m, index, scores, valid = fixture()
    predicted = valid.clone()
    predicted[0, 0] = False  # Missing a negative must not make a positive rank improve.
    predicted[3] = False
    records = replay(m, index, scores, predicted, encoded=torch.tensor([True, True, True, False, True]))
    assert records[0]['rank'] == records[3]['rank'] == 0
    assert records[0]['failure_reason'] == 'incomplete_candidate_predictions'
    assert records[3]['failure_reason'] == 'query_not_encoded'
    assert grouped_metrics(records, m)[0]['metrics']['recall_at_1'] == .2
    assert records[1]['collision_energy_raw_missing'] and records[1]['collision_energy_source'] == 'unused_by_model'


@pytest.mark.parametrize('change', ['nan', 'padding', 'query', 'precision', 'drop', 'order'])
def test_inconsistent_saved_prediction_is_rejected(change):
    m, index, scores, valid = fixture()
    encoded = torch.ones(5, dtype=torch.bool)
    if change == 'nan':
        scores[0, 0] = float('nan')
    elif change == 'padding':
        valid[1, 1] = True
    elif change == 'query':
        encoded[0] = False
    elif change == 'precision':
        scores = scores.double()
    elif change == 'drop':
        scores = scores[:-1]
    else:
        index['query_metadata'].reverse()
    with pytest.raises(ValueError):
        replay(m, index, scores, valid, encoded=encoded)


def test_raw_snapshot_roundtrip_is_replayed_against_fixed_index(tmp_path):
    m, index, scores, valid = fixture()
    manifest_path, input_dir, index_path, receipt = input_artifacts(tmp_path, m, index)
    records = records_from_scores(
        scores, valid, torch.ones(5, dtype=torch.bool), [None] * 5, index, m,
        checkpoint_sha256='a' * 64, evaluator=evaluator_provenance())
    result = {'scores': scores, 'candidate_predicted': valid, 'query_encoded': torch.ones(5, dtype=torch.bool),
              'failure_reasons': [None] * 5, 'execution_error': None, 'seconds': 0.}
    output = tmp_path / 'prediction'
    write_prediction_artifacts(
        output, index=index, manifest=m, result=result, records=records, checkpoint_sha256='a' * 64,
        input_receipt=receipt, input_index_sha256=file_sha256(index_path),
        input_manifest_sha256=file_sha256(manifest_path), selection_receipt={}, model_receipt={})
    audit = audit_prediction_artifacts(output, input_dir, manifest_path, tmp_path / 'audit')
    assert audit['state'] == 'complete_independent_cpu_replay_audit'
    assert audit['recomputed_groups'][0]['metrics']['queries'] == 5


def formal_model_config():
    return {'spec_encoder': {'adduct_conditioning': {'adducts': ['[M+H]+', '[M+Na]+'],
                                                     'unknown_id': 2, 'unknown_policy': 'identity'}}}


def formal_snapshot(tmp_path, *, state_override=None, model_config=None):
    m, index, scores, valid = fixture()
    manifest_path, input_dir, index_path, receipt = input_artifacts(tmp_path, m, index)
    config = formal_model_config() if model_config is None else model_config
    if config.get('spectrum_conditioning') is not None:
        conditions = prediction_conditions(m, spectrum_conditioning=config['spectrum_conditioning'])
    else:
        conditions = prediction_conditions(m, adduct_settings=config['spec_encoder']['adduct_conditioning'])
    records = records_from_scores(
        scores, valid, torch.ones(5, dtype=torch.bool), [None] * 5, index, m,
        checkpoint_sha256='a' * 64, evaluator=evaluator_provenance(), conditions=conditions)
    result = {'scores': scores, 'candidate_predicted': valid, 'query_encoded': torch.ones(5, dtype=torch.bool),
              'failure_reasons': [None] * 5, 'execution_error': None, 'seconds': 0.}
    output = tmp_path / 'prediction'
    prediction_receipt = write_prediction_artifacts(
        output, index=index, manifest=m, result=result, records=records, checkpoint_sha256='a' * 64,
        input_receipt=receipt, input_index_sha256=file_sha256(index_path),
        input_manifest_sha256=file_sha256(manifest_path), selection_receipt={},
        model_receipt={'formal_receipt': {}, 'model_config': config}, state_override=state_override)
    return output, input_dir, manifest_path, prediction_receipt


def test_formal_conditions_are_rebuilt_during_cpu_snapshot_replay(tmp_path):
    output, input_dir, manifest_path, _ = formal_snapshot(tmp_path)
    audit = audit_prediction_artifacts(output, input_dir, manifest_path, tmp_path / 'audit')
    assert audit['formal_report_eligible'] is True
    receipt = json.loads((output / 'receipt.json').read_text())
    rows = [json.loads(line) for line in (output / 'records.jsonl').read_text().splitlines()]
    rows[0]['adduct_actual'] = '[M+Na]+'
    (output / 'records.jsonl').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    receipt['files']['records.jsonl'] = file_sha256(output / 'records.jsonl')
    (output / 'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='conditions'):
        audit_prediction_artifacts(output, input_dir, manifest_path, tmp_path / 'audit_changed')


def test_ce_only_condition_transform_is_bound_during_cpu_snapshot_replay(tmp_path):
    settings = {
        'schema': 'msalign_v2_ce_only_v1', 'collision_energy_dim': 64,
        'collision_energy_encoding': 'sinusoidal',
        'collision_energy_input': 'raw_reported_float32',
        'collision_energy_scale_divisor': 100.0,
        'collision_energy_unknown_policy': 'learned',
        'collision_energy_unknown_std': 0.02, 'initialization_seed': 3500042,
    }
    config = {'spec_encoder': {}, 'spectrum_conditioning': settings}
    output, input_dir, manifest_path, _ = formal_snapshot(tmp_path, model_config=config)
    audit = audit_prediction_artifacts(output, input_dir, manifest_path, tmp_path / 'audit')
    assert audit['formal_report_eligible'] is True
    rows = [json.loads(line) for line in (output / 'records.jsonl').read_text().splitlines()]
    rows[0]['collision_energy_encoding_argument_float32'] += 0.25
    (output / 'records.jsonl').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    receipt = json.loads((output / 'receipt.json').read_text())
    receipt['files']['records.jsonl'] = file_sha256(output / 'records.jsonl')
    (output / 'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='conditions'):
        audit_prediction_artifacts(output, input_dir, manifest_path, tmp_path / 'audit_changed')


def test_quarantined_snapshot_replay_is_not_formal_report_eligible(tmp_path):
    output, input_dir, manifest_path, _ = formal_snapshot(
        tmp_path, state_override='quarantined_post_forward_binding_change')
    audit = audit_prediction_artifacts(output, input_dir, manifest_path, tmp_path / 'audit')
    assert audit['prediction_state'] == 'quarantined_post_forward_binding_change'
    assert audit['formal_report_eligible'] is False


def test_nan_execution_failure_cannot_write_complete_prediction_state(tmp_path):
    m, index, scores, valid = fixture()
    manifest_path, input_dir, index_path, receipt = input_artifacts(tmp_path, m, index)
    failed_scores = torch.full_like(scores, float('nan'))
    failed_predicted = torch.zeros_like(valid)
    failures = ['nonfinite_similarity_score'] * len(m['queries'])
    records = records_from_scores(
        failed_scores, failed_predicted, torch.ones(5, dtype=torch.bool), failures, index, m,
        checkpoint_sha256='a' * 64, evaluator=evaluator_provenance())
    output = tmp_path / 'prediction'
    prediction_receipt = write_prediction_artifacts(
        output, index=index, manifest=m,
        result={'scores': failed_scores, 'candidate_predicted': failed_predicted,
                'query_encoded': torch.ones(5, dtype=torch.bool), 'failure_reasons': failures,
                'execution_error': None}, records=records, checkpoint_sha256='a' * 64,
        input_receipt=receipt, input_index_sha256=file_sha256(index_path),
        input_manifest_sha256=file_sha256(manifest_path), selection_receipt={}, model_receipt={})
    assert prediction_receipt['state'] == 'failed_prediction_snapshot'
    assert prediction_receipt['execution']['execution_failed_queries'] == 5
    assert prediction_receipt['execution']['all_queries_forwarded'] is False
