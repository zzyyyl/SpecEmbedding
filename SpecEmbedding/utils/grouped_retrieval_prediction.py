"""Replay complete-query predictions from saved scores and explicit execution masks."""

from importlib.metadata import version
from pathlib import Path

import torch

from SpecEmbedding.utils.grouped_retrieval import TOP_K, grouped_metrics, unused_conditions, validate_results
from SpecEmbedding.utils.grouped_retrieval_inputs import canonical_sha256
from SpecEmbedding.utils.grouped_retrieval_io import file_sha256
from SpecEmbedding.utils.retrieval_validation import PROTOCOL, retrieval_metrics


def evaluator_provenance():
    root = Path(__file__).parent
    # Ranking and forward execution are one evaluator contract.  Including the
    # encoding source prevents a ranking-only SHA from being reused after a
    # change to candidate batching, adduct binding, or partial-failure rules.
    files = [
        Path(__file__), root / 'grouped_retrieval_encoding.py', root / 'retrieval_validation.py',
        root / 'grouped_retrieval.py', root / 'adduct_metadata.py', root / 'fingerprint_cache.py',
        root / 'fingerprint_validation.py', root / 'graph_fingerprint_validation.py',
        root / 'grouped_retrieval_query_binding.py',
        root / 'spectrum_condition_metadata.py', root.parent / 'models_spectrum_conditioning.py',
        root / 'molecule_graph_cache.py', root.parent / 'data' / 'graph_utils.py',
        root.parent / 'data' / 'datasets_eval.py', root.parent / 'data' / 'tokenizer.py',
        root.parent / 'data' / 'const.py', root.parent / 'type.py',
    ]
    result = {'source_sha256': {p.name: file_sha256(p) for p in files},
              'versions': {name: version(name) for name in (
                  'torch', 'torchmetrics', 'numpy', 'rdkit', 'matchms', 'torch_geometric')},
              'protocol': PROTOCOL, 'failed_queries': 'rank_zero_full_denominator',
              'candidate_prediction_requirement': 'every_graph_eligible_source_candidate'}
    return result | {'sha256': canonical_sha256(result)}


def records_from_scores(scores, predicted, query_encoded, failures, index, manifest, *,
                        checkpoint_sha256, evaluator=None, conditions=None):
    """Keep failed queries and raw exclusions; rank only complete finite prediction rows.

    `predicted` describes actual usable query-candidate scores, not merely an encoded
    candidate molecule. It must remain false if the query was not encoded.
    """
    n = len(manifest['queries'])
    valid, positive = index['candidate_indices'] >= 0, index['positive_mask']
    if (scores.device.type != 'cpu' or predicted.device.type != 'cpu' or query_encoded.device.type != 'cpu'
            or scores.dtype != torch.float32 or predicted.dtype != torch.bool or query_encoded.dtype != torch.bool
            or scores.shape != valid.shape or predicted.shape != valid.shape or positive.shape != valid.shape
            or scores.ndim != 2 or scores.shape[0] != n or query_encoded.shape != (n,) or len(failures) != n):
        raise ValueError('Saved score shapes, precision, devices or full query counts differ')
    if ((predicted & ~valid).any() or (predicted & ~query_encoded[:, None]).any()
            or not torch.isfinite(scores[predicted]).all() or (positive & ~valid).any()):
        raise ValueError('Prediction mask contradicts eligibility, query encoding or finite scores')
    if ([r['query_id'] for r in index['query_metadata']] != [q['query_id'] for q in manifest['queries']]
            or index['raw_query_indices'] != list(range(n)) or index['excluded_query_indices']):
        raise ValueError('Saved test predictions lost, reordered or excluded a query')
    evaluator = evaluator_provenance() if evaluator is None else evaluator
    if evaluator['protocol'] != PROTOCOL:
        raise ValueError('Prediction evaluator changed the fixed ranking protocol')
    if conditions is None:
        conditions = [unused_conditions() for _ in range(n)]
    if len(conditions) != n:
        raise ValueError('Actual model conditions must cover every query')
    counts = predicted.sum(dim=1)
    complete = query_encoded & valid.any(dim=1) & (counts == valid.sum(dim=1))
    reasons = []
    for i, failure in enumerate(failures):
        if failure is not None and (not isinstance(failure, str) or not failure):
            raise ValueError('Failure must be an explicit nonempty reason or null')
        if failure is None and not query_encoded[i]:
            failure = 'query_not_encoded'
        if failure is None and not valid[i].any():
            failure = 'no_eligible_candidates'
        if failure is None and not complete[i]:
            failure = 'incomplete_candidate_predictions'
        reasons.append(failure)
    complete &= torch.tensor([reason is None for reason in reasons], dtype=torch.bool)
    ranks = torch.zeros(n, dtype=torch.long)
    if complete.any():
        _, ranks[complete] = retrieval_metrics(scores[complete], positive[complete], valid[complete], TOP_K)
    records = []
    for i, query in enumerate(manifest['queries']):
        meta = index['query_metadata'][i]
        if (meta['eligible_candidate_count'] != int(valid[i].sum())
                or meta['target_present_eligible'] != bool(positive[i].any())):
            raise ValueError('Candidate coverage metadata differs from the actual rank input')
        rank = int(ranks[i])
        record = query | meta | conditions[i] | {
            'candidate_type': index['candidate_type'], 'checkpoint_sha256': checkpoint_sha256,
            'evaluator_sha256': evaluator['sha256'], 'evaluator_protocol': PROTOCOL,
            'predicted_candidate_count': int(counts[i]), 'query_encoded': bool(query_encoded[i]),
            'rank': rank, 'evaluable': bool(complete[i]), 'failure_reason': reasons[i],
            **{f'hit_at_{k}': 0 < rank <= k for k in TOP_K},
        }
        records.append(record)
    validate_results(records, manifest)
    return records


def prediction_conditions(manifest, *, adduct_settings=None, spectrum_conditioning=None):
    """Return explicit model-condition provenance for every fixed test query."""
    if adduct_settings is not None and spectrum_conditioning is not None:
        raise ValueError('Global spectrum conditioning cannot combine with peak-level adduct settings')
    if spectrum_conditioning is not None:
        from SpecEmbedding.models_spectrum_conditioning import spectrum_conditioning_kind
        from SpecEmbedding.utils.grouped_retrieval import original_collision_energy

        condition_kind = spectrum_conditioning_kind(spectrum_conditioning)
        if condition_kind != 'ce_only' and spectrum_conditioning.get('adducts') != ['[M+H]+', '[M+Na]+']:
            raise ValueError('Global spectrum condition vocabulary does not match the fixed manifest protocol')
        result = []
        for query in manifest['queries']:
            ce = original_collision_energy(query['collision_energy_raw_text'])
            ce_input = (float(torch.tensor(ce, dtype=torch.float32).item())
                        if ce is not None else None)
            common = {
                # Keep original raw fields on the query record. This field is the
                # exact float32 raw CE forwarded to the model.
                'collision_energy_actual': ce_input,
                'collision_energy_source': 'raw_reported' if ce is not None else 'missing_unknown',
            }
            if condition_kind == 'ce_only':
                normalized = (float((torch.tensor(ce_input, dtype=torch.float32) / 100.0).item())
                              if ce_input is not None else None)
                common.update({
                    'adduct_actual': None,
                    'adduct_source': 'unused_by_model',
                    'adduct_used': None,
                    'collision_energy_model_input_raw_float32': ce_input,
                    'collision_energy_encoding_argument_float32': normalized,
                    'collision_energy_encoding_transform': (
                        'raw_reported_float32_divided_by_100_numeric_scale_only'
                    ),
                })
            else:
                common.update({
                    'adduct_actual': query['adduct'],
                    'adduct_source': 'observed_manifest',
                })
            result.append(unused_conditions() | common)
        return result
    if adduct_settings is None:
        return [unused_conditions() | {'adduct_actual': None, 'adduct_source': 'unused_by_model'}
                for _ in manifest['queries']]
    # The formal A13 input is the observed value in the immutable query
    # manifest.  Do not derive it from CE, instrument, or an external default.
    if adduct_settings.get('adducts') != ['[M+H]+', '[M+Na]+']:
        raise ValueError('Formal adduct vocabulary does not match the fixed manifest protocol')
    return [unused_conditions() | {'adduct_actual': q['adduct'], 'adduct_source': 'observed_manifest'}
            for q in manifest['queries']]


def _save_torch_exclusive(path, value):
    with Path(path).open('xb') as stream:
        torch.save(value, stream)


def _prepare_output_directory(output):
    """Atomically claim a fresh output directory."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing existing prediction output: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    return output


def write_prediction_artifacts(output, *, index, manifest, result, records, checkpoint_sha256,
                               input_receipt, input_index_sha256, input_manifest_sha256,
                               selection_receipt, model_receipt, conditions=None,
                               input_receipt_sha256=None, runtime=None, state_override=None,
                               output_claimed=False):
    """Write a complete, immutable prediction snapshot and query replay records.

    The scores and masks are saved separately from JSON records so an audit can
    recompute ranks without trusting the reported metrics or rank fields.
    """
    import json

    output = Path(output)
    if not output_claimed:
        output = _prepare_output_directory(output)
    elif not output.is_dir():
        raise ValueError(f'Claimed prediction output is not a directory: {output}')
    required = ('scores', 'candidate_predicted', 'query_encoded', 'failure_reasons')
    if any(key not in result for key in required):
        raise ValueError('Prediction execution result is missing a required snapshot tensor')
    snapshot = {
        'scores': result['scores'].detach().cpu(),
        'candidate_predicted': result['candidate_predicted'].detach().cpu(),
        'query_encoded': result['query_encoded'].detach().cpu(),
        'source_positions': index['source_positions'].detach().cpu(),
        'positive_mask': index['positive_mask'].detach().cpu(),
    }
    paths = {}
    for name, value in snapshot.items():
        path = output / f'{name}.pt'
        _save_torch_exclusive(path, value)
        paths[path.name] = file_sha256(path)
    reasons_path = output / 'failure_reasons.json'
    with reasons_path.open('x', encoding='utf-8') as stream:
        json.dump(result['failure_reasons'], stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    paths[reasons_path.name] = file_sha256(reasons_path)

    if conditions is None:
        conditions = [unused_conditions() for _ in manifest['queries']]
    if len(records) != len(manifest['queries']) or len(conditions) != len(records):
        raise ValueError('Prediction records and conditions must cover every fixed query')
    validate_results(records, manifest)
    records_path = output / 'records.jsonl'
    with records_path.open('x', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    paths[records_path.name] = file_sha256(records_path)
    counts = {'mass' if index['candidate_type'] == 'mass' else index['candidate_type']:
              grouped_metrics(records, manifest)}
    counts_path = output / 'counts.json'
    with counts_path.open('x', encoding='utf-8') as stream:
        json.dump(counts, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    paths[counts_path.name] = file_sha256(counts_path)
    evaluator = evaluator_provenance()
    execution_error = result.get('execution_error')
    failed_queries = sum(not record['evaluable'] for record in records)
    execution_failed_queries = sum(record['failure_reason'] not in (None, 'no_eligible_candidates')
                                   for record in records)
    prediction_complete = execution_error is None and execution_failed_queries == 0
    receipt = {
        'state': (state_override if state_override is not None else
                  ('complete_prediction_snapshot' if prediction_complete else 'failed_prediction_snapshot')),
        'schema_version': 1, 'split': 'test', 'candidate_type': index['candidate_type'],
        'queries': len(manifest['queries']), 'checkpoint_sha256': checkpoint_sha256,
        'evaluator': evaluator, 'input_index_sha256': input_index_sha256,
        'input_manifest_sha256': input_manifest_sha256, 'input_receipt': input_receipt,
        'input_receipt_sha256': input_receipt_sha256,
        'selection': selection_receipt, 'model': model_receipt,
        'execution': {
            'error': execution_error, 'seconds': result.get('seconds'), 'runtime': runtime,
            'complete_queries': len(records) - failed_queries, 'failed_queries': failed_queries,
            'execution_failed_queries': execution_failed_queries,
            'all_queries_forwarded': prediction_complete,
        },
        'files': paths, 'test_used_for_selection': False,
    }
    receipt_path = output / 'receipt.json'
    with receipt_path.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    return receipt


def _read_jsonl(path):
    import json

    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def audit_prediction_artifacts(prediction_dir, input_dir, manifest_path, output, *, index_path=None):
    """Independently replay a saved snapshot against a freshly verified input index.

    This audit loads raw score/mask tensors, recomputes every rank and grouped
    count, and compares those results with the saved records.  JSON metrics are
    therefore evidence to check, rather than the source of the audit result.
    """
    import json

    from SpecEmbedding.utils.grouped_retrieval_inputs import load_test_inputs

    prediction_dir = Path(prediction_dir).resolve()
    input_dir = Path(input_dir).resolve()
    manifest_path = Path(manifest_path).resolve()
    if index_path is None:
        index_path = input_dir / 'index.pt'
    index_path = Path(index_path).resolve()
    receipt_path = prediction_dir / 'receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if receipt.get('schema_version') != 1 or receipt.get('split') != 'test':
        raise ValueError('Unknown prediction snapshot protocol')
    if receipt.get('test_used_for_selection') is not False:
        raise ValueError('Prediction snapshot is not selection-free')
    files = receipt.get('files')
    if not isinstance(files, dict):
        raise ValueError('Prediction snapshot has no complete file inventory')
    for name, digest in files.items():
        path = prediction_dir / name
        if file_sha256(path) != digest:
            raise ValueError(f'Prediction snapshot fingerprint mismatch: {name}')
    index, manifest, input_receipt = load_test_inputs(input_dir, manifest_path)
    if file_sha256(index_path) != receipt.get('input_index_sha256'):
        raise ValueError('Prediction snapshot is bound to a different test index')
    if file_sha256(manifest_path) != receipt.get('input_manifest_sha256'):
        raise ValueError('Prediction snapshot is bound to a different query manifest')
    if input_receipt != receipt.get('input_receipt'):
        raise ValueError('Prediction snapshot input receipt changed')
    saved_input_receipt_sha = receipt.get('input_receipt_sha256')
    if saved_input_receipt_sha is not None:
        observed_input_receipt_sha = file_sha256(input_dir / 'receipt.json')
        if observed_input_receipt_sha != saved_input_receipt_sha:
            raise ValueError('Prediction snapshot input receipt file changed')
    if index['candidate_type'] != receipt.get('candidate_type'):
        raise ValueError('Prediction snapshot candidate type changed')
    current_evaluator = evaluator_provenance()
    if receipt.get('evaluator') != current_evaluator:
        raise ValueError('Prediction evaluator or encoding implementation changed')
    tensors = {}
    for name in ('scores', 'candidate_predicted', 'query_encoded', 'source_positions', 'positive_mask'):
        tensors[name] = torch.load(prediction_dir / f'{name}.pt', map_location='cpu', weights_only=False)
    n, width = index['candidate_indices'].shape
    if (tensors['scores'].dtype != torch.float32 or tensors['scores'].shape != (n, width)
            or tensors['candidate_predicted'].dtype != torch.bool
            or tensors['candidate_predicted'].shape != (n, width)
            or tensors['query_encoded'].dtype != torch.bool or tensors['query_encoded'].shape != (n,)
            or not torch.equal(tensors['source_positions'], index['source_positions'])
            or not torch.equal(tensors['positive_mask'], index['positive_mask'])):
        raise ValueError('Prediction snapshot tensor shapes or fixed masks changed')
    failures = json.loads((prediction_dir / 'failure_reasons.json').read_text(encoding='utf-8'))
    saved = _read_jsonl(prediction_dir / 'records.jsonl')
    evaluator = receipt['evaluator']
    formal_model = receipt.get('model')
    if isinstance(formal_model, dict) and formal_model.get('formal_receipt') is not None:
        model_config = formal_model.get('model_config')
        if not isinstance(model_config, dict) or not isinstance(model_config.get('spec_encoder'), dict):
            raise ValueError('Formal prediction snapshot lacks its model condition configuration')
        expected_conditions = prediction_conditions(
            manifest, adduct_settings=model_config['spec_encoder'].get('adduct_conditioning'),
            spectrum_conditioning=model_config.get('spectrum_conditioning'))
        base_condition_keys = ('collision_energy_actual', 'collision_energy_source', 'instrument_actual',
                               'instrument_source', 'adduct_actual', 'adduct_source')
        for record, expected in zip(saved, expected_conditions, strict=True):
            condition_keys = base_condition_keys + tuple(
                key for key in ('adduct_used', 'collision_energy_model_input_raw_float32',
                                'collision_energy_encoding_argument_float32',
                                'collision_energy_encoding_transform') if key in expected
            )
            if any(record.get(key) != expected[key] for key in condition_keys):
                raise ValueError('Formal prediction conditions differ from the fixed model/manifest binding')
        conditions = expected_conditions
    else:
        conditions = []
        for record in saved:
            condition = unused_conditions()
            for key in ('collision_energy_actual', 'collision_energy_source', 'instrument_actual',
                        'instrument_source', 'adduct_actual', 'adduct_source', 'adduct_used',
                        'collision_energy_model_input_raw_float32',
                        'collision_energy_encoding_argument_float32',
                        'collision_energy_encoding_transform'):
                if key in record:
                    condition[key] = record[key]
            conditions.append(condition)
    replayed = records_from_scores(
        tensors['scores'], tensors['candidate_predicted'], tensors['query_encoded'], failures,
        index, manifest, checkpoint_sha256=receipt['checkpoint_sha256'], evaluator=evaluator,
        conditions=conditions,
    )
    if replayed != saved:
        raise ValueError('Saved query records do not reproduce from the raw score snapshot')
    recomputed = grouped_metrics(replayed, manifest)
    saved_counts = json.loads((prediction_dir / 'counts.json').read_text(encoding='utf-8'))
    if saved_counts != {index['candidate_type']: recomputed}:
        raise ValueError('Saved grouped counts do not reproduce from the query records')
    result = {
        'state': 'complete_independent_cpu_replay_audit', 'split': 'test',
        'candidate_type': index['candidate_type'], 'queries': n,
        'prediction_receipt_sha256': file_sha256(receipt_path),
        'input_index_sha256': file_sha256(index_path),
        'input_manifest_sha256': file_sha256(manifest_path),
        'evaluator': current_evaluator, 'recomputed_groups': recomputed,
        'prediction_state': receipt.get('state'),
        'formal_report_eligible': (
            receipt.get('state') == 'complete_prediction_snapshot'
            if isinstance(formal_model, dict) and formal_model.get('formal_receipt') is not None else None),
        'test_used_for_selection': False,
    }
    output = Path(output)
    _prepare_output_directory(output)
    with (output / 'audit.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    result['audit_sha256'] = file_sha256(output / 'audit.json')
    with (output / 'receipt.json').open('x', encoding='utf-8') as stream:
        json.dump({**result, 'state': 'complete_independent_cpu_replay_audit_receipt'},
                  stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    return result
