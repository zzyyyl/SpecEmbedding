"""Fixed-condition, full-denominator retrieval reports; no model selection logic."""

import math
from collections import Counter

SCHEMA_VERSION = 1
TOP_K = (1, 5, 10, 20)
ADDUCTS = ('[M+H]+', '[M+Na]+')
INSTRUMENT_MIN_QUERIES = 30
QUERY_FIELDS = (
    'query_id', 'official_fold', 'simulation_challenge', 'adduct',
    'collision_energy_raw', 'collision_energy_raw_text', 'collision_energy_raw_missing',
    'instrument_raw', 'instrument_raw_text', 'instrument_raw_missing', 'test_query_index',
)


def original_collision_energy(value):
    """Retain the raw text separately: imputation must never affect group assignment."""
    if not isinstance(value, str):
        raise ValueError('Official collision_energy must be its original TSV text')
    if not value.strip() or value.strip().lower() in ('nan', 'na', 'n/a', 'null'):
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f'Unparseable original collision energy: {value!r}') from exc
    if not math.isfinite(parsed):
        raise ValueError('Original collision energy must be finite or explicitly missing')
    return parsed


def build_query_manifest(rows, *, expected_counts, expected_simulation_test, expected_missing_ce_test):
    """Read every official row and retain every test row in source order."""
    if set(expected_counts) != {'train', 'val', 'test'}:
        raise ValueError('Explicit counts for all three official folds are required')
    identifiers, counts, queries = set(), Counter(), []
    for row in rows:
        identifier = row['identifier']
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError('Missing or duplicate official query ID')
        identifiers.add(identifier)
        fold = row['fold']
        if fold not in expected_counts:
            raise ValueError(f'Unknown official fold: {fold!r}')
        counts[fold] += 1
        flag = row['simulation_challenge']
        if flag not in ('True', 'False'):
            raise ValueError('simulation_challenge must be the official True/False field')
        flag = flag == 'True'
        ce_text = row['collision_energy']
        ce = original_collision_energy(ce_text)
        adduct, instrument = row['adduct'], row['instrument_type']
        if adduct not in ADDUCTS or not isinstance(instrument, str):
            raise ValueError('Unexpected original adduct or instrument field')
        missing_instrument = not instrument.strip() or instrument.strip().lower() in ('nan', 'na', 'n/a', 'null')
        instrument_value = None if missing_instrument else instrument
        expected_flag = ce is not None and instrument_value in ('Orbitrap', 'QTOF') and adduct == '[M+H]+'
        if flag != expected_flag:
            raise ValueError(f'Official simulation flag disagrees with its audited condition rule: {identifier}')
        if fold == 'test':
            queries.append({
                'query_id': identifier, 'official_fold': fold, 'simulation_challenge': flag,
                'adduct': adduct, 'collision_energy_raw': ce, 'collision_energy_raw_text': ce_text,
                'collision_energy_raw_missing': ce is None, 'instrument_raw': instrument_value,
                'instrument_raw_text': instrument, 'instrument_raw_missing': missing_instrument,
                'test_query_index': len(queries),
            })
    if dict(counts) != expected_counts:
        raise ValueError(f'Official fold coverage changed: {dict(counts)}')
    if sum(q['simulation_challenge'] for q in queries) != expected_simulation_test:
        raise ValueError('Unexpected simulation test count')
    if sum(q['collision_energy_raw_missing'] for q in queries) != expected_missing_ce_test:
        raise ValueError('Unexpected original missing-CE test count')
    groups = fixed_groups(queries)
    return {'schema_version': SCHEMA_VERSION, 'split': 'test', 'split_counts': dict(counts),
            'queries': queries, 'groups': groups, 'test_used_for_selection': False,
            'instrument_min_queries': INSTRUMENT_MIN_QUERIES,
            'simulation_rule_checked_rows': len(identifiers)}


def fixed_groups(queries):
    """Two complete partitions plus instrument views; never select groups by scores."""
    if not queries or len({q['query_id'] for q in queries}) != len(queries):
        raise ValueError('Groups require a nonempty unique query list')
    if any(q['official_fold'] != 'test' or q['test_query_index'] != i for i, q in enumerate(queries)):
        raise ValueError('Groups require the original complete test order')
    groups = []

    def add(name, family, predicate, *, minimum=0):
        indices = [i for i, q in enumerate(queries) if predicate(q)]
        groups.append({'name': name, 'family': family, 'query_indices': indices,
                       'queries': len(indices), 'report_metrics': len(indices) >= minimum,
                       'minimum_queries': minimum})

    add('full_test', 'full', lambda q: True)
    for flag in (True, False):
        add(f'simulation_{str(flag).lower()}', 'simulation_partition',
            lambda q, flag=flag: q['simulation_challenge'] is flag)
    for missing in (False, True):
        for adduct in ADDUCTS:
            ce = 'missing' if missing else 'known'
            add(f'ce_{ce}|{adduct}', 'ce_adduct_partition',
                lambda q, missing=missing, adduct=adduct:
                q['collision_energy_raw_missing'] is missing and q['adduct'] == adduct)
    add('instrument_missing', 'instrument_view', lambda q: q['instrument_raw_missing'])
    for instrument in ('Orbitrap', 'QTOF'):
        add(f'instrument_{instrument}', 'instrument_view',
            lambda q, instrument=instrument: q['instrument_raw'] == instrument,
            minimum=INSTRUMENT_MIN_QUERIES)
    add('instrument_other', 'instrument_view',
        lambda q: not q['instrument_raw_missing'] and q['instrument_raw'] not in ('Orbitrap', 'QTOF'),
        minimum=INSTRUMENT_MIN_QUERIES)
    for family in ('simulation_partition', 'ce_adduct_partition', 'instrument_view'):
        flattened = [i for g in groups if g['family'] == family for i in g['query_indices']]
        if sorted(flattened) != list(range(len(queries))):
            raise ValueError(f'Group family is not a disjoint complete partition: {family}')
    return groups


def unused_conditions():
    return {'collision_energy_actual': None, 'collision_energy_source': 'unused_by_model',
            'instrument_actual': None, 'instrument_source': 'unused_by_model'}


def validate_query_manifest(manifest):
    """Reconstruct group assignments from raw conditions, including after JSON reload."""
    if (manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('split') != 'test'
            or manifest.get('test_used_for_selection') is not False
            or manifest.get('instrument_min_queries') != INSTRUMENT_MIN_QUERIES):
        raise ValueError('Unknown grouped-evaluation manifest protocol')
    queries = manifest['queries']
    counts = manifest['split_counts']
    if (set(counts) != {'train', 'val', 'test'}
            or any(type(n) is not int or n < 0 for n in counts.values())
            or counts['test'] != len(queries)
            or manifest['simulation_rule_checked_rows'] != sum(counts.values())):
        raise ValueError('Manifest does not retain the complete official test split')
    for q in queries:
        ce = original_collision_energy(q['collision_energy_raw_text'])
        instrument = q['instrument_raw_text']
        if not isinstance(instrument, str):
            raise ValueError('Invalid original instrument text')
        missing = not instrument.strip() or instrument.strip().lower() in ('nan', 'na', 'n/a', 'null')
        actual = None if missing else instrument
        if (q['adduct'] not in ADDUCTS or q['collision_energy_raw'] != ce
                or q['collision_energy_raw_missing'] is not (ce is None)
                or q['instrument_raw'] != actual or q['instrument_raw_missing'] is not missing
                or q['simulation_challenge'] is not (
                    ce is not None and actual in ('Orbitrap', 'QTOF') and q['adduct'] == '[M+H]+')):
            raise ValueError('Manifest conditions differ from the original fields')
    if manifest['groups'] != fixed_groups(queries):
        raise ValueError('Changed group definitions')


def validate_query_result(record, query):
    """Validate stored predictions before aggregation; no missing rows or invented ranks."""
    if any(record.get(key) != query[key] or type(record.get(key)) is not type(query[key]) for key in QUERY_FIELDS):
        raise ValueError('Prediction metadata or query order differs from the fixed manifest')
    if record.get('candidate_type') not in ('mass', 'formula'):
        raise ValueError('Explicit Mass or Formula candidate type is required')
    for key in ('checkpoint_sha256', 'candidate_pool_sha256', 'positive_mask_sha256', 'evaluator_sha256'):
        value = record.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'Missing or invalid prediction provenance: {key}')
    if not isinstance(record.get('evaluator_protocol'), str) or not record['evaluator_protocol']:
        raise ValueError('An explicit evaluator protocol is required')
    for key in ('candidate_count', 'eligible_candidate_count', 'predicted_candidate_count', 'rank'):
        if type(record.get(key)) is not int or record[key] < 0:
            raise ValueError(f'Invalid nonnegative integer result field: {key}')
    n, eligible, predicted = (record[k] for k in (
        'candidate_count', 'eligible_candidate_count', 'predicted_candidate_count'))
    if not predicted <= eligible <= n:
        raise ValueError('Candidate coverage counts are inconsistent')
    for key in ('query_encoded', 'target_present_source', 'target_present_eligible'):
        if type(record.get(key)) is not bool:
            raise ValueError(f'Invalid Boolean result field: {key}')
    if record['target_present_eligible'] and not record['target_present_source']:
        raise ValueError('Eligible target cannot be absent from the source pool')
    reason = record.get('failure_reason')
    if reason is not None and (not isinstance(reason, str) or not reason):
        raise ValueError('Failure reason must be null or a nonempty explicit reason')
    evaluable = record['query_encoded'] and eligible > 0 and predicted == eligible and reason is None
    if record.get('evaluable') is not evaluable:
        raise ValueError('Evaluation status disagrees with actual prediction coverage')
    if not evaluable and reason is None:
        raise ValueError('Unevaluable query requires an explicit failure reason')
    rank = record['rank']
    if (rank > eligible or (rank > 0 and (not evaluable or not record['target_present_eligible']))
            or (evaluable and record['target_present_eligible'] and rank == 0)):
        raise ValueError('Rank is inconsistent with target coverage or execution status')
    for k in TOP_K:
        if type(record.get(f'hit_at_{k}')) is not bool or record[f'hit_at_{k}'] != (0 < rank <= k):
            raise ValueError('Saved hit flags disagree with the single saved rank')
    for prefix in ('collision_energy', 'instrument'):
        actual, source = record.get(f'{prefix}_actual'), record.get(f'{prefix}_source')
        if not isinstance(source, str) or not source:
            raise ValueError('Actual model condition requires an explicit source')
        if source == 'unused_by_model' and actual is not None:
            raise ValueError('An unused model condition cannot have an actual input value')
        if source == 'original' and actual != record[f'{prefix}_raw']:
            raise ValueError('An original condition must equal its raw value')
    actual_ce = record['collision_energy_actual']
    if actual_ce is not None and (type(actual_ce) not in (int, float) or not math.isfinite(actual_ce)):
        raise ValueError('Actual collision energy must be finite or null')
    if record['instrument_actual'] is not None and not isinstance(record['instrument_actual'], str):
        raise ValueError('Actual instrument must be a string or null')


def validate_results(records, manifest):
    validate_query_manifest(manifest)
    queries = manifest['queries']
    if len(records) != len(queries):
        raise ValueError('Incomplete predictions')
    for record, query in zip(records, queries, strict=True):
        validate_query_result(record, query)
    for key in ('checkpoint_sha256', 'candidate_type', 'evaluator_protocol', 'evaluator_sha256'):
        if len({record[key] for record in records}) != 1:
            raise ValueError(f'Cannot aggregate mixed prediction sources: {key}')


def summarize_group(records):
    count = len(records)
    evaluable = [r for r in records if r['evaluable']]
    hits = {f'hits_at_{k}': sum(r[f'hit_at_{k}'] for r in records) for k in TOP_K}
    metrics = {f'recall_at_{k}': hits[f'hits_at_{k}'] / count if count else None for k in TOP_K}
    metrics['mrr'] = sum(1 / r['rank'] if r['rank'] else 0 for r in records) / count if count else None
    source_candidates = sum(r['candidate_count'] for r in records)
    eligible_candidates = sum(r['eligible_candidate_count'] for r in records)
    predicted_candidates = sum(r['predicted_candidate_count'] for r in records)
    source_targets = sum(r['target_present_source'] for r in records)
    eligible_targets = sum(r['target_present_eligible'] for r in records)
    return {
        'queries': count, **hits, **metrics,
        'target_queries_source': source_targets, 'target_queries_eligible': eligible_targets,
        'target_coverage_source': source_targets / count if count else None,
        'target_coverage_eligible': eligible_targets / count if count else None,
        'queries_with_any_candidate_prediction': sum(r['predicted_candidate_count'] > 0 for r in records),
        'queries_with_complete_candidate_prediction': sum(
            r['eligible_candidate_count'] > 0 and r['predicted_candidate_count'] == r['eligible_candidate_count'] for r in records),
        'source_candidates': source_candidates, 'eligible_candidates': eligible_candidates,
        'predicted_candidates': predicted_candidates,
        'candidate_prediction_coverage_source': predicted_candidates / source_candidates if source_candidates else None,
        'candidate_prediction_coverage_eligible': predicted_candidates / eligible_candidates if eligible_candidates else None,
        'evaluable_queries': len(evaluable), 'failed_queries': count - len(evaluable),
        'failure_reasons': dict(sorted(Counter(r['failure_reason'] for r in records if not r['evaluable']).items())),
        'supplement_evaluable_only': {
            'queries': len(evaluable),
            **{f'recall_at_{k}': sum(r[f'hit_at_{k}'] for r in evaluable) / len(evaluable)
               if evaluable else None for k in TOP_K},
            'mrr': sum(1 / r['rank'] if r['rank'] else 0 for r in evaluable) / len(evaluable) if evaluable else None,
        },
    }


def grouped_metrics(records, manifest):
    validate_results(records, manifest)
    result = []
    for group in manifest['groups']:
        selected = [records[i] for i in group['query_indices']]
        result.append({key: value for key, value in group.items() if key != 'query_indices'} | {
            'metrics': summarize_group(selected) if group['report_metrics'] else None,
            'small_group_note': None if group['report_metrics'] else 'Below preregistered instrument group size; count retained',
        })
    return result


def paired_group_changes(baseline, candidate, manifest):
    """Same-query differences only; callers also bind checkpoint and evaluator fingerprints."""
    validate_results(baseline, manifest)
    validate_results(candidate, manifest)
    for first, second in zip(baseline, candidate, strict=True):
        for key in ('candidate_type', 'candidate_pool_sha256', 'positive_mask_sha256', 'evaluator_protocol', 'evaluator_sha256',
                    'candidate_count', 'eligible_candidate_count', 'target_present_source', 'target_present_eligible'):
            if key not in first or first[key] != second.get(key):
                raise ValueError(f'Cannot pair different query candidate/identity protocols: {key}')
    result = []
    for group in manifest['groups']:
        ids = group['query_indices']
        changes = None
        if ids and group['report_metrics']:
            a, b = summarize_group([baseline[i] for i in ids]), summarize_group([candidate[i] for i in ids])
            changes = {f'delta_recall_at_{k}': b[f'recall_at_{k}'] - a[f'recall_at_{k}'] for k in TOP_K}
            changes['delta_mrr'] = b['mrr'] - a['mrr']
            for k in TOP_K:
                changes[f'gained_at_{k}'] = sum(not baseline[i][f'hit_at_{k}'] and candidate[i][f'hit_at_{k}'] for i in ids)
                changes[f'lost_at_{k}'] = sum(baseline[i][f'hit_at_{k}'] and not candidate[i][f'hit_at_{k}'] for i in ids)
            changes['delta_failed_queries'] = b['failed_queries'] - a['failed_queries']
        result.append({'name': group['name'], 'family': group['family'], 'queries': len(ids), 'changes': changes})
    return result
