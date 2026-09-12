"""Exclusive, fingerprinted artifacts for the fixed grouped-test protocol."""

import csv
import hashlib
import json
from pathlib import Path

from SpecEmbedding.utils.grouped_retrieval import (
    build_query_manifest,
    grouped_metrics,
    paired_group_changes,
    validate_query_manifest,
)

OFFICIAL_COUNTS = {'train': 194119, 'val': 19429, 'test': 17556}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json_exclusive(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(text)


def prepare_manifest(source, output):
    """Audit original metadata only; never read retrieval scores or change a fold."""
    source, output = Path(source).resolve(), Path(output)
    before = file_sha256(source)
    with source.open(encoding='utf-8', newline='') as stream:
        manifest = build_query_manifest(
            csv.DictReader(stream, delimiter='\t'), expected_counts=OFFICIAL_COUNTS,
            expected_simulation_test=9954, expected_missing_ce_test=7394,
        )
    if file_sha256(source) != before:
        raise ValueError('Official source changed during metadata audit')
    manifest['source'] = {'path': str(source), 'sha256': before}
    manifest['implementation_sha256'] = file_sha256(Path(__file__).with_name('grouped_retrieval.py'))
    validate_query_manifest(manifest)
    output.mkdir(parents=True, exist_ok=False)
    write_json_exclusive(output / 'query_manifest.json', manifest)
    # Do not repeat query indices in the human-readable census.
    census = [{k: v for k, v in g.items() if k != 'query_indices'} for g in manifest['groups']]
    write_json_exclusive(output / 'metadata_audit.json', {
        'state': 'complete_metadata_audit_no_predictions', 'source': manifest['source'],
        'query_manifest_sha256': file_sha256(output / 'query_manifest.json'),
        'split_counts': manifest['split_counts'], 'groups': census,
        'simulation_rule_checked_rows': manifest['simulation_rule_checked_rows'],
        'test_used_for_selection': False,
    })
    return census


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl_exclusive(path, records):
    with Path(path).open('x', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')


def report_markdown(groups):
    lines = [
        '# Fixed full-test grouped retrieval', '',
        'All rates use every query in the named group. Execution failures count as misses; '
        'evaluable-only rates are supplementary in metrics.json. Formula is formula-conditioned retrieval.', '',
        '| Group | Candidates | N | R@1 | R@5 | R@10 | R@20 | MRR | Target coverage (source / eligible) | '
        'Prediction coverage (source / eligible) | Failed |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |',
    ]

    def pct(value):
        return 'NA' if value is None else f'{100 * value:.2f}%'

    for candidate_type in ('mass', 'formula'):
        for group in groups[candidate_type]:
            metric = group['metrics']
            row = [group['name'].replace('|', '\\|'), candidate_type, str(group['queries'])]
            if metric is None:
                row += ['below fixed N threshold'] + ['—'] * 7
            else:
                row += [pct(metric[f'recall_at_{k}']) for k in (1, 5, 10, 20)]
                row += ['NA' if metric['mrr'] is None else f"{metric['mrr']:.6f}"]
                row += [f"{pct(metric['target_coverage_source'])} / {pct(metric['target_coverage_eligible'])}"]
                row += [f"{pct(metric['candidate_prediction_coverage_source'])} / {pct(metric['candidate_prediction_coverage_eligible'])}"]
                row += [str(metric['failed_queries'])]
            lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', 'Failure reasons (all nonempty groups, including overlapping views):', '']
    for kind in ('mass', 'formula'):
        for group in groups[kind]:
            if group['metrics'] and group['metrics']['failure_reasons']:
                lines.append(f"- {kind} / {group['name']}: {json.dumps(group['metrics']['failure_reasons'], ensure_ascii=False)}")
    lines += ['', 'Groups describe associations, not isolated causal effects of CE, adduct or instrument. '
              'No test-based model selection or direct comparison with a different evaluator is implied.', '']
    return '\n'.join(lines)


def summarize_files(manifest_path, predictions, output):
    """Reuse complete per-query predictions; refuse mixed models or partial splits."""
    if set(predictions) != {'mass', 'formula'}:
        raise ValueError('Both candidate protocols must be reported')
    paths = {'query_manifest': Path(manifest_path), **{k: Path(v) for k, v in predictions.items()}}
    before = {k: file_sha256(p) for k, p in paths.items()}
    manifest = json.loads(paths['query_manifest'].read_text())
    records = {k: read_jsonl(paths[k]) for k in ('mass', 'formula')}
    groups = {k: grouped_metrics(v, manifest) for k, v in records.items()}
    for kind, rows in records.items():
        if rows[0]['candidate_type'] != kind:
            raise ValueError('Prediction candidate type disagrees with the requested input')
    for key in ('checkpoint_sha256', 'evaluator_protocol', 'evaluator_sha256'):
        if records['mass'][0][key] != records['formula'][0][key]:
            raise ValueError(f'Mass and Formula cannot mix models or evaluators: {key}')
    if before != {k: file_sha256(p) for k, p in paths.items()}:
        raise ValueError('Prediction inputs changed during aggregation')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json_exclusive(output / 'query_manifest.json', manifest)
    for kind, rows in records.items():
        write_jsonl_exclusive(output / f'{kind}_queries.jsonl', rows)
    write_json_exclusive(output / 'metrics.json', {
        'schema_version': 1, 'split': 'test', 'groups': groups,
        'checkpoint_sha256': records['mass'][0]['checkpoint_sha256'],
        'evaluator_protocol': records['mass'][0]['evaluator_protocol'],
        'evaluator_sha256': records['mass'][0]['evaluator_sha256'], 'test_used_for_selection': False,
    })
    with (output / 'report.md').open('x', encoding='utf-8') as stream:
        stream.write(report_markdown(groups))
    files = ('query_manifest.json', 'mass_queries.jsonl', 'formula_queries.jsonl', 'metrics.json', 'report.md')
    write_json_exclusive(output / 'receipt.json', {
        'state': 'complete_grouped_aggregation', 'test_used_for_selection': False,
        'inputs': {k: {'path': str(p.resolve()), 'sha256': before[k]} for k, p in paths.items()},
        'files': {name: file_sha256(output / name) for name in files},
        'aggregation_sha256': file_sha256(Path(__file__).with_name('grouped_retrieval.py')),
    })
    return output


def load_report(directory):
    directory = Path(directory)
    receipt = json.loads((directory / 'receipt.json').read_text())
    required = ('query_manifest.json', 'mass_queries.jsonl', 'formula_queries.jsonl', 'metrics.json', 'report.md')
    if receipt['state'] != 'complete_grouped_aggregation':
        raise ValueError('Report has no completed aggregation receipt')
    for name in required:
        if file_sha256(directory / name) != receipt['files'].get(name):
            raise ValueError(f'Grouped report fingerprint mismatch: {name}')
    manifest = json.loads((directory / 'query_manifest.json').read_text())
    records = {k: read_jsonl(directory / f'{k}_queries.jsonl') for k in ('mass', 'formula')}
    saved = json.loads((directory / 'metrics.json').read_text())
    if saved['groups'] != {k: grouped_metrics(v, manifest) for k, v in records.items()}:
        raise ValueError('Saved group metrics do not reproduce from per-query records')
    return manifest, records


def compare_reports(baseline, candidate, output):
    first, a = load_report(baseline)
    second, b = load_report(candidate)
    if first != second:
        raise ValueError('Paired reports must use the same fixed query manifest')
    changes = {k: paired_group_changes(a[k], b[k], first) for k in ('mass', 'formula')}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json_exclusive(output / 'paired_changes.json', {
        'schema_version': 1, 'state': 'complete_paired_comparison', 'split': 'test',
        'test_used_for_selection': False, 'confidence_intervals': 'not_requested',
        'baseline': {'path': str(Path(baseline).resolve()), 'receipt_sha256': file_sha256(Path(baseline) / 'receipt.json')},
        'candidate': {'path': str(Path(candidate).resolve()), 'receipt_sha256': file_sha256(Path(candidate) / 'receipt.json')},
        'groups': changes,
    })
    return changes
