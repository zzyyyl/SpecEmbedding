"""CPU test inputs with full official IDs and unchanged source candidate positions."""

import hashlib
import json
import math
import pickle
from importlib.metadata import version
from pathlib import Path

import torch

from SpecEmbedding.utils.grouped_retrieval import validate_query_manifest
from SpecEmbedding.utils.grouped_retrieval_io import OFFICIAL_COUNTS, file_sha256, write_json_exclusive
from SpecEmbedding.utils.massspecgym_v15 import IDENTITY_POLICY, identity, verify_dataset
from SpecEmbedding.utils.retrieval_validation import PROTOCOL, build_validation_index

VAL_EXCLUSIONS = [7686, 7687, 7688, 8464, 8465, 8466]


def construction_provenance():
    utility = Path(__file__).parent
    files = [Path(__file__), utility / 'retrieval_validation.py', utility / 'massspecgym_v15.py',
             utility.parent / 'data/tokenizer.py']
    return {'source_sha256': {str(p): file_sha256(p) for p in files},
            'versions': {name: version(name) for name in ('torch', 'rdkit', 'matchms')}}


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def bind_raw_queries(raw, manifest):
    validate_query_manifest(manifest)
    if len(raw) != len(manifest['queries']):
        raise ValueError('Processed test does not contain every official query')
    for spectrum, query in zip(raw, manifest['queries'], strict=True):
        for field, saved in (('identifier', 'query_id'), ('fold', 'official_fold'), ('adduct', 'adduct'),
                             ('simulation_challenge', 'simulation_challenge')):
            if spectrum.get(field) != query[saved]:
                raise ValueError(f'Processed test differs from the official query metadata: {field}')
        ce = spectrum.get('collision_energy')
        if ce is not None and isinstance(ce, float) and math.isnan(ce):
            ce = None
        instrument = spectrum.get('instrument_type')
        # pandas stores missing string-column entries as float NaN in the original pickle.
        if isinstance(instrument, float) and math.isnan(instrument):
            instrument = None
        if isinstance(instrument, str) and instrument.strip().lower() in ('', 'nan', 'na', 'n/a', 'null'):
            instrument = None
        if ce != query['collision_energy_raw'] or instrument != query['instrument_raw']:
            raise ValueError(f'Processed test contains altered original CE or instrument conditions: {query["query_id"]}')


def candidate_query_metadata(raw, candidates, index):
    """Bind raw and graph-eligible pools separately, including source aliases and positives."""
    if index['raw_query_indices'] != list(range(len(raw))) or index['excluded_query_indices']:
        raise ValueError('Grouped test cannot apply validation exclusions or reorder queries')
    keys = dict(zip(index['mol_smiles'], index['mol_identity_2d'], strict=True))
    pools, rows = {}, []
    for i, spectrum in enumerate(raw):
        target = spectrum.get('smiles')
        target_identity = spectrum.get('identity_2d')
        valid = index['candidate_indices'][i] >= 0
        positions = index['source_positions'][i, valid].tolist()
        if target not in pools:
            source = candidates[target]
            labels = []
            for smiles in source:
                if smiles not in keys:
                    try:
                        keys[smiles] = identity(smiles)
                    except ValueError:
                        # Sanitization failures were already excluded by the shared source audit.
                        # Keep an explicit unknown identity in the raw pool, never a fabricated key.
                        keys[smiles] = None
                labels.append(None if keys[smiles] is None else keys[smiles] == target_identity)
            if any(labels[p] is None for p in positions):
                raise ValueError('A graph-eligible candidate has no audited 2D identity')
            if index['positive_mask'][i, valid].tolist() != [labels[p] for p in positions]:
                raise ValueError('Test positives do not match source identities')
            pools[target] = {
                'target_smiles': target, 'target_identity_2d': target_identity,
                'candidate_count': len(source), 'eligible_candidate_count': len(positions),
                'target_present_source': any(labels), 'target_present_eligible': any(labels[p] for p in positions),
                'source_identity_unavailable_count': labels.count(None),
                'candidate_pool_sha256': canonical_sha256({'source': source, 'eligible_source_positions': positions,
                    'identity_policy': IDENTITY_POLICY, 'graph_policy': 'rdkit_sanitized'}),
                'positive_mask_sha256': canonical_sha256({'target_identity_2d': target_identity,
                    'source_positive_mask': labels, 'eligible_source_positions': positions}),
            }
        if (pools[target]['eligible_candidate_count'] != len(positions)
                or index['positive_mask'][i, valid].any().item() != pools[target]['target_present_eligible']):
            raise ValueError('Repeated target pool changed between test queries')
        rows.append({'query_id': spectrum.get('identifier'), **pools[target]})
    return rows


def prepare_test_inputs(data_path, manifest_path, candidate_type, tokenizer_config, output, *, workers):
    if candidate_type not in ('mass', 'formula'):
        raise ValueError('Unknown candidate protocol')
    output, data_path, manifest_path = Path(output), Path(data_path), Path(manifest_path)
    if output.exists():
        raise FileExistsError('Refusing existing test input artifacts')
    manifest_hash = file_sha256(manifest_path)
    construction = construction_provenance()
    manifest = json.loads(manifest_path.read_text())
    if manifest['split_counts'] != OFFICIAL_COUNTS:
        raise ValueError('Formal test must retain all official folds and 17,556 test queries')
    # These exclusions only verify the inherited alignment dataset; they do not filter test.
    report = verify_dataset(data_path, OFFICIAL_COUNTS, VAL_EXCLUSIONS)
    if manifest['source']['sha256'] != report['sources']['MassSpecGym1.5.tsv']['sha256']:
        raise ValueError('Grouped metadata and processed spectra use different official releases')
    files = {name: file_sha256(data_path / name) for name in (
        'dataset_manifest.json', 'test.pkl', f'candidates_{candidate_type}.pkl', f'invalid_graph_{candidate_type}.jsonl')}
    if files[f'invalid_graph_{candidate_type}.jsonl'] != report['candidate_audits'][candidate_type]['graph_rejections']['sha256']:
        raise ValueError('Source graph rejection audit changed')
    with (data_path / 'test.pkl').open('rb') as stream:
        raw = pickle.load(stream)
    bind_raw_queries(raw, manifest)
    with (data_path / f'candidates_{candidate_type}.pkl').open('rb') as stream:
        candidates = pickle.load(stream)
    rejections = {}
    for line in (data_path / f'invalid_graph_{candidate_type}.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['target'] in rejections:
            raise ValueError('Duplicate graph rejection source')
        rejections[row['target']] = row['rejected']
    index = build_validation_index(raw, candidates, [], rejections, tokenizer_config, workers=workers)
    index.update(split='test', candidate_type=candidate_type, query_manifest_sha256=manifest_hash,
                 query_metadata=candidate_query_metadata(raw, candidates, index),
                 dataset_manifest_sha256=files['dataset_manifest.json'], dataset_outputs=report['outputs'],
                 graph_policy='rdkit_sanitized', construction=construction,
                 input_sha256={str(data_path / k): v for k, v in files.items()})
    if (files != {name: file_sha256(data_path / name) for name in files}
            or manifest_hash != file_sha256(manifest_path) or construction_provenance() != construction):
        raise ValueError('Test sources changed while building the index')
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'index.pt').open('xb') as stream:
        torch.save(index, stream)
    receipt = {
        'state': 'complete_test_index_no_model_predictions', 'split': 'test', 'candidate_type': candidate_type,
        'queries': len(raw), 'molecules': len(index['mol_smiles']), 'protocol': PROTOCOL,
        'index_sha256': file_sha256(output / 'index.pt'), 'query_manifest_sha256': manifest_hash,
        'input_sha256': index['input_sha256'], 'tokenizer_config': tokenizer_config,
        'construction': construction,
        'excluded_test_queries': [], 'forcing': False, 'limit': 0,
        'source_candidates': sum(row['candidate_count'] for row in index['query_metadata']),
        'eligible_candidates': sum(row['eligible_candidate_count'] for row in index['query_metadata']),
        'source_identity_unavailable_candidates': sum(row['source_identity_unavailable_count'] for row in index['query_metadata']),
        'target_queries_source': sum(row['target_present_source'] for row in index['query_metadata']),
        'target_queries_eligible': sum(row['target_present_eligible'] for row in index['query_metadata']),
        'test_used_for_selection': False,
    }
    write_json_exclusive(output / 'receipt.json', receipt)
    return receipt


def load_test_inputs(directory, manifest_path):
    directory = Path(directory)
    receipt = json.loads((directory / 'receipt.json').read_text())
    if (receipt['state'] != 'complete_test_index_no_model_predictions'
            or receipt['index_sha256'] != file_sha256(directory / 'index.pt')
            or receipt['query_manifest_sha256'] != file_sha256(manifest_path)
            or not all(file_sha256(path) == digest for path, digest in receipt['input_sha256'].items())):
        raise ValueError('Test input receipt or source fingerprint changed')
    current = construction_provenance()
    # A fixed worktree may move; content fingerprints and versions must remain identical.
    if (receipt['construction']['versions'] != current['versions']
            or {Path(p).name: h for p, h in receipt['construction']['source_sha256'].items()}
            != {Path(p).name: h for p, h in current['source_sha256'].items()}):
        raise ValueError('Test construction changed; rebuild the input cache')
    manifest = json.loads(Path(manifest_path).read_text())
    validate_query_manifest(manifest)
    index = torch.load(directory / 'index.pt', map_location='cpu', weights_only=False)
    n = len(manifest['queries'])
    if (index['split'] != 'test' or index['candidate_type'] != receipt['candidate_type']
            or index['query_manifest_sha256'] != receipt['query_manifest_sha256']
            or index['protocol'] != receipt['protocol'] or index['protocol'] != PROTOCOL
            or index['identity_policy'] != IDENTITY_POLICY or index['graph_policy'] != 'rdkit_sanitized'
            or index['raw_query_indices'] != list(range(n)) or index['excluded_query_indices']
            or index['tokenizer_config'] != receipt['tokenizer_config'] or len(index['sequences']) != n
            or index['construction'] != receipt['construction']
            or index['source_query_count'] != n or receipt['queries'] != n
            or [r['query_id'] for r in index['query_metadata']] != [q['query_id'] for q in manifest['queries']]):
        raise ValueError('Test index differs from the fixed complete query protocol')
    ids, positive, positions = index['candidate_indices'], index['positive_mask'], index['source_positions']
    if (ids.dtype != torch.int64 or positive.dtype != torch.bool or positions.dtype != torch.int64
            or ids.shape != positive.shape or ids.shape != positions.shape or ids.shape[0] != n or ids.shape[1] > 256
            or ids.min() < -1 or ids.max() >= len(index['mol_smiles']) or (positive & (ids < 0)).any()):
        raise ValueError('Invalid test candidate matrix')
    return index, manifest, receipt
