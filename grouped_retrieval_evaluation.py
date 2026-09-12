"""Fixed metadata census, formal prediction orchestration and CPU replay audit."""

import argparse
import json

from SpecEmbedding.utils.grouped_retrieval_io import compare_reports, prepare_manifest, summarize_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare-manifest')
    prepare.add_argument('--source-tsv', required=True)
    prepare.add_argument('--output', required=True)
    aggregate = commands.add_parser('summarize')
    aggregate.add_argument('--manifest', required=True)
    aggregate.add_argument('--mass-predictions', required=True)
    aggregate.add_argument('--formula-predictions', required=True)
    aggregate.add_argument('--output', required=True)
    compare = commands.add_parser('compare')
    compare.add_argument('--baseline', required=True)
    compare.add_argument('--candidate', required=True)
    compare.add_argument('--output', required=True)
    formal_common = {
        '--checkpoint': {'required': True}, '--input': {'required': True, 'dest': 'input_dir'},
        '--manifest': {'required': True, 'dest': 'manifest_path'},
        '--selection-freeze': {'required': True, 'dest': 'selection_freeze'},
        '--params': {'required': True, 'dest': 'params_path'},
        '--output': {'required': True}, '--index': {'dest': 'index_path'},
        '--graph-cache': {'dest': 'graph_cache'}, '--fingerprint-cache': {'dest': 'fingerprint_cache'},
    }
    preflight = commands.add_parser('preflight')
    for flag, kwargs in formal_common.items():
        preflight.add_argument(flag, **kwargs)
    predict = commands.add_parser('predict')
    for flag, kwargs in formal_common.items():
        predict.add_argument(flag, **kwargs)
    predict.add_argument('--device', required=True, help='Explicit cuda:N; formal prediction never falls back to CPU')
    audit = commands.add_parser('audit')
    audit.add_argument('--prediction', required=True, dest='prediction_dir')
    audit.add_argument('--input', required=True, dest='input_dir')
    audit.add_argument('--manifest', required=True, dest='manifest_path')
    audit.add_argument('--output', required=True)
    audit.add_argument('--index', dest='index_path')
    inputs = commands.add_parser('prepare-inputs')
    inputs.add_argument('--data-path', required=True)
    inputs.add_argument('--manifest', required=True)
    inputs.add_argument('--candidate-type', choices=('mass', 'formula'), required=True)
    inputs.add_argument('--config', required=True, help='Pinned params.yaml supplying data.tokenizer')
    inputs.add_argument('--workers', required=True, type=int)
    inputs.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'prepare-manifest':
        result = prepare_manifest(args.source_tsv, args.output)
    elif args.command == 'summarize':
        result = str(summarize_files(args.manifest, {
            'mass': args.mass_predictions, 'formula': args.formula_predictions,
        }, args.output))
    elif args.command == 'compare':
        result = compare_reports(args.baseline, args.candidate, args.output)
    elif args.command == 'prepare-inputs':
        from pathlib import Path

        import yaml

        from SpecEmbedding.utils.grouped_retrieval_inputs import prepare_test_inputs
        settings = yaml.safe_load(Path(args.config).read_text())
        result = prepare_test_inputs(args.data_path, args.manifest, args.candidate_type,
                                     settings['data']['tokenizer'], args.output, workers=args.workers)
    elif args.command == 'preflight':
        from SpecEmbedding.utils.grouped_retrieval_formal import preflight_formal_prediction

        result = preflight_formal_prediction(
            args.checkpoint, args.input_dir, args.manifest_path, args.selection_freeze, args.output,
            params_path=args.params_path, index_path=args.index_path, graph_cache=args.graph_cache,
            fingerprint_cache=args.fingerprint_cache)
    elif args.command == 'predict':
        from SpecEmbedding.utils.grouped_retrieval_formal import run_formal_prediction

        result = run_formal_prediction(
            args.checkpoint, args.input_dir, args.manifest_path, args.selection_freeze, args.output,
            device=args.device,
            params_path=args.params_path,
            index_path=args.index_path, graph_cache=args.graph_cache, fingerprint_cache=args.fingerprint_cache)
    else:
        from SpecEmbedding.utils.grouped_retrieval_formal import audit_formal_prediction

        result = audit_formal_prediction(
            args.prediction_dir, args.input_dir, args.manifest_path, args.output, index_path=args.index_path)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    if args.command in ('preflight', 'predict'):
        state = result.get('state') if isinstance(result, dict) else None
        if (not isinstance(state, str) or state.startswith(('failed', 'quarantined'))
                or result.get('execution_error') is not None):
            raise SystemExit(2)
    if args.command == 'audit' and result.get('formal_report_eligible') is False:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
