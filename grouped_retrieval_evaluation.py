"""CPU-only fixed metadata census, complete-query aggregation and paired comparison."""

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
    else:
        from pathlib import Path

        import yaml

        from SpecEmbedding.utils.grouped_retrieval_inputs import prepare_test_inputs
        settings = yaml.safe_load(Path(args.config).read_text())
        result = prepare_test_inputs(args.data_path, args.manifest, args.candidate_type,
                                     settings['data']['tokenizer'], args.output, workers=args.workers)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
