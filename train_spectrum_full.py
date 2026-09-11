"""Audited train-only original-spectrum pretraining; never reuse legacy weights."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from SpecEmbedding.config import config
from SpecEmbedding.trainer.trainer_spectrum_full import train_spectrum_pretraining
from SpecEmbedding.utils.runtime import resolve_device, setup_logging
from SpecEmbedding.utils.spectrum_pretraining import (
    audit_spectrum_pretraining,
    pretraining_inputs,
    require,
    validate_pretraining_settings,
    write_json,
)
from SpecEmbedding.utils.storage import external_storage_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('check-inputs', 'train', 'audit'), required=True)
    parser.add_argument('--data-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-inputs', type=Path, help='Pinned complete CPU input check required for train/audit')
    parser.add_argument('--device', help='Explicit cuda:N; only the train mode accepts a device')
    args = parser.parse_args()
    require((args.mode != 'check-inputs') == (args.expected_inputs is not None),
            'Train/audit require the pinned CPU input check; check-inputs does not reuse one')
    settings = config.clean_spectrum_pretraining.to_dict()
    validate_pretraining_settings(settings)
    root = external_storage_root(os.environ.get('SPECEMBEDDING_STORAGE_ROOT'))
    require(args.output.resolve().is_relative_to(root) and args.output.resolve() != root,
            'Pretraining artifacts must use the external project storage root')
    counts = config.fulltrain.expected_counts.to_dict()
    require(counts == {'train': 194119, 'val': 19429, 'test': 17556} and settings['seed'] == 42,
            'Formal pretraining uses the complete v1.5 split and seed42')
    require(config.fulltrain.exclude_val_query_indices == [7686, 7687, 7688, 8464, 8465, 8466],
            'Pretraining identity audit must preserve the fixed validation exclusions')
    if args.mode == 'train':
        require(args.device is not None and args.device.startswith('cuda:')
                and os.environ.get('SPECEMBEDDING_REQUIRE_CUDA') == '1',
                'Formal pretraining requires the strict GPU runner and explicit cuda:N')
        require(not args.output.exists(), 'Pretraining requires a new output directory')
        source = Path(__file__).resolve().parent
        require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=source, text=True, timeout=10).strip(),
                'Formal pretraining requires clean frozen source')
        device = resolve_device(args.device)
    else:
        require(args.device is None and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
                and os.environ.get('SPECEMBEDDING_REQUIRE_CUDA') != '1', 'CPU pretraining audit must hide CUDA devices')
    setup_logging()
    dataset, inputs = pretraining_inputs(args.data_path, counts, config.fulltrain.exclude_val_query_indices,
        config.data.tokenizer.to_dict(), config.augmentation.to_dict(), settings['seed'])
    if args.expected_inputs is not None:
        require(json.loads(args.expected_inputs.read_text()) == inputs, 'Fresh pretraining inputs differ from CPU preflight')
    if args.mode == 'check-inputs':
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / 'inputs.json', inputs)
        result = {'state': 'complete_input_check', 'inputs': inputs, 'training_started': False}
    elif args.mode == 'train':
        result = train_spectrum_pretraining(dataset, settings=settings, spectrum_config=config.model.spec_encoder.to_dict(),
            inputs=inputs, output=args.output, device=device, formal=True)
    else:
        result = audit_spectrum_pretraining(args.output, dataset, inputs, settings=settings,
                                            spectrum_config=config.model.spec_encoder.to_dict())
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
