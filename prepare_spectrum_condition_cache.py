"""Prepare and freshly audit a schema-pinned spectrum-condition cache on CPU."""

import argparse
import json
import logging
from pathlib import Path

from SpecEmbedding.config import config
from SpecEmbedding.models_spectrum_conditioning import validate_spectrum_conditioning
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.spectrum_condition_metadata import (
    audit_spectrum_condition_cache,
    load_spectrum_condition_cache,
    prepare_spectrum_condition_cache,
)

PRESETS = {
    "a26_global_adduct_ce": "spectrum_conditioning_encoder",
    "a35_ce_only": "ce_only_spectrum_conditioning_encoder",
}


def condition_settings_for_preset(preset, active_config=config):
    try:
        setting_name = PRESETS[preset]
    except KeyError as error:
        raise ValueError(f"Unknown spectrum-condition preset: {preset!r}") from error
    if not hasattr(active_config, setting_name):
        raise ValueError(f"Selected condition preset {setting_name!r} is absent from the active config")
    settings = getattr(active_config, setting_name).to_dict()
    validate_spectrum_conditioning(settings)
    return settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New external storage directory; no overwrite/resume")
    parser.add_argument("--preset", choices=tuple(PRESETS), default="a26_global_adduct_ce",
                        help="Condition schema to bind; defaults to the historical A26 preset")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Refusing an existing spectrum condition cache output")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        settings = condition_settings_for_preset(args.preset)
    except ValueError as error:
        parser.error(str(error))
    options = (config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices,
               config.data.tokenizer.to_dict(), settings)
    prepare_spectrum_condition_cache(args.data_path, args.output, *options)
    audit_spectrum_condition_cache(args.data_path, args.output, *options)
    splits = {split: load_spectrum_condition_cache(args.data_path, args.output, split, *options)
              for split in ("train", "val")}
    report = {
        "state": "complete_spectrum_condition_cache_preparation", "cpu_only": True,
        "preset": args.preset,
        "model_encoding_performed": False, "test_evaluated": False,
        "splits": {split: {"queries": len(value.rows), "provenance": value.provenance}
                   for split, value in splits.items()},
        "entry_source_sha256": sha256_file(Path(__file__)),
    }
    with (args.output / "preparation.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    print(json.dumps({"state": report["state"],
                      "queries": {split: len(value.rows) for split, value in splits.items()}}, indent=2))


if __name__ == "__main__":
    main()

