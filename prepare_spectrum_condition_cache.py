"""Prepare and freshly audit the independent A26 adduct/CE train/val cache on CPU."""

import argparse
import json
import logging
from pathlib import Path

from SpecEmbedding.config import config
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.spectrum_condition_metadata import (
    audit_spectrum_condition_cache,
    load_spectrum_condition_cache,
    prepare_spectrum_condition_cache,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New external storage directory; no overwrite/resume")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Refusing an existing spectrum condition cache output")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = config.spectrum_conditioning_encoder.to_dict()
    options = (config.fulltrain.expected_counts.to_dict(), config.fulltrain.exclude_val_query_indices,
               config.data.tokenizer.to_dict(), settings)
    prepare_spectrum_condition_cache(args.data_path, args.output, *options)
    audit_spectrum_condition_cache(args.data_path, args.output, *options)
    splits = {split: load_spectrum_condition_cache(args.data_path, args.output, split, *options)
              for split in ("train", "val")}
    report = {
        "state": "complete_spectrum_condition_cache_preparation", "cpu_only": True,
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

