"""Prepare the full grouped-test molecule graph cache under the memory guard."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from SpecEmbedding.utils.grouped_retrieval_graph_cache import (
    MAX_CHUNK_SIZE,
    MAX_WALL_SECONDS,
    GraphCachePreparationError,
    prepare_grouped_retrieval_graph_cache,
)


def _bounded_positive_int(name: str, maximum: int):
    def parse(raw: str) -> int:
        try:
            value = int(raw, 10)
        except ValueError as error:
            raise argparse.ArgumentTypeError("%s must be a positive integer" % name) from error
        if value <= 0 or value > maximum:
            raise argparse.ArgumentTypeError("%s must be between 1 and %d" % (name, maximum))
        return value

    return parse


def _production_output_path(path: Path) -> Path:
    if path.exists() or path.is_symlink():
        raise FileExistsError("Refusing existing graph-cache output: %s" % path)
    if not path.is_absolute():
        raise GraphCachePreparationError("--output-dir must be an absolute new path under /data1")
    resolved = path.resolve(strict=False)
    try:
        common = os.path.commonpath(("/data1", str(resolved)))
    except ValueError as error:
        raise GraphCachePreparationError("--output-dir must be below /data1") from error
    if common != "/data1" or resolved == Path("/data1"):
        raise GraphCachePreparationError("--output-dir must be a new child path below /data1")
    if not resolved.parent.is_dir():
        raise GraphCachePreparationError("--output-dir parent must already exist")
    return resolved


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build and fully audit the complete natural MassSpecGym test graph cache. "
            "Requires run_with_memory_budget.py with max-owned-children=0; does not load a model."
        )
    )
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--query-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-type", choices=("mass", "formula"), required=True)
    parser.add_argument("--chunk-size", type=_bounded_positive_int("--chunk-size", MAX_CHUNK_SIZE), required=True)
    parser.add_argument("--max-seconds", type=_bounded_positive_int("--max-seconds", MAX_WALL_SECONDS), required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        output_dir = _production_output_path(args.output_dir)
        receipt = prepare_grouped_retrieval_graph_cache(
            inputs_dir=args.inputs_dir,
            query_manifest=args.query_manifest,
            output_dir=output_dir,
            candidate_type=args.candidate_type,
            chunk_size=args.chunk_size,
            max_seconds=args.max_seconds,
        )
    except (GraphCachePreparationError, OSError, ValueError, RuntimeError) as error:
        print("grouped test graph-cache preparation failed: %s" % error, file=sys.stderr, flush=True)
        return 1
    print(
        json.dumps(
            {
                "state": receipt["state"],
                "output_dir": str(output_dir),
                "candidate_type": receipt["candidate_type"],
                "query_count": receipt["query_count"],
                "molecule_count": receipt["molecule_count"],
                "workers": receipt["workers"],
                "manifest_sha256": receipt["graph_cache"]["manifest_sha256"],
                "audit_sha256": receipt["graph_cache"]["audit_sha256"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
