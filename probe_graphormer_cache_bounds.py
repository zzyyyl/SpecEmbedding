"""CLI for a bounded, nonformal CPU graph cache size diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from SpecEmbedding.utils.graphormer_cache_bounds import (
    MAX_IO_CHUNK_BYTES,
    write_graph_cache_bounds_probe,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-cache", type=Path, required=True,
                        help="Explicit molecule graph cache directory")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New exclusive directory for receipt.json")
    parser.add_argument("--chunk-bytes", type=int, default=MAX_IO_CHUNK_BYTES,
                        help="Int64 pointer scan read size; a multiple of 8 up to 1 MiB")
    args = parser.parse_args()

    try:
        receipt = write_graph_cache_bounds_probe(
            args.graph_cache,
            args.output_dir,
            chunk_bytes=args.chunk_bytes,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "state": receipt["state"],
        "graph_count": receipt["graph_count"],
        "max_nodes": receipt["max_nodes"],
        "max_edges": receipt["max_edges"],
        "max_raw_tensor_bytes": receipt["max_raw_tensor_bytes"],
        "raw_tensor_cache_20000_bytes": receipt["raw_tensor_cache_20000_bytes"],
        "receipt": str(args.output_dir.resolve() / "receipt.json"),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
