"""Measure the fixed A12 model's complete train candidate-refresh path on CUDA.

The command is an engineering measurement only.  It performs no optimizer
step, validation/test forward, retrieval metric calculation, or model
selection.  CPU is reserved for the synthetic utility tests and is rejected by
the production wrapper.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from SpecEmbedding.utils.train_candidate_refresh import (
    run_train_candidate_refresh,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--device", required=True, help="Explicit CUDA device in the form cuda:N")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = run_train_candidate_refresh(
        checkpoint=args.checkpoint,
        metadata_path=args.metadata,
        data_path=args.data_path,
        graph_cache=args.graph_cache,
        decision_path=args.decision,
        params_path=args.params,
        device=args.device,
        output=args.output,
        entry_path=Path(__file__).resolve(),
    )
    print(json.dumps({"state": report["state"], "output": str(args.output.resolve()),
                      "queries": report["counts"]["queries_seen"],
                      "molecules": report["counts"]["molecules_seen"]}, sort_keys=True))


if __name__ == "__main__":
    main()
