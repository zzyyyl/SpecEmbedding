#!/usr/bin/env python3
"""Dispatch one prepared A33 Graphormer resource measurement.

The root agent is responsible for starting this command detached when the
request is approved.  Importing this entry point or validating a request does
not start a child; ``--request`` is the only execution path.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from SpecEmbedding.utils.graphormer_probe_dispatch import DispatchError, dispatch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True,
                        help="Explicit, hashed A33 single-dispatch request JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return dispatch(args.request)
    except (DispatchError, OSError, ValueError, RuntimeError) as error:
        print(f"A33 probe dispatch failed: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
