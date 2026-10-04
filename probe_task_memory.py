"""Run one fixed, administrator-reviewed task memory probe mode."""

import argparse
import sys
from typing import List, Optional

from SpecEmbedding.utils.task_memory_probe import run_probe


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("inheritance", "overlimit"))
    arguments = parser.parse_args(argv)
    return run_probe(arguments.mode)


if __name__ == "__main__":
    sys.exit(main())
