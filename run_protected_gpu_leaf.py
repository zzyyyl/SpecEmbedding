"""Execute one immutable, admitted A33 GPU leaf in the guarded payload PID."""

from __future__ import annotations

import argparse
import sys

from SpecEmbedding.utils.protected_gpu_leaf import ProtectedLeafError, run_protected_leaf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--registration-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        run_protected_leaf(args.registration, args.registration_sha256)
    except (ProtectedLeafError, OSError, ValueError) as error:
        print(f"protected A33 GPU leaf admission failed: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
