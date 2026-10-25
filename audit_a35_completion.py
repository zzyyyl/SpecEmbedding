"""Run the A35 full completion audit without synthesizing runner status.json."""

import argparse
from pathlib import Path

from SpecEmbedding.utils.a35_completion_audit import audit_a35_completion, write_a35_completion_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--audit-root", required=True)
    parser.add_argument("--output", required=True, help="New JSON report path outside run-root")
    args = parser.parse_args()
    run_root = Path(args.run_root).expanduser().resolve(strict=True)
    output = Path(args.output).expanduser()
    if not output.is_absolute() or output.resolve(strict=False).is_relative_to(run_root):
        parser.error("--output must be absolute and outside --run-root")
    report = audit_a35_completion(run_root, args.audit_root)
    write_a35_completion_report(report, output, run_root=run_root)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
