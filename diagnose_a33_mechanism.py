"""Run the fixed-strata A33 saved-score mechanism diagnostic on CPU."""

import argparse
import json
import logging
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New exclusive directory under the external storage audits root")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from SpecEmbedding.utils.a33_mechanism_diagnostic import run_a33_mechanism_diagnostic

    result = run_a33_mechanism_diagnostic(
        args.run_root,
        args.audit_report,
        args.decision,
        args.output_root,
    )
    print(json.dumps({
        "state": result["state"],
        "selected_epoch": result["selected_epoch"],
        "full_query_metrics": result["full_query_metrics"],
        "fixed_strata_delta_difference_low_minus_high": (
            result["fixed_identity_balanced_strata"]["delta_difference_low_minus_high"]
        ),
        "mechanism_interpretation": result["mechanism_interpretation"],
        "promotion_changed": result["promotion_changed"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
