#!/usr/bin/env python3
"""Run the read-only A27/A28 negative-sampling CPU diagnostics.

The command deliberately accepts only complete, train-only audited artifacts.
It has no ``--limit`` option: a formal invocation is bound to all 194119
training queries.  The command reads the checkpoint only for its scalar
``logit_scale`` and never constructs a model or performs a forward pass.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

from SpecEmbedding.utils.negative_sampling_diagnostic import (
    EPOCH,
    SEED,
    TRAIN_QUERY_COUNT,
    DiagnosticInputError,
    diagnose_n1,
    diagnose_n2_support,
    input_records_after,
    load_a22_pool_reference,
    load_audited_candidates,
    load_checkpoint_logit_scale,
    load_d33_measurement,
    load_sample_reference,
    replay_a12_production_reference,
    replay_a22_fixed_d33_reference,
    write_report,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CPU-only provenance-bound N1/N2 negative-sampling diagnostic"
    )
    parser.add_argument("--measurement-dir", required=True, type=Path)
    parser.add_argument("--candidate-metadata", required=True, type=Path)
    parser.add_argument("--candidate-receipt", required=True, type=Path)
    parser.add_argument("--candidate-verification", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--a12-sample", type=Path,
                        help="Audited A12 identity sample NPZ (all 194119 queries, 16 slots)")
    parser.add_argument("--a12-sample-receipt", type=Path)
    parser.add_argument("--a22-sample", type=Path,
                        help=(
                            "Audited A22 sample NPZ (explicit molecule/source arrays or "
                            "records[...,2]), with a receipt bound to this D33 measurement"
                        ))
    parser.add_argument("--a22-sample-receipt", type=Path)
    parser.add_argument(
        "--a22-score-pool",
        type=Path,
        help=(
            "Optional ModelScorePool pickle already bound to this exact D33 score snapshot; "
            "ordinary A22 refresh pools are rejected. Without it, replay the production "
            "A22 algorithm on fixed D33 scores"
        ),
    )
    parser.add_argument("--run-n2", action="store_true",
                        help="Also hash/map D33's molecule bank and measure ReLU support only")
    return parser


def _input_record_map(candidates: Any, measurement: Any, checkpoint: dict[str, Any],
                      a12: Any, a22: Any) -> dict[str, Any]:
    def file_binding(record: Any) -> dict[str, Any]:
        """Keep only the immutable file fields for before/after rehashing.

        A ModelScorePool reference carries additional in-memory provenance
        (pool version and kind) beside its pickle file record.  Those fields
        belong in reference metadata, not in the file-record equality check.
        """

        if not isinstance(record, dict):
            return record
        observed = record.get("observed")
        if isinstance(observed, dict):
            record = observed
        return {
            key: record[key]
            for key in ("path", "bytes", "sha256")
            if key in record
        }

    records: dict[str, Any] = {
        "candidate_metadata": file_binding(candidates.metadata_record),
        "candidate_receipt": file_binding(candidates.receipt_record),
        "candidate_verification": file_binding(candidates.verification_record),
        "measurement": file_binding(measurement.measurement_record),
        "checkpoint": file_binding(checkpoint["checkpoint"]),
    }
    for name, record in measurement.artifact_records.items():
        records[f"measurement.{name}"] = file_binding(record)
    for label, reference in (("a12_sample", a12), ("a22_sample", a22)):
        if reference is None:
            continue
        artifact_path = reference.artifact_record.get("path")
        if not (isinstance(artifact_path, str) and artifact_path.startswith("<")):
            records[label] = file_binding(reference.artifact_record)
        if reference.receipt_record is not None and reference.source_policy is None:
            records[f"{label}.receipt"] = reference.receipt_record
    return records


def _workload_estimate(measurement: Any, *, run_n2: bool) -> dict[str, Any]:
    queries, width = measurement.score_shape
    molecule_spec = measurement.molecule_artifact["spec"]
    shape = molecule_spec.get("shape")
    dimension = int(shape[1]) if isinstance(shape, list) and len(shape) == 2 else None
    result: dict[str, Any] = {
        "queries": int(queries),
        "candidate_width": int(width),
        "n1_score_grouping": {"order": "O(Q*K)", "scalar_entries": int(queries * width)},
        "n2_requested": bool(run_n2),
        "n2_geometry": {"order": "O(Q*K*D)", "dimension": dimension},
    }
    if run_n2 and dimension is not None:
        result["n2_geometry"]["float_multiply_add_upper_bound"] = int(queries * width * dimension)
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.a12_sample_receipt is not None and args.a12_sample is None:
        raise DiagnosticInputError("--a12-sample-receipt requires --a12-sample")
    if args.a22_sample_receipt is not None and args.a22_sample is None:
        raise DiagnosticInputError("--a22-sample-receipt requires --a22-sample")
    if args.a22_score_pool is not None and args.a22_sample is not None:
        raise DiagnosticInputError("Choose either --a22-sample or --a22-score-pool, not both")
    if args.a22_sample is not None and args.a22_sample_receipt is None:
        raise DiagnosticInputError(
            "--a22-sample requires a receipt bound to the exact D33 measurement"
        )
    if args.output.expanduser().resolve().exists():
        raise DiagnosticInputError(f"Refusing to reuse diagnostic output directory: {args.output}")

    started_wall = time.perf_counter()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    started_cpu = (float(usage.ru_utime), float(usage.ru_stime))
    started_rss = int(usage.ru_maxrss)

    candidates = load_audited_candidates(
        args.candidate_metadata,
        args.candidate_receipt,
        args.candidate_verification,
        expected_queries=TRAIN_QUERY_COUNT,
    )
    checkpoint = load_checkpoint_logit_scale(args.checkpoint)
    measurement = load_d33_measurement(
        args.measurement_dir,
        candidates,
        expected_queries=TRAIN_QUERY_COUNT,
        require_molecule_bank=bool(args.run_n2),
        expected_checkpoint_sha256=checkpoint["checkpoint"]["sha256"],
    )

    a12 = (
        replay_a12_production_reference(candidates)
        if args.a12_sample is None
        else load_sample_reference(
            args.a12_sample,
            candidates,
            label="A12",
            receipt_path=args.a12_sample_receipt,
            expected_seed=SEED,
            expected_epoch=EPOCH,
        )
    )
    if args.a22_sample is not None:
        a22 = load_sample_reference(
            args.a22_sample,
            candidates,
            label="A22",
            receipt_path=args.a22_sample_receipt,
            expected_measurement_sha256=measurement.measurement_record["sha256"],
            expected_seed=SEED,
            expected_epoch=EPOCH,
        )
    elif args.a22_score_pool is not None:
        a22 = load_a22_pool_reference(
            args.a22_score_pool,
            candidates,
            measurement,
            score_scale=float(checkpoint["score_scale"]),
        )
    else:
        a22 = replay_a22_fixed_d33_reference(
            candidates,
            measurement,
            score_scale=float(checkpoint["score_scale"]),
            checkpoint_sha256=checkpoint["checkpoint"]["sha256"],
        )

    per_query, n1_summary = diagnose_n1(
        candidates,
        measurement,
        score_scale=float(checkpoint["score_scale"]),
        uniform_reference=a12,
        a22_reference=a22,
    )
    summary: dict[str, Any] = {
        **n1_summary,
        "protocol": {
            "train_queries_required": TRAIN_QUERY_COUNT,
            "candidate_width_required": 256,
            "no_limit": True,
            "no_model_forward": True,
            "uses_validation_or_test": False,
            "mass_2d_identity_pool": True,
            "positive_forcing": False,
        },
        "checkpoint": checkpoint,
        "workload_estimate": _workload_estimate(measurement, run_n2=args.run_n2),
        "reference_provenance": {
            "a12": a12.source_policy if a12.source_policy is not None else (
                "audited_artifact" if a12.audited else "artifact_without_receipt"
            ),
            "a22": a22.source_policy if a22.source_policy is not None else (
                "audited_artifact" if a22.audited else "artifact_without_receipt"
            ),
        },
        "reference_artifact_metadata": {
            label: {
                key: value
                for key, value in reference.artifact_record.items()
                if key not in {"path", "bytes", "sha256"}
            }
            for label, reference in (("a12", a12), ("a22", a22))
        },
    }
    summary["formal_report_eligible"] = bool(
        summary["formal_report_eligible"]
        and a12.audited
        and a22.audited
    )

    if args.run_n2:
        n2_per_query, n2_summary = diagnose_n2_support(
            candidates,
            measurement,
            per_query,
            score_scale=float(checkpoint["score_scale"]),
        )
        per_query.update(n2_per_query)
        summary["n2"] = n2_summary
        summary["formal_report_eligible"] = bool(
            summary["formal_report_eligible"] and n2_summary["formal_report_eligible"]
        )
        summary["formal_blockers"].extend(n2_summary["formal_blockers"])

    records = _input_record_map(candidates, measurement, checkpoint, a12, a22)
    summary["input_sha256_before"] = {
        name: (dict(item.get("observed", item)) if isinstance(item, dict) else item)
        for name, item in records.items()
    }
    summary["input_sha256_after"] = input_records_after(records)
    summary["runtime"] = {
        "wall_seconds": float(time.perf_counter() - started_wall),
        "cpu_user_seconds": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime - started_cpu[0]),
        "cpu_system_seconds": float(resource.getrusage(resource.RUSAGE_SELF).ru_stime - started_cpu[1]),
        "max_rss_bytes": int(max(started_rss, int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)) * 1024),
    }
    summary["runtime"]["rss_unit"] = "bytes; Linux ru_maxrss converted from KiB"
    result = write_report(args.output, per_query=per_query, summary=summary)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        run(args)
    except (DiagnosticInputError, OSError, ValueError) as error:
        print(f"diagnose_negative_sampling: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
