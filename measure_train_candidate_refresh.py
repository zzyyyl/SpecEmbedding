"""Measure the fixed A12 path or an explicitly bound A22 teacher on CUDA.

The command is an engineering measurement only.  It performs no optimizer
step, validation/test forward, retrieval metric calculation, or model
selection.  ``--prepare-only`` exercises the same input binding without model
construction or forward.  CPU is reserved for the synthetic utility tests and
the explicit input-only preflight; the production wrapper rejects CPU.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from SpecEmbedding.utils.train_candidate_refresh import (
    PreparedTrainInputs,
    prepare_train_inputs,
    run_train_candidate_refresh,
)


def _write_preflight(path: Path, prepared: PreparedTrainInputs, *, binding_sha256: str | None) -> dict:
    """Write an input-only receipt from the same source used by measurement."""

    payload = {
        "schema_version": 1,
        "state": "complete_cpu_preflight_without_model",
        "model_forward": False,
        "test_evaluated": False,
        "counts": {
            "molecules": len(prepared.molecules),
            "queries": len(prepared.sequences),
        },
        "protocol": {
            "binding_mode": prepared.model_protocol.get("binding_mode"),
            "candidate_binding": prepared.model_protocol["candidate_binding"],
            "teacher_binding_sha256": binding_sha256,
        },
        "decision": prepared.decision,
        "input_paths": {name: str(value) for name, value in prepared.input_paths.items()},
        "input_sha256": prepared.input_before,
        "dependency_paths": {name: str(value) for name, value in prepared.dependency_paths.items()},
        "dependency_sha256": prepared.dependency_before,
        "dependency_versions": prepared.dependency_versions_before,
        "preparation_timing": prepared.preparation_timing,
    }
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--device", help="Explicit CUDA device in the form cuda:N")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--teacher-binding", type=Path,
        help="Opt in to the strictly bound A22 epoch-28 teacher manifest",
    )
    parser.add_argument(
        "--teacher-binding-sha256",
        help="Required SHA-256 for --teacher-binding",
    )
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="Run prepare_train_inputs and write an input-only preflight receipt; never load a model",
    )
    parser.add_argument(
        "--preflight-output", type=Path,
        help="Output JSON path used with --prepare-only",
    )
    args = parser.parse_args(argv)
    if args.teacher_binding is None and args.teacher_binding_sha256 is not None:
        parser.error("--teacher-binding-sha256 requires --teacher-binding")
    if args.teacher_binding is not None and args.teacher_binding_sha256 is None:
        parser.error("--teacher-binding requires --teacher-binding-sha256")
    if args.prepare_only:
        if args.preflight_output is None:
            parser.error("--prepare-only requires --preflight-output")
        if args.output is not None:
            parser.error("--prepare-only does not accept --output")
    elif args.output is None or args.device is None:
        parser.error("measurement requires both --device and --output")
    elif args.preflight_output is not None:
        parser.error("--preflight-output requires --prepare-only")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.prepare_only:
        prepared = prepare_train_inputs(
            checkpoint=args.checkpoint,
            metadata_path=args.metadata,
            data_path=args.data_path,
            graph_cache=args.graph_cache,
            decision_path=args.decision,
            params_path=args.params,
            entry_path=Path(__file__).resolve(),
            teacher_binding=args.teacher_binding,
            teacher_binding_sha256=args.teacher_binding_sha256,
        )
        payload = _write_preflight(
            args.preflight_output, prepared, binding_sha256=args.teacher_binding_sha256,
        )
        print(json.dumps({"state": payload["state"], "output": str(args.preflight_output.resolve()),
                          "queries": payload["counts"]["queries"],
                          "molecules": payload["counts"]["molecules"]}, sort_keys=True))
        return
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
        teacher_binding=args.teacher_binding,
        teacher_binding_sha256=args.teacher_binding_sha256,
    )
    print(json.dumps({"state": report["state"], "output": str(args.output.resolve()),
                      "queries": report["counts"]["queries_seen"],
                      "molecules": report["counts"]["molecules_seen"]}, sort_keys=True))


if __name__ == "__main__":
    main()
