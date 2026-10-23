"""CLI for the A33 grouped test Graphormer tail preflight.

Production invocation requires two outer wrappers: run_with_storage.py must
provide a dedicated external runtime root, and run_with_memory_budget.py must
own the payload PID with finite AS/DATA limits and task RSS/headroom monitoring.
The audit output directory must be a new sibling of those runtime artifacts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("scan", "measure-cuda"):
        child = commands.add_parser(name)
        child.add_argument("--source-root", type=Path, required=True,
                           help="Fixed formal source worktree used to load the A33 evaluator")
        child.add_argument("--expected-source-commit", required=True,
                           help="Reviewed commit hash expected from --source-root")
        child.add_argument("--checkpoint", type=Path, required=True)
        child.add_argument("--input-dir", type=Path, required=True)
        child.add_argument("--manifest", type=Path, required=True)
        child.add_argument("--selection-freeze", type=Path, required=True)
        child.add_argument("--params", type=Path, required=True)
        child.add_argument("--graph-cache", type=Path, required=True)
        child.add_argument("--candidate-type", choices=("mass", "formula"), required=True)
        child.add_argument("--runtime-root", type=Path, required=True,
                           help="Must match SPECEMBEDDING_RUNTIME_ROOT from run_with_storage.py")
        child.add_argument("--memory-supervisor-output-dir", type=Path, required=True,
                           help="run_with_memory_budget.py --output-dir; its terminal receipt links task RSS evidence")
        child.add_argument("--output", type=Path, required=True,
                           help="New external-storage audit directory, separate from runtime and supervisor output")
    measure = commands.choices["measure-cuda"]
    measure.add_argument("--scan-receipt", type=Path, required=True)
    measure.add_argument("--scan-receipt-sha256", required=True,
                         help="Reviewed digest of scan/receipt.json")
    measure.add_argument("--device", required=True, help="Explicit CUDA device, e.g. cuda:0")
    return parser


def _load_logic(source_root: Path) -> Any:
    source_root = source_root.expanduser().resolve()
    formal_entry = source_root / "SpecEmbedding" / "utils" / "grouped_retrieval_formal.py"
    if not formal_entry.is_file():
        raise ValueError(f"--source-root does not contain the formal evaluator: {formal_entry}")
    if "SpecEmbedding" in sys.modules:
        raise ValueError("SpecEmbedding was imported before the fixed source root was pinned")
    sys.path.insert(0, str(source_root))
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

    local_root = Path(__file__).resolve().parents[1]
    helper_path = local_root / "SpecEmbedding" / "utils" / "a33_grouped_tail_preflight.py"
    spec = importlib.util.spec_from_file_location("a33_grouped_tail_preflight_logic", helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load owned tail preflight logic: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logic = _load_logic(args.source_root)
    # Verify the supervisor PID/starttime/rlimits and external storage bindings
    # before reading any model checkpoint or loading the full index.
    logic.verify_outer_memory_guard()
    storage = logic.validate_output_storage_context(
        output_dir=args.output,
        runtime_root=args.runtime_root,
        memory_supervisor_output_dir=args.memory_supervisor_output_dir,
    )
    cli_path = Path(__file__).resolve()
    common = {
        "checkpoint": args.checkpoint,
        "input_dir": args.input_dir,
        "manifest_path": args.manifest,
        "selection_freeze": args.selection_freeze,
        "params_path": args.params,
        "graph_cache": args.graph_cache,
        "candidate_type": args.candidate_type,
        "expected_source_commit": args.expected_source_commit,
        "cli_source_path": cli_path,
        "output_dir": args.output,
        "runtime_root": args.runtime_root,
        "memory_supervisor_output_dir": args.memory_supervisor_output_dir,
    }
    if args.command == "scan":
        receipt = logic.scan_grouped_test_tail(**common)
    else:
        receipt = logic.measure_grouped_test_tail_cuda(
            scan_receipt_path=args.scan_receipt,
            scan_receipt_sha256=args.scan_receipt_sha256,
            device_name=args.device,
            **common,
        )
    receipt_path = logic.write_receipt(args.output, receipt)
    print(json.dumps({"state": receipt["state"], "receipt": str(receipt_path),
                      "storage": storage}, ensure_ascii=False, sort_keys=True))
    return 0 if receipt["state"] in {
        "complete_scan", "complete_selected_checkpoint_forward_measurement",
    } else 2


if __name__ == "__main__":
    raise SystemExit(main())
