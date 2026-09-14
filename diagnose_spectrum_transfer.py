#!/usr/bin/env python3
"""Run the fixed-weight spectrum-transfer representation diagnostic.

Run every stage through ``run_with_storage.py`` with a dedicated external
``--runtime-root`` (all output directories must be new):

  python diagnose_spectrum_transfer.py prepare \
      --data-dir /data1/.../data/MassSpecGym \
      --output /data1/.../diagnostic_inputs \
      --runtime-root /data1/.../runtime/g6

  python diagnose_spectrum_transfer.py encode \
      --prepared /data1/.../diagnostic_inputs \
      --output /data1/.../diagnostic_a20_selected \
      --runtime-root /data1/.../runtime/g6 \
      --kind downstream --checkpoint /data1/.../best_model_stage2.pth \
      --device cuda:0

  python diagnose_spectrum_transfer.py summarize \
      --encoded /data1/.../diagnostic_a20_epoch001 \
      --output /data1/.../summary_a20_epoch001 \
      --runtime-root /data1/.../runtime/g6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from SpecEmbedding.utils.spectrum_transfer_diagnostic import (
    encode_prepared,
    prepare_inputs,
    summarize_encoded,
)


def _common_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    prepare = subparsers.add_parser("prepare", help="prepare complete train/effective-val token inputs")
    prepare.add_argument("--data-dir", required=True, type=Path)
    _common_output(prepare)

    encode = subparsers.add_parser("encode", help="encode one fixed checkpoint on explicit CUDA")
    encode.add_argument("--prepared", required=True, type=Path)
    encode.add_argument("--kind", required=True, choices=("pretrained50", "downstream"))
    encode.add_argument("--checkpoint", type=Path)
    encode.add_argument("--pretraining-dir", type=Path)
    encode.add_argument("--selection", type=Path)
    encode.add_argument("--audit-receipt", type=Path,
                        help="Completed validation audit receipt required for a non-selected downstream checkpoint")
    encode.add_argument("--device", required=True, help="Explicit CUDA device, e.g. cuda:0")
    encode.add_argument("--batch-size", type=int, default=128)
    _common_output(encode)

    summarize = subparsers.add_parser("summarize", help="CPU-only representation and fixed-pair summary")
    summarize.add_argument("--encoded", required=True, type=Path)
    _common_output(summarize)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "prepare":
        result = prepare_inputs(data_dir=args.data_dir, output_dir=args.output, runtime_root=args.runtime_root)
        print(json.dumps({"mode": args.mode, "state": result["state"], "output": str(args.output.resolve()),
                          "test_used": result["test_used"]}, ensure_ascii=False))
        return 0
    if args.mode == "encode":
        result = encode_prepared(
            prepared_dir=args.prepared,
            output_dir=args.output,
            runtime_root=args.runtime_root,
            kind=args.kind,
            checkpoint=args.checkpoint,
            pretraining_dir=args.pretraining_dir,
            selection=args.selection,
            audit_receipt=args.audit_receipt,
            device=args.device,
            batch_size=args.batch_size,
        )
        print(json.dumps({"mode": args.mode, "state": result["state"], "output": str(args.output.resolve()),
                          "device": result["device"], "test_used": result["test_used"]}, ensure_ascii=False))
        return 0
    result = summarize_encoded(encoded_dir=args.encoded, output_dir=args.output, runtime_root=args.runtime_root)
    print(json.dumps({"mode": args.mode, "state": result["state"], "output": str(args.output.resolve()),
                      "test_used": result["test_used"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
