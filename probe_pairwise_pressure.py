#!/usr/bin/env python3
"""Run the bounded A34 resource-only shape and cache pressure probe."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_pressure_module():
    helper = Path(__file__).resolve().parent / "SpecEmbedding/utils/pairwise_pressure_probe.py"
    spec = importlib.util.spec_from_file_location("_standalone_pairwise_pressure_probe", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load pressure helper: {helper}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    return _load_pressure_module().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
