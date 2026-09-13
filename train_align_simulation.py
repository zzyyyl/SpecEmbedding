"""Thin subprocess entry for the explicit A24 simulation profile.

Profile validation and model/trainer business logic live behind
``train_align.py --simulation-profile``.  This file only binds the runtime
configuration and forwards a reviewable command; importing it cannot create a
model or start a training process.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-manifest", required=True, type=Path)
    parser.add_argument("--candidate-training-input", required=True, type=Path)
    parser.add_argument("--validation-index", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--save-dir", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--validation-graph-cache", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    command = [
        sys.executable,
        str(ROOT / "train_align.py"),
        "--simulation-profile", str(args.profile_manifest.resolve()),
        "--candidate-training-input", str(args.candidate_training_input.resolve()),
        "--validation-index", str(args.validation_index.resolve()),
        "--save_dir", str(args.save_dir.resolve()),
        "--device", args.device,
        "--seed", str(args.seed),
    ]
    if args.validation_graph_cache is not None:
        command.extend(("--validation-graph-cache", str(args.validation_graph_cache.resolve())))
    env = os.environ.copy()
    env["SPECEMBEDDING_CONFIG"] = str(args.config.resolve())
    env["SPECEMBEDDING_REQUIRE_CUDA"] = "1"
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
