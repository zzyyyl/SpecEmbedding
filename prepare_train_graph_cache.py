"""Build and independently audit the complete MassSpecGym train graph cache on CPU."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import logging
import os
import platform
import time
import uuid
from pathlib import Path
from typing import Any

from SpecEmbedding import config as config_module
from SpecEmbedding.data import graph_utils
from SpecEmbedding.utils import fulltrain, massspecgym_v15, molecule_graph_cache, training_candidates
from SpecEmbedding.utils.molecule_graph_cache import (
    audit_graph_cache,
    build_graph_cache,
    graph_cache_provenance,
    load_graph_cache,
)
from SpecEmbedding.utils.training_candidates import load_training_candidates

D33_WORKERS = 4
D33_CHUNK_SIZE = 256
D33_POOL_CACHE_SIZE = 1
D33_EXPECTED_COUNTS = {"train": 194_119, "val": 19_429, "test": 17_556}
D33_VAL_EXCLUSIONS = [7686, 7687, 7688, 8464, 8465, 8466]
D33_METADATA_SHA256 = "da003b6b022310a1875ba770046436c5efb497415f1a79fb106a5ed93f429163"
D33_DATASET_MANIFEST_SHA256 = "967bed53ade38b1a8581138c43f382eb9f907996d927a95057d7f9d68f7c5678"
D33_MOLECULE_COUNT = 5_711_753
D33_CANDIDATE_ENTRIES = 6_350_650


def _sha256(path: Path) -> str:
    return fulltrain.sha256_file(path)


def _source_paths(metadata_path: Path, data_path: Path) -> dict[str, Path]:
    """Return exactly the serialized train inputs rechecked by load_training_candidates."""

    return {
        "candidate_metadata": metadata_path,
        "candidate_receipt": metadata_path.parent / "receipt.json",
        "candidate_verification": metadata_path.parent / "verification.json",
        "dataset_manifest": data_path / "dataset_manifest.json",
        "train": data_path / "train.pkl",
        "val": data_path / "val.pkl",
        "test": data_path / "test.pkl",
        "candidates_mass": data_path / "candidates_mass.pkl",
        "candidates_formula": data_path / "candidates_formula.pkl",
        "invalid_graph_mass": data_path / "invalid_graph_mass.jsonl",
        "invalid_graph_formula": data_path / "invalid_graph_formula.jsonl",
        "identity_retry_mass": data_path / "identity_retry_mass.jsonl",
        "identity_retry_formula": data_path / "identity_retry_formula.jsonl",
    }


def _dependency_paths() -> dict[str, Path]:
    return {
        "entry": Path(__file__).resolve(),
        "fulltrain": Path(fulltrain.__file__).resolve(),
        "massspecgym_v15": Path(massspecgym_v15.__file__).resolve(),
        "training_candidates": Path(training_candidates.__file__).resolve(),
        "molecule_graph_cache": Path(molecule_graph_cache.__file__).resolve(),
        "graph_utils": Path(graph_utils.__file__).resolve(),
        "config": Path(config_module.__file__).resolve(),
        "params": Path(__file__).resolve().with_name("params.yaml"),
    }


def _dependency_versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "rdkit", "torch", "torch-geometric", "PyYAML", "matchms")
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions["python"] = platform.python_version()
    versions["python_implementation"] = platform.python_implementation()
    return versions


def _hash_paths(paths: dict[str, Path]) -> dict[str, str]:
    result = {}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing D33 {name}: {path}")
        result[name] = _sha256(path)
    return result


def _validate_fixed_inputs(metadata_path: Path, data_path: Path) -> dict[str, Any]:
    metadata_path = metadata_path.expanduser().resolve()
    data_path = data_path.expanduser().resolve()
    metadata_sha256 = _sha256(metadata_path)
    if metadata_sha256 != D33_METADATA_SHA256:
        raise ValueError(
            f"D33 train metadata SHA mismatch: expected {D33_METADATA_SHA256}, got {metadata_sha256}"
        )
    source_paths = _source_paths(metadata_path, data_path)
    input_hashes = _hash_paths(source_paths)
    if input_hashes["dataset_manifest"] != D33_DATASET_MANIFEST_SHA256:
        raise ValueError(
            "D33 dataset manifest SHA mismatch: "
            f"expected {D33_DATASET_MANIFEST_SHA256}, got {input_hashes['dataset_manifest']}"
        )
    return {
        "metadata_path": str(metadata_path),
        "data_path": str(data_path),
        "metadata_sha256": metadata_sha256,
        "dataset_manifest_sha256": input_hashes["dataset_manifest"],
        "input_hashes": input_hashes,
    }


def _validate_candidate_index(index: Any, fixed: dict[str, Any]) -> dict[str, Any]:
    metadata = index.metadata
    provenance = index.provenance
    observed = provenance.get("observed", {})
    if metadata.get("split") != "train" or metadata.get("candidate_type") != "mass":
        raise ValueError("D33 requires mass/train candidate metadata")
    if metadata.get("forcing") is not False:
        raise ValueError("D33 requires forcing=false candidate metadata")
    expected = {
        "queries": D33_EXPECTED_COUNTS["train"],
        "candidate_strings": D33_MOLECULE_COUNT,
        "candidate_entries": D33_CANDIDATE_ENTRIES,
    }
    for key, value in expected.items():
        if observed.get(key) != value:
            raise ValueError(f"D33 candidate metadata {key} mismatch: {observed.get(key)!r}")
    if provenance.get("sha256") != fixed["metadata_sha256"]:
        raise ValueError("D33 graph provenance must bind train metadata SHA")
    if provenance.get("dataset_manifest_sha256") != fixed["dataset_manifest_sha256"]:
        raise ValueError("D33 graph provenance must bind the audited train dataset manifest")
    if len(metadata["mol_smiles"]) != D33_MOLECULE_COUNT:
        raise ValueError("D33 molecule registry count mismatch")
    for name in ("raw_query_indices", "query_target_rows"):
        values = metadata.get(name)
        if values is None or len(values) != D33_EXPECTED_COUNTS["train"]:
            raise ValueError(f"D33 {name} count mismatch")
    if metadata["candidate_indices"].shape[1] != 256:
        raise ValueError("D33 candidate matrix width mismatch")
    return {
        "metadata_sha256": fixed["metadata_sha256"],
        "dataset_manifest_sha256": fixed["dataset_manifest_sha256"],
        "observed": dict(observed),
        "forcing": False,
        "candidate_type": "mass",
        "split": "train",
    }


def _claim_output(output: Path) -> dict[str, Any]:
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"D33 refuses an existing or partial graph-cache directory: {output}")
    claim_path = output.with_name(output.name + ".d33.claim.json")
    if claim_path.exists():
        raise FileExistsError(f"D33 refuses an existing output claim: {claim_path}")
    claim = {
        "schema_version": 1,
        "output": str(output),
        "token": uuid.uuid4().hex,
        "pid": os.getpid(),
    }
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    with claim_path.open("x", encoding="utf-8") as handle:
        json.dump(claim, handle, sort_keys=True)
        handle.write("\n")
    if output.exists():
        # Preserve the exclusive claim as an audit trail; never remove a lock
        # after another process has won the output-directory race.
        raise FileExistsError(f"D33 output appeared while claiming: {output}")
    return {"output": output, "path": claim_path, "token": claim["token"]}


def _claim_matches(claim: dict[str, Any]) -> bool:
    try:
        payload = json.loads(claim["path"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, KeyError):
        return False
    return payload.get("output") == str(claim["output"]) and payload.get("token") == claim["token"]


def _build_inputs_match(output: Path, provenance: dict[str, Any]) -> bool:
    try:
        inputs = json.loads((output / "inputs.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return inputs == {"provenance": provenance, "workers": D33_WORKERS, "chunk_size": D33_CHUNK_SIZE}


def _write_exclusive(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _write_failure(
    output: Path,
    claim: dict[str, Any],
    error: BaseException,
    context: dict[str, Any],
    *,
    owned: bool,
) -> None:
    if not owned or not output.exists() or not _claim_matches(claim):
        return
    failure = {
        "state": "failed_or_interrupted_train_graph_cache_preparation",
        "error_type": type(error).__name__,
        "error": str(error),
        "cpu_only": True,
        "model_encoding_performed": False,
        "test_evaluated": False,
        "output_claim": str(claim["path"]),
        "context": context,
    }
    failure_path = output / "failure.json"
    if not failure_path.exists():
        _write_exclusive(failure_path, failure)


def prepare_train_graph_cache(
    metadata_path: Path,
    data_path: Path,
    output: Path,
) -> dict[str, Any]:
    """Prepare, audit, and reopen the complete train graph cache."""

    fixed = _validate_fixed_inputs(metadata_path, data_path)
    claim = _claim_output(output)
    output = claim["output"]
    dependency_paths = _dependency_paths()
    dependency_before = _hash_paths(dependency_paths)
    dependency_versions_before = _dependency_versions()
    source_paths = _source_paths(Path(fixed["metadata_path"]), Path(fixed["data_path"]))
    input_before = _hash_paths(source_paths)
    if input_before != fixed["input_hashes"]:
        raise ValueError("D33 input changed between fixed-input validation and preparation start")
    started = time.monotonic()
    context = {
        "fixed": fixed,
        "settings": {"workers": D33_WORKERS, "chunk_size": D33_CHUNK_SIZE},
        "dependency_hashes_before": dependency_before,
        "dependency_paths": {name: str(path.resolve()) for name, path in dependency_paths.items()},
        "dependency_versions_before": dependency_versions_before,
        "input_hashes_before": input_before,
        "output_claim": str(claim["path"]),
    }
    owned = False
    build_conflict = False
    try:
        index = load_training_candidates(
            fixed["metadata_path"],
            fixed["data_path"],
            D33_EXPECTED_COUNTS,
            D33_VAL_EXCLUSIONS,
            pool_cache_size=D33_POOL_CACHE_SIZE,
        )
        candidate_binding = _validate_candidate_index(index, fixed)
        molecule_smiles = index.metadata["mol_smiles"]
        provenance = graph_cache_provenance(
            molecule_smiles,
            index_sha256=fixed["metadata_sha256"],
            dataset_manifest_sha256=fixed["dataset_manifest_sha256"],
        )
        try:
            build_graph_cache(
                molecule_smiles,
                output,
                provenance,
                workers=D33_WORKERS,
                chunk_size=D33_CHUNK_SIZE,
            )
        except FileExistsError:
            build_conflict = True
            raise
        except BaseException:
            owned = _build_inputs_match(output, provenance)
            raise
        owned = True
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        audit = audit_graph_cache(
            molecule_smiles,
            output,
            provenance,
            workers=D33_WORKERS,
            chunk_size=D33_CHUNK_SIZE,
        )
        load_started = time.monotonic()
        _, graph_receipt = load_graph_cache(molecule_smiles, output, provenance)
        graph_load_seconds = time.monotonic() - load_started
        graph_payload_bytes = sum(int(item["bytes"]) for item in graph_receipt["files"].values())
        del molecule_smiles
        del index
        gc.collect()
        refreshed = load_training_candidates(
            fixed["metadata_path"],
            fixed["data_path"],
            D33_EXPECTED_COUNTS,
            D33_VAL_EXCLUSIONS,
            pool_cache_size=D33_POOL_CACHE_SIZE,
        )
        refreshed_binding = _validate_candidate_index(refreshed, fixed)
        refreshed_provenance = graph_cache_provenance(
            refreshed.metadata["mol_smiles"],
            index_sha256=fixed["metadata_sha256"],
            dataset_manifest_sha256=fixed["dataset_manifest_sha256"],
        )
        if refreshed_binding != candidate_binding or refreshed_provenance != provenance:
            raise ValueError("D33 train candidate source changed during graph-cache preparation")
        del refreshed_provenance
        del refreshed
        gc.collect()
        input_after = _hash_paths(source_paths)
        dependency_after = _hash_paths(dependency_paths)
        dependency_versions_after = _dependency_versions()
        if (
            input_after != input_before
            or dependency_after != dependency_before
            or dependency_versions_after != dependency_versions_before
        ):
            raise ValueError("D33 input or execution dependency changed during graph preparation")
        report = {
            "schema_version": 1,
            "state": "complete_train_graph_cache_preparation",
            "protocol": "D33 complete MassSpecGym train natural mass candidate graph cache",
            "elapsed_seconds": time.monotonic() - started,
            "cpu_only": True,
            "model_encoding_performed": False,
            "test_evaluated": False,
            "settings": {"workers": D33_WORKERS, "chunk_size": D33_CHUNK_SIZE},
            "candidate_binding": candidate_binding,
            "graph_cache": graph_receipt,
            "manifest_sha256": _sha256(output / "manifest.json"),
            "graph_cache_build_seconds": manifest["build_seconds"],
            "graph_cache_audit_seconds": audit["audit_seconds"],
            "graph_cache_load_seconds": graph_load_seconds,
            "graph_cache_payload_bytes": graph_payload_bytes,
            "entry_source_sha256": dependency_before["entry"],
            "output_claim": str(claim["path"]),
            "audit": audit,
            "input_binding": {
                "metadata_path": fixed["metadata_path"],
                "dataset_path": fixed["data_path"],
                "before": input_before,
                "after": input_after,
                "stable": input_before == input_after,
            },
            "execution_binding": {
                "sources": {
                    name: {
                        "path": str(dependency_paths[name].resolve()),
                        "sha256_before": dependency_before[name],
                        "sha256_after": dependency_after[name],
                    }
                    for name in dependency_paths
                },
                "versions_before": dependency_versions_before,
                "versions_after": dependency_versions_after,
                "stable": (
                    dependency_before == dependency_after
                    and dependency_versions_before == dependency_versions_after
                ),
            },
            "source_limits": [
                "CPU lossless graph construction and independent tensor audit only",
                "Validation/test sources are used only for source, split, and identity verification; no model encoding, training, scoring, or evaluation is performed on them",
                "No molecule strings are duplicated in this preparation receipt",
            ],
        }
        _write_exclusive(output / "preparation.json", report)
        return report
    except BaseException as error:
        try:
            _write_failure(output, claim, error, context, owned=owned and not build_conflict)
        except Exception:
            logging.exception("Could not write the D33 failure receipt")
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = prepare_train_graph_cache(args.metadata, args.data_path, args.output)
    print(
        json.dumps(
            {
                "state": report["state"],
                "molecules": report["candidate_binding"]["observed"]["candidate_strings"],
                "output": str(Path(args.output).expanduser().resolve()),
                "manifest_sha256": report["manifest_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
