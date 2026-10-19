"""Bind an audited molecule graph cache to the verified training candidate order."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.molecule_graph_cache import graph_cache_provenance, load_graph_cache


class CandidateGraphCacheError(ValueError):
    """Raised when a negative-graph cache is not bound to the candidate index."""


def _file_receipt(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}


def _file_stat_receipt(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "bytes": stat.st_size,
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "mtime_ns": stat.st_mtime_ns,
    }


def load_candidate_graph_cache(candidates: Any, cache_root: str | Path):
    """Load the full audited cache using the candidate index's existing SMILES list.

    The ``mol_smiles`` object is passed through unchanged: this does not build a
    second molecule list or an SMILES-to-ID map. ``load_graph_cache`` performs
    its normal full payload and pointer validation before returning the reader.
    """

    metadata = getattr(candidates, "metadata", None)
    provenance = getattr(candidates, "provenance", None)
    if not isinstance(metadata, dict) or not isinstance(provenance, dict):
        raise CandidateGraphCacheError("Candidate graph cache requires a verified training candidate index")
    smiles = metadata.get("mol_smiles")
    if not isinstance(smiles, list) or not smiles:
        raise CandidateGraphCacheError("Candidate metadata does not expose its ordered mol_smiles list")
    index_sha256 = provenance.get("sha256")
    dataset_manifest_sha256 = provenance.get("dataset_manifest_sha256")
    try:
        graph_provenance = graph_cache_provenance(
            smiles,
            index_sha256=index_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
        )
        store, receipt = load_graph_cache(smiles, cache_root, graph_provenance)
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise CandidateGraphCacheError(f"Cannot load candidate-bound audited graph cache: {error}") from error
    root = Path(cache_root).expanduser().resolve()
    manifest = _file_receipt(root / "manifest.json")
    audit = _file_receipt(root / "audit.json")
    payload_stats = {
        name: _file_stat_receipt(root / str(entry["filename"]))
        for name, entry in store.manifest["files"].items()
    }
    if (manifest["sha256"] != receipt["manifest_sha256"]
            or audit["sha256"] != receipt["audit_sha256"]):
        raise CandidateGraphCacheError("Graph cache receipts changed after full cache validation")
    binding = {
        "enabled": True,
        "directory": str(root),
        "manifest": manifest,
        "audit": audit,
        "payload_stats": payload_stats,
        "files": receipt["files"],
        "provenance": receipt["provenance"],
        "startup_validation": "existing load_graph_cache full payload and pointer SHA validation",
        "post_run_validation": "manifest/audit SHA plus payload file stat receipts; not a second payload SHA pass",
    }
    # CandidateAlignDataset records the binding in its provenance without
    # copying the large candidate metadata or altering the shared cache reader.
    store.candidate_graph_cache_binding = binding
    return store, binding


def verify_candidate_graph_cache_stable(binding: dict[str, Any]) -> dict[str, Any]:
    """Recheck the small authoritative manifest/audit receipts after a run."""

    if not isinstance(binding, dict) or binding.get("enabled") is not True:
        raise CandidateGraphCacheError("Missing enabled candidate graph-cache binding")
    root = Path(str(binding.get("directory", ""))).expanduser().resolve()
    observed = {
        "manifest": _file_receipt(root / "manifest.json"),
        "audit": _file_receipt(root / "audit.json"),
    }
    if observed != {name: binding.get(name) for name in ("manifest", "audit")}:
        raise CandidateGraphCacheError("Candidate graph-cache manifest or audit changed during use")
    try:
        payload_stats = {
            name: _file_stat_receipt(root / str(entry["filename"]))
            for name, entry in binding["files"].items()
        }
    except (KeyError, OSError, TypeError) as error:
        raise CandidateGraphCacheError("Candidate graph-cache payload stat receipt is incomplete") from error
    if payload_stats != binding.get("payload_stats"):
        raise CandidateGraphCacheError("Candidate graph-cache payload files changed during use")
    return {**observed, "payload_stats": payload_stats}
