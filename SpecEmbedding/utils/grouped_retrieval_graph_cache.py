"""Bounded single-process preparation of the fixed grouped-test graph cache.

This module keeps imports light until the active task-memory guard has been
verified. It prepares graph tensors only; it never loads a model or produces
predictions.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import resource
import signal
import stat
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple, Union

OFFICIAL_TEST_QUERY_COUNT = 17_556
MAX_TOP_K = 256
MAX_CHUNK_SIZE = 256
MAX_WALL_SECONDS = 86_400


class GraphCachePreparationError(RuntimeError):
    """Raised when inputs, guard state, or bounded preparation cannot be verified."""


class _PreparationDeadline(GraphCachePreparationError):
    pass


def _positive_int(name: str, value: Any, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise GraphCachePreparationError("%s must be a positive integer" % name)
    if maximum is not None and value > maximum:
        raise GraphCachePreparationError("%s must be at most %d" % (name, maximum))
    return value


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolved_new_output(path: Union[os.PathLike, str]) -> Path:
    raw = Path(path).expanduser()
    if raw.exists() or raw.is_symlink():
        raise FileExistsError("Refusing existing graph-cache output: %s" % raw)
    if not raw.is_absolute():
        raise GraphCachePreparationError("graph-cache output must be an absolute external path")
    output = raw.resolve(strict=False)
    if output == Path(output.anchor) or not output.parent.is_dir():
        raise GraphCachePreparationError("graph-cache output parent must already exist")
    return output


def _reject_source_overlap(output: Path, source_paths: Tuple[Path, ...]) -> None:
    for source in source_paths:
        resolved = source.resolve(strict=True)
        if output == resolved or output in resolved.parents or resolved in output.parents:
            raise GraphCachePreparationError("graph-cache output overlaps a bound input: %s" % source)


def _read_pdeathsig() -> int:
    # PR_GET_PDEATHSIG. A payload which can outlive its supervisor is not an
    # accepted preparation process, even if its rlimits happen to match.
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.restype = ctypes.c_int
    received = ctypes.c_int(0)
    result = prctl(ctypes.c_int(2), ctypes.byref(received), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0))
    if result != 0:
        error = ctypes.get_errno()
        raise GraphCachePreparationError("PR_GET_PDEATHSIG failed: errno %d" % error)
    return received.value


def _verify_guarded_main() -> Dict[str, Any]:
    """Verify the current process is the zero-child payload of the accepted launcher."""

    if not sys.platform.startswith("linux") or not Path("/proc").is_dir():
        raise GraphCachePreparationError("production cache preparation requires Linux /proc")

    from SpecEmbedding.utils import task_memory_budget as memory_budget

    if os.environ.get(memory_budget.PROTOCOL_ENV) != "1":
        raise GraphCachePreparationError("launch through run_with_memory_budget.py is required")
    if memory_budget.WORKER_DATA_ENV in os.environ:
        raise GraphCachePreparationError("graph-cache preparation requires max-owned-children=0")

    required = (
        memory_budget.MAIN_PID_ENV,
        memory_budget.MAIN_STARTTIME_ENV,
        memory_budget.MAIN_SID_ENV,
        memory_budget.MAIN_AS_ENV,
        memory_budget.MAIN_DATA_ENV,
        memory_budget.REGISTER_FD_ENV,
    )
    values: Dict[str, int] = {}
    for key in required:
        raw = os.environ.get(key)
        if raw is None or not raw.isdigit():
            raise GraphCachePreparationError("missing or invalid protected-launch variable %s" % key)
        values[key] = int(raw, 10)

    pid = os.getpid()
    main_pid = values[memory_budget.MAIN_PID_ENV]
    main_starttime = values[memory_budget.MAIN_STARTTIME_ENV]
    session_id = values[memory_budget.MAIN_SID_ENV]
    as_limit = values[memory_budget.MAIN_AS_ENV]
    data_limit = values[memory_budget.MAIN_DATA_ENV]
    register_fd = values[memory_budget.REGISTER_FD_ENV]
    if main_pid != pid or session_id != pid or os.getsid(0) != session_id:
        raise GraphCachePreparationError("protected payload PID/session identity does not match its launch record")
    if as_limit <= 0 or data_limit <= 0 or data_limit > as_limit:
        raise GraphCachePreparationError("protected payload limits are not positive finite AS/DATA values")
    try:
        if not stat.S_ISFIFO(os.fstat(register_fd).st_mode):
            raise GraphCachePreparationError("protected launch registration descriptor is not a pipe")
    except OSError as error:
        raise GraphCachePreparationError("protected launch registration descriptor is unavailable") from error

    reader = memory_budget.LinuxProcReader()
    identity = reader.read_identity(pid)
    if identity.state == "Z" or identity.starttime != main_starttime or identity.sid != session_id:
        raise GraphCachePreparationError("protected payload /proc PID/starttime/session identity changed")

    actual_as = resource.getrlimit(resource.RLIMIT_AS)
    actual_data = resource.getrlimit(resource.RLIMIT_DATA)
    if actual_as != (as_limit, as_limit) or actual_data != (data_limit, data_limit):
        raise GraphCachePreparationError("protected payload RLIMIT_AS/RLIMIT_DATA did not read back exactly")
    snapshot = reader.read_process(pid)
    if snapshot.identity.key() != identity.key():
        raise GraphCachePreparationError("protected payload identity changed during limit readback")
    if (
        snapshot.rlimit_as_soft != as_limit
        or snapshot.rlimit_as_hard != as_limit
        or snapshot.rlimit_data_soft != data_limit
        or snapshot.rlimit_data_hard != data_limit
        or snapshot.vmsize_bytes > as_limit
        or snapshot.vmdata_bytes > data_limit
    ):
        raise GraphCachePreparationError("/proc limits or current mappings exceed the protected payload budget")
    pdeathsig = _read_pdeathsig()
    if pdeathsig != int(signal.SIGKILL):
        raise GraphCachePreparationError("protected payload parent-death signal is not SIGKILL")

    return {
        "verified": True,
        "verified_scope": "payload PID/session, AS/DATA limits, current mappings, and PDEATHSIG",
        "protocol": "SPECEMBED_MEMORY_BUDGET_PROTOCOL=1",
        "max_owned_children": 0,
        "identity": {
            "pid": identity.pid,
            "ppid": identity.ppid,
            "sid": identity.sid,
            "starttime": identity.starttime,
            "state": identity.state,
        },
        "rlimit_as_bytes": list(actual_as),
        "rlimit_data_bytes": list(actual_data),
        "vmrss_bytes": snapshot.vmrss_bytes,
        "vmdata_bytes": snapshot.vmdata_bytes,
        "vmsize_bytes": snapshot.vmsize_bytes,
        "pdeathsig": "SIGKILL",
        "worker_data_environment_absent": True,
    }


@contextmanager
def _wall_clock_bound(seconds: int) -> Iterator[None]:
    _positive_int("max_seconds", seconds, MAX_WALL_SECONDS)
    if threading.current_thread() is not threading.main_thread():
        raise GraphCachePreparationError("bounded preparation must run in the main thread")
    if not hasattr(signal, "setitimer") or not hasattr(signal, "ITIMER_REAL"):
        raise GraphCachePreparationError("a bounded SIGALRM wall clock is unavailable")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_handler is not signal.SIG_DFL or previous_timer[0] > 0:
        raise GraphCachePreparationError("refusing to replace an existing SIGALRM handler or timer")

    def on_deadline(_signum: int, _frame: Any) -> None:
        raise _PreparationDeadline("graph-cache preparation exceeded its %d-second wall bound" % seconds)

    signal.signal(signal.SIGALRM, on_deadline)
    armed = False
    try:
        signal.setitimer(signal.ITIMER_REAL, float(seconds))
        armed = True
        yield
    finally:
        if armed:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def _normalized_construction(value: Mapping[str, Any]) -> Dict[str, Any]:
    source = value.get("source_sha256")
    versions = value.get("versions")
    if not isinstance(source, dict) or not isinstance(versions, dict):
        raise GraphCachePreparationError("test input construction fingerprint is malformed")
    normalized = {Path(path).name: digest for path, digest in source.items()}
    if (
        not normalized
        or len(normalized) != len(source)
        or any(not isinstance(digest, str) or len(digest) != 64 for digest in normalized.values())
    ):
        raise GraphCachePreparationError("test input construction source hashes are malformed")
    return {"source_sha256_by_name": normalized, "versions": versions}


def _dataset_manifest_binding(receipt: Mapping[str, Any]) -> Tuple[Path, str]:
    input_hashes = receipt.get("input_sha256")
    if not isinstance(input_hashes, dict):
        raise GraphCachePreparationError("test input source fingerprint map is missing")
    matches = [
        (Path(path).resolve(strict=True), digest)
        for path, digest in input_hashes.items()
        if Path(path).name == "dataset_manifest.json"
    ]
    if len(matches) != 1:
        raise GraphCachePreparationError("expected exactly one bound dataset_manifest.json")
    path, digest = matches[0]
    if not isinstance(digest, str) or len(digest) != 64 or _sha256_file(path) != digest:
        raise GraphCachePreparationError("bound dataset manifest does not match its SHA-256")
    return path, digest


def _validate_full_test_index(
    index: Mapping[str, Any],
    manifest: Mapping[str, Any],
    receipt: Mapping[str, Any],
    candidate_type: str,
    input_api: Any,
    input_io: Any,
    massspecgym: Any,
) -> Tuple[int, str, str]:
    if candidate_type not in ("mass", "formula"):
        raise GraphCachePreparationError("candidate_type must be mass or formula")
    query_count = OFFICIAL_TEST_QUERY_COUNT
    split_counts = manifest.get("split_counts")
    if split_counts != input_io.OFFICIAL_COUNTS or split_counts.get("test") != query_count:
        raise GraphCachePreparationError("query manifest does not retain the complete official split counts")
    queries = manifest.get("queries")
    if not isinstance(queries, list) or len(queries) != query_count:
        raise GraphCachePreparationError("test query manifest is not the complete 17,556-query set")

    if (
        receipt.get("state") != "complete_test_index_no_model_predictions"
        or receipt.get("split") != "test"
        or receipt.get("candidate_type") != candidate_type
        or receipt.get("protocol") != input_api.PROTOCOL
        or receipt.get("queries") != query_count
        or receipt.get("forcing") is not False
        or type(receipt.get("limit")) is not int
        or receipt.get("limit") != 0
        or receipt.get("excluded_test_queries") != []
        or receipt.get("test_used_for_selection") is not False
    ):
        raise GraphCachePreparationError("test input receipt differs from the no-forcing full-test protocol")
    if (
        index.get("split") != "test"
        or index.get("candidate_type") != candidate_type
        or index.get("protocol") != input_api.PROTOCOL
        or index.get("identity_policy") != massspecgym.IDENTITY_POLICY
        or index.get("graph_policy") != "rdkit_sanitized"
        or index.get("raw_query_indices") != list(range(query_count))
        or index.get("excluded_query_indices") != []
        or index.get("source_query_count") != query_count
    ):
        raise GraphCachePreparationError("test index differs from the natural 2D test protocol")

    construction = receipt.get("construction")
    if not isinstance(construction, dict) or index.get("construction") != construction:
        raise GraphCachePreparationError("test index and receipt construction fingerprints differ")
    current_construction = input_api.construction_provenance()
    if _normalized_construction(construction) != _normalized_construction(current_construction):
        raise GraphCachePreparationError("test input construction source/version fingerprint changed")

    index_sha256 = receipt.get("index_sha256")
    manifest_sha256 = receipt.get("query_manifest_sha256")
    for name, value in (("index_sha256", index_sha256), ("query_manifest_sha256", manifest_sha256)):
        if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise GraphCachePreparationError("test receipt has an invalid %s" % name)
    if index.get("query_manifest_sha256") != manifest_sha256:
        raise GraphCachePreparationError("test index/query manifest fingerprint differs")

    sequences = index.get("sequences")
    metadata = index.get("query_metadata")
    smiles = index.get("mol_smiles")
    ids = index.get("candidate_indices")
    positive = index.get("positive_mask")
    positions = index.get("source_positions")
    if (
        not isinstance(sequences, list)
        or len(sequences) != query_count
        or not isinstance(metadata, list)
        or len(metadata) != query_count
        or not isinstance(smiles, list)
        or not smiles
        or ids is None
        or positive is None
        or positions is None
        or getattr(ids, "ndim", None) != 2
        or getattr(positive, "shape", None) != getattr(ids, "shape", None)
        or getattr(positions, "shape", None) != getattr(ids, "shape", None)
        or ids.shape[0] != query_count
        or ids.shape[1] < 1
        or ids.shape[1] > MAX_TOP_K
    ):
        raise GraphCachePreparationError("test index does not contain complete bounded query/candidate arrays")
    if any(not isinstance(value, str) or not value for value in smiles):
        raise GraphCachePreparationError("test molecule index contains an invalid SMILES")
    if [row.get("query_id") for row in metadata] != [row.get("query_id") for row in queries]:
        raise GraphCachePreparationError("test query metadata order differs from the official manifest")

    source_count = 0
    eligible_count = 0
    widest = 0
    for row_number, row in enumerate(metadata):
        candidate_count = row.get("candidate_count")
        eligible = row.get("eligible_candidate_count")
        if (
            isinstance(candidate_count, bool)
            or not isinstance(candidate_count, int)
            or not 0 <= candidate_count <= MAX_TOP_K
            or isinstance(eligible, bool)
            or not isinstance(eligible, int)
            or not 0 <= eligible <= candidate_count
        ):
            raise GraphCachePreparationError("test query %d has invalid natural candidate counts" % row_number)
        row_ids = ids[row_number]
        row_positions = positions[row_number]
        row_positive = positive[row_number]
        valid_ids = row_ids >= 0
        observed = int(valid_ids.sum().item())
        if observed != eligible:
            raise GraphCachePreparationError("test query %d candidate matrix was truncated or reordered" % row_number)
        observed_positions = row_positions[valid_ids].tolist()
        if (
            len(observed_positions) != eligible
            or any(type(value) is not int or value < 0 or value >= candidate_count for value in observed_positions)
            or observed_positions != sorted(set(observed_positions))
            or bool((row_positions[~valid_ids] != -1).any().item())
            or bool(row_positive[~valid_ids].any().item())
        ):
            raise GraphCachePreparationError("test query %d source candidate order/padding is invalid" % row_number)
        source_count += candidate_count
        eligible_count += eligible
        widest = max(widest, eligible)
    if ids.shape[1] != widest:
        raise GraphCachePreparationError("test candidate matrix width differs from its complete natural pools")
    if (
        type(receipt.get("source_candidates")) is not int
        or receipt.get("source_candidates") != source_count
        or type(receipt.get("eligible_candidates")) is not int
        or receipt.get("eligible_candidates") != eligible_count
        or receipt.get("molecules") != len(smiles)
    ):
        raise GraphCachePreparationError("test receipt candidate/molecule totals differ from the full index")

    _, dataset_manifest_sha256 = _dataset_manifest_binding(receipt)
    if index.get("dataset_manifest_sha256") != dataset_manifest_sha256:
        raise GraphCachePreparationError("test index and bound dataset manifest fingerprints differ")
    return query_count, index_sha256, dataset_manifest_sha256


def _source_bindings(
    input_api: Any,
    input_io: Any,
    cache_api: Any,
    grouped_module: Any,
    graph_utils: Any,
    memory_budget: Any,
) -> Dict[str, str]:
    repo_root = Path(__file__).resolve().parents[2]
    paths = {
        "helper": Path(__file__).resolve(),
        "cli": repo_root / "prepare_grouped_retrieval_graph_cache.py",
        "task_memory_budget": Path(memory_budget.__file__).resolve(),
        "grouped_retrieval_inputs": Path(input_api.__file__).resolve(),
        "grouped_retrieval_io": Path(input_io.__file__).resolve(),
        "grouped_retrieval": Path(grouped_module.__file__).resolve(),
        "molecule_graph_cache": Path(cache_api.__file__).resolve(),
        "graph_utils": Path(graph_utils.__file__).resolve(),
    }
    if any(not path.is_file() for path in paths.values()):
        raise GraphCachePreparationError("a bound graph-cache preparation source file is missing")
    return {name: _sha256_file(path) for name, path in paths.items()}


def _verify_input_files_unchanged(
    input_dir: Path,
    manifest_path: Path,
    receipt: Mapping[str, Any],
    initial_receipt_sha256: str,
    initial_index_sha256: str,
    initial_manifest_sha256: str,
) -> None:
    if (
        _sha256_file(input_dir / "receipt.json") != initial_receipt_sha256
        or _sha256_file(input_dir / "index.pt") != initial_index_sha256
        or _sha256_file(manifest_path) != initial_manifest_sha256
    ):
        raise GraphCachePreparationError(
            "test input receipt, index, or query manifest changed during graph preparation"
        )
    input_hashes = receipt.get("input_sha256")
    if not isinstance(input_hashes, dict):
        raise GraphCachePreparationError("test input source hashes disappeared during graph preparation")
    for raw_path, digest in input_hashes.items():
        if _sha256_file(Path(raw_path)) != digest:
            raise GraphCachePreparationError(
                "a bound test input source changed during graph preparation: %s" % raw_path
            )


def prepare_grouped_retrieval_graph_cache(
    *,
    inputs_dir: Union[os.PathLike, str],
    query_manifest: Union[os.PathLike, str],
    output_dir: Union[os.PathLike, str],
    candidate_type: str,
    chunk_size: int,
    max_seconds: int,
) -> Dict[str, Any]:
    """Build, independently audit, and reopen one full natural test graph cache.

    ``output_dir`` is created by the existing graph-cache builder and must not
    exist. The CLI additionally restricts it to an external ``/data1`` path.
    """

    _positive_int("chunk_size", chunk_size, MAX_CHUNK_SIZE)
    _positive_int("max_seconds", max_seconds, MAX_WALL_SECONDS)
    if candidate_type not in ("mass", "formula"):
        raise GraphCachePreparationError("candidate_type must be mass or formula")
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        raise GraphCachePreparationError("grouped test graph preparation is CPU-only; hide CUDA devices")

    input_dir = Path(inputs_dir).expanduser().resolve(strict=True)
    manifest_path = Path(query_manifest).expanduser().resolve(strict=True)
    if not input_dir.is_dir() or not manifest_path.is_file():
        raise GraphCachePreparationError("test input directory or query manifest is missing")
    output = _resolved_new_output(output_dir)
    _reject_source_overlap(output, (input_dir, manifest_path))

    guard = _verify_guarded_main()
    start = time.monotonic()
    with _wall_clock_bound(max_seconds):
        # Heavy project imports happen only after the active payload limits and
        # parent-death protection have been verified.
        from SpecEmbedding.utils import grouped_retrieval as grouped_module
        from SpecEmbedding.utils import grouped_retrieval_inputs as input_api
        from SpecEmbedding.utils import grouped_retrieval_io as input_io
        from SpecEmbedding.utils import massspecgym_v15

        input_receipt_path = input_dir / "receipt.json"
        index_path = input_dir / "index.pt"
        if not input_receipt_path.is_file() or not index_path.is_file():
            raise GraphCachePreparationError("test input receipt/index files are missing")
        receipt_sha256_before = _sha256_file(input_receipt_path)
        index_sha256_before = _sha256_file(index_path)
        query_manifest_sha256_before = _sha256_file(manifest_path)

        index, manifest, input_receipt = input_api.load_test_inputs(input_dir, manifest_path)
        query_count, bound_index_sha256, dataset_manifest_sha256 = _validate_full_test_index(
            index,
            manifest,
            input_receipt,
            candidate_type,
            input_api,
            input_io,
            massspecgym_v15,
        )
        if (
            bound_index_sha256 != index_sha256_before
            or input_receipt.get("query_manifest_sha256") != query_manifest_sha256_before
        ):
            raise GraphCachePreparationError("strict test loader bindings differ from current input files")

        _reject_source_overlap(
            output,
            tuple(Path(path) for path in input_receipt["input_sha256"])
            + (input_receipt_path, index_path, manifest_path),
        )

        from SpecEmbedding.data import graph_utils
        from SpecEmbedding.utils import molecule_graph_cache as cache_api
        from SpecEmbedding.utils import task_memory_budget as memory_budget

        source_bindings = _source_bindings(
            input_api,
            input_io,
            cache_api,
            grouped_module,
            graph_utils,
            memory_budget,
        )
        construction = input_receipt["construction"]
        construction_sha256 = _canonical_sha256(construction)
        smiles = index["mol_smiles"]
        provenance = cache_api.graph_cache_provenance(
            smiles,
            index_sha256=bound_index_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
        )

        build_manifest = cache_api.build_graph_cache(
            smiles,
            output,
            provenance,
            workers=1,
            chunk_size=chunk_size,
        )
        audit = cache_api.audit_graph_cache(
            smiles,
            output,
            provenance,
            workers=1,
            chunk_size=chunk_size,
        )
        graph_store, graph_receipt = cache_api.load_graph_cache(smiles, output, provenance)
        if len(graph_store) != len(smiles) or audit.get("audited_molecules") != len(smiles):
            raise GraphCachePreparationError("completed graph cache does not cover every test molecule")

        current_construction = input_api.construction_provenance()
        if _normalized_construction(current_construction) != _normalized_construction(construction):
            raise GraphCachePreparationError("test construction sources changed during graph-cache preparation")
        if (
            cache_api.graph_cache_provenance(
                smiles,
                index_sha256=bound_index_sha256,
                dataset_manifest_sha256=dataset_manifest_sha256,
            )
            != provenance
        ):
            raise GraphCachePreparationError("graph-cache source/order/version fingerprint changed during build")
        _verify_input_files_unchanged(
            input_dir,
            manifest_path,
            input_receipt,
            receipt_sha256_before,
            index_sha256_before,
            query_manifest_sha256_before,
        )
        if (
            _source_bindings(
                input_api,
                input_io,
                cache_api,
                grouped_module,
                graph_utils,
                memory_budget,
            )
            != source_bindings
        ):
            raise GraphCachePreparationError("graph-cache implementation sources changed during preparation")

        cache_manifest_sha256 = _sha256_file(output / "manifest.json")
        cache_audit_sha256 = _sha256_file(output / "audit.json")
        if (
            build_manifest.get("provenance") != provenance
            or audit.get("manifest_sha256") != cache_manifest_sha256
            or graph_receipt.get("manifest_sha256") != cache_manifest_sha256
            or graph_receipt.get("audit_sha256") != cache_audit_sha256
        ):
            raise GraphCachePreparationError("graph-cache build/audit/load receipts disagree")

        preparation = {
            "state": "complete_test_graph_cache_preparation",
            "split": "test",
            "candidate_type": candidate_type,
            "query_count": query_count,
            "molecule_count": len(smiles),
            "candidate_protocol": "natural source-order top-256, 2D identity, graph-eligible entries only",
            "forcing": False,
            "limit": 0,
            "workers": 1,
            "chunk_size": chunk_size,
            "cpu_only": True,
            "model_loaded": False,
            "scores_or_predictions_created": False,
            "test_used_for_selection": False,
            "wall_clock_bound_seconds": max_seconds,
            "elapsed_seconds": round(time.monotonic() - start, 3),
            "guard_readback": guard,
            "inputs": {
                "directory": str(input_dir),
                "receipt": str(input_receipt_path),
                "receipt_sha256": receipt_sha256_before,
                "index": str(index_path),
                "index_sha256": bound_index_sha256,
                "query_manifest": str(manifest_path),
                "query_manifest_sha256": query_manifest_sha256_before,
                "dataset_manifest": str(_dataset_manifest_binding(input_receipt)[0]),
                "dataset_manifest_sha256": dataset_manifest_sha256,
                "input_sha256": input_receipt["input_sha256"],
                "construction": construction,
                "construction_sha256": construction_sha256,
            },
            "graph_cache": {
                "directory": str(output),
                "provenance": provenance,
                "manifest_sha256": cache_manifest_sha256,
                "audit_sha256": cache_audit_sha256,
                "audited_molecules": audit["audited_molecules"],
                "tensor_comparison": audit["tensor_comparison"],
                "source_bindings_sha256": source_bindings,
            },
        }
        input_io.write_json_exclusive(output / "preparation.json", preparation)
        return preparation
