"""Opt-in, bounded real PyTorch IPC check for A35 runtime path lengths.

This integration test writes only under explicit, fresh /data1 output paths and
is skipped in ordinary test runs. It uses synthetic tensors and the existing
storage and memory-budget launchers; it never loads project data or uses CUDA.
The short case applies the actual A35 full-validation runtime helper to a fresh
guard workspace before importing torch; the long case keeps the raw 83-byte
launcher TMPDIR to reproduce the original socket-path failure.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STORAGE_ROOT = Path("/data1/zyl/SpecEmbedding")
OLD_TMPDIR_BYTES = 83
AF_UNIX_SUN_PATH_BYTES = 108
SOCKET_SUFFIX_BYTES = len(b"/pymp-") + 8 + len(b"/listener-") + 8
OUTER_TIMEOUT_SECONDS = 60
MIB = 1024 * 1024
EXPECTED_BUDGET = {
    "main_as_bytes": 16 * 1024 * MIB,
    "main_data_bytes": 4 * 1024 * MIB,
    "task_rss_stop_bytes": 8 * 1024 * MIB,
    "min_host_available_bytes": 321 * 1024 * MIB,
    "max_owned_children": 4,
    "worker_data_bytes": 4 * 1024 * MIB,
}


_DATALOADER_PAYLOAD = r"""
import json
import os
import signal
import sys
from pathlib import Path

def _alarm(_signum, _frame):
    raise TimeoutError("15-second IPC smoke payload deadline")


expected_tmpdir = sys.argv[1]
mode = sys.argv[2]
output_dir = Path(sys.argv[3])
helper_applied = False
guard_workspace = None
phase_cache_dir = None
if mode == "short-helper":
    from SpecEmbedding.utils import a35_ce_resource_probe as probe

    guard_dir = output_dir / "guard"
    guard_dir.mkdir(exist_ok=False)
    guard_workspace = probe._new_guard_resource_workspace(guard_dir)
    probe._configure_runtime_dirs(guard_workspace, "full-validation")
    helper_applied = True
    phase_cache_dir = os.environ["TORCH_HOME"]
elif mode != "long-raw":
    raise AssertionError(f"unknown IPC smoke mode: {mode}")

assert os.environ["TMPDIR"] == expected_tmpdir
import tempfile

effective_tmpdir = str(Path(tempfile.gettempdir()).resolve())
assert effective_tmpdir == str(Path(expected_tmpdir).resolve())
print(json.dumps({
    "mode": mode,
    "tmpdir": effective_tmpdir,
    "tmpdir_bytes": len(os.fsencode(effective_tmpdir)),
    "helper_applied": helper_applied,
    "guard_workspace": str(guard_workspace) if guard_workspace is not None else None,
    "phase_cache_dir": phase_cache_dir,
    "phase_cache_dir_bytes": len(os.fsencode(phase_cache_dir)) if phase_cache_dir else None,
}), flush=True)

import torch
from torch.utils.data import DataLoader, Dataset
from SpecEmbedding.utils.task_memory_budget import protect_current_worker


def _protect_worker(_worker_id):
    protect_current_worker()


class TinyTensorDataset(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        return torch.full((4096,), index, dtype=torch.float32)


signal.signal(signal.SIGALRM, _alarm)
signal.alarm(15)
torch.set_num_threads(1)
torch.multiprocessing.set_sharing_strategy("file_descriptor")
loader = DataLoader(
    TinyTensorDataset(),
    batch_size=1,
    num_workers=4,
    worker_init_fn=_protect_worker,
    prefetch_factor=1,
    persistent_workers=False,
    multiprocessing_context="fork",
    timeout=5,
)
iterator = iter(loader)
worker_pids = [worker.pid for worker in iterator._workers]
try:
    values = [next(iterator) for _ in range(4)]
    assert [int(value[0, 0].item()) for value in values] == [0, 1, 2, 3]
    print(json.dumps({
        "tmpdir": os.environ["TMPDIR"],
        "tmpdir_bytes": len(os.fsencode(os.environ["TMPDIR"])),
        "worker_pids": worker_pids,
        "batches_received": len(values),
        "sharing_strategy": torch.multiprocessing.get_sharing_strategy(),
    }), flush=True)
finally:
    iterator._shutdown_workers()
    signal.alarm(0)
"""


def _required_env(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"Set {name} to an explicit path before opting into this integration test")
    return Path(value).expanduser().resolve()


def _long_runtime_root() -> Path:
    parent = STORAGE_ROOT / "runtime"
    leaf_bytes = OLD_TMPDIR_BYTES - len(os.fsencode(str(parent))) - 1 - len(b"/tmp")
    prefix = "a35ipc-"
    nonce = secrets.token_hex(4)
    filler_bytes = leaf_bytes - len(prefix.encode()) - len(nonce.encode())
    if filler_bytes < 0:
        raise AssertionError("Cannot construct a same-length isolated runtime root")
    runtime_root = parent / f"{prefix}{nonce}{'x' * filler_bytes}"
    tmpdir = runtime_root / "tmp"
    if len(os.fsencode(str(tmpdir))) != OLD_TMPDIR_BYTES:
        raise AssertionError("Synthetic long TMPDIR differs from the observed A35 path length")
    if runtime_root.exists():
        raise AssertionError(f"Refusing to reuse an existing synthetic long runtime: {runtime_root}")
    return runtime_root


def _case_command(runtime_root: Path, output_dir: Path, expected_tmpdir: Path, mode: str) -> list[str]:
    return [
        sys.executable,
        str(REPO_ROOT / "run_with_storage.py"),
        "--storage-root",
        str(STORAGE_ROOT),
        "--runtime-root",
        str(runtime_root),
        "--",
        sys.executable,
        str(REPO_ROOT / "run_with_memory_budget.py"),
        "--main-as-mib",
        "16384",
        "--main-data-mib",
        "4096",
        "--task-rss-stop-mib",
        "8192",
        "--min-host-memavailable-mib",
        str(321 * 1024),
        "--max-owned-children",
        "4",
        "--worker-data-mib",
        "4096",
        "--output-dir",
        str(output_dir),
        "--",
        sys.executable,
        "-c",
        _DATALOADER_PAYLOAD,
        str(expected_tmpdir),
        mode,
        str(output_dir),
    ]


def _run_case(
    runtime_root: Path, output_dir: Path, expected_tmpdir: Path, mode: str,
) -> tuple[int, str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONPATH": str(REPO_ROOT),
        }
    )
    process = subprocess.Popen(
        _case_command(runtime_root, output_dir, expected_tmpdir, mode),
        cwd=REPO_ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=OUTER_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            # This is the exact launcher process started above; its own
            # supervisor/sentinel remains responsible for its registered tree.
            process.kill()
            stdout, stderr = process.communicate(timeout=10)
        receipt_path = output_dir / "receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
        if receipt.get("cleanup_verified") is not True:
            raise AssertionError(
                "Outer timeout fired and the memory supervisor did not verify cleanup; "
                f"launcher_pid={process.pid}, receipt={receipt_path}, stderr={stderr[-2000:]}"
            )
        raise AssertionError(
            f"Bounded IPC smoke exceeded {OUTER_TIMEOUT_SECONDS}s despite payload deadline; "
            f"launcher cleanup was verified. stdout={stdout[-1000:]!r}, stderr={stderr[-2000:]!r}"
        )
    return process.returncode, stdout, stderr


def _read_receipt(output_dir: Path) -> dict:
    path = output_dir / "receipt.json"
    if not path.is_file():
        raise AssertionError(f"Memory-budget supervisor did not write its receipt: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_protection_receipt(receipt: dict) -> None:
    if (
        receipt.get("budget") != EXPECTED_BUDGET
        or receipt.get("cleanup_verified") is not True
        or receipt.get("sentinel_cleanup_verified") is not True
        or receipt.get("worker_registration_count") != 4
    ):
        raise AssertionError(f"Worker/resource protection or cleanup receipt mismatch: {receipt}")


@pytest.mark.skipif(
    os.environ.get("A35_RUN_RUNTIME_IPC_SMOKE") != "1",
    reason="opt-in external-storage PyTorch IPC smoke; see test docstring",
)
def test_a35_runtime_tmpdir_controls_real_torch_tensor_ipc():
    if sys.platform != "linux":
        pytest.skip("A35 AF_UNIX socket behavior is Linux-specific")
    short_runtime = _required_env("A35_IPC_SHORT_RUNTIME_ROOT")
    output_root = _required_env("A35_IPC_OUTPUT_ROOT")
    if not short_runtime.is_relative_to(STORAGE_ROOT) or short_runtime == STORAGE_ROOT:
        pytest.fail("Short runtime root must be a dedicated child of the external storage root")
    if not output_root.is_relative_to(STORAGE_ROOT) or output_root == STORAGE_ROOT:
        pytest.fail("Output root must be a dedicated child of the external storage root")
    if short_runtime.exists():
        pytest.fail(f"Refusing to reuse an existing short runtime root: {short_runtime}")
    short_output, long_output = output_root / "short_path", output_root / "long_path"
    if short_output.exists() or long_output.exists():
        pytest.fail("Refusing to reuse either IPC smoke output directory")

    short_tmpdir = short_runtime / "tmp"
    short_bytes = len(os.fsencode(str(short_tmpdir)))
    if short_bytes + SOCKET_SUFFIX_BYTES >= AF_UNIX_SUN_PATH_BYTES:
        pytest.fail(f"Proposed short TMPDIR still exceeds AF_UNIX limit: {short_bytes} bytes")
    short_code, short_stdout, short_stderr = _run_case(
        short_runtime, short_output, short_tmpdir, "short-helper",
    )
    short_receipt = _read_receipt(short_output)
    _assert_protection_receipt(short_receipt)
    if (
        short_code != 0
        or short_receipt.get("terminal_state") != "completed"
        or short_receipt.get("payload_exit_code") != 0
        or short_receipt.get("guards_intact") is not True
    ):
        pytest.fail(
            "Short-path real tensor IPC did not complete: "
            f"exit={short_code}, receipt={short_receipt}, stderr={short_stderr[-2000:]}, "
            f"launcher_stdout={short_stdout[-1000:]}"
        )
    short_stdout_lines = (short_output / "stdout.log").read_text(encoding="utf-8").splitlines()
    short_transport = json.loads(short_stdout_lines[0])
    short_payload = json.loads(short_stdout_lines[-1])
    expected_cache_dir = (
        short_output / "guard" / "resource_workspace" / "runtime" / "full-validation" / "torch"
    )
    if (
        short_transport.get("mode") != "short-helper"
        or short_transport.get("tmpdir") != str(short_tmpdir)
        or short_transport.get("tmpdir_bytes") != short_bytes
        or short_transport.get("helper_applied") is not True
        or short_transport.get("guard_workspace")
        != str(short_output / "guard" / "resource_workspace")
        or short_transport.get("phase_cache_dir") != str(expected_cache_dir)
        or short_transport.get("phase_cache_dir_bytes", 0) <= short_bytes
        or short_payload.get("tmpdir") != str(short_tmpdir)
        or short_payload.get("tmpdir_bytes") != short_bytes
        or len(short_payload.get("worker_pids", [])) != 4
        or short_payload.get("batches_received") != 4
        or short_payload.get("sharing_strategy") != "file_descriptor"
    ):
        pytest.fail(f"Short-path payload did not verify four forked tensor-sharing workers: {short_payload}")

    long_runtime = _long_runtime_root()
    long_tmpdir = long_runtime / "tmp"
    if len(os.fsencode(str(long_tmpdir))) + SOCKET_SUFFIX_BYTES < AF_UNIX_SUN_PATH_BYTES:
        pytest.fail("Synthetic long TMPDIR no longer crosses the AF_UNIX pathname limit")
    long_code, long_stdout, long_stderr = _run_case(
        long_runtime, long_output, long_tmpdir, "long-raw",
    )
    long_receipt = _read_receipt(long_output)
    _assert_protection_receipt(long_receipt)
    long_logs = "\n".join(
        [long_stderr, (long_output / "stderr.log").read_text(encoding="utf-8", errors="replace")]
    )
    long_stdout_lines = (long_output / "stdout.log").read_text(encoding="utf-8").splitlines()
    long_transport = json.loads(long_stdout_lines[0]) if long_stdout_lines else {}
    if (
        long_code == 0
        or long_receipt.get("terminal_state") == "completed"
        or "AF_UNIX path too long" not in long_logs
        or long_transport.get("mode") != "long-raw"
        or long_transport.get("tmpdir") != str(long_tmpdir)
        or long_transport.get("tmpdir_bytes") != OLD_TMPDIR_BYTES
        or long_transport.get("helper_applied") is not False
    ):
        pytest.fail(
            "Same-length isolated TMPDIR did not reproduce and cleanly report the socket-path failure: "
            f"exit={long_code}, receipt={long_receipt}, stderr={long_logs[-3000:]}, "
            f"launcher_stdout={long_stdout[-1000:]}"
        )
