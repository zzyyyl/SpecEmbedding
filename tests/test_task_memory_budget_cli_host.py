"""Opt-in host acceptance for the real, unprivileged memory-budget CLI.

Set SPECEMBEDDING_MEMORY_BUDGET_HOST_ACCEPTANCE_ROOT to the fresh audit
directory documented for this acceptance run. Ordinary CI skips this test and
never writes to /data1.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_ROOT_ENV = "SPECEMBEDDING_MEMORY_BUDGET_HOST_ACCEPTANCE_ROOT"
MIB = 1024 * 1024
SYSTEM_RESERVE_MIB = 128 * 1024
TOTAL_RSS_RESERVE_MIB = 2 * 1024
POSITIVE_ALLOCATION_MIB = 4
NEGATIVE_ALLOCATION_MIB = 48


def _below_data1(path: Path) -> bool:
    try:
        path.relative_to(Path("/data1"))
    except ValueError:
        return False
    return path != Path("/data1")


def _host_root() -> Path:
    raw = os.environ.get(HOST_ROOT_ENV)
    if not raw:
        pytest.skip(f"set {HOST_ROOT_ENV} to opt in to the host acceptance")
    root = Path(raw).expanduser().resolve()
    if not _below_data1(root):
        pytest.fail(f"host acceptance root must be a child of /data1; got {root}")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _source_binding() -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    files = (
        REPO_ROOT / "run_with_memory_budget.py",
        REPO_ROOT / "SpecEmbedding/utils/task_memory_budget.py",
    )
    return {
        "git_commit": commit,
        "cli_sha256": hashlib.sha256(files[0].read_bytes()).hexdigest(),
        "supervisor_sha256": hashlib.sha256(files[1].read_bytes()).hexdigest(),
        "host_test_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": sys.version,
    }


def _memavailable_bytes() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise AssertionError("/proc/meminfo has no MemAvailable field")


def _payload_code(allocation_mib: int, hold_seconds: float) -> str:
    return textwrap.dedent(
        f"""\
        import errno
        import json
        import math
        import resource
        import time

        expected_as = 128 * {MIB}
        expected_data = 80 * {MIB}
        buffer = bytearray({allocation_mib} * {MIB})
        for offset in range(0, len(buffer), 4096):
            buffer[offset] = 0x5A
        buffer[-1] = 0xA5
        as_limit = resource.getrlimit(resource.RLIMIT_AS)
        data_limit = resource.getrlimit(resource.RLIMIT_DATA)
        assert as_limit == (expected_as, expected_as), as_limit
        assert data_limit == (expected_data, expected_data), data_limit
        try:
            resource.setrlimit(
                resource.RLIMIT_DATA,
                (expected_data, expected_data + {MIB}),
            )
        except ValueError as error:
            hard_raise_rejection = {{
                "type": type(error).__name__,
                "errno": getattr(error, "errno", None),
                "classification": "python_resource_api_value_error; kernel result unknown",
                "message": str(error),
            }}
        except OSError as error:
            assert error.errno == errno.EPERM, error
            hard_raise_rejection = {{
                "type": type(error).__name__,
                "errno": error.errno,
                "classification": "os_error_eperm",
                "message": str(error),
            }}
        else:
            raise AssertionError("resource.setrlimit allowed a hard DATA limit increase")
        assert resource.getrlimit(resource.RLIMIT_DATA) == (expected_data, expected_data)
        assert all(math.isfinite(float(value)) for value in (*as_limit, *data_limit))
        payload = {{
            "state": "ready",
            "allocation_bytes": len(buffer),
            "readback": [buffer[0], buffer[min(4096, len(buffer) - 1)], buffer[-1]],
            "rlimit_as": list(as_limit),
            "rlimit_data": list(data_limit),
            "hard_data_raise_rejected": hard_raise_rejection is not None,
            "hard_data_raise_rejection": hard_raise_rejection,
            "finite": True,
        }}
        print("HOST_MEMORY_PAYLOAD=" + json.dumps(payload, sort_keys=True), flush=True)
        time.sleep({hold_seconds})
        """
    )


def _cli_command(output_dir: Path, task_rss_stop_mib: int, allocation_mib: int, hold: float) -> list[str]:
    return [
        sys.executable,
        str(REPO_ROOT / "run_with_memory_budget.py"),
        "--main-as-mib",
        "128",
        "--main-data-mib",
        "80",
        "--task-rss-stop-mib",
        str(task_rss_stop_mib),
        "--min-host-memavailable-mib",
        str(SYSTEM_RESERVE_MIB),
        "--max-owned-children",
        "0",
        "--output-dir",
        str(output_dir),
        "--",
        sys.executable,
        "-c",
        _payload_code(allocation_mib, hold),
    ]


def _run_cli(
    output_dir: Path,
    task_rss_stop_mib: int,
    allocation_mib: int,
    hold: float,
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _cli_command(output_dir, task_rss_stop_mib, allocation_mib, hold),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict), f"expected JSON object in {path}"
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert all(isinstance(row, dict) for row in rows), f"expected JSON objects in {path}"
    return rows


def _payload_result(output_dir: Path) -> dict[str, Any]:
    lines = (output_dir / "stdout.log").read_text(encoding="utf-8").splitlines()
    matches = [line.removeprefix("HOST_MEMORY_PAYLOAD=") for line in lines if line.startswith("HOST_MEMORY_PAYLOAD=")]
    assert len(matches) == 1, f"payload did not emit one success record; see {output_dir / 'stdout.log'}"
    result = json.loads(matches[0])
    assert isinstance(result, dict)
    return result


def _assert_role_snapshots(snapshots: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    required = {"supervisor", "heartbeat_sentinel", "main"}
    observed = []
    for snapshot in snapshots:
        roles = {record.get("role") for record in snapshot.get("processes", [])}
        if required.issubset(roles) and required.issubset(set(snapshot.get("rss_accounting_roles", []))):
            observed.append(snapshot)
    assert observed, "no real RSS snapshot accounted for supervisor, sentinel, and payload"
    for snapshot in observed:
        assert isinstance(snapshot.get("task_rss_bytes"), int) and snapshot["task_rss_bytes"] > 0
        assert snapshot.get("host_memavailable_bytes", 0) >= SYSTEM_RESERVE_MIB * MIB
        assert snapshot.get("owned_child_count") == 0
    maximum = max(observed, key=lambda snapshot: snapshot["task_rss_bytes"])
    return maximum["task_rss_bytes"], maximum


def _assert_clean_sentinel(receipt: dict[str, Any]) -> None:
    assert receipt["sentinel_cleanup_verified"] is True
    assert receipt["sentinel_exit_code"] == 0
    assert receipt["sentinel_status"]["state"] == "stopped"
    assert receipt["sentinel_identity"]["pid"] > 0
    assert receipt["sentinel_limits"]["AS"] == [64 * MIB, 64 * MIB]
    assert receipt["sentinel_limits"]["DATA"] == [32 * MIB, 32 * MIB]


def test_production_cli_positive_and_real_rss_stop() -> None:
    root = _host_root()
    positive_dir = root / "positive"
    stop_dir = root / "rss_stop"
    summary_path = root / "host_acceptance.json"
    for path in (positive_dir, stop_dir, summary_path):
        if path.exists():
            pytest.fail(f"refusing to overwrite existing acceptance output: {path}")

    summary: dict[str, Any] = {
        "state": "running",
        "source": _source_binding(),
        "acceptance_root": str(root),
        "budget": {
            "main_as_mib": 128,
            "main_data_mib": 80,
            "system_memavailable_reserve_mib": SYSTEM_RESERVE_MIB,
            "total_task_rss_reserve_mib": TOTAL_RSS_RESERVE_MIB,
            "max_payload_allocation_mib": NEGATIVE_ALLOCATION_MIB,
            "gpu_allocations": 0,
        },
        "host_memavailable_before_bytes": None,
        "positive": None,
        "rss_stop": None,
    }

    try:
        available_before = _memavailable_bytes()
        summary["host_memavailable_before_bytes"] = available_before
        assert available_before >= SYSTEM_RESERVE_MIB * MIB, (
            "host MemAvailable is below the 128 GiB reserve; no CLI payload was started"
        )

        positive = _run_cli(
            positive_dir,
            task_rss_stop_mib=TOTAL_RSS_RESERVE_MIB,
            allocation_mib=POSITIVE_ALLOCATION_MIB,
            hold=1.5,
            timeout=20,
        )
        assert positive.returncode == 0, (
            f"positive CLI exited {positive.returncode}: stdout={positive.stdout!r} "
            f"stderr={positive.stderr!r}; artifacts={positive_dir}"
        )
        positive_receipt = _read_json(positive_dir / "receipt.json")
        positive_snapshots = _read_jsonl(positive_dir / "snapshots.jsonl")
        positive_max_rss, positive_max_snapshot = _assert_role_snapshots(positive_snapshots)
        positive_payload = _payload_result(positive_dir)

        assert positive_receipt["terminal_state"] == "completed"
        assert positive_receipt["payload_exit_code"] == 0
        assert positive_receipt["exec_permitted"] is True
        assert positive_receipt["cleanup_verified"] is True
        assert positive_receipt["guards_intact"] is True
        assert positive_receipt["worker_registration_count"] == 0
        assert positive_receipt["budget"]["main_as_bytes"] == 128 * MIB
        assert positive_receipt["budget"]["main_data_bytes"] == 80 * MIB
        assert positive_receipt["budget"]["task_rss_stop_bytes"] == TOTAL_RSS_RESERVE_MIB * MIB
        assert positive_receipt["budget"]["min_host_available_bytes"] == SYSTEM_RESERVE_MIB * MIB
        assert positive_receipt["budget"]["max_owned_children"] == 0
        assert positive_receipt["budget"]["worker_data_bytes"] is None
        assert set(positive_receipt["rss_accounting_roles"]) >= {
            "supervisor",
            "heartbeat_sentinel",
            "main payload",
            "registered and pending descendants",
        }
        assert positive_max_snapshot["task_rss_bytes"] == positive_max_rss
        assert {
            key: positive_payload[key]
            for key in (
                "state",
                "allocation_bytes",
                "readback",
                "rlimit_as",
                "rlimit_data",
                "finite",
            )
        } == {
            "state": "ready",
            "allocation_bytes": POSITIVE_ALLOCATION_MIB * MIB,
            "readback": [0x5A, 0x5A, 0xA5],
            "rlimit_as": [128 * MIB, 128 * MIB],
            "rlimit_data": [80 * MIB, 80 * MIB],
            "finite": True,
        }
        assert positive_payload["hard_data_raise_rejected"] is True
        rejection = positive_payload["hard_data_raise_rejection"]
        assert isinstance(rejection, dict)
        if rejection["type"] == "ValueError":
            assert rejection["classification"] == (
                "python_resource_api_value_error; kernel result unknown"
            )
            assert rejection["errno"] is None
        else:
            assert rejection["type"] in {"PermissionError", "OSError"}
            assert rejection["classification"] == "os_error_eperm"
            assert rejection["errno"] == errno.EPERM
        _assert_clean_sentinel(positive_receipt)
        summary["positive"] = {
            "terminal_state": positive_receipt["terminal_state"],
            "receipt": str(positive_dir / "receipt.json"),
            "snapshots": str(positive_dir / "snapshots.jsonl"),
            "maximum_task_rss_bytes": positive_max_rss,
            "max_snapshot_roles": [row["role"] for row in positive_max_snapshot["processes"]],
            "payload": positive_payload,
        }

        # Set the negative threshold just above the measured baseline, rounded up
        # to a whole MiB; the next payload can cross it using at most 48 MiB.
        threshold_bytes = positive_max_rss + 16 * MIB
        stop_threshold_mib = (threshold_bytes + MIB - 1) // MIB
        assert stop_threshold_mib < TOTAL_RSS_RESERVE_MIB

        stopped = _run_cli(
            stop_dir,
            task_rss_stop_mib=stop_threshold_mib,
            allocation_mib=NEGATIVE_ALLOCATION_MIB,
            hold=5.0,
            timeout=30,
        )
        assert stopped.returncode == 1, (
            f"RSS-stop CLI exited {stopped.returncode}, expected 1: stdout={stopped.stdout!r} "
            f"stderr={stopped.stderr!r}; artifacts={stop_dir}"
        )
        stop_receipt = _read_json(stop_dir / "receipt.json")
        stop_snapshots = _read_jsonl(stop_dir / "snapshots.jsonl")
        stop_events = _read_jsonl(stop_dir / "events.jsonl")
        stop_max_rss, stop_max_snapshot = _assert_role_snapshots(stop_snapshots)
        stop_payload = _payload_result(stop_dir)
        trigger_snapshots = [
            row
            for row in stop_snapshots
            if row.get("guard_failure")
            and row.get("task_rss_bytes", 0) > stop_threshold_mib * MIB
            and "processes" in row
            and "rss_accounting_roles" in row
        ]
        cleanup_started = next(row for row in stop_events if row.get("event") == "cleanup_started")
        cleanup_finished = next(row for row in stop_events if row.get("event") == "cleanup_finished")

        assert stop_receipt["terminal_state"] == "failed"
        assert stop_receipt["exec_permitted"] is True
        assert stop_receipt["guards_intact"] is False
        assert stop_receipt["cleanup_verified"] is True
        assert stop_receipt["failure_reason"] and "task RSS sum" in stop_receipt["failure_reason"]
        assert stop_receipt["budget"]["task_rss_stop_bytes"] == stop_threshold_mib * MIB
        assert stop_receipt["budget"]["main_as_bytes"] == 128 * MIB
        assert stop_receipt["budget"]["main_data_bytes"] == 80 * MIB
        assert stop_receipt["budget"]["min_host_available_bytes"] == SYSTEM_RESERVE_MIB * MIB
        assert len(trigger_snapshots) == 1
        trigger = trigger_snapshots[0]
        assert trigger["task_rss_bytes"] > stop_threshold_mib * MIB
        assert trigger["guard_failure"] in stop_receipt["failure_reason"]
        assert stop_max_snapshot["task_rss_bytes"] == stop_max_rss
        assert stop_payload["state"] == "ready"
        assert stop_payload["allocation_bytes"] == NEGATIVE_ALLOCATION_MIB * MIB
        assert stop_payload["readback"] == [0x5A, 0x5A, 0xA5]
        assert stop_payload["rlimit_as"] == [128 * MIB, 128 * MIB]
        assert stop_payload["rlimit_data"] == [80 * MIB, 80 * MIB]
        assert cleanup_finished["cleanup_verified"] is True
        assert cleanup_finished["terminal_checks"] and all(
            state is True for state in cleanup_finished["terminal_checks"]
        )
        main_identity = stop_receipt["main_identity"]
        main_key = (main_identity["pid"], main_identity["starttime"])
        known_keys = {tuple(identity) for identity in cleanup_started["known_identities"]}
        signalled_keys = {
            (row["pid"], row["starttime"]) for row in cleanup_finished["signal_results"]
        }
        assert main_key in known_keys
        assert main_key in signalled_keys
        assert signalled_keys <= known_keys
        _assert_clean_sentinel(stop_receipt)
        summary["rss_stop"] = {
            "terminal_state": stop_receipt["terminal_state"],
            "receipt": str(stop_dir / "receipt.json"),
            "snapshots": str(stop_dir / "snapshots.jsonl"),
            "events": str(stop_dir / "events.jsonl"),
            "baseline_max_task_rss_bytes": positive_max_rss,
            "threshold_mib": stop_threshold_mib,
            "trigger_task_rss_bytes": trigger["task_rss_bytes"],
            "trigger_roles": [row["role"] for row in trigger["processes"]],
            "main_identity": main_identity,
            "cleanup_signal_identities": [list(key) for key in sorted(signalled_keys)],
            "terminal_checks": cleanup_finished["terminal_checks"],
        }
        summary["state"] = "passed"
    except BaseException as error:
        summary["state"] = "failed"
        summary["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
