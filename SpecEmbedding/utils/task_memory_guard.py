"""Validate a pre-configured cgroup memory boundary before replacing this process.

This module deliberately does not create or modify cgroups.  It is a small,
standard-library-only gate for an administrator/systemd-created task cgroup:
it reads the process' cgroup membership, resolves the real memory controller
mount, checks the current group and its ancestors, and returns a JSON-friendly
receipt.  The caller may then use :func:`exec_in_place` so that the worker
keeps the same PID and cgroup.

The checks are intentionally conservative.  An unknown, missing, unlimited,
or shared boundary is a failure.  ``RLIMIT_AS`` and RSS polling are not used
as substitutes for a cgroup hard limit.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

UNLIMITED_THRESHOLD = 1 << 62
FAILURE_EXIT_CODE = 78
_MAX_PROC_FILE_BYTES = 4 * 1024 * 1024
_SHARED_PATH_PARTS = re.compile(r"(?:^user(?:-\d+)?\.slice$|^user@[^/]+\.service$|^session-[^/]+\.(?:scope|session)$)")


class GuardError(RuntimeError):
    """A fail-closed memory-boundary validation error."""


@dataclass(frozen=True)
class CgroupEntry:
    hierarchy: str
    controllers: tuple[str, ...]
    path: str


@dataclass(frozen=True)
class CgroupMount:
    version: str
    root: str
    mountpoint: Path
    controllers: tuple[str, ...]


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    starttime: int


def _error(message: str) -> GuardError:
    return GuardError(message)


def _read(path: Path, *, label: str) -> str:
    try:
        with path.open("rb") as stream:
            data = stream.read(_MAX_PROC_FILE_BYTES + 1)
    except (OSError, UnicodeError) as exc:
        raise _error(f"cannot read {label}: {path}: {exc}") from exc
    if len(data) > _MAX_PROC_FILE_BYTES:
        raise _error(f"{label} is unexpectedly large: {path}")
    try:
        return data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise _error(f"{label} is not ASCII: {path}") from exc


def _canonical_cgroup_path(raw: str, *, label: str = "cgroup path") -> str:
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise _error(f"invalid {label}")
    if not raw.startswith("/"):
        raise _error(f"{label} must be absolute: {raw!r}")
    if raw == "/":
        return raw
    parts = raw.split("/")[1:]
    if any(not part or part in {".", ".."} for part in parts):
        raise _error(f"path traversal or empty component in {label}: {raw!r}")
    return "/" + "/".join(parts)


def _unescape_mountinfo(value: str) -> str:
    # mountinfo uses octal escapes for whitespace, backslash and control bytes.
    def replace(match: re.Match[str]) -> str:
        return chr(int(match.group(1), 8))

    return re.sub(r"\\([0-7]{3})", replace, value)


def parse_proc_cgroup(text: str) -> tuple[CgroupEntry, ...]:
    """Parse ``/proc/self/cgroup`` without assigning meaning to other lines."""

    entries: list[CgroupEntry] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split(":", 2)
        if len(fields) != 3 or not fields[0] or not fields[2]:
            raise _error(f"malformed /proc/self/cgroup line {line_number}")
        hierarchy, controller_text, raw_path = fields
        if not hierarchy.isdigit():
            raise _error(f"invalid cgroup hierarchy id on line {line_number}")
        controllers = tuple(controller for controller in controller_text.split(",") if controller)
        if any("\x00" in controller or "/" in controller for controller in controllers):
            raise _error(f"invalid cgroup controller on line {line_number}")
        entries.append(
            CgroupEntry(
                hierarchy=hierarchy,
                controllers=controllers,
                path=_canonical_cgroup_path(raw_path, label="/proc/self/cgroup path"),
            )
        )
    if not entries:
        raise _error("/proc/self/cgroup has no entries")
    return tuple(entries)


def parse_mountinfo(text: str) -> tuple[CgroupMount, ...]:
    """Parse cgroup mounts from ``/proc/self/mountinfo``.

    The mountpoint and mount root are retained as kernel-reported paths.  A
    later resolution step checks that the cgroup path remains beneath the
    mountpoint, so cgroup names cannot escape through ``..`` or symlinks.
    """

    mounts: list[CgroupMount] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            separator = fields.index("-")
            root_raw, mountpoint_raw, mount_options = fields[3:6]
            fstype, _source, super_options = fields[separator + 1 : separator + 4]
        except (ValueError, IndexError) as exc:
            raise _error(f"malformed /proc/self/mountinfo line {line_number}") from exc

        root = _canonical_cgroup_path(_unescape_mountinfo(root_raw), label="mount root")
        mountpoint_text = _unescape_mountinfo(mountpoint_raw)
        if not mountpoint_text.startswith("/") or "\x00" in mountpoint_text:
            raise _error(f"invalid cgroup mountpoint on line {line_number}")
        mountpoint = Path(mountpoint_text)
        all_options = set(mount_options.split(",")) | set(super_options.split(","))
        if fstype == "cgroup":
            controllers = tuple(sorted(option for option in all_options if option == "memory"))
            if controllers:
                mounts.append(CgroupMount("v1", root, mountpoint, controllers))
        elif fstype == "cgroup2":
            mounts.append(CgroupMount("v2", root, mountpoint, ()))
    return tuple(mounts)


def _proc_self_dir(proc_root: Path, pid: int) -> Path:
    self_dir = proc_root / "self"
    if self_dir.exists():
        return self_dir
    return proc_root / str(pid)


def read_process_identity(proc_root: os.PathLike[str] | str = "/proc", *, pid: int | None = None) -> ProcessIdentity:
    """Read PID and Linux ``/proc/<pid>/stat`` starttime before exec."""

    actual_pid = os.getpid() if pid is None else pid
    if isinstance(actual_pid, bool) or not isinstance(actual_pid, int) or actual_pid <= 0:
        raise _error(f"invalid PID: {actual_pid}")
    root = Path(proc_root)
    if actual_pid == os.getpid():
        # Keep the fixture-compatible self path for callers that model /proc
        # with a `self` directory, while using a numeric path if it is absent.
        stat_path = _proc_self_dir(root, actual_pid) / "stat"
    else:
        # Never let /proc/self stand in for an explicitly requested process.
        stat_path = root / str(actual_pid) / "stat"
    text = _read(stat_path, label="process stat").strip()
    opening_paren = text.find("(")
    closing_paren = text.rfind(")")
    if opening_paren <= 0 or closing_paren <= opening_paren:
        raise _error("malformed process stat: missing comm delimiters")
    pid_text = text[:opening_paren].strip()
    if not pid_text.isdigit() or int(pid_text, 10) != actual_pid:
        raise _error("process stat PID does not match requested PID")
    fields_after_comm = text[closing_paren + 1 :].split()
    # The first field after comm is field 3; starttime is field 22.
    if len(fields_after_comm) <= 19:
        raise _error("malformed process stat: missing starttime")
    try:
        starttime = int(fields_after_comm[19], 10)
    except ValueError as exc:
        raise _error("malformed process stat: invalid starttime") from exc
    if starttime < 0:
        raise _error("malformed process stat: negative starttime")
    return ProcessIdentity(actual_pid, starttime)


def _safe_mount_base(mountpoint: Path) -> Path:
    try:
        base = mountpoint.resolve(strict=False)
    except OSError as exc:
        raise _error(f"cannot resolve cgroup mountpoint {mountpoint}: {exc}") from exc
    if not base.is_absolute():
        raise _error(f"cgroup mountpoint is not absolute: {mountpoint}")
    return base


def _map_cgroup_path(mount: CgroupMount, cgroup_path: str) -> Path:
    path = _canonical_cgroup_path(cgroup_path)
    root = _canonical_cgroup_path(mount.root, label="mount root")
    if root == "/":
        suffix = path[1:]
    elif path == root:
        suffix = ""
    elif path.startswith(root.rstrip("/") + "/"):
        suffix = path[len(root.rstrip("/")) + 1 :]
    else:
        raise _error(f"cgroup path {path!r} is outside mount root {root!r}")

    base = _safe_mount_base(mount.mountpoint)
    candidate = base.joinpath(*suffix.split("/")) if suffix else base
    try:
        resolved = candidate.resolve(strict=False)
        resolved.relative_to(base)
    except (OSError, ValueError) as exc:
        raise _error(f"cgroup path escapes mountpoint: {candidate}") from exc
    return resolved


def _ancestor_paths(mount: CgroupMount, cgroup_path: str) -> tuple[tuple[str, Path], ...]:
    path = _canonical_cgroup_path(cgroup_path)
    root = _canonical_cgroup_path(mount.root, label="mount root")
    path_parts = [] if path == "/" else path[1:].split("/")
    root_parts = [] if root == "/" else root[1:].split("/")
    if len(path_parts) < len(root_parts) or path_parts[: len(root_parts)] != root_parts:
        raise _error(f"cgroup path {path!r} is outside mount root {root!r}")
    result: list[tuple[str, Path]] = []
    for end in range(len(path_parts), len(root_parts) - 1, -1):
        ancestor = "/" if end == 0 else "/" + "/".join(path_parts[:end])
        result.append((ancestor, _map_cgroup_path(mount, ancestor)))
    return tuple(result)


def _read_pids(group_dir: Path, *, label: str) -> tuple[int, ...]:
    text = _read(group_dir / "cgroup.procs", label=f"{label} cgroup.procs")
    pids: list[int] = []
    for line in text.splitlines():
        value = line.strip()
        if not value:
            continue
        if not value.isdigit() or int(value) <= 0:
            raise _error(f"malformed {label} cgroup.procs")
        pids.append(int(value))
    return tuple(sorted(set(pids)))


def _parse_limit(raw: str, *, label: str) -> tuple[int | None, bool]:
    value = raw.strip()
    if value == "max" or (value.isdigit() and int(value) >= UNLIMITED_THRESHOLD):
        return None, True
    if not value or not value.isdigit():
        raise _error(f"invalid {label} limit: {value!r}")
    parsed = int(value, 10)
    if parsed < 0:
        raise _error(f"negative {label} limit")
    return parsed, False


def _read_limit_file(group_dir: Path, filename: str, *, label: str) -> tuple[int | None, bool]:
    return _parse_limit(_read(group_dir / filename, label=f"{label} {filename}"), label=label)


def _parse_single_int(raw: str, *, label: str) -> int:
    value = raw.strip()
    if not re.fullmatch(r"[0-9]+", value):
        raise _error(f"invalid {label}: {value!r}")
    return int(value, 10)


def _parse_words(raw: str) -> tuple[str, ...]:
    return tuple(word for word in raw.split() if word)


def _shared_path_reason(path: str) -> str | None:
    parts = () if path == "/" else tuple(path[1:].split("/"))
    # A dedicated service may legitimately live below user.slice.  Only reject
    # a leaf that is itself the shared user slice, manager service, or scope.
    if parts:
        leaf = parts[-1]
        if _SHARED_PATH_PARTS.fullmatch(leaf):
            return f"leaf component {leaf!r} denotes a shared user slice/session"
        if leaf.endswith(".scope"):
            return f"leaf component {leaf!r} denotes a session scope"
    return None


def _child_cgroups(group_dir: Path) -> tuple[str, ...]:
    try:
        children = []
        for entry in group_dir.iterdir():
            try:
                if entry.is_dir() or entry.is_symlink():
                    children.append(entry.name)
            except OSError as exc:
                raise _error(f"cannot inspect cgroup child {entry}: {exc}") from exc
    except OSError as exc:
        raise _error(f"cannot inspect cgroup children at {group_dir}: {exc}") from exc
    return tuple(sorted(children))


def _select_mount(entries: Sequence[CgroupEntry], mounts: Sequence[CgroupMount]) -> tuple[CgroupMount, CgroupEntry]:
    v1_entries = [entry for entry in entries if "memory" in entry.controllers]
    if v1_entries:
        if len(v1_entries) != 1:
            raise _error("ambiguous v1 memory controller membership")
        candidates = [mount for mount in mounts if mount.version == "v1" and "memory" in mount.controllers]
        if len(candidates) != 1:
            raise _error("v1 memory membership has no unique memory mount")
        return candidates[0], v1_entries[0]

    v2_entries = [entry for entry in entries if entry.hierarchy == "0" and not entry.controllers]
    if len(v2_entries) != 1:
        raise _error("no unique v2 unified cgroup membership")
    candidates = [mount for mount in mounts if mount.version == "v2"]
    if len(candidates) != 1:
        raise _error("v2 membership has no unique cgroup2 mount")
    return candidates[0], v2_entries[0]


def _validate_v1(
    ancestors: Sequence[tuple[str, Path]],
    *,
    ram_budget: int,
    swap_budget: int,
    current_pids: tuple[int, ...],
    identity: ProcessIdentity,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    ram_values: list[int | None] = []
    memsw_values: list[int | None] = []
    for path, group_dir in ancestors:
        ram, ram_unlimited = _read_limit_file(group_dir, "memory.limit_in_bytes", label="v1 RAM")
        memsw, memsw_unlimited = _read_limit_file(group_dir, "memory.memsw.limit_in_bytes", label="v1 memsw")
        hierarchy = _parse_single_int(
            _read(group_dir / "memory.use_hierarchy", label="v1 use_hierarchy"),
            label="v1 use_hierarchy",
        )
        if hierarchy != 1:
            raise _error(f"v1 memory.use_hierarchy is not enabled at {path}")
        oom_text = _read(group_dir / "memory.oom_control", label="v1 oom_control")
        oom_values: dict[str, str] = {}
        for line in oom_text.splitlines():
            if not line.strip():
                continue
            # Legacy memory.oom_control is whitespace-separated (some test
            # fixtures and older wrappers use ``key: value``), so accept both
            # spellings while still rejecting unknown line shapes.
            key, separator, value = line.partition(":")
            if separator:
                key, value = key.strip(), value.strip()
            else:
                fields = line.split()
                if len(fields) != 2:
                    raise _error(f"malformed v1 memory.oom_control at {path}")
                key, value = fields
            if not key or not value:
                raise _error(f"malformed v1 memory.oom_control at {path}")
            oom_values[key] = value
        if oom_values.get("oom_kill_disable") != "0":
            raise _error(f"v1 OOM killing is disabled or unknown at {path}")
        if ram is not None and ram <= 0:
            raise _error(f"v1 RAM limit is not positive at {path}")
        if memsw is not None and memsw < 0:
            raise _error(f"v1 memsw limit is negative at {path}")
        if ram is not None and memsw is not None and memsw < ram:
            raise _error(f"v1 memsw total is below RAM limit at {path}")
        pids = _read_pids(group_dir, label=f"v1 {path}")
        ram_values.append(ram)
        memsw_values.append(memsw)
        records.append(
            {
                "path": path,
                "ram_limit_bytes": ram,
                "ram_unlimited": ram_unlimited,
                "memsw_total_bytes": memsw,
                "memsw_unlimited": memsw_unlimited,
                "use_hierarchy": hierarchy,
                "oom_kill_disable": int(oom_values["oom_kill_disable"]),
                "process_count": len(pids),
                "contains_self": identity.pid in pids,
                "shared": len(pids) > 1,
            }
        )

    if current_pids != (identity.pid,):
        raise _error(
            "current cgroup is shared or does not contain only this PID "
            f"(pids={list(current_pids)!r}, pid={identity.pid})"
        )
    current_ram = ram_values[0]
    current_memsw = memsw_values[0]
    if current_ram is None or current_memsw is None:
        raise _error("current v1 cgroup has an unlimited hard limit")
    if current_ram > ram_budget or current_memsw > ram_budget + swap_budget:
        raise _error("current v1 cgroup limit exceeds the requested budget")
    effective_ram = min((value for value in ram_values if value is not None), default=None)
    effective_memsw = min((value for value in memsw_values if value is not None), default=None)
    if effective_ram is None or effective_memsw is None:
        raise _error("v1 effective hard limit is unlimited")
    requested_total = ram_budget + swap_budget
    if effective_ram > ram_budget or effective_memsw > requested_total:
        raise _error("v1 effective cgroup limit exceeds the requested budget")
    return {
        "version": "v1",
        "requested": {
            "ram_bytes": ram_budget,
            "swap_bytes": swap_budget,
            "memsw_total_bytes": requested_total,
        },
        "effective": {
            "ram_limit_bytes": effective_ram,
            "memsw_total_bytes": effective_memsw,
            "memsw_total_is_ram_plus_swap_budget": True,
        },
        "ancestors": records,
        "safety": {
            "use_hierarchy": "required_and_enabled",
            "oom_kill_disable": "required_zero",
            "swap_limit_is_independent": False,
            "rlimit_as_used": False,
            "rss_polling_used": False,
        },
    }


def _validate_v2(
    ancestors: Sequence[tuple[str, Path]],
    *,
    ram_budget: int,
    swap_budget: int,
    current_pids: tuple[int, ...],
    identity: ProcessIdentity,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    ram_values: list[int | None] = []
    swap_values: list[int | None] = []
    for index, (path, group_dir) in enumerate(ancestors):
        is_root = path == "/"
        controllers = _parse_words(_read(group_dir / "cgroup.controllers", label="v2 cgroup.controllers"))
        if "memory" not in controllers:
            raise _error(f"v2 memory controller is unavailable at {path}")
        if is_root:
            # cgroup v2's hierarchy root may expose controllers without the
            # leaf memory.max/swap/events interface files.  Its boundary is
            # represented as unlimited; the current dedicated task group
            # supplies the finite hard limit required below.
            ram, ram_unlimited = None, True
            swap, swap_unlimited = None, True
        else:
            ram, ram_unlimited = _read_limit_file(group_dir, "memory.max", label="v2 RAM")
            swap, swap_unlimited = _read_limit_file(group_dir, "memory.swap.max", label="v2 swap")
            if ram is not None and ram <= 0:
                raise _error(f"v2 RAM limit is not positive at {path}")
            if swap is not None and swap < 0:
                raise _error(f"v2 swap limit is negative at {path}")
        pids = _read_pids(group_dir, label=f"v2 {path}")
        events: dict[str, int] = {}
        memory_events_available = False
        oom_group: int | None = None
        if not is_root:
            # memory.events is the observable v2 OOM accounting interface.  It
            # is read for a receipt, while OOM group-kill remains caller policy.
            events_text = _read(group_dir / "memory.events", label="v2 memory.events")
            memory_events_available = True
            for line in events_text.splitlines():
                key, separator, value = line.partition(" ")
                if separator and key and value.strip().isdigit():
                    events[key] = int(value.strip(), 10)
            oom_group = _parse_single_int(
                _read(group_dir / "memory.oom.group", label="v2 memory.oom.group"),
                label="v2 memory.oom.group",
            )
            if oom_group not in (0, 1):
                raise _error(f"invalid v2 memory.oom.group at {path}")
        # For a non-root cgroup, memory must be enabled in its parent
        # subtree_control.  The current group itself controls only children.
        parent_subtree = None
        if index + 1 < len(ancestors):
            parent_dir = ancestors[index + 1][1]
            parent_subtree = _parse_words(_read(parent_dir / "cgroup.subtree_control", label="v2 cgroup.subtree_control"))
            if "memory" not in parent_subtree:
                raise _error(f"v2 memory is not enabled for child {path}")
        ram_values.append(ram)
        swap_values.append(swap)
        records.append(
            {
                "path": path,
                "ram_limit_bytes": ram,
                "ram_unlimited": ram_unlimited,
                "swap_limit_bytes": swap,
                "swap_unlimited": swap_unlimited,
                "process_count": len(pids),
                "contains_self": identity.pid in pids,
                "shared": len(pids) > 1,
                "memory_events": events,
                "memory_events_available": memory_events_available,
                "oom_group": oom_group,
                "parent_subtree_control": parent_subtree,
            }
        )

    if current_pids != (identity.pid,):
        raise _error(
            "current cgroup is shared or does not contain only this PID "
            f"(pids={list(current_pids)!r}, pid={identity.pid})"
        )
    current_ram = ram_values[0]
    current_swap = swap_values[0]
    if current_ram is None or current_swap is None:
        raise _error("current v2 cgroup has an unlimited hard limit")
    if current_ram > ram_budget or current_swap > swap_budget:
        raise _error("current v2 cgroup limit exceeds the requested budget")
    effective_ram = min((value for value in ram_values if value is not None), default=None)
    effective_swap = min((value for value in swap_values if value is not None), default=None)
    if effective_ram is None or effective_swap is None:
        raise _error("v2 effective hard limit is unlimited")
    if effective_ram > ram_budget or effective_swap > swap_budget:
        raise _error("v2 effective cgroup limit exceeds the requested budget")
    return {
        "version": "v2",
        "requested": {"ram_bytes": ram_budget, "swap_bytes": swap_budget},
        "effective": {"ram_limit_bytes": effective_ram, "swap_limit_bytes": effective_swap},
        "ancestors": records,
        "safety": {
            "hierarchy": "implicit_v2_hierarchy",
            "memory_events_read": "required_for_non_root_groups",
            "oom_group_file": "required_for_non_root_groups",
            "oom_group_policy": "reported_only",
            "rlimit_as_used": False,
            "rss_polling_used": False,
        },
    }


def verify_memory_guard(
    ram_bytes: int,
    swap_bytes: int,
    expected_cgroup: str,
    *,
    proc_root: os.PathLike[str] | str = "/proc",
    pid: int | None = None,
) -> dict[str, Any]:
    """Verify the current process is inside a dedicated finite memory cgroup.

    ``expected_cgroup`` is the controller-relative cgroup path from
    ``/proc/self/cgroup`` (for example ``/specembedding/task-01``), not the
    filesystem path of a mount.  The returned dictionary is safe to serialize
    as the pre-exec receipt.  No cgroup or process state is modified.
    """

    if isinstance(ram_bytes, bool) or not isinstance(ram_bytes, int) or ram_bytes <= 0:
        raise _error("ram_bytes must be a positive integer")
    if isinstance(swap_bytes, bool) or not isinstance(swap_bytes, int) or swap_bytes < 0:
        raise _error("swap_bytes must be a non-negative integer")
    expected = _canonical_cgroup_path(expected_cgroup, label="expected cgroup")
    if expected == "/":
        raise _error("the cgroup root cannot be a dedicated task group")
    shared_reason = _shared_path_reason(expected)
    if shared_reason:
        raise _error(f"expected cgroup is not dedicated: {shared_reason}")

    root = Path(proc_root)
    identity = read_process_identity(root, pid=pid)
    self_dir = _proc_self_dir(root, identity.pid)
    entries = parse_proc_cgroup(_read(self_dir / "cgroup", label="/proc/self/cgroup"))
    mounts = parse_mountinfo(_read(self_dir / "mountinfo", label="/proc/self/mountinfo"))
    mount, entry = _select_mount(entries, mounts)
    if entry.path != expected:
        raise _error(f"current cgroup {entry.path!r} does not exactly match expected {expected!r}")
    if entry.path == mount.root:
        raise _error("the visible cgroup root cannot be a dedicated task group")

    ancestors = _ancestor_paths(mount, entry.path)
    if not ancestors or ancestors[0][0] != entry.path:
        raise _error("cannot resolve current cgroup ancestors")
    current_pids = _read_pids(ancestors[0][1], label=f"current {entry.path}")
    children = _child_cgroups(ancestors[0][1])
    if children:
        raise _error(f"current cgroup has existing child cgroups: {list(children)!r}")

    if mount.version == "v1":
        limits = _validate_v1(
            ancestors,
            ram_budget=ram_bytes,
            swap_budget=swap_bytes,
            current_pids=current_pids,
            identity=identity,
        )
    elif mount.version == "v2":
        limits = _validate_v2(
            ancestors,
            ram_budget=ram_bytes,
            swap_budget=swap_bytes,
            current_pids=current_pids,
            identity=identity,
        )
    else:  # pragma: no cover - mount parser only emits v1/v2.
        raise _error(f"unsupported cgroup version: {mount.version}")

    return {
        "ok": True,
        "pid": identity.pid,
        "starttime": identity.starttime,
        "cgroup": {
            "version": mount.version,
            "controller": "memory",
            "path": entry.path,
            "expected_path": expected,
            "mount_root": mount.root,
            "mountpoint": str(_safe_mount_base(mount.mountpoint)),
            "group_path": str(ancestors[0][1]),
            "processes": list(current_pids),
            "child_cgroups": list(children),
            "dedicated": current_pids == (identity.pid,),
        },
        "limits": limits,
        "verification": {
            "preconfigured_cgroup_only": True,
            "cgroup_mutated": False,
            "exec_in_place": True,
            "rlimit_as_used": False,
            "rss_polling_used": False,
            "note": "This module verifies administrator/systemd protection; it cannot create a hard limit without cgroup permission.",
        },
    }


def _write_json_receipt(path: os.PathLike[str] | str, receipt: Mapping[str, Any]) -> None:
    """Write an optional non-overwriting receipt only below the storage root."""

    target = Path(path)
    if not target.is_absolute():
        raise _error("external receipt path must be absolute")
    storage_root = Path("/data1").resolve(strict=False)
    try:
        target_parent = target.parent.resolve(strict=False)
        target_parent.relative_to(storage_root)
    except (OSError, ValueError) as exc:
        raise _error("external receipt path must remain below /data1") from exc
    if target.exists():
        raise _error(f"refusing to overwrite existing receipt: {target}")
    try:
        fd = os.open(
            target,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
    except OSError as exc:
        raise _error(f"cannot create external receipt {target}: {exc}") from exc
    try:
        payload = json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n"
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def exec_in_place(
    command: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
    exec_fn: Callable[[str, Sequence[str], Mapping[str, str]], Any] | None = None,
) -> None:
    """Replace this process with ``command`` while preserving its cgroup."""

    if not command or any(not isinstance(part, str) or not part for part in command):
        raise _error("command must contain a non-empty executable and arguments")
    fn = os.execvpe if exec_fn is None else exec_fn
    environment = os.environ if environ is None else environ
    fn(command[0], list(command), environment)


def json_line(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


__all__ = [
    "FAILURE_EXIT_CODE",
    "GuardError",
    "exec_in_place",
    "json_line",
    "parse_mountinfo",
    "parse_proc_cgroup",
    "read_process_identity",
    "verify_memory_guard",
]
