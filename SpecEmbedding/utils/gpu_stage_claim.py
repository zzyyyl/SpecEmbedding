"""Opt-in GPU-stage admission and child claim supervision.

This module is deliberately small and generic.  The lock implementation is
owned by :mod:`graphormer_probe_dispatch`; this module only adapts that public
claim to staged runners.  A claim is acquired after the normal headroom wait,
and the inherited child descriptor keeps the physical GPU reserved if the
controller loses supervision unexpectedly.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from SpecEmbedding.utils.gpu import parse_cuda_device
from SpecEmbedding.utils.graphormer_probe_dispatch import ClaimBusy, GPUClaim


class ClaimAdmissionRetry(OSError):
    """Admission lost a race or headroom; the child has not started."""


def process_identity(pid: int) -> dict[str, Any]:
    """Return a Linux process identity, tolerating a fast child exit.

    ``starttime`` is the kernel start-time field used to distinguish PID
    reuse.  A missing ``/proc`` entry is represented by ``None`` because a
    short-lived child can exit before the controller records it.
    """

    result: dict[str, Any] = {"pid": int(pid), "state": None, "starttime": None}
    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, UnicodeError, ValueError):
        return result
    close = text.rfind(")")
    if close < 0:
        return result
    fields = text[close + 2 :].split()
    if fields:
        result["state"] = fields[0]
    if len(fields) > 19 and fields[19].isdigit():
        result["starttime"] = fields[19]
    return result


def _pinned_uuid(pinned: Mapping[Any, Any], index: int) -> str:
    value = pinned.get(str(index), pinned.get(index))
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing pinned UUID for physical GPU {index}")
    return value


def guarded_snapshot(
    snapshot: Callable[..., tuple[Mapping[str, Any], str]],
    claim_root: str | Path,
    pinned: Mapping[Any, Any],
    *,
    allowed_indices: Sequence[int] | None = None,
) -> Callable[..., tuple[Mapping[str, Any], str]]:
    """Wrap a GPU query so claimed cards are treated as unavailable.

    ``wait_for_any_gpu`` already treats ``OSError`` as a per-card query
    failure and resets only that card's timer.  Raising the shared public
    ``ClaimBusy`` therefore skips a claimed card without changing the common
    pool waiter or hiding a broken claim directory.
    """

    root = Path(claim_root).expanduser().resolve()
    allowed = None if allowed_indices is None else frozenset(int(index) for index in allowed_indices)

    def query(device: str, **kwargs: Any) -> tuple[Mapping[str, Any], str]:
        index = parse_cuda_device(str(device))
        if allowed is not None and index not in allowed:
            raise ValueError(f"GPU {index} is outside the stage claim pool")
        expected_uuid = _pinned_uuid(pinned, index)
        if GPUClaim.is_busy(root, index):
            raise ClaimBusy(f"shared GPU claim is held for physical GPU {index}")
        state, table = snapshot(device, **kwargs)
        if state.get("index") != index or state.get("uuid") != expected_uuid:
            raise RuntimeError(f"Physical GPU {index} identity changed during stage wait")
        return state, table

    return query


def _available(state: Mapping[str, Any], settings: Any) -> bool:
    try:
        utilization = state["utilization_gpu_pct"]
        free_mib = state["memory_free_mib"]
        max_utilization = settings.max_utilization
        min_free_mib = settings.min_free_mib
    except (KeyError, AttributeError, TypeError) as error:
        raise ValueError("GPU admission state/settings are incomplete") from error
    return utilization <= max_utilization and free_mib >= min_free_mib


def claim_and_recheck(
    claim_root: str | Path,
    index: int,
    owner: Mapping[str, Any],
    pinned: Mapping[Any, Any],
    settings: Any,
    *,
    snapshot: Callable[..., tuple[Mapping[str, Any], str]],
    before_final_check: Callable[[], None] | None = None,
) -> tuple[GPUClaim, dict[str, Any]]:
    """Atomically claim a card and perform the final UUID/headroom check.

    A competing claim or a transient final query failure is an admission
    retry.  Any identity/configuration error is terminal.  Every failed
    admission releases the claim before returning or raising.
    """

    root = Path(claim_root).expanduser().resolve()
    index = int(index)
    expected_uuid = _pinned_uuid(pinned, index)
    claim = GPUClaim.try_acquire(root, index, owner)
    try:
        if before_final_check is not None:
            # The claim closes the admission race while this potentially
            # expensive immutable-input preflight runs.  Only after it passes
            # do we take the final UUID/headroom sample used for dispatch.
            before_final_check()
        try:
            state, _ = snapshot(f"cuda:{index}", timeout=10, include_table=False)
        except (OSError, subprocess.SubprocessError) as error:
            claim.release({**dict(owner), "state": "released_after_finalcheck_failure",
                           "gpu_index": index, "error": repr(error)})
            raise ClaimAdmissionRetry(f"final GPU query failed for physical GPU {index}") from error
        if state.get("index") != index or state.get("uuid") != expected_uuid:
            claim.release({**dict(owner), "state": "released_after_finalcheck_identity",
                           "gpu_index": index, "gpu_uuid": state.get("uuid")})
            raise RuntimeError(f"Physical GPU {index} identity changed during final admission check")
        if not _available(state, settings):
            claim.release({**dict(owner), "state": "released_after_finalcheck_headroom",
                           "gpu_index": index, "gpu_uuid": expected_uuid})
            raise ClaimAdmissionRetry(f"GPU {index} lost headroom after claiming")
        claim.write({**dict(owner), "state": "claimed", "gpu_index": index, "gpu_uuid": expected_uuid})
    except ClaimAdmissionRetry:
        raise
    except BaseException:
        if not claim.closed:
            claim.release({**dict(owner), "state": "released_after_finalcheck_failure", "gpu_index": index})
        raise
    return claim, dict(state)


def wait_for_stage_gpu_claim(
    gpus: Sequence[int],
    settings: Any,
    pinned: Mapping[Any, Any],
    claim_root: str | Path,
    owner: Mapping[str, Any],
    *,
    wait_for_any_gpu_fn: Callable[..., Mapping[str, Any]],
    snapshot_fn: Callable[..., tuple[Mapping[str, Any], str]],
    before_dispatch: Callable[[], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[GPUClaim, dict[str, Any]]:
    """Wait, claim, and recheck a stage GPU for either pool or single mode."""

    requested = tuple(int(gpu) for gpu in gpus)
    if not requested:
        raise ValueError("At least one GPU is required for a claimed stage")
    guarded = guarded_snapshot(snapshot_fn, claim_root, pinned, allowed_indices=requested)
    while True:
        selected = dict(wait_for_any_gpu_fn(
            list(requested), settings, pinned, snapshot=guarded,
        ))
        index = selected.get("index")
        if type(index) is not int or index not in requested:
            raise ValueError(f"GPU waiter returned an invalid physical index: {index!r}")
        # The waiter's final sample is advisory.  The claim closes the race;
        # the callback and final UUID/headroom sample then happen in that
        # order while no other cooperating stage can take this card.
        try:
            claim, final = claim_and_recheck(
                claim_root, index, owner, pinned, settings, snapshot=snapshot_fn,
                before_final_check=before_dispatch,
            )
        except (ClaimBusy, ClaimAdmissionRetry):
            sleep(float(settings.poll_seconds))
            continue
        return claim, final


def popen_with_claim(
    command: Sequence[str],
    claim: GPUClaim,
    *,
    popen_factory: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Start one direct child with the claim descriptor explicitly inherited."""

    if claim.closed:
        raise RuntimeError("Cannot start a child with a closed GPU claim")
    if "pass_fds" in kwargs:
        raise ValueError("popen_with_claim owns pass_fds so the GPU claim cannot be omitted")
    factory = subprocess.Popen if popen_factory is None else popen_factory
    return factory(command, close_fds=True, pass_fds=(claim.fd,), **kwargs)


def observed_exit_code(process: Any) -> int | None:
    """Return a verified nonblocking child exit code, or ``None`` if unknown."""

    try:
        value = process.poll()
    except BaseException:
        return None
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def settle_controller_failure(
    claim: GPUClaim,
    process: Any,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Release only an observed child or detach when its state is unknown."""

    observed = observed_exit_code(process)
    if observed is None:
        claim.detach_controller_copy()
        return {"claim_state": "inherited_child_fd", "claim_released": False, "child_exit_code": None}
    claim.release({**dict(payload), "state": "released_after_controller_error", "child_exit_code": observed})
    return {"claim_state": "released", "claim_released": True, "child_exit_code": observed}


__all__ = [
    "ClaimAdmissionRetry",
    "ClaimBusy",
    "GPUClaim",
    "claim_and_recheck",
    "guarded_snapshot",
    "observed_exit_code",
    "popen_with_claim",
    "process_identity",
    "settle_controller_failure",
    "wait_for_stage_gpu_claim",
]
