"""Synthetic checks for the one-shot A33 chunk-measure controller."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import SpecEmbedding.utils.graphormer_chunk_dispatch as dispatch
from SpecEmbedding.utils.gpu_stage_claim import GPUClaim


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _source(path: Path) -> str:
    path.mkdir(parents=True)
    _write(path / "run_with_storage.py", "# synthetic wrapper\n")
    _write(path / "measure_graphormer_chunks.py", "# synthetic measure entry\n")
    _write(path / "SpecEmbedding/utils/graphormer_chunk_measure.py", "# synthetic measure module\n")
    subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@test.invalid"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "--quiet", "-m", "fixture"], check=True)
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
    ).stdout.strip()


def _manifest(path: Path) -> Path:
    summary = {
        "logical_queries": 128,
        "negative_graphs": 2048,
        "negative_min": 16,
        "negative_max": 16,
        "negative_mean": 16.0,
        "positive_graphs": 128,
        "total_molecule_graphs": 2176,
    }
    value = {
        "schema_version": "a33-graphormer-chunk-probe-v1",
        "state": "prepared_cpu_nonformal_diagnostic",
        "formal_result": False,
        "test_evaluated": False,
        "formal_checkpoint_reusable": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "execution": {"enabled": True},
        "canonical_inherited": {"candidate": {"summary": summary}},
        "cases": {
            "tail391": {"batch_summary": summary},
            "tail350": {"batch_summary": summary},
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    storage = tmp_path / "storage"
    storage.mkdir()
    claims = storage / "audits/gpu_claims"
    claims.mkdir(mode=0o700, parents=True)
    source_path = tmp_path / "repos/source"
    source = _source(source_path)
    manifest_path = _manifest(storage / "cpu/manifest.json")
    monkeypatch.setattr(dispatch, "SOURCE_PARENT", source_path.parent)
    monkeypatch.setattr(dispatch, "STORAGE_ROOT", storage)
    monkeypatch.setattr(dispatch, "GPU_CLAIM_ROOT", claims)
    document = {
        "schema_version": dispatch.SCHEMA_VERSION,
        "source": {"path": str(source_path), "commit": source},
        "python": sys.executable,
        "manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
        "storage_root": str(storage),
        "runtime_root": str(storage / "rt/measurement"),
        "output_root": str(storage / "measurements/a33"),
        "log_root": str(storage / "audits/logs/a33"),
        "controller_root": str(storage / "audits/controller/a33"),
        "gpu_claim_root": str(claims),
        "gpu_pool": [0, 1],
        "gpu_uuids": {"0": "GPU-0", "1": "GPU-1"},
    }
    return {"document": document, "storage": storage, "claims": claims, "manifest": manifest_path}


@pytest.fixture
def request_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return _request(tmp_path, monkeypatch)


def _validator(path: Path) -> dict[str, Any]:
    return {"manifest_receipt": {"sha256": _sha(path)}}


def test_validate_request_requires_explicit_two_gpu_pool(request_fixture: dict[str, Any]) -> None:
    with pytest.raises(dispatch.ChunkDispatchError, match="gpu_pool"):
        dispatch.validate_request({**request_fixture["document"], "gpu_pool": [0]})


def test_validate_only_runs_preflight_without_creating_roots(request_fixture: dict[str, Any], tmp_path: Path) -> None:
    document = request_fixture["document"]
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    binding = dispatch.validate_request(request_path)
    observed = dispatch.preflight_request(binding, manifest_validator=_validator)
    assert observed["manifest_receipt"]["sha256"] == binding.manifest_sha256
    assert not Path(document["runtime_root"]).exists()
    assert not Path(document["output_root"]).exists()
    assert not Path(document["controller_root"]).exists()


def test_child_environment_binds_order_and_logical_uuid(
    request_fixture: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_path = request_fixture["storage"] / "request.json"
    request_path.write_text(json.dumps(request_fixture["document"]) + "\n", encoding="utf-8")
    binding = dispatch.validate_request(request_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-0,GPU-1")
    monkeypatch.setenv("SPECEMBEDDING_EXPECTED_CUDA_UUID", "GPU-1")
    monkeypatch.setenv("SPECEMBEDDING_EXPECTED_CUDA_DEVICE", "cuda:1")
    observed = dispatch._validate_measure_environment(binding, "cuda:1")
    assert observed["selected_uuid"] == "GPU-1"
    assert observed["uuid_binding_source"] == "request.gpu_uuids"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1,GPU-0")
    with pytest.raises(dispatch.ChunkDispatchError, match="order"):
        dispatch._validate_measure_environment(binding, "cuda:1")


def _state(index: int) -> dict[str, Any]:
    return {
        "index": index,
        "uuid": f"GPU-{index}",
        "memory_free_mib": 20_000,
        "utilization_gpu_pct": 0,
        "temperature_c": 40,
    }


def _report(binding: dispatch.ChunkDispatchRequest, device: str) -> dict[str, Any]:
    summary = binding.manifest["canonical_inherited"]["candidate"]["summary"]
    case = {
        "input": {"batch_summary": summary},
        "candidate_epoch": 1,
        "include_validation": True,
        "measurement": {"state": "complete", "logical_batch": summary},
    }
    tail = {
        "input": {"batch_summary": summary},
        "candidate_epoch": 9,
        "include_validation": False,
        "measurement": {"state": "complete", "logical_batch": summary},
    }
    tail2 = {
        "input": {"batch_summary": summary},
        "candidate_epoch": 1,
        "include_validation": False,
        "measurement": {"state": "complete", "logical_batch": summary},
    }
    return {
        "schema_version": "a33-graphormer-chunk-measure-v1",
        "state": "complete",
        "formal_result": False,
        "test_evaluated": False,
        "formal_checkpoint_reusable": False,
        "model_forward_performed": True,
        "gpu_used": True,
        "manifest_path": str(binding.manifest_path),
        "manifest_sha256": binding.manifest_sha256,
        "output_root": str(binding.output_root),
        "device": device,
        "execution": binding.manifest["execution"],
        "synthetic_replay": {
            "checks": {key: True for key in (
            "same_chunk_layout", "outputs", "loss", "gradients", "rng_before",
                "rng_after_forward", "rng_after_backward",
            )},
            "rng": {
                "cuda_state_compared": True,
                "forward_device_rng_consumed": {"reference": True, "checkpoint": True},
            },
            "synthetic": {"target_device_rng_check": True},
        },
        "cases": {"canonical": case, "tail391": tail, "tail350": tail2},
        "resource_limits": {"gpu_admission": {"uuid": "GPU-0"}},
    }


def test_dispatch_claims_full_uuid_pool_and_holds_until_child_exit(
    request_fixture: dict[str, Any], tmp_path: Path,
) -> None:
    document = request_fixture["document"]
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    binding_for_report = dispatch.validate_request(request_path)
    calls: list[dict[str, Any]] = []

    def wait_claim(gpus, settings, pinned, claim_root, owner, **_kwargs):
        assert list(gpus) == [0, 1]
        assert settings.min_free_mib == 10_000
        claim = GPUClaim.try_acquire(claim_root, 0, owner)
        _kwargs["before_dispatch"]()
        return claim, _state(0)

    def fake_popen(command, **kwargs):
        calls.append({"command": command, **kwargs})
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-0,GPU-1"
        assert kwargs["env"]["SPECEMBEDDING_EXPECTED_CUDA_DEVICE"] == "cuda:0"
        assert kwargs["env"]["PYTHONPATH"] == str(binding_for_report.source_root)
        assert len(kwargs["pass_fds"]) == 1
        assert GPUClaim.is_busy(request_fixture["claims"], 0)
        binding = binding_for_report
        binding.output_root.mkdir(mode=0o700, parents=True)
        (binding.output_root / dispatch.RESOURCE_REPORT_NAME).write_text(
            json.dumps(_report(binding, "cuda:0")) + "\n", encoding="utf-8",
        )
        return SimpleNamespace(pid=os.getpid(), wait=lambda: 0, poll=lambda: 0)

    result = dispatch.dispatch(
        request_path,
        manifest_validator=_validator,
        pin_pool_fn=lambda _pool: {"0": "GPU-0", "1": "GPU-1"},
        wait_for_stage_gpu_claim_fn=wait_claim,
        popen_factory=fake_popen,
        sleep_fn=lambda _seconds: pytest.fail("unexpected admission retry"),
    )
    assert result == 0
    assert len(calls) == 1
    start = json.loads((Path(document["controller_root"]) / "start.json").read_text())
    assert start["selected_state"]["memory_free_mib"] == 20_000
    assert start["admission_snapshots"] == []
    completed = json.loads((Path(document["controller_root"]) / "completed.json").read_text())
    assert completed["resource_report_verified"] is True
    assert not GPUClaim.is_busy(request_fixture["claims"], 0)


def test_report_checker_rejects_missing_case(request_fixture: dict[str, Any]) -> None:
    request_path = request_fixture["storage"] / "request.json"
    request_path.write_text(json.dumps(request_fixture["document"]) + "\n", encoding="utf-8")
    binding = dispatch.validate_request(request_path)
    binding.output_root.mkdir(parents=True)
    report = _report(binding, "cuda:0")
    del report["cases"]["tail350"]
    (binding.output_root / dispatch.RESOURCE_REPORT_NAME).write_text(json.dumps(report) + "\n", encoding="utf-8")
    with pytest.raises(dispatch.ChunkDispatchError, match="all fixed cases"):
        dispatch._report_check(binding, device="cuda:0", selected_uuid="GPU-0")


def test_source_dirty_and_existing_output_fail_before_claim(request_fixture: dict[str, Any], tmp_path: Path) -> None:
    source = Path(request_fixture["document"]["source"]["path"])
    _write(source / "dirty.txt", "dirty\n")
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request_fixture["document"]) + "\n", encoding="utf-8")
    with pytest.raises(dispatch.ChunkDispatchError, match="dirty"):
        dispatch.validate_request(request_path)
