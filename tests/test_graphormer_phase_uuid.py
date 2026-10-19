import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from SpecEmbedding.utils.graphormer_phase_probe import (
    PhaseProbeError,
    _validate_runtime_gpu_uuid_mapping,
    validate_gpu_invocation,
)

UUID_A = "GPU-12345678-1234-1234-1234-123456789abc"
UUID_A_BODY = "12345678-1234-1234-1234-123456789abc"
UUID_B = "GPU-abcdef01-2345-6789-abcd-ef0123456789"


def test_runtime_uuid_mapping_accepts_prefixless_ascii_bytes_and_records_proof():
    proof = _validate_runtime_gpu_uuid_mapping(
        device="cuda:0",
        expected_gpu_uuid=UUID_A,
        observed_gpu_uuid=UUID_A_BODY.encode("ascii"),
        visible_devices=UUID_A,
        visible_device_count=1,
    )

    assert proof["verified"] is True
    assert proof["expected_gpu_uuid"] == UUID_A
    assert proof["observed_gpu_uuid_value"] == UUID_A_BODY
    assert proof["observed_gpu_uuid_raw_type"] == "builtins.bytes"
    assert proof["observed_gpu_uuid_canonical"] == UUID_A_BODY
    assert proof["canonical_gpu_uuid"] == UUID_A_BODY


def test_runtime_uuid_mapping_accepts_torch_cuuuid_bytes_and_cross_checks_string(monkeypatch):
    import torch

    raw_uuid = bytes.fromhex(UUID_A_BODY.replace("-", ""))

    class FakeCUuuid:
        def __init__(self, value):
            self.bytes = list(value)

        def __str__(self):
            return str(uuid.UUID(bytes=bytes(self.bytes)))

    FakeCUuuid.__module__ = "torch._C"
    FakeCUuuid.__qualname__ = "_CUuuid"
    monkeypatch.setattr(torch._C, "_CUuuid", FakeCUuuid)
    observed = FakeCUuuid(raw_uuid)
    proof = _validate_runtime_gpu_uuid_mapping(
        device="cuda:0",
        expected_gpu_uuid=UUID_A,
        observed_gpu_uuid=observed,
        visible_devices=UUID_A,
        visible_device_count=1,
    )

    assert proof["verified"] is True
    assert proof["observed_gpu_uuid_value"] == UUID_A_BODY
    assert proof["observed_gpu_uuid_bytes_hex"] == raw_uuid.hex()
    assert proof["observed_gpu_uuid_raw_type"] == "torch._C._CUuuid"


@pytest.mark.parametrize(
    ("raw_bytes", "display_uuid"),
    [
        ([1, 2, 3], "12345678-1234-1234-1234-123456789abc"),
        ([*range(15), 256], "00010203-0405-0607-0809-0a0b0c0d0e0f"),
        (list(bytes.fromhex(UUID_A_BODY.replace("-", ""))), UUID_B.removeprefix("GPU-")),
    ],
)
def test_runtime_uuid_mapping_rejects_malformed_or_inconsistent_cuuuid(
    monkeypatch, raw_bytes, display_uuid
):
    import torch

    class FakeCUuuid:
        def __init__(self):
            self.bytes = raw_bytes

        def __str__(self):
            return display_uuid

    FakeCUuuid.__module__ = "torch._C"
    FakeCUuuid.__qualname__ = "_CUuuid"
    monkeypatch.setattr(torch._C, "_CUuuid", FakeCUuuid)
    with pytest.raises(PhaseProbeError, match="_CUuuid value is malformed"):
        _validate_runtime_gpu_uuid_mapping(
            device="cuda:0",
            expected_gpu_uuid=UUID_A,
            observed_gpu_uuid=FakeCUuuid(),
            visible_devices=UUID_A,
            visible_device_count=1,
        )


def test_installed_torch_cuuuid_metadata_is_read_without_cuda_initialization():
    import torch

    cuuid_type = torch._C._CUuuid
    bytes_descriptor = cuuid_type.__dict__["bytes"]

    assert cuuid_type.__module__ == "torch._C"
    assert cuuid_type.__qualname__ == "_CUuuid"
    assert bytes_descriptor.fset is None
    assert callable(cuuid_type.__dict__["__str__"])
    assert torch.cuda.is_initialized() is False


def test_runtime_uuid_mapping_accepts_case_and_prefix_spelling_variance():
    proof = _validate_runtime_gpu_uuid_mapping(
        device="cuda:0",
        expected_gpu_uuid=UUID_A,
        observed_gpu_uuid="gpu-12345678-1234-1234-1234-123456789ABC",
        visible_devices=UUID_A,
        visible_device_count=1,
    )

    assert proof["verified"] is True
    assert proof["observed_gpu_uuid_canonical"] == UUID_A_BODY


def test_runtime_uuid_mapping_rejects_different_physical_gpu_with_diagnostic():
    with pytest.raises(PhaseProbeError) as error:
        _validate_runtime_gpu_uuid_mapping(
            device="cuda:0",
            expected_gpu_uuid=UUID_A,
            observed_gpu_uuid=UUID_B,
            visible_devices=UUID_A,
            visible_device_count=1,
        )

    message = str(error.value)
    assert UUID_B in message
    assert UUID_A in message
    assert "type=builtins.str" in message


@pytest.mark.parametrize(
    "observed",
    ["GPU-short", "MIG-GPU-12345678-1234-1234-1234-123456789abc", b"\xff", object()],
)
def test_runtime_uuid_mapping_rejects_malformed_or_unsupported_identity(observed):
    with pytest.raises(PhaseProbeError) as error:
        _validate_runtime_gpu_uuid_mapping(
            device="cuda:0",
            expected_gpu_uuid=UUID_A,
            observed_gpu_uuid=observed,
            visible_devices=UUID_A,
            visible_device_count=1,
        )

    message = str(error.value)
    assert "actual=" in message
    assert UUID_A in message
    assert "type=" in message


def test_invocation_accepts_complete_uuid_without_display_prefix():
    validate_gpu_invocation(device="cuda:0", physical_gpu=0, gpu_uuid=UUID_A_BODY)


@pytest.mark.parametrize(
    ("device", "physical_gpu", "gpu_uuid"),
    [
        ("cuda:1", 0, UUID_A),
        ("cuda:0", 1, UUID_A),
        ("cuda:0", 0, "GPU-short"),
    ],
)
def test_invocation_rejects_wrong_device_or_malformed_uuid(device, physical_gpu, gpu_uuid):
    with pytest.raises(PhaseProbeError):
        validate_gpu_invocation(device=device, physical_gpu=physical_gpu, gpu_uuid=gpu_uuid)


def test_cli_passes_uuid_proofs_to_phase_progress_entry_without_cuda_initialization(monkeypatch):
    import torch

    from SpecEmbedding.utils import gpu, gpu_pool, gpu_stage_claim, graphormer_phase_probe

    class FakeClaim:
        def __init__(self):
            self.released = None

        def release(self, receipt):
            self.released = receipt

    claim = FakeClaim()
    captured = {}
    writes = []
    monkeypatch.setattr(gpu_pool, "pin_pool", lambda _indices: {"0": UUID_A})
    monkeypatch.setattr(gpu_pool, "pool_environment", lambda _state: {"CUDA_VISIBLE_DEVICES": UUID_A})
    monkeypatch.setattr(gpu, "gpu_snapshot", lambda *_args, **_kwargs: ({"uuid": UUID_A}, ""))

    def wait_for_claim(_gpus, _settings, _pinned, _claim_root, _owner, **kwargs):
        kwargs["before_dispatch"]()
        return claim, {"index": 0, "uuid": UUID_A}

    monkeypatch.setattr(gpu_stage_claim, "wait_for_stage_gpu_claim", wait_for_claim)
    monkeypatch.setattr(graphormer_phase_probe, "_phase_source_receipts", lambda *_args: {"fixed": True})
    monkeypatch.setattr(graphormer_phase_probe, "_formal_phase_inputs", lambda **_kwargs: {})

    def fake_profile(**kwargs):
        captured.update(kwargs)
        return Path("/tmp/fake-graphormer-phase-report.json")

    monkeypatch.setattr(graphormer_phase_probe, "run_phase_profile", fake_profile)
    monkeypatch.setattr(
        graphormer_phase_probe,
        "_read_json",
        lambda *_args: {"state": graphormer_phase_probe.FULL_PHASE_COMPLETE_STATE},
    )
    monkeypatch.setattr(graphormer_phase_probe, "_replace_json", lambda path, payload: writes.append((path, payload)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _index: SimpleNamespace(uuid=UUID_A_BODY.encode("ascii")))

    args = SimpleNamespace(
        device="cuda:0",
        physical_gpu=0,
        gpu_uuid=UUID_A,
        config="/tmp/params.yaml",
        legacy_manifest="/tmp/legacy.json",
        data="/tmp/data",
        candidate_training_input="/tmp/candidate.json",
        validation_index="/tmp/index.json",
        validation_graph_cache="/tmp/validation-cache",
        train_graph_cache="/tmp/train-cache",
        cache_bounds_receipt="/tmp/bounds.json",
        output_root="/tmp/phase-output",
        phase_source_root="/tmp/source",
        phase_source_commit="a" * 40,
    )
    report_path = graphormer_phase_probe.run_phase_cli(args)

    identity = captured["gpu_identity_proof"]
    assert identity["device_count_exactly_one"] is True
    assert identity["inventory_uuid_proof"]["verified"] is True
    assert identity["runtime_uuid_proof"]["observed_gpu_uuid_raw_type"] == "builtins.bytes"
    assert identity["runtime_uuid_proof"]["observed_gpu_uuid_canonical"] == UUID_A_BODY
    assert report_path == Path("/tmp/fake-graphormer-phase-report.json")
    assert writes[0][1]["gpu_admission"]["runtime_uuid_proof"] == identity["runtime_uuid_proof"]
    assert claim.released["state"] == "released_after_payload"
    assert torch.cuda.is_initialized() is False
