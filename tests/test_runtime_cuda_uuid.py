import logging
from types import SimpleNamespace

import pytest
import torch

from SpecEmbedding.utils import runtime

UUID_A = "GPU-12345678-1234-1234-1234-123456789abc"
UUID_A_BODY = "12345678-1234-1234-1234-123456789abc"
UUID_B = "GPU-abcdef01-2345-6789-abcd-ef0123456789"


def _fake_cuda(monkeypatch, *, uuid=UUID_A_BODY, count=1):
    property_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)

    def get_properties(index):
        property_calls.append(index)
        return SimpleNamespace(uuid=uuid)

    monkeypatch.setattr(torch.cuda, "get_device_properties", get_properties)
    return property_calls


def _strict_environment(monkeypatch, *, expected=UUID_A, visible=UUID_A, required="1"):
    monkeypatch.setenv("SPECEMBEDDING_REQUIRE_CUDA", required)
    monkeypatch.setenv("SPECEMBEDDING_EXPECTED_CUDA_DEVICE", "cuda:0")
    monkeypatch.setenv("SPECEMBEDDING_EXPECTED_CUDA_UUID", expected)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)


def test_expected_uuid_gate_accepts_str_and_logs_canonical_mapping(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _strict_environment(monkeypatch, visible=UUID_A)
    property_calls = _fake_cuda(monkeypatch, uuid=UUID_A_BODY)

    resolved = runtime.resolve_device("cuda:0")

    assert resolved == torch.device("cuda:0")
    assert property_calls == [0]
    assert f"expected={UUID_A}" in caplog.text
    assert f"actual={UUID_A_BODY}" in caplog.text
    assert f"canonical={UUID_A_BODY}" in caplog.text
    assert torch.cuda.is_initialized() is False


def test_expected_uuid_gate_accepts_only_the_exact_cuuuid_class(monkeypatch):
    class FakeCUuuid:
        def __str__(self):
            return UUID_A_BODY

    FakeCUuuid.__module__ = "torch._C"
    FakeCUuuid.__qualname__ = "_CUuuid"
    monkeypatch.setattr(torch._C, "_CUuuid", FakeCUuuid)
    _strict_environment(monkeypatch)
    _fake_cuda(monkeypatch, uuid=FakeCUuuid())

    assert runtime.resolve_device("cuda:0") == torch.device("cuda:0")
    assert torch.cuda.is_initialized() is False


@pytest.mark.parametrize(
    ("runtime_uuid", "visible", "count", "device", "expected_device"),
    [
        (UUID_B, UUID_A, 1, "cuda:0", "cuda:0"),
        (UUID_A_BODY, "0", 1, "cuda:0", "cuda:0"),
        (UUID_A_BODY, "GPU-short", 1, "cuda:0", "cuda:0"),
        (UUID_A_BODY, f"{UUID_A},{UUID_B}", 1, "cuda:0", "cuda:0"),
        (UUID_A_BODY, UUID_A, 2, "cuda:0", "cuda:0"),
        (UUID_A_BODY, UUID_A, 1, "cuda:1", "cuda:1"),
        ("GPU-short", UUID_A, 1, "cuda:0", "cuda:0"),
        ("MIG-GPU-12345678-1234-1234-1234-123456789abc", UUID_A, 1, "cuda:0", "cuda:0"),
    ],
)
def test_expected_uuid_gate_rejects_mismatched_or_nonunique_mapping(
    monkeypatch, runtime_uuid, visible, count, device, expected_device
):
    _strict_environment(monkeypatch, visible=visible)
    monkeypatch.setenv("SPECEMBEDDING_EXPECTED_CUDA_DEVICE", expected_device)
    property_calls = _fake_cuda(monkeypatch, uuid=runtime_uuid, count=count)

    with pytest.raises((RuntimeError, ValueError)):
        runtime.resolve_device(device)

    assert torch.cuda.is_initialized() is False
    if device == "cuda:1" or visible != UUID_A or count != 1:
        assert property_calls == []


def test_expected_uuid_gate_rejects_arbitrary_object_even_when_str_looks_valid(monkeypatch):
    class SpoofedUUID:
        def __str__(self):
            return UUID_A_BODY

    _strict_environment(monkeypatch)
    property_calls = _fake_cuda(monkeypatch, uuid=SpoofedUUID())

    with pytest.raises(RuntimeError, match="unsupported type"):
        runtime.resolve_device("cuda:0")

    assert property_calls == [0]
    assert torch.cuda.is_initialized() is False


def test_expected_uuid_requires_strict_cuda_mode(monkeypatch):
    monkeypatch.setenv("SPECEMBEDDING_EXPECTED_CUDA_UUID", UUID_A)
    monkeypatch.delenv("SPECEMBEDDING_REQUIRE_CUDA", raising=False)
    property_calls = _fake_cuda(monkeypatch)

    with pytest.raises(RuntimeError, match="requires SPECEMBEDDING_REQUIRE_CUDA=1"):
        runtime.resolve_device("cuda:0")

    assert property_calls == []
    assert torch.cuda.is_initialized() is False


def test_expected_uuid_requires_cuda_visible_uuid(monkeypatch):
    _strict_environment(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    property_calls = _fake_cuda(monkeypatch)

    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        runtime.resolve_device("cuda:0")

    assert property_calls == []
    assert torch.cuda.is_initialized() is False


def test_unset_expected_uuid_preserves_existing_strict_and_cpu_paths(monkeypatch):
    monkeypatch.delenv("SPECEMBEDDING_EXPECTED_CUDA_UUID", raising=False)
    monkeypatch.setenv("SPECEMBEDDING_REQUIRE_CUDA", "1")
    monkeypatch.setenv("SPECEMBEDDING_EXPECTED_CUDA_DEVICE", "cuda:1")
    property_calls = _fake_cuda(monkeypatch, count=2)

    assert runtime.resolve_device("cuda:1") == torch.device("cuda:1")
    assert property_calls == []
    monkeypatch.delenv("SPECEMBEDDING_REQUIRE_CUDA", raising=False)
    monkeypatch.delenv("SPECEMBEDDING_EXPECTED_CUDA_DEVICE", raising=False)
    assert runtime.resolve_device("cpu") == torch.device("cpu")
    assert torch.cuda.is_initialized() is False
