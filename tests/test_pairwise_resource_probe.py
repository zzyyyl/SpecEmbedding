import os
import random
import resource
import signal
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import SpecEmbedding.utils.pairwise_resource_probe as pairwise_probe
from SpecEmbedding.utils.pairwise_resource_probe import (
    CUDA_COMPAT_MAX_TENSOR_BYTES,
    CUDA_COMPAT_TIMEOUT_SECONDS,
    MAX_PHASE_SECONDS,
    ProbeDeadlineExceeded,
    _load_production_context,
    _run_bounded_phase,
    _seed_as_loader_worker_zero,
    _validate_parent_recipe,
    build_parser,
    candidate_smiles_length_census,
    canonical_physical_gpu_uuid,
    full_validation_inputs,
    full_validation_settings,
    measured_optimizer_step,
    parse_explicit_cuda,
    require_new_directory,
    validate_cuda_uuid_mapping,
    validate_full_validation_cost_gate,
    validate_full_validation_variant_uuid,
    validate_guard_limits,
    validate_probe_dimensions,
    validate_shared_initialization,
    write_json_new,
)
from SpecEmbedding.utils.task_memory_budget import (
    MAIN_AS_ENV,
    MAIN_DATA_ENV,
    MAIN_PID_ENV,
    MAIN_SID_ENV,
    PROTOCOL_ENV,
)

GPU_UUID_A = "a52199f5-d656-ff80-6b9c-489eecd7869f"
GPU_UUID_B = "2d79e3ad-6c31-4da8-a762-bcc0fd20b45f"


def test_probe_refuses_reduced_batch_token_or_negative_budget():
    accepted = validate_probe_dimensions(
        logical_queries=128, token_width=100, negative_min=16, negative_max=16,
    )
    assert accepted == {
        "logical_queries": 128,
        "token_width": 100,
        "negative_min": 16,
        "negative_max": 16,
    }

    for kwargs in (
        {"logical_queries": 127, "token_width": 100, "negative_min": 16, "negative_max": 16},
        {"logical_queries": 128, "token_width": 99, "negative_min": 16, "negative_max": 16},
        {"logical_queries": 128, "token_width": 101, "negative_min": 16, "negative_max": 16},
        {"logical_queries": 128, "token_width": 100, "negative_min": 15, "negative_max": 16},
    ):
        with pytest.raises(ValueError):
            validate_probe_dimensions(**kwargs)


def _a12_parent_runtime_recipe():
    """Mirror A12's canonical runtime layout: counts/exclusions are fulltrain-root fields."""
    return {
        "fulltrain": {
            "expected_counts": {"train": 194_119, "val": 19_429, "test": 17_556},
            "exclude_val_query_indices": [7686, 7687, 7688, 8464, 8465, 8466],
            "v15": {
                "alignment_seed": 42,
                "graph_policy": "rdkit_sanitized",
                "sources": {"dataset": "MassSpecGym v1.5"},
            },
        },
        "train": {
            "align": {
                "batching": "mass_blocks",
                "mass_block_size": 32,
                "batch_size": 128,
                "num_workers": 4,
                "candidate_supervision": {
                    "enabled": True,
                    "negative_count": 16,
                    "loss_weight": 2.0,
                },
            },
        },
        "data": {"tokenizer": {"max_len": 100}},
    }


def test_parent_recipe_uses_a12_canonical_fulltrain_fields():
    runtime = _a12_parent_runtime_recipe()

    counts, exclusions = _validate_parent_recipe(runtime)

    assert counts == runtime["fulltrain"]["expected_counts"]
    assert exclusions == runtime["fulltrain"]["exclude_val_query_indices"]


def test_parent_recipe_does_not_fallback_to_misplaced_v15_fields():
    runtime = _a12_parent_runtime_recipe()
    runtime["fulltrain"]["v15"]["expected_counts"] = runtime["fulltrain"].pop("expected_counts")
    runtime["fulltrain"]["v15"]["exclude_val_query_indices"] = runtime["fulltrain"].pop(
        "exclude_val_query_indices"
    )

    with pytest.raises(KeyError, match="expected_counts"):
        _validate_parent_recipe(runtime)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("expected_counts", {"train": 194_118, "val": 19_429, "test": 17_556}, "full split counts"),
        ("exclude_val_query_indices", [7686, 7687, 7688, 8464, 8465], "validation exclusions"),
    ],
)
def test_parent_recipe_rejects_changed_fulltrain_counts_or_exclusions(field, value, message):
    runtime = _a12_parent_runtime_recipe()
    runtime["fulltrain"][field] = value

    with pytest.raises(ValueError, match=message):
        _validate_parent_recipe(runtime)


@pytest.mark.parametrize("value", ["cpu", "cuda", "cuda:-1", "cuda:0,1", "", None])
def test_probe_requires_an_explicit_single_cuda_device(value):
    with pytest.raises(ValueError, match="explicit cuda:N"):
        parse_explicit_cuda(value)


def test_probe_accepts_explicit_cuda_without_querying_device_state():
    assert parse_explicit_cuda("cuda:3") == ("cuda:3", 3)


def test_cuda_compat_requires_finite_guard_limits_and_matching_session():
    report = validate_guard_limits(
        protocol="1", current_pid=12, current_sid=12, main_pid=12, main_sid=12,
        expected_as_bytes=2_000_000_000, expected_data_bytes=1_000_000_000,
        as_limits=(2_000_000_000, 2_000_000_000),
        data_limits=(1_000_000_000, 1_000_000_000),
        process_memory={"rss": 10_000, "data": 20_000, "size": 30_000},
    )
    assert report["limits_verified"] is True
    assert report["rlimit_data_bytes"]["registered"] == 1_000_000_000
    assert report["process_memory_bytes"]["rss"] == 10_000

    with pytest.raises(ValueError, match="RLIMIT_AS"):
        validate_guard_limits(
            protocol="1", current_pid=12, current_sid=12, main_pid=12, main_sid=12,
            expected_as_bytes=2_000_000_000, expected_data_bytes=1_000_000_000,
            as_limits=(-1, -1), data_limits=(1_000_000_000, 1_000_000_000),
            process_memory={"rss": 10_000, "data": 20_000, "size": 30_000},
        )


def test_protected_launch_reads_back_registered_limits(monkeypatch):
    pid = pairwise_probe.os.getpid()
    monkeypatch.setenv(PROTOCOL_ENV, "1")
    monkeypatch.setenv(MAIN_PID_ENV, str(pid))
    monkeypatch.setenv(MAIN_SID_ENV, str(pid))
    monkeypatch.setenv(MAIN_AS_ENV, "4000000")
    monkeypatch.setenv(MAIN_DATA_ENV, "2000000")
    monkeypatch.setattr(pairwise_probe.os, "getsid", lambda _pid: pid)
    monkeypatch.setattr(pairwise_probe, "_proc_memory_bytes", lambda: {"rss": 100, "data": 200, "size": 300})
    monkeypatch.setattr(
        resource,
        "getrlimit",
        lambda limit: (4_000_000, 4_000_000) if limit == resource.RLIMIT_AS else (2_000_000, 2_000_000),
    )

    report = pairwise_probe._require_protected_launch()
    assert report["limits_verified"] is True
    assert report["rlimit_as_bytes"]["registered"] == 4_000_000
    assert report["rlimit_data_bytes"]["registered"] == 2_000_000

    monkeypatch.setenv(MAIN_DATA_ENV, "3000000")
    with pytest.raises(ValueError, match="RLIMIT_DATA"):
        pairwise_probe._require_protected_launch()


def test_cuda_compat_binds_logical_device_to_expected_physical_uuid():
    assert canonical_physical_gpu_uuid(f"GPU-{GPU_UUID_A.upper()}") == GPU_UUID_A
    assert canonical_physical_gpu_uuid(GPU_UUID_A.upper()) == GPU_UUID_A
    report = validate_cuda_uuid_mapping(
        device_name="cuda:1", expected_gpu_uuid=f"GPU-{GPU_UUID_A.upper()}",
        observed_gpu_uuid=GPU_UUID_A.upper(),
        visible_devices=f"GPU-{GPU_UUID_B.upper()},GPU-{GPU_UUID_A.upper()}", visible_device_count=2,
    )
    assert report["logical_index"] == 1
    assert report["visible_token"] == f"GPU-{GPU_UUID_A.upper()}"
    assert report["expected_gpu_uuid"] == f"GPU-{GPU_UUID_A.upper()}"
    assert report["observed_gpu_uuid"] == GPU_UUID_A.upper()
    assert report["expected_gpu_uuid_canonical"] == GPU_UUID_A
    assert report["observed_gpu_uuid_canonical"] == GPU_UUID_A
    assert report["visible_token_canonical"] == GPU_UUID_A
    assert report["verified"] is True

    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES UUID token"):
        validate_cuda_uuid_mapping(
            device_name="cuda:1", expected_gpu_uuid=GPU_UUID_A, observed_gpu_uuid=GPU_UUID_A,
            visible_devices=f"GPU-{GPU_UUID_A},GPU-{GPU_UUID_B}", visible_device_count=2,
        )
    with pytest.raises(ValueError, match="resolved to UUID"):
        validate_cuda_uuid_mapping(
            device_name="cuda:1", expected_gpu_uuid=GPU_UUID_A, observed_gpu_uuid=GPU_UUID_B,
            visible_devices=f"GPU-{GPU_UUID_B},GPU-{GPU_UUID_A}", visible_device_count=2,
        )


@pytest.mark.parametrize(
    "bad_uuid",
    [None, "", "unavailable", "GPU-short", "not-a-canonical-uuid", f"MIG-GPU-{GPU_UUID_A}/1/0"],
)
def test_cuda_uuid_mapping_rejects_missing_malformed_short_and_mig_ids(bad_uuid):
    with pytest.raises(ValueError):
        validate_cuda_uuid_mapping(
            device_name="cuda:0", expected_gpu_uuid=bad_uuid, observed_gpu_uuid=GPU_UUID_A,
            visible_devices=f"GPU-{GPU_UUID_A}", visible_device_count=1,
        )
    with pytest.raises(ValueError):
        validate_cuda_uuid_mapping(
            device_name="cuda:0", expected_gpu_uuid=GPU_UUID_A, observed_gpu_uuid=bad_uuid,
            visible_devices=f"GPU-{GPU_UUID_A}", visible_device_count=1,
        )


def test_cuda_visible_device_mig_token_cannot_impersonate_physical_gpu():
    with pytest.raises(ValueError, match="MIG UUID"):
        validate_cuda_uuid_mapping(
            device_name="cuda:0", expected_gpu_uuid=GPU_UUID_A, observed_gpu_uuid=GPU_UUID_A,
            visible_devices=f"MIG-GPU-{GPU_UUID_A}/1/0", visible_device_count=1,
        )


@pytest.mark.parametrize("visible_token", ["GPU-short", "12345678-1234-1234-1234-123456789ab"])
def test_cuda_visible_device_rejects_short_physical_uuid_tokens(visible_token):
    with pytest.raises(ValueError, match="invalid physical GPU UUID token"):
        validate_cuda_uuid_mapping(
            device_name="cuda:0", expected_gpu_uuid=GPU_UUID_A, observed_gpu_uuid=GPU_UUID_A,
            visible_devices=visible_token, visible_device_count=1,
        )


def test_cuda_visible_numeric_index_uses_observed_logical_device_identity():
    report = validate_cuda_uuid_mapping(
        device_name="cuda:0", expected_gpu_uuid=GPU_UUID_A, observed_gpu_uuid=f"GPU-{GPU_UUID_A}",
        visible_devices="0", visible_device_count=1,
    )
    assert report["visible_token"] == "0"
    assert report["visible_token_canonical"] is None
    assert report["observed_gpu_uuid_canonical"] == GPU_UUID_A


def test_full_validation_uuid_binding_accepts_prefix_variants_and_rejects_other_device():
    binding = validate_full_validation_variant_uuid(
        variant_uuid=f"GPU-{GPU_UUID_A.upper()}",
        current_uuid=GPU_UUID_A,
        recorded_canonical_uuid=GPU_UUID_A,
    )
    assert binding["measured_gpu_uuid"] == f"GPU-{GPU_UUID_A.upper()}"
    assert binding["current_gpu_uuid"] == GPU_UUID_A
    assert binding["measured_gpu_uuid_canonical"] == GPU_UUID_A
    assert binding["current_gpu_uuid_canonical"] == GPU_UUID_A

    with pytest.raises(ValueError, match="differs from the measured"):
        validate_full_validation_variant_uuid(
            variant_uuid=GPU_UUID_A, current_uuid=GPU_UUID_B,
            recorded_canonical_uuid=GPU_UUID_A,
        )
    with pytest.raises(ValueError, match="raw/canonical GPU UUID fields disagree"):
        validate_full_validation_variant_uuid(
            variant_uuid=f"GPU-{GPU_UUID_A}", current_uuid=GPU_UUID_A,
            recorded_canonical_uuid=GPU_UUID_B,
        )


def test_gpu_device_identity_preserves_torch_raw_uuid_and_canonicalizes_without_gpu(monkeypatch):
    properties = SimpleNamespace(
        name="Synthetic CUDA device", total_memory=8 * 1024**3, major=8, minor=0, uuid=GPU_UUID_A,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: properties)

    identity = pairwise_probe._gpu_device_identity(torch.device("cuda:3"))

    assert identity["visible_device_index"] == 3
    assert identity["uuid"] == GPU_UUID_A
    assert identity["uuid_canonical"] == GPU_UUID_A


def test_nvidia_smi_usage_matches_bare_torch_uuid_to_prefixed_physical_uuid(monkeypatch):
    current_pid = os.getpid()
    output = (
        f"{current_pid}, 128, GPU-{GPU_UUID_A}\n"
        f"{current_pid + 1}, 64, GPU-{GPU_UUID_B.upper()}\n"
        f"{current_pid + 2}, 32, MIG-GPU-{GPU_UUID_A}/1/0\n"
    )
    monkeypatch.setattr(
        pairwise_probe.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout=output, stderr=""),
    )

    usage = pairwise_probe._nvidia_smi_process_usage(GPU_UUID_A)

    assert usage["requested_gpu_uuid"] == GPU_UUID_A
    assert usage["requested_gpu_uuid_canonical"] == GPU_UUID_A
    assert usage["current_process_rows"] == [{
        "pid": current_pid,
        "used_memory_mib": 128,
        "gpu_uuid": f"GPU-{GPU_UUID_A}",
        "gpu_uuid_canonical": GPU_UUID_A,
    }]
    assert usage["all_process_rows_on_device"] == usage["current_process_rows"]


def test_cuda_compat_cli_requires_device_uuid_and_external_output_path():
    args = build_parser().parse_args([
        "cuda-compat", "--device", "cuda:0", "--expected-gpu-uuid", "GPU-abc",
        "--output-root", "/data1/SpecEmbedding/cuda-compat",
    ])
    assert args.phase == "cuda-compat"
    assert args.device == "cuda:0"
    assert args.expected_gpu_uuid == "GPU-abc"
    assert args.output_root == "/data1/SpecEmbedding/cuda-compat"
    assert CUDA_COMPAT_TIMEOUT_SECONDS == 120
    assert CUDA_COMPAT_MAX_TENSOR_BYTES == 32 * 1024 * 1024


def test_internal_deadline_interrupts_phase_and_restores_signal_state():
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    assert previous_timer == (0.0, 0.0)

    with pytest.raises(ProbeDeadlineExceeded, match="synthetic exceeded its 1-second"):
        _run_bounded_phase("synthetic", 1, lambda: time.sleep(5))

    assert signal.getsignal(signal.SIGALRM) is previous_handler
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    with pytest.raises(ValueError, match=f"between 1 and {MAX_PHASE_SECONDS}"):
        _run_bounded_phase("synthetic", 0, lambda: None)


def test_warm_replay_rng_matches_production_loader_worker_zero():
    seed = 42
    generator = torch.Generator(device="cpu").manual_seed(seed)
    loader = DataLoader(
        [], batch_size=1, num_workers=0, generator=generator,
    )
    iterator = iter(loader)
    loader_base_seed = iterator._base_seed
    del iterator

    worker_seed = loader_base_seed % (2**32)
    torch.manual_seed(loader_base_seed)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    expected = (random.random(), float(np.random.random()), float(torch.rand(())))

    replay_base_seed = _seed_as_loader_worker_zero(seed)
    observed = (random.random(), float(np.random.random()), float(torch.rand(())))
    assert replay_base_seed == loader_base_seed
    assert observed == expected


def test_optimizer_step_runs_loss_backward_clip_and_adamw_update():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    x = torch.tensor([[10.0]])
    target = torch.zeros_like(x)
    before = model.weight.detach().clone()
    sync_calls = []

    result = measured_optimizer_step(
        model,
        optimizer,
        lambda: ((model(x) - target).square().mean(), 128),
        synchronize=lambda: sync_calls.append("sync"),
    )

    assert not torch.equal(before, model.weight.detach())
    assert result["queries"] == 128
    assert result["clip_norm"] == 1.0
    assert result["gradient_norm_before_clip"] > 1.0
    assert result["seconds"] >= 0
    assert len(sync_calls) == 2
    assert int(optimizer.state[model.weight]["step"]) == 1


def test_shared_initialization_binds_pairwise_wrapper_to_plain_gine_keys():
    state = {
        "spec_encoder.embedding.weight": torch.tensor([1.0, 2.0]),
        "mol_encoder.weight": torch.tensor([3.0]),
        "logit_scale": torch.tensor(0.5),
    }
    paired = {
        "spec_encoder.base.embedding.weight": torch.tensor([1.0, 2.0]),
        "mol_encoder.weight": torch.tensor([3.0]),
        "logit_scale": torch.tensor(0.5),
        "spec_encoder.pair_mlp.weight": torch.tensor([9.0]),
    }

    report = validate_shared_initialization(state, paired)
    assert report["shared_tensor_count"] == 3
    assert report["bit_identical"] is True

    paired["mol_encoder.weight"] = torch.tensor([4.0])
    with pytest.raises(ValueError, match="shared initialization differs"):
        validate_shared_initialization(state, paired)


def test_bounded_validation_is_explicitly_not_full_acceptance():
    report = full_validation_inputs(
        queries=19_423,
        batch_size=128,
        max_tokens=100,
        top_k=256,
        exclusions=[7686, 7687, 7688, 8464, 8465, 8466],
        measured_queries=128,
    )
    assert report["expected_batches"] == 152
    assert report["full_pass_measured"] is False
    assert report["acceptance"] == "not_full_validation_acceptance"
    assert "complete fresh validation" in report["required_follow_up"]


def test_full_validation_requires_a_complete_step_screen_at_or_below_two_x():
    measurement = {
        "state": "complete_resource_smoke_not_formal_result",
        "promotion_eligible": False,
        "full_training_completed": False,
        "variants": {
            name: {"steps": [{"phase": "cold", "seconds": 1.4},
                             {"phase": "warm", "seconds": seconds}]}
            for name, seconds in (("a12_gine", 0.5), ("a34_pairwise", 1.0))
        },
        "step_cost_screen": {
            "warm_step_ratio_a34_over_a12": 2.0,
            "over_two_x": False,
        },
    }

    gate = validate_full_validation_cost_gate(measurement)

    assert gate["decision"] == "allowed_for_resource_only_full_validation"
    assert gate["warm_step_ratio_a34_over_a12"] == 2.0
    measurement["variants"]["a34_pairwise"]["steps"][1]["seconds"] = 1.01
    measurement["step_cost_screen"].update(
        warm_step_ratio_a34_over_a12=1.01 / 0.5,
        over_two_x=True,
    )
    with pytest.raises(ValueError, match="exceeds the 2x"):
        validate_full_validation_cost_gate(measurement)


def test_full_validation_settings_keep_a12_batches_workers_and_retrieval_cutoffs():
    inherited = {
        "mol_batch_size": 512,
        "spec_batch_size": 128,
        "num_workers": 4,
        "top_k": [1, 5, 10, 20],
    }
    runtime = {
        "retrieval_validation": inherited,
        "data": {"tokenizer": {"max_len": 100}},
    }

    assert full_validation_settings(
        runtime, {"retrieval_validation": inherited}, {"spec_batch_size": 128},
    ) == inherited

    changed_runtime = {"retrieval_validation": {**inherited, "num_workers": 2}}
    with pytest.raises(ValueError, match="changed the inherited"):
        full_validation_settings(runtime, changed_runtime, {"spec_batch_size": 128})
    with pytest.raises(ValueError, match="four-worker"):
        full_validation_settings(
            {**runtime, "retrieval_validation": {**inherited, "num_workers": 2}},
            {"retrieval_validation": {**inherited, "num_workers": 2}},
            {"spec_batch_size": 128},
        )


def test_full_validation_cli_requires_bounded_explicit_cuda_and_uuid():
    args = build_parser().parse_args([
        "full-validation", "--runtime-root", "/data1/SpecEmbedding/runtime/a34",
        "--device", "cuda:0", "--expected-gpu-uuid", "GPU-abc",
        "--output-root", "/data1/SpecEmbedding/validation-resource/a34",
        "--max-seconds", "1800",
    ])

    assert args.phase == "full-validation"
    assert args.device == "cuda:0"
    assert args.expected_gpu_uuid == "GPU-abc"
    assert args.max_seconds == 1800


def test_full_validation_rejects_uuid_before_loading_full_validation_inputs(monkeypatch, tmp_path):
    events = []
    preflight = {
        "device_name": "cuda:0",
        "device_index": 0,
        "expected_gpu_uuid": "GPU-expected",
        "output_root": tmp_path / "new-output",
        "measurement": {"variants": {}},
    }

    def build_preflight(**_kwargs):
        events.append("preflight")
        return preflight

    def reject_uuid(**_kwargs):
        events.append("uuid")
        raise ValueError("physical GPU UUID mismatch")

    monkeypatch.setattr(pairwise_probe, "_full_validation_preflight", build_preflight)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(pairwise_probe, "_gpu_device_identity", lambda _device: {"uuid": "GPU-observed"})
    monkeypatch.setattr(pairwise_probe, "validate_cuda_uuid_mapping", reject_uuid)

    with pytest.raises(ValueError, match="physical GPU UUID mismatch"):
        pairwise_probe._full_validation_probe_impl(
            runtime_root=tmp_path / "runtime", device_name="cuda:0",
            expected_gpu_uuid="GPU-expected", output_root=tmp_path / "new-output",
        )

    assert events == ["preflight", "uuid"]
    assert not preflight["output_root"].exists()


def test_full_validation_accepts_actual_audited_cache_loader_receipt(tmp_path):
    from SpecEmbedding.utils.fulltrain import sha256_file
    from SpecEmbedding.utils.molecule_graph_cache import (
        audit_graph_cache,
        build_graph_cache,
        graph_cache_provenance,
    )
    from SpecEmbedding.utils.retrieval_validation import load_validation_graph_cache

    index_path = tmp_path / "validation-index.synthetic"
    index_path.write_bytes(b"synthetic validation index")
    index = {
        "mol_smiles": ["CCO", "c1ccccc1"],
        "dataset_manifest_sha256": "a" * 64,
    }
    cache_directory = tmp_path / "validation-graph-cache"
    provenance = graph_cache_provenance(
        index["mol_smiles"],
        index_sha256=sha256_file(index_path),
        dataset_manifest_sha256=index["dataset_manifest_sha256"],
    )
    build_graph_cache(index["mol_smiles"], cache_directory, provenance, workers=1, chunk_size=1)
    audit_graph_cache(index["mol_smiles"], cache_directory, provenance, workers=1, chunk_size=1)

    graph_cache, receipt = load_validation_graph_cache(index_path, index, cache_directory)

    assert len(graph_cache) == 2
    assert receipt["directory"] == str(cache_directory.resolve())
    assert "path" not in receipt
    expected_cache_files = {
        "manifest.json": {"sha256": receipt["manifest_sha256"]},
        "audit.json": {"sha256": receipt["audit_sha256"]},
    }
    pairwise_probe._verify_validation_graph_cache_receipt(
        receipt,
        expected_directory=cache_directory.resolve(),
        expected_cache_files=expected_cache_files,
        expected_molecules=2,
    )

    mismatched_receipts = []
    wrong_directory = dict(receipt)
    wrong_directory["directory"] = str(tmp_path / "other-validation-graph-cache")
    mismatched_receipts.append(wrong_directory)

    wrong_manifest = dict(receipt)
    wrong_manifest["manifest_sha256"] = "0" * 64
    mismatched_receipts.append(wrong_manifest)

    wrong_audit = dict(receipt)
    wrong_audit["audit_sha256"] = "0" * 64
    mismatched_receipts.append(wrong_audit)

    wrong_molecule_count = {**receipt, "provenance": {**receipt["provenance"], "molecules": 3}}
    mismatched_receipts.append(wrong_molecule_count)

    path_only = dict(receipt)
    path_only.pop("directory")
    path_only["path"] = str(cache_directory.resolve())
    mismatched_receipts.append(path_only)

    for mismatched_receipt in mismatched_receipts:
        with pytest.raises(ValueError, match="differs from the prepared binding"):
            pairwise_probe._verify_validation_graph_cache_receipt(
                mismatched_receipt,
                expected_directory=cache_directory.resolve(),
                expected_cache_files=expected_cache_files,
                expected_molecules=2,
            )


def test_full_validation_variant_uses_strict_reload_and_discards_stub_metrics(monkeypatch, tmp_path):
    import sys
    import types

    class FakeModel:
        def __init__(self):
            self.loaded = None

        def load_state_dict(self, state, strict):
            self.loaded = (state, strict)
            return SimpleNamespace(missing_keys=[], unexpected_keys=[])

        def to(self, _device):
            return self

    model = FakeModel()
    factory = types.ModuleType("SpecEmbedding.utils.formal_alignment")
    factory.build_formal_alignment = lambda _config: model
    monkeypatch.setitem(sys.modules, "SpecEmbedding.utils.formal_alignment", factory)
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: {"stub_weight": 3})
    monkeypatch.setattr(pairwise_probe, "_sync", lambda _device: None)
    monkeypatch.setattr(pairwise_probe, "_proc_memory_bytes", lambda: {"rss": 10, "data": 20, "size": 30})
    monkeypatch.setattr(pairwise_probe, "_active_memory_guard_report", lambda: {"limits_verified": True})
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_args: 100)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_args: 200)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_args: 300)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_args: 400)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    calls = []

    def validator(loaded_model, device, epoch, stage):
        calls.append((loaded_model, device, epoch, stage))
        return {"queries": 19_423, "mrr": 0.42, "top1": 0.25}

    report = pairwise_probe._resource_full_validation_variant(
        name="a12_stub", model_config={"kind": "tiny"},
        checkpoint_path=tmp_path / "stub.pth",
        checkpoint_receipt={
            "path": str(tmp_path / "stub.pth"), "bytes": 1, "sha256": "a" * 64,
            "save_seconds": 0.1, "reload_seconds": 0.2,
            "promotion_eligible": False,
        },
        validator=validator, device="fake-cuda-device", expected_molecules=7,
    )

    assert model.loaded == ({"stub_weight": 3}, True)
    assert calls == [(model, "fake-cuda-device", 0, "resource_full_validation")]
    assert report["full_validation"]["queries_encoded"] == 19_423
    assert report["full_validation"]["molecules_encoded"] == 7
    assert report["full_validation"]["returned_retrieval_metrics_discarded"] is True
    assert report["full_validation"]["scores_and_ranks_persisted"] is False
    assert "mrr" not in str(report) and "top1" not in str(report)


def test_full_candidate_smiles_census_reports_string_scope_and_longest_tail():
    report = candidate_smiles_length_census(["CC", "C" * 50, "N" * 100, "O" * 100, "P" * 1_000])

    assert report["candidate_count"] == 5
    assert report["maximum_string_length"] == 1_000
    assert report["maximum_candidate_index"] == 4
    assert report["length_histogram"] == {
        "0-49": 1,
        "50-99": 1,
        "100-199": 2,
        "200-499": 0,
        "500-999": 0,
        "1000+": 1,
    }
    assert report["longest_tail"] == [
        {"candidate_index": 4, "string_length": 1_000},
        {"candidate_index": 2, "string_length": 100},
        {"candidate_index": 3, "string_length": 100},
        {"candidate_index": 1, "string_length": 50},
        {"candidate_index": 0, "string_length": 2},
    ]
    assert "string length only" in report["scope"]
    assert "not graph atom/edge counts" in report["scope"]


def test_production_context_passes_the_bound_full_validation_index(monkeypatch, tmp_path):
    import SpecEmbedding.data.datasets_align as datasets_align
    import SpecEmbedding.data.datasets_candidates as datasets_candidates
    import SpecEmbedding.data.tokenizer as tokenizer_module
    import SpecEmbedding.utils.candidate_training as candidate_training
    import SpecEmbedding.utils.graphormer_probe as graphormer_probe
    import SpecEmbedding.utils.massspecgym_v15 as massspecgym_v15
    import SpecEmbedding.utils.retrieval_validation as retrieval_validation
    from SpecEmbedding.utils.pairwise_resource_probe import FULL_TRAIN_QUERIES

    class CandidateIndex:
        metadata = {
            "query_target_rows": np.array([0, 1], dtype=np.int64),
            "target_smiles": ["CC", "CN"],
        }
        provenance = {"dataset_manifest_sha256": "manifest-sha"}

    class FakeDataset:
        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return FULL_TRAIN_QUERIES

    expected_validation_index = tmp_path / "validation-index.pt"
    observed = {}
    expected_counts = {"train": FULL_TRAIN_QUERIES, "val": 19_429, "test": 17_556}
    exclusions = [7686, 7687, 7688, 8464, 8465, 8466]
    candidate_settings = {"negative_count": 16, "graph_cache_size": 1}
    classified = {"train_data": {}, "train_keys": []}
    audit = {
        "dataset_manifest_sha256": "manifest-sha",
        "expected_epoch_counts": {"train": FULL_TRAIN_QUERIES, "val": 19_423},
    }

    def read_candidates(path, data_path, settings, counts, excluded):
        observed["candidate_settings"] = settings
        return CandidateIndex(), {"provenance": {"dataset_manifest_sha256": "manifest-sha"}}, {"sha256": "input-sha"}

    def prepare_validation(path, data_path, counts, excluded, tokenizer_config):
        observed["validation_index"] = path
        observed["validation_data_path"] = data_path
        return {"queries": 19_423, "sha256": "validation-sha"}

    def classify(data_path, counts, excluded, tokenizer):
        return classified, audit

    monkeypatch.setattr(candidate_training, "read_candidate_training_input", read_candidates)
    monkeypatch.setattr(graphormer_probe, "validate_complete_candidate_index",
                        lambda candidates, *, expected_queries: {"queries": expected_queries})
    monkeypatch.setattr(retrieval_validation, "prepared_validation_input", prepare_validation)
    monkeypatch.setattr(massspecgym_v15, "classified_full_spectra", classify)
    monkeypatch.setattr(tokenizer_module, "Tokenizer", lambda **kwargs: object())
    monkeypatch.setattr(datasets_align, "AlignGraphDataset", FakeDataset)
    monkeypatch.setattr(datasets_candidates, "CandidateAlignDataset", FakeDataset)

    context = _load_production_context(
        parent_runtime={
            "train": {"align": {"candidate_supervision": candidate_settings, "graph_cache_size": 1}},
            "data": {"tokenizer": {"max_len": 100}},
            "augmentation": {},
            "model": {"mol_encoder": {"graph_policy": "rdkit_sanitized"}},
        },
        selection={"data_path": str(tmp_path)},
        candidate_input=tmp_path / "candidate-input.json",
        validation_index=expected_validation_index,
        expected_counts=expected_counts,
        exclusions=exclusions,
    )

    assert observed["validation_index"] == expected_validation_index
    assert observed["validation_data_path"] == tmp_path
    assert context["validation_index_report"] == {"queries": 19_423, "sha256": "validation-sha"}
    assert len(context["candidate_dataset"]) == FULL_TRAIN_QUERIES
    assert context["target_smiles"] == ["CC", "CN"]


def test_probe_outputs_are_exclusive_and_do_not_overwrite(tmp_path):
    output = require_new_directory(tmp_path / "probe")
    report = output / "manifest.json"
    write_json_new(report, {"state": "prepared"})
    with pytest.raises(FileExistsError):
        write_json_new(report, {"state": "replaced"})
    with pytest.raises(FileExistsError):
        require_new_directory(output)
