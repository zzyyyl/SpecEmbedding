import copy
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from SpecEmbedding.trainer.trainer_align import TrainerAlign
from SpecEmbedding.utils.weight_averaging import (
    EpochWeightAverager,
    audit_weight_averaging,
    average_state_dicts,
    canonical_state_dict_sha256,
    parameter_names_sha256,
    preserve_process_state,
    replay_a23_initialization,
    state_tensor_sha256,
    validate_weight_averaging_settings,
)


class TinyAverageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.0, 2.0], dtype=torch.float32))
        self.frozen = nn.Parameter(torch.tensor([4.0], dtype=torch.float32), requires_grad=False)
        self.logit_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("fixed_float", torch.tensor([7.0], dtype=torch.float32))
        self.register_buffer("num_batches_tracked", torch.tensor(3, dtype=torch.int64))


def state_with(model, value):
    state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
    state["weight"] = torch.tensor([value, value + 2], dtype=torch.float32)
    state["logit_scale"] = torch.tensor(value, dtype=torch.float32)
    return state


def test_scalar_and_integer_state_are_hashed_and_averaged_without_view_failure():
    model = TinyAverageModel()
    first, second = state_with(model, 1), state_with(model, 3)
    averaged = average_state_dicts([first, second], dict(model.named_parameters()))

    assert averaged["logit_scale"].shape == torch.Size([])
    assert averaged["logit_scale"].item() == pytest.approx(2.0)
    assert torch.equal(averaged["num_batches_tracked"], model.num_batches_tracked)
    assert len(state_tensor_sha256(first)) == 64


def test_complete_formal_gine_model_state_hash_handles_real_scalar_state():
    from SpecEmbedding.config import config
    from SpecEmbedding.utils.formal_alignment import build_formal_alignment
    from train_align import _state_dict_sha256

    model_config = copy.deepcopy(config.model.to_dict())
    model_config["mol_encoder"]["graph_policy"] = "rdkit_sanitized"
    model = build_formal_alignment(model_config)
    assert model.logit_scale.shape == torch.Size([])
    assert len(state_tensor_sha256(model.state_dict())) == 64
    assert len(canonical_state_dict_sha256(model.state_dict())) == 64
    assert canonical_state_dict_sha256(model.state_dict()) == _state_dict_sha256(model.state_dict())
    random.seed(93)
    np.random.seed(93)
    torch.manual_seed(93)
    before = (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone())
    replay = replay_a23_initialization(model_config)
    after = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    assert replay["construction"] == ["GINEEncoder", "build_spectrum_encoder", "SpecMolAlignModel"]
    assert replay["parameter_names"] == [name for name, _ in model.named_parameters()]
    assert replay["parameter_names_sha256"] == parameter_names_sha256(replay["parameter_names"])
    assert before[0] == after[0]
    assert np.array_equal(before[1][1], after[1][1])
    assert torch.equal(before[2], after[2])


def test_cpu_replay_does_not_touch_cuda_rng_api(monkeypatch):
    from SpecEmbedding.config import config

    model_config = copy.deepcopy(config.model.to_dict())
    model_config["mol_encoder"]["graph_policy"] = "rdkit_sanitized"

    def forbidden(*_args, **_kwargs):
        raise AssertionError("CPU initialization replay touched a CUDA API")

    # Replacing the methods themselves catches C-extension callables as well as
    # Python wrappers without changing the CPU model construction path.
    for name in ("is_available", "is_initialized", "get_rng_state", "set_rng_state",
                 "get_rng_state_all", "set_rng_state_all", "manual_seed", "manual_seed_all"):
        monkeypatch.setattr(torch.cuda, name, forbidden)

    replay = replay_a23_initialization(model_config)
    assert replay["construction"] == ["GINEEncoder", "build_spectrum_encoder", "SpecMolAlignModel"]
    assert len(replay["state_tensor_sha256"]) == 64


def test_cpu_preserve_process_state_does_not_query_cuda_rng(monkeypatch):
    model = TinyAverageModel().eval()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("CPU process-state preservation touched a CUDA API")

    for name in ("is_available", "is_initialized", "get_rng_state", "set_rng_state",
                 "get_rng_state_all", "set_rng_state_all"):
        monkeypatch.setattr(torch.cuda, name, forbidden)

    with preserve_process_state(model):
        pass


def test_changed_nonfloating_state_fails_closed():
    model = TinyAverageModel()
    first, changed = state_with(model, 1), state_with(model, 2)
    changed["num_batches_tracked"] = torch.tensor(4, dtype=torch.int64)
    with pytest.raises(ValueError, match="num_batches_tracked"):
        average_state_dicts([first, changed], dict(model.named_parameters()))


def test_floating_average_accumulates_in_float64_before_casting():
    model = TinyAverageModel()
    states = [state_with(model, value) for value in (1e8, 1.0, -1e8)]
    averaged = average_state_dicts(states, dict(model.named_parameters()))
    assert averaged["logit_scale"].item() == pytest.approx(1.0 / 3.0, rel=1e-6)


def _capture_epochs(root, count=6):
    model = TinyAverageModel()
    manager = EpochWeightAverager(model, root, "stage2")
    for epoch in range(1, count + 1):
        with torch.no_grad():
            model.weight.fill_(float(epoch))
            model.logit_scale.fill_(float(epoch))
        manager.capture(epoch)
    return root / "weight_averaging" / "stage2"


def test_audit_recomputes_every_window_and_rejects_orphans(tmp_path):
    root = _capture_epochs(tmp_path, 6)
    report = audit_weight_averaging(root, expected_epochs=6,
                                    expected_parameter_names=["weight", "frozen", "logit_scale"])
    assert report["epochs"] == 6
    assert report["records"][-1]["source_epochs"] == [2, 3, 4, 5, 6]
    assert report["accumulation_dtype"] == "float64"
    assert report["parameter_names"] == ["weight", "frozen", "logit_scale"]

    (root / "orphan.pth").write_bytes(b"orphan")
    with pytest.raises(ValueError, match="Orphan or extra"):
        audit_weight_averaging(root, expected_epochs=6)


def test_audit_binds_actual_source_sha_list_and_accumulation_dtype(tmp_path):
    import hashlib
    import json

    root = _capture_epochs(tmp_path, 1)
    receipt_path = root / "epoch001.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["source_student_state_sha256"] = ["f" * 64]
    receipt["accumulation_dtype"] = "float32"
    unsigned = dict(receipt)
    unsigned.pop("receipt_sha256")
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    receipt_path.write_text(json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported accumulation dtype|Raw source binding"):
        audit_weight_averaging(root, expected_epochs=1,
                               expected_parameter_names=["weight", "frozen", "logit_scale"])


def test_audit_rejects_parameter_names_that_do_not_match_formal_model(tmp_path):
    root = _capture_epochs(tmp_path, 1)
    with pytest.raises(ValueError, match="Parameter-name binding"):
        audit_weight_averaging(root, expected_epochs=1,
                               expected_parameter_names=["weight", "frozen"])


def test_audit_rejects_wrong_payload_kind_stage_or_epoch(tmp_path):
    root = _capture_epochs(tmp_path, 1)
    path = root / "student_epoch001.pth"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["kind"] = "mean"
    torch.save(payload, path)
    with pytest.raises(ValueError):
        audit_weight_averaging(root, expected_epochs=1)


def test_preserve_process_state_rejects_global_rng_and_restores_flags():
    model = TinyAverageModel().eval()
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    before = (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone())
    with pytest.raises(RuntimeError, match="global RNG"):
        with preserve_process_state(model):
            model.train()
            random.random()
            np.random.random()
            torch.rand(3)
    after = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    assert not model.training
    assert before[0] == after[0]
    assert np.array_equal(before[1][1], after[1][1])
    assert torch.equal(before[2], after[2])


def _make_trainer(tmp_path, enabled):
    values = torch.arange(8, dtype=torch.float32)
    dataset = TensorDataset(values, values.mul(0.25))
    train_generator = torch.Generator().manual_seed(101)
    val_generator = train_generator
    train_loader = DataLoader(dataset, batch_size=2, shuffle=True, generator=train_generator)
    val_loader = DataLoader(dataset, batch_size=2, shuffle=True, generator=val_generator)
    model = TinyAverageModel()
    trainer = TrainerAlign(
        model, train_loader, val_loader, torch.device("cpu"), save_dir=tmp_path / ("enabled" if enabled else "disabled"),
        weight_averaging={"enabled": enabled, "stage": "stage2", "window_size": 5},
    )
    trainer.trajectory = []
    trainer.optimizer_trace = []
    trainer.scheduler_trace = []
    trainer.train_order = []
    trainer.val_order = []
    trainer.global_rng_trace = []
    trainer.train_global_rng_trace = []
    trainer.loader_rng_trace = []

    def train_epoch(optimizer, epoch, _stage):
        epoch_order = []
        total_loss = torch.zeros((), dtype=torch.float32)
        for batch_values, batch_targets in trainer.train_loader:
            epoch_order.extend(batch_values.tolist())
            optimizer.zero_grad(set_to_none=True)
            dropped = torch.nn.functional.dropout(batch_values, p=0.25, training=True)
            noise = torch.rand((), dtype=torch.float32)
            prediction = trainer.model.weight[0] * dropped.mean() + trainer.model.logit_scale * 0.01
            loss = (prediction - batch_targets.mean()).square() + noise * 0.001
            loss.backward()
            optimizer.step()
            total_loss = total_loss + loss.detach()
        trainer.train_order.append(epoch_order)
        trainer.trajectory.append(copy.deepcopy(trainer.model.state_dict()))
        trainer.optimizer_trace.append(copy.deepcopy(optimizer.state_dict()))
        trainer.train_global_rng_trace.append((random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()))
        return float(total_loss / len(trainer.train_loader))

    def validate(_epoch, _stage):
        epoch_order = []
        total = 0.0
        for batch_values, batch_targets in trainer.val_loader:
            epoch_order.extend(batch_values.tolist())
            total += float((trainer.model.weight[0].detach() * batch_values.mean() - batch_targets.mean()).square())
        trainer.val_order.append(epoch_order)
        return total / len(trainer.val_loader)

    def retrieve(model, _device, _epoch, _stage):
        trainer.global_rng_trace.append((random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()))
        trainer.loader_rng_trace.append(trainer.train_loader.generator.get_state().clone())
        value = float(model.weight[0].detach()) / 10.0
        return {"queries": 8, "positive_queries": 8, "coverage": 1.0,
                "top1": value, "top5": value, "top10": value, "top20": value, "mrr": value}

    trainer.train_epoch = train_epoch
    trainer.validate = validate
    trainer.retrieval_validator = retrieve
    return trainer


def _rng_equal(left, right):
    return (left[0] == right[0] and np.array_equal(left[1][1], right[1][1])
            and left[1][0] == right[1][0] and left[1][2:] == right[1][2:]
            and torch.equal(left[2], right[2]))


def _state_dict_equal(left, right):
    return (list(left) == list(right)
            and all(torch.equal(left[name], right[name]) for name in left))


def _run_trajectory(tmp_path, enabled):
    random.seed(711)
    np.random.seed(711)
    torch.manual_seed(711)
    trainer = _make_trainer(tmp_path.parent, enabled)
    optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=0.01, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    original_scheduler_step = scheduler.step

    def scheduler_step():
        original_scheduler_step()
        snapshot = copy.deepcopy(scheduler.state_dict())
        snapshot.pop("step", None)
        trainer.scheduler_trace.append(snapshot)

    scheduler.step = scheduler_step
    initial_rng = (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone())
    trainer.fit(3, optimizer, scheduler=scheduler, stage_name="stage2", patience=99)
    final_rng = (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone())
    return trainer, optimizer, scheduler, initial_rng, final_rng


def test_enabled_and_disabled_students_share_optimizer_trajectory_and_original_loader_rng(tmp_path):
    enabled, enabled_optimizer, enabled_scheduler, enabled_initial, enabled_final = _run_trajectory(tmp_path / "enabled", True)
    disabled, disabled_optimizer, disabled_scheduler, disabled_initial, disabled_final = _run_trajectory(tmp_path / "disabled", False)

    assert _rng_equal(enabled_initial, disabled_initial)
    assert _rng_equal(enabled_final, disabled_final)
    assert enabled.train_order == disabled.train_order
    assert enabled.val_order == disabled.val_order
    assert len(enabled.trajectory) == len(disabled.trajectory) == 3
    for left, right in zip(enabled.trajectory, disabled.trajectory, strict=True):
        assert _state_dict_equal(left, right)
    for left, right in zip(enabled.optimizer_trace, disabled.optimizer_trace, strict=True):
        assert left["param_groups"] == right["param_groups"]
        assert left["state"].keys() == right["state"].keys()
        for parameter_id in left["state"]:
            for name in left["state"][parameter_id]:
                assert torch.equal(left["state"][parameter_id][name], right["state"][parameter_id][name])
    assert enabled.scheduler_trace == disabled.scheduler_trace
    assert len(enabled.global_rng_trace) == len(disabled.global_rng_trace) == 3
    assert all(_rng_equal(left, right) for left, right in zip(enabled.global_rng_trace, disabled.global_rng_trace, strict=True))
    assert all(torch.equal(left, right) for left, right in zip(enabled.loader_rng_trace, disabled.loader_rng_trace, strict=True))
    assert enabled_optimizer.state_dict()["param_groups"] == disabled_optimizer.state_dict()["param_groups"]
    enabled_scheduler_state = enabled_scheduler.state_dict()
    disabled_scheduler_state = disabled_scheduler.state_dict()
    enabled_scheduler_state.pop("step", None)
    disabled_scheduler_state.pop("step", None)
    assert enabled_scheduler_state == disabled_scheduler_state
    assert (tmp_path / "enabled" / "weight_averaging" / "stage2").is_dir()
    assert not (tmp_path / "disabled" / "weight_averaging").exists()


def test_enabled_validation_global_random_consumption_is_rejected(tmp_path):
    trainer = _make_trainer(tmp_path, True)
    random.seed(812)
    np.random.seed(812)
    torch.manual_seed(812)
    before = (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone())

    def validate(_epoch, _stage):
        random.random()
        np.random.random()
        torch.rand(3)
        list(trainer.val_loader)
        return float(trainer.model.weight[0].detach())

    trainer.validate = validate
    with pytest.raises(RuntimeError, match="global RNG"):
        trainer.fit(1, torch.optim.SGD(trainer.model.parameters(), lr=0.1), stage_name="stage2", patience=99)
    after = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    assert before[0] == after[0]
    assert np.array_equal(before[1][1], after[1][1])
    assert _rng_equal(trainer.train_global_rng_trace[0], after)


def test_shared_dataloader_generator_preserves_original_loader_contract(tmp_path):
    dataset = TensorDataset(torch.arange(4))
    generator = torch.Generator().manual_seed(3)
    train_loader = DataLoader(dataset, batch_size=2, shuffle=True, generator=generator)
    val_loader = DataLoader(dataset, batch_size=2, shuffle=True, generator=generator)
    TrainerAlign(TinyAverageModel(), train_loader, val_loader, torch.device("cpu"), save_dir=tmp_path)


def test_invalid_configuration_is_rejected():
    assert validate_weight_averaging_settings(None)["enabled"] is False
    with pytest.raises(ValueError, match="window_size=5"):
        validate_weight_averaging_settings({"enabled": True, "stage": "stage2", "window_size": 4})
    with pytest.raises(ValueError, match="bound to stage2"):
        validate_weight_averaging_settings({"enabled": True, "stage": "stage1", "window_size": 5})
