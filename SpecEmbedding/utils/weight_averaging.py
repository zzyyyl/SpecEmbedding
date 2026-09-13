"""Fixed five-epoch parameter averaging and its fail-closed audit protocol."""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

POLICY_NAME = "fixed_rolling_parameter_average_v1"
SCHEMA_VERSION = 1
WINDOW_SIZE = 5
STAGE_NAME = "stage2"
ACCUMULATION_DTYPE = "float64"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cpu_tensor_bytes(value: torch.Tensor) -> bytes:
    if value.layout != torch.strided:
        raise ValueError("Weight averaging requires dense strided tensors")
    tensor = value.detach().to(device="cpu").contiguous()
    # reshape(-1) is required for scalar tensors such as logit_scale.
    return tensor.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")


def _tensor_bitwise_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (left.dtype == right.dtype and tuple(left.shape) == tuple(right.shape)
            and _cpu_tensor_bytes(left) == _cpu_tensor_bytes(right))


def state_tensor_sha256(state_dict: Mapping[str, Any]) -> str:
    """Hash state names, types, dtypes, shapes and raw CPU bytes."""

    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name]
        digest.update(name.encode("utf-8") + b"\0")
        if isinstance(value, torch.Tensor):
            digest.update(str(value.dtype).encode("ascii") + b"\0")
            digest.update(repr(tuple(value.shape)).encode("ascii") + b"\0")
            digest.update(_cpu_tensor_bytes(value))
        else:
            digest.update(type(value).__qualname__.encode("utf-8") + b"\0")
            digest.update(repr(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def parameter_names_sha256(names: Sequence[str]) -> str:
    ordered = tuple(names)
    if any(not isinstance(name, str) for name in ordered) or len(set(ordered)) != len(ordered):
        raise ValueError("Model parameter names must be unique strings")
    return hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()


def replay_a23_initialization(model_config: Mapping[str, Any], *, seed: int = 42) -> dict[str, Any]:
    """Rebuild the fresh A23 GINE model in the train_align construction order.

    This is deliberately CPU-only and does not load data or checkpoints.  It
    returns the two independent state digests and the complete parameter-name
    binding needed by the formal audit.  Construction is isolated from the
    caller's Python, NumPy, torch, and initialized CUDA RNG streams.
    """

    if seed != 42:
        raise ValueError("A23 initialization replay is fixed to seed 42")
    if not isinstance(model_config, Mapping):
        raise ValueError("A23 initialization replay requires a model mapping")
    allowed = {"type", "spec_encoder", "mol_encoder", "align"}
    if set(model_config) - allowed or model_config.get("type", "gine") != "gine":
        raise ValueError("A23 initialization replay requires the original GINE model configuration")
    mol_config = model_config.get("mol_encoder")
    spec_config = model_config.get("spec_encoder")
    align_config = model_config.get("align")
    if not isinstance(mol_config, Mapping) or not isinstance(spec_config, Mapping) or not isinstance(align_config, Mapping):
        raise ValueError("A23 initialization replay requires complete model configuration mappings")
    if mol_config.get("graph_policy") != "rdkit_sanitized":
        raise ValueError("A23 initialization replay requires rdkit_sanitized GINE graphs")

    python_state, numpy_state = random.getstate(), np.random.get_state()
    # ``torch.manual_seed`` also seeds every available CUDA device.  The replay
    # constructs a CPU model, so seed only the CPU default generator and leave
    # all CUDA contexts completely untouched.
    cpu_generator = torch.random.default_generator
    torch_state = cpu_generator.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        cpu_generator.manual_seed(seed)
        # Keep the train_align order explicit: molecule tower first, spectrum
        # tower second, then the cross-modal alignment wrapper.
        from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
        from SpecEmbedding.models_precursor_delta import build_spectrum_encoder

        molecule = {key: deepcopy(value) for key, value in mol_config.items() if key != "graph_policy"}
        mol_encoder = GINEEncoder(**molecule)
        spec_encoder = build_spectrum_encoder(deepcopy(dict(spec_config)))
        model = SpecMolAlignModel(
            spec_encoder=spec_encoder,
            mol_encoder=mol_encoder,
            spec_dim=spec_config["dim_target"],
            hidden_dim=align_config["final_dim"],
            final_dim=align_config["final_dim"],
            dropout_rate=align_config["dropout_rate"],
            tau=align_config["tau"],
        )
        names = [name for name, _ in model.named_parameters()]
        state = model.state_dict()
        return {
            "seed": seed,
            "state_dict_sha256": canonical_state_dict_sha256(state),
            "state_tensor_sha256": state_tensor_sha256(state),
            "parameter_names": names,
            "parameter_names_sha256": parameter_names_sha256(names),
            "construction": ["GINEEncoder", "build_spectrum_encoder", "SpecMolAlignModel"],
            "model_config": deepcopy(dict(model_config)),
        }
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        cpu_generator.set_state(torch_state)


def canonical_state_dict_sha256(state_dict: Mapping[str, Any]) -> str:
    """Preserve the historical initialization-receipt digest algorithm."""

    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Model state entry is not a tensor: {name}")
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(_cpu_tensor_bytes(tensor))
    return digest.hexdigest()


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, Any]:
    return {name: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else deepcopy(value)
            for name, value in model.state_dict().items()}


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor) and _tensor_bitwise_equal(left, right)
    return type(left) is type(right) and left == right


def _state_signature(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    result = {}
    for name, value in state_dict.items():
        result[name] = ({"kind": "tensor", "dtype": str(value.dtype), "shape": list(value.shape),
                         "layout": str(value.layout)} if isinstance(value, torch.Tensor)
                        else {"kind": type(value).__qualname__})
    return result


def _validate_state_compatibility(states: Sequence[Mapping[str, Any]], parameter_names: frozenset[str]) -> tuple[str, ...]:
    if not states:
        raise ValueError("Weight averaging requires at least one student state")
    keys = tuple(states[0])
    if len(set(keys)) != len(keys) or not parameter_names.issubset(keys):
        raise ValueError("Student state schema does not contain every model parameter")
    for index, state in enumerate(states[1:], 1):
        if tuple(state) != keys:
            raise ValueError(f"Student state key order/schema changed at window position {index}")
    for name in keys:
        first = states[0][name]
        for index, state in enumerate(states[1:], 1):
            value = state[name]
            if isinstance(first, torch.Tensor) != isinstance(value, torch.Tensor):
                raise ValueError(f"State value kind changed for {name} at window position {index}")
            if isinstance(first, torch.Tensor) and (first.layout != torch.strided or value.layout != torch.strided
                                                     or first.dtype != value.dtype
                                                     or tuple(first.shape) != tuple(value.shape)):
                raise ValueError(f"State dtype/shape/layout changed for {name} at window position {index}")
            if not isinstance(first, torch.Tensor) and type(first) is not type(value):
                raise ValueError(f"State value type changed for {name} at window position {index}")
    return keys


def average_state_dicts(states: Sequence[Mapping[str, Any]], parameter_names: Sequence[str] | set[str] | frozenset[str]) -> dict[str, Any]:
    """Average floating parameters in float64; require all other state to match bitwise."""

    parameters = frozenset(parameter_names)
    keys = _validate_state_compatibility(states, parameters)
    result: dict[str, Any] = {}
    for name in keys:
        first = states[0][name]
        if name in parameters and isinstance(first, torch.Tensor) and first.is_floating_point():
            accumulator = torch.zeros(first.shape, dtype=torch.float64)
            for state in states:
                value = state[name]
                if not torch.isfinite(value.detach()).all().item():
                    raise ValueError(f"Non-finite floating parameter cannot be averaged: {name}")
                accumulator.add_(value.detach().cpu().to(dtype=torch.float64))
            result[name] = (accumulator / len(states)).to(dtype=first.dtype)
        else:
            for index, state in enumerate(states[1:], 1):
                if not _same_value(first, state[name]):
                    kind = "parameter" if name in parameters else "buffer/state"
                    raise ValueError(f"{kind} changed but cannot be averaged: {name} at window position {index}")
            result[name] = first.detach().cpu().clone() if isinstance(first, torch.Tensor) else deepcopy(first)
    return result


def validate_weight_averaging_settings(settings: Mapping[str, Any] | None) -> dict[str, Any]:
    if settings is None:
        return {"enabled": False, "stage": STAGE_NAME, "window_size": WINDOW_SIZE}
    values = dict(settings)
    if type(values.get("enabled", False)) is not bool:
        raise ValueError("weight_averaging.enabled must be boolean")
    if values.get("stage", STAGE_NAME) != STAGE_NAME:
        raise ValueError("A23 weight averaging is bound to stage2")
    if type(values.get("window_size", WINDOW_SIZE)) is not int or values.get("window_size", WINDOW_SIZE) != WINDOW_SIZE:
        raise ValueError("A23 weight averaging requires fixed window_size=5")
    if set(values) - {"enabled", "stage", "window_size"}:
        raise ValueError("Unknown weight_averaging configuration fields")
    return {"enabled": values.get("enabled", False), "stage": STAGE_NAME, "window_size": WINDOW_SIZE}


def _model_cuda_devices(model: torch.nn.Module) -> tuple[torch.device, ...]:
    """Return only CUDA devices occupied by registered model state."""

    devices: dict[int | None, torch.device] = {}
    for tensor in model.parameters():
        if tensor.device.type == "cuda":
            devices[tensor.device.index] = tensor.device
    for tensor in model.buffers():
        if tensor.device.type == "cuda":
            devices[tensor.device.index] = tensor.device
    return tuple(sorted(devices.values(), key=lambda device: -1 if device.index is None else device.index))


@contextmanager
def preserve_process_state(model: torch.nn.Module) -> Iterator[None]:
    """Reject global RNG use and restore flags; DataLoader generators are not rewound.

    The fixed-window validation path may use its own generators, but it must not
    silently consume and then rewind Python/NumPy/torch global streams.  Doing
    that would make the next training epoch diverge from the ordinary student
    trajectory.  We still restore the snapshots in ``finally`` so a rejected
    validation cannot leave process state half-mutated.
    """

    flags = [(module, bool(module.training)) for module in model.modules()]
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    # Do not call get_rng_state_all(): it touches every visible device.  A
    # formal model is single-device, and only the device carrying its state is
    # part of this process-state contract.
    cuda_states = tuple((device, torch.cuda.get_rng_state(device))
                        for device in _model_cuda_devices(model))
    caught = None
    try:
        yield
    except BaseException as error:
        caught = error
        raise
    finally:
        python_changed = random.getstate() != python_state
        numpy_after = np.random.get_state()
        numpy_changed = (numpy_after[0] != numpy_state[0] or not np.array_equal(numpy_after[1], numpy_state[1])
                         or numpy_after[2:] != numpy_state[2:])
        torch_changed = not torch.equal(torch.random.get_rng_state(), torch_state)
        cuda_changed = any(
            not torch.equal(torch.cuda.get_rng_state(device), before)
            for device, before in cuda_states
        )
        for module, flag in flags:
            module.training = flag
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        for device, state in cuda_states:
            torch.cuda.set_rng_state(state, device)
        if caught is None and (python_changed or numpy_changed or torch_changed or cuda_changed):
            raise RuntimeError("Weight-averaged validation consumed a global RNG; use an isolated generator")


def _write_payload(path: Path, payload: Mapping[str, Any]) -> str:
    with path.open("xb") as handle:
        torch.save(dict(payload), handle)
        handle.flush()
        os.fsync(handle.fileno())
    return _sha256_file(path)


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return _sha256_file(path)


@dataclass(frozen=True)
class AveragedEpoch:
    epoch: int
    state_dict: dict[str, Any]
    record: dict[str, Any]


class EpochWeightAverager:
    def __init__(self, model: torch.nn.Module, save_dir: str | Path, stage_name: str, window_size: int = WINDOW_SIZE):
        if stage_name != STAGE_NAME or type(window_size) is not int or window_size != WINDOW_SIZE:
            raise ValueError("A23 weight averaging is only available for stage2 with window_size=5")
        self.model, self.stage_name, self.window_size = model, stage_name, window_size
        self.root = Path(save_dir).expanduser().resolve() / "weight_averaging" / stage_name
        self.root.mkdir(parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            raise FileExistsError(f"Weight-averaging directory is not empty: {self.root}")
        self.parameter_names = tuple(name for name, _ in model.named_parameters())
        self._states: deque[dict[str, Any]] = deque(maxlen=window_size)
        self._sources: deque[dict[str, Any]] = deque(maxlen=window_size)
        self.records: list[dict[str, Any]] = []

    def capture(self, epoch: int) -> AveragedEpoch:
        if type(epoch) is not int or epoch != len(self.records) + 1:
            raise ValueError("Weight-averaging epochs must be contiguous positive integers")
        state = _cpu_state_dict(self.model)
        student_state_sha = state_tensor_sha256(state)
        student_path = self.root / f"student_epoch{epoch:03d}.pth"
        student_file_sha = _write_payload(student_path, {
            "schema_version": SCHEMA_VERSION, "policy": POLICY_NAME, "kind": "student", "stage": self.stage_name,
            "epoch": epoch, "state_tensor_sha256": student_state_sha, "state_signature": _state_signature(state),
            "state_dict": state,
        })
        source = {"epoch": epoch, "state_tensor_sha256": student_state_sha, "artifact": student_path.name,
                  "artifact_sha256": student_file_sha}
        self._states.append(state)
        self._sources.append(source)
        averaged = average_state_dicts(tuple(self._states), self.parameter_names)
        mean_state_sha = state_tensor_sha256(averaged)
        mean_path = self.root / f"mean_epoch{epoch:03d}.pth"
        mean_file_sha = _write_payload(mean_path, {
            "schema_version": SCHEMA_VERSION, "policy": POLICY_NAME, "kind": "mean", "stage": self.stage_name,
            "epoch": epoch, "window_size": self.window_size,
            "source_epochs": [item["epoch"] for item in self._sources],
            "source_student_state_sha256": [item["state_tensor_sha256"] for item in self._sources],
            "source_student_artifact_sha256": [item["artifact_sha256"] for item in self._sources],
            "parameter_names": list(self.parameter_names), "accumulation_dtype": ACCUMULATION_DTYPE,
            "state_tensor_sha256": mean_state_sha,
            "state_signature": _state_signature(averaged), "state_dict": averaged,
        })
        record = {
            "schema_version": SCHEMA_VERSION, "policy": POLICY_NAME, "stage": self.stage_name, "epoch": epoch,
            "window_size": self.window_size, "source_epochs": [item["epoch"] for item in self._sources],
            "source_student_state_sha256": [item["state_tensor_sha256"] for item in self._sources],
            "source_student_artifact_sha256": [item["artifact_sha256"] for item in self._sources],
            "student_artifact": student_path.name, "student_artifact_sha256": student_file_sha,
            "student_state_tensor_sha256": student_state_sha, "mean_artifact": mean_path.name,
            "mean_artifact_sha256": mean_file_sha, "mean_state_tensor_sha256": mean_state_sha,
            "parameter_names": list(self.parameter_names), "accumulation_dtype": ACCUMULATION_DTYPE,
        }
        record["receipt_sha256"] = hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        _write_json(self.root / f"epoch{epoch:03d}.json", record)
        self.records.append(record)
        return AveragedEpoch(epoch, averaged, record)

    def summary(self) -> dict[str, Any]:
        return {"enabled": True, "policy": POLICY_NAME, "schema_version": SCHEMA_VERSION, "stage": self.stage_name,
                "window_size": self.window_size, "root": str(self.root), "parameter_count": len(self.parameter_names),
                "parameter_names_sha256": parameter_names_sha256(self.parameter_names),
                "parameter_names": list(self.parameter_names), "accumulation_dtype": ACCUMULATION_DTYPE,
                "epochs": deepcopy(self.records)}


def _payload_keys(kind: str) -> set[str]:
    common = {"schema_version", "policy", "kind", "stage", "epoch", "state_tensor_sha256", "state_signature", "state_dict"}
    return common if kind == "student" else common | {"window_size", "source_epochs", "source_student_state_sha256",
                                                       "source_student_artifact_sha256", "parameter_names",
                                                       "accumulation_dtype"}


def audit_weight_averaging(root: str | Path, expected_epochs: int | None = None,
                           expected_parameter_names: Sequence[str] | None = None) -> dict[str, Any]:
    """Recompute every mean and reject orphan, malformed, or extra artifacts."""

    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    receipts = sorted(root.glob("epoch[0-9][0-9][0-9].json"))
    all_entries = {item.name for item in root.iterdir()}
    if expected_epochs is not None and len(receipts) != expected_epochs:
        raise ValueError(f"Expected {expected_epochs} weight-averaging receipts, found {len(receipts)}")
    states: deque[dict[str, Any]] = deque(maxlen=WINDOW_SIZE)
    sources: deque[dict[str, Any]] = deque(maxlen=WINDOW_SIZE)
    parameter_names = None if expected_parameter_names is None else tuple(expected_parameter_names)
    if parameter_names is not None:
        parameter_names_sha256(parameter_names)
    expected_files: set[str] = set()
    output_records = []
    for position, receipt_path in enumerate(receipts, 1):
        record = json.loads(receipt_path.read_text(encoding="utf-8"))
        expected_keys = {"schema_version", "policy", "stage", "epoch", "window_size", "source_epochs",
                         "source_student_state_sha256", "source_student_artifact_sha256", "student_artifact",
                         "student_artifact_sha256", "student_state_tensor_sha256", "mean_artifact",
                         "mean_artifact_sha256", "mean_state_tensor_sha256", "parameter_names", "receipt_sha256"}
        expected_keys.add("accumulation_dtype")
        if set(record) != expected_keys or record.get("schema_version") != SCHEMA_VERSION or record.get("policy") != POLICY_NAME:
            raise ValueError(f"Invalid weight-averaging receipt schema: {receipt_path}")
        if record["stage"] != STAGE_NAME or record["epoch"] != position or record["window_size"] != WINDOW_SIZE:
            raise ValueError(f"Invalid weight-averaging stage/epoch/window: {receipt_path}")
        without_hash = dict(record)
        receipt_hash = without_hash.pop("receipt_sha256")
        expected_hash = hashlib.sha256(json.dumps(without_hash, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        if receipt_hash != expected_hash:
            raise ValueError(f"Receipt hash mismatch: {receipt_path}")
        expected_count = min(position, WINDOW_SIZE)
        if (record["source_epochs"] != list(range(position - expected_count + 1, position + 1))
                or len(record["source_student_state_sha256"]) != expected_count
                or len(record["source_student_artifact_sha256"]) != expected_count):
            raise ValueError(f"Invalid raw source window: {receipt_path}")
        student_name, mean_name = record["student_artifact"], record["mean_artifact"]
        expected_files.update((receipt_path.name, student_name, mean_name))
        if Path(student_name).name != student_name or Path(mean_name).name != mean_name:
            raise ValueError(f"Artifact escapes weight-averaging root: {receipt_path}")
        student_path, mean_path = root / student_name, root / mean_name
        if not student_path.is_file() or not mean_path.is_file():
            raise ValueError(f"Missing raw/mean artifact: {receipt_path}")
        if _sha256_file(student_path) != record["student_artifact_sha256"] or _sha256_file(mean_path) != record["mean_artifact_sha256"]:
            raise ValueError(f"Artifact fingerprint mismatch: {receipt_path}")
        student = torch.load(student_path, map_location="cpu", weights_only=False)
        mean = torch.load(mean_path, map_location="cpu", weights_only=False)
        for payload, kind, path in ((student, "student", student_path), (mean, "mean", mean_path)):
            if set(payload) != _payload_keys(kind) or payload["schema_version"] != SCHEMA_VERSION or payload["policy"] != POLICY_NAME:
                raise ValueError(f"Invalid {kind} payload schema: {path}")
            if payload["kind"] != kind or payload["stage"] != STAGE_NAME or payload["epoch"] != position:
                raise ValueError(f"Invalid {kind} payload binding: {path}")
            if payload["state_tensor_sha256"] != state_tensor_sha256(payload["state_dict"]):
                raise ValueError(f"{kind} state hash mismatch: {path}")
            if payload["state_signature"] != _state_signature(payload["state_dict"]):
                raise ValueError(f"{kind} state signature mismatch: {path}")
        if record["accumulation_dtype"] != ACCUMULATION_DTYPE or mean["accumulation_dtype"] != ACCUMULATION_DTYPE:
            raise ValueError(f"Unsupported accumulation dtype: {receipt_path}")
        if student["state_tensor_sha256"] != record["student_state_tensor_sha256"] or mean["state_tensor_sha256"] != record["mean_state_tensor_sha256"]:
            raise ValueError(f"State binding mismatch: {receipt_path}")
        if parameter_names is None:
            parameter_names = tuple(record["parameter_names"])
        if (tuple(record["parameter_names"]) != parameter_names or tuple(mean["parameter_names"]) != parameter_names
                or parameter_names_sha256(parameter_names) != parameter_names_sha256(record["parameter_names"])):
            raise ValueError(f"Parameter-name binding changed: {receipt_path}")
        states.append(student["state_dict"])
        sources.append({"epoch": position, "state_tensor_sha256": student["state_tensor_sha256"],
                        "artifact": student_name, "artifact_sha256": _sha256_file(student_path)})
        actual_source_epochs = [item["epoch"] for item in sources]
        actual_source_state_shas = [item["state_tensor_sha256"] for item in sources]
        actual_source_artifact_shas = [item["artifact_sha256"] for item in sources]
        if (record["source_epochs"] != actual_source_epochs
                or record["source_student_state_sha256"] != actual_source_state_shas
                or record["source_student_artifact_sha256"] != actual_source_artifact_shas):
            raise ValueError(f"Raw source binding mismatch: {receipt_path}")
        recomputed = average_state_dicts(tuple(states), parameter_names)
        if state_tensor_sha256(recomputed) != mean["state_tensor_sha256"]:
            raise ValueError(f"Mean recomputation mismatch: {receipt_path}")
        if (mean["source_epochs"] != actual_source_epochs
                or mean["source_student_state_sha256"] != actual_source_state_shas
                or mean["source_student_artifact_sha256"] != actual_source_artifact_shas):
            raise ValueError(f"Mean source binding mismatch: {receipt_path}")
        output_records.append({"epoch": position, "mean_state_tensor_sha256": mean["state_tensor_sha256"],
                               "source_epochs": list(record["source_epochs"])})
    if all_entries != expected_files:
        raise ValueError(f"Orphan or extra weight-averaging artifacts: {sorted(all_entries - expected_files)}")
    return {"schema_version": SCHEMA_VERSION, "policy": POLICY_NAME, "root": str(root), "epochs": len(receipts),
            "parameter_count": 0 if parameter_names is None else len(parameter_names),
            "parameter_names": [] if parameter_names is None else list(parameter_names),
            "parameter_names_sha256": None if parameter_names is None else parameter_names_sha256(parameter_names),
            "accumulation_dtype": ACCUMULATION_DTYPE, "records": output_records}
