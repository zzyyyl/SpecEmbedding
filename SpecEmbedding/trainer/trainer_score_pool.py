"""Opt-in A22 trainer hooks for refreshing immutable model-score pools.

The scorer is injected as a callable because its molecule and spectrum input
construction is model/checkpoint specific.  The callable receives the current
model and an exclusive refresh directory, and must return a complete
``ModelScorePool`` (or ``ScorePoolRefreshResult``) whose checkpoint SHA is the
supplied model-state tensor SHA.  This
module owns the epoch boundary, state/RNG restoration, source binding, and
fail-closed installation; it never replaces the normal candidate gradient
path with cached embeddings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from collections.abc import Mapping
from contextlib import contextmanager
from numbers import Integral
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import torch

from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.utils.model_score_sampling import ModelScorePool
from SpecEmbedding.utils.score_pool_training import (
    SCORE_POOL_POLICY,
    ScorePoolRefreshResult,
    ScorePoolTrainingIndex,
    read_score_pool,
    validate_score_pool_binding,
)

RefreshCallable = Callable[..., ModelScorePool | ScorePoolRefreshResult]


def model_state_sha256(model: torch.nn.Module) -> str:
    """Hash the current state tensors in a stable name/dtype/shape order."""

    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        if isinstance(value, torch.Tensor):
            tensor = value.detach().to(device="cpu").contiguous()
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(b"\0")
            digest.update(repr(tuple(tensor.shape)).encode("ascii"))
            digest.update(b"\0")
            digest.update(tensor.numpy().tobytes(order="C"))
        else:
            digest.update(repr(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor | Any]:
    result: dict[str, torch.Tensor | Any] = {}
    for name, value in model.state_dict().items():
        result[name] = value.detach().to(device="cpu").clone() if isinstance(value, torch.Tensor) else value
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_score_scale(model: torch.nn.Module) -> float:
    getter = getattr(model, "get_logit_scale", None)
    if not callable(getter):
        raise ValueError("Score-pool refresh model must expose get_logit_scale()")
    value = getter()
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise ValueError("Score-pool refresh model returned an invalid logit scale")
    scale = float(value.detach().to(device="cpu").item())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Score-pool refresh model scale must be finite and positive")
    return scale


def _validate_sha_map(values: Any, name: str, *, require_files: bool) -> dict[str, str]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError(f"Formal score-pool refresh receipt has no {name} bindings")
    result: dict[str, str] = {}
    for raw_path, digest in values.items():
        if not isinstance(raw_path, str) or not Path(raw_path).is_absolute():
            raise ValueError(f"Formal score-pool refresh receipt has an invalid {name} path")
        if not isinstance(digest, str) or len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"Formal score-pool refresh receipt has an invalid {name} SHA")
        path = Path(raw_path)
        if require_files:
            if not path.is_file() or _sha256_file(path) != digest:
                raise ValueError(f"Formal score-pool refresh receipt {name} source changed: {path}")
        result[str(path)] = digest
    return result


def _validate_cost_mapping(value: Any, name: str, *, integer: bool = False) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"Formal score-pool refresh receipt {name} must be a non-empty mapping")
    result = dict(value)
    for key, raw in result.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Formal score-pool refresh receipt {name}.{key} is not numeric")
        if not np.isfinite(float(raw)) or float(raw) < 0:
            raise ValueError(f"Formal score-pool refresh receipt {name}.{key} is not finite/non-negative")
        if integer and not isinstance(raw, Integral):
            raise ValueError(f"Formal score-pool refresh receipt {name}.{key} must be an integer")
    return result


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _write_state_snapshot(path: Path, model: torch.nn.Module, binding: dict[str, Any]) -> dict[str, Any]:
    """Persist the exact CPU state used as the score-pool source, exclusively."""

    payload = {"schema_version": 1, **binding, "state_dict": _cpu_state_dict(model)}
    with path.open("xb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256_file(path)}


@contextmanager
def preserve_training_state(model: torch.nn.Module) -> Iterator[None]:
    """Restore module flags and all process RNG streams even after refresh failure."""

    module_flags = [(module, bool(module.training)) for module in model.modules()]
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_cpu_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else None
    )
    try:
        yield
    finally:
        # Assign the flags directly. Calling model.train()/eval() recursively
        # would destroy intentionally different child-module flags.
        for module, flag in module_flags:
            module.training = flag
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


class ScorePoolCandidateTrainerAlign(CandidateTrainerAlign):
    """Candidate trainer with explicit epoch-boundary score-pool refreshes.

    Epochs ``1..warmup_end`` use the inherited source-order sampler.  At the
    beginning of each later refresh boundary (epoch 6, 11, ... for A22), the
    previous epoch's completed model state is snapshotted and passed to the
    injected scorer.  The pool is installed only after all bindings validate.
    """

    def __init__(
        self,
        *args,
        score_pool_refresher: RefreshCallable | Any | None = None,
        score_pool_refresh_root: str | Path | None = None,
        require_forward_receipt: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        dataset = self.train_loader.dataset
        if not isinstance(dataset.candidates, ScorePoolTrainingIndex):
            raise ValueError("Score-pool trainer requires a ScorePoolTrainingIndex adapter")
        self.score_pool_index = dataset.candidates
        self.score_pool_refresher = score_pool_refresher
        self.score_pool_refresh_root = None if score_pool_refresh_root is None else Path(score_pool_refresh_root).expanduser().resolve()
        if score_pool_refresher is not None and self.score_pool_refresh_root is None:
            raise ValueError("A score-pool refresher requires an explicit exclusive refresh root")
        if not isinstance(require_forward_receipt, bool):
            raise ValueError("require_forward_receipt must be boolean")
        self.require_forward_receipt = require_forward_receipt
        self.score_pool_refreshes: list[dict[str, Any]] = []
        self.score_pool_refresh_attempts: list[dict[str, Any]] = []
        # Only receipts for refreshes performed by this trainer instance are
        # accepted as same-process duplicate-boundary evidence.  A pool loaded
        # in the adapter constructor has no such record and is never treated as
        # a resumable refresh.
        self._installed_refresh_bindings: dict[int, dict[str, Any]] = {}

    @property
    def _warmup_end(self) -> int:
        return self.score_pool_index.warmup_end

    @property
    def _refresh_period(self) -> int:
        return self.score_pool_index.refresh_period

    def _refresh_boundary(self, epoch: int) -> bool:
        return epoch > self._warmup_end and (epoch - self._warmup_end - 1) % self._refresh_period == 0

    def _invoke_refresher(
        self,
        *,
        output_dir: Path,
        source_epoch: int,
        applicable_epoch_start: int,
        applicable_epoch_end: int,
        model_state_tensor_sha256: str,
        score_scale: float,
    ) -> ScorePoolRefreshResult:
        refresher = self.score_pool_refresher
        if hasattr(refresher, "refresh"):
            function = refresher.refresh
        elif callable(refresher):
            function = refresher
        else:
            raise TypeError("score_pool_refresher must be callable or expose refresh()")
        raw_result = function(
            model=self.model,
            device=self.device,
            output_dir=output_dir,
            source_epoch=source_epoch,
            applicable_epoch_start=applicable_epoch_start,
            applicable_epoch_end=applicable_epoch_end,
            model_state_tensor_sha256=model_state_tensor_sha256,
            metadata_sha256=self.score_pool_index.provenance["sha256"],
            score_scale=score_scale,
        )
        if isinstance(raw_result, ScorePoolRefreshResult):
            result = raw_result
        elif isinstance(raw_result, ModelScorePool):
            result = ScorePoolRefreshResult(raw_result, {})
        else:
            raise ValueError("Score-pool refresher did not return a ModelScorePool or ScorePoolRefreshResult")
        if not isinstance(result.receipt, Mapping):
            raise ValueError("Score-pool refresh receipt must be a mapping")
        return result

    def _validate_forward_receipt(
        self,
        receipt: Mapping[str, Any],
        pool: ModelScorePool,
        *,
        source_epoch: int,
        applicable_epoch_start: int,
        applicable_epoch_end: int,
    ) -> dict[str, Any]:
        payload = dict(receipt)
        if self.require_forward_receipt:
            required = {
                "state", "source_epoch", "applicable_epoch_start", "applicable_epoch_end",
                "model_state_tensor_sha256", "metadata_sha256", "pool_version", "score_scale",
                "binding_kind", "negative_count", "top_pool_size", "hard_count",
                "source_files_sha256", "input_files_sha256", "config_path", "config_sha256",
                "timing", "peak_memory", "device", "pool_file",
            }
            missing = sorted(required - payload.keys())
            if missing:
                raise ValueError(
                    "Formal score-pool refresh receipt lacks required fields: " + ", ".join(missing)
                )
            if payload.get("state") != "complete":
                raise ValueError("Formal score-pool refresh requires a complete forward-source receipt")
            if payload.get("binding_kind") != "canonical_model_state_tensor_sha256":
                raise ValueError("Formal score-pool refresh receipt has an invalid model-state binding kind")
            _validate_sha_map(payload["source_files_sha256"], "source_files_sha256", require_files=True)
            _validate_sha_map(payload["input_files_sha256"], "input_files_sha256", require_files=True)
            config_path = payload["config_path"]
            if not isinstance(config_path, str) or not Path(config_path).is_absolute():
                raise ValueError("Formal score-pool refresh receipt config_path must be absolute")
            if not Path(config_path).is_file() or _sha256_file(Path(config_path)) != payload["config_sha256"]:
                raise ValueError("Formal score-pool refresh receipt config source changed")
            for name, expected in {
                "source_epoch": source_epoch,
                "applicable_epoch_start": applicable_epoch_start,
                "applicable_epoch_end": applicable_epoch_end,
                "model_state_tensor_sha256": pool.checkpoint_sha256,
                "metadata_sha256": pool.metadata_sha256,
                "pool_version": pool.pool_version,
                "negative_count": pool.negative_count,
                "top_pool_size": pool.top_pool_size,
                "hard_count": pool.hard_count,
            }.items():
                if payload[name] != expected:
                    raise ValueError(f"Formal score-pool refresh receipt {name} differs from the pool binding")
            try:
                receipt_scale = float(payload["score_scale"])
            except (TypeError, ValueError):
                raise ValueError("Formal score-pool refresh receipt score_scale is invalid") from None
            if not np.isfinite(receipt_scale) or receipt_scale != float(pool.score_scale):
                raise ValueError("Formal score-pool refresh receipt score_scale differs from the pool binding")
            if str(payload["device"]) != str(self.device):
                raise ValueError("Formal score-pool refresh receipt device differs from the trainer device")
            _validate_cost_mapping(payload["timing"], "timing")
            _validate_cost_mapping(payload["peak_memory"], "peak_memory", integer=True)
            pool_file = payload["pool_file"]
            if not isinstance(pool_file, Mapping):
                raise ValueError("Formal score-pool refresh receipt pool_file must be a mapping")
            pool_path = pool_file.get("path")
            if not isinstance(pool_path, str) or not Path(pool_path).is_absolute():
                raise ValueError("Formal score-pool refresh receipt pool_file path must be absolute")
            if not isinstance(pool_file.get("bytes"), int) or pool_file["bytes"] < 1:
                raise ValueError("Formal score-pool refresh receipt pool_file bytes are invalid")
            if not isinstance(pool_file.get("sha256"), str) or len(pool_file["sha256"]) != 64:
                raise ValueError("Formal score-pool refresh receipt pool_file SHA is invalid")
            if not Path(pool_path).is_file() or Path(pool_path).stat().st_size != pool_file["bytes"]:
                raise ValueError("Formal score-pool refresh receipt pool_file changed or is missing")
            if _sha256_file(Path(pool_path)) != pool_file["sha256"]:
                raise ValueError("Formal score-pool refresh receipt pool_file SHA differs from its file")
        for name, expected in {
            "pool_version": pool.pool_version,
            "source_epoch": source_epoch,
            "applicable_epoch_start": applicable_epoch_start,
            "applicable_epoch_end": applicable_epoch_end,
            "checkpoint_sha256": pool.checkpoint_sha256,
            "metadata_sha256": pool.metadata_sha256,
        }.items():
            if name in payload and payload[name] != expected:
                raise ValueError(f"Score-pool forward receipt {name} differs from the pool binding")
        if "score_scale" in payload:
            try:
                receipt_scale = float(payload["score_scale"])
            except (TypeError, ValueError):
                raise ValueError("Score-pool forward receipt score_scale is invalid") from None
            if not np.isfinite(receipt_scale) or receipt_scale != float(pool.score_scale):
                raise ValueError("Score-pool forward receipt score_scale differs from the pool binding")
        return payload

    def _refresh_before_epoch(self, epoch: int, stage_name: str) -> None:
        source_epoch = epoch - 1
        applicable_start = epoch
        applicable_end = epoch + self._refresh_period - 1
        existing = self.score_pool_index.pool_for_epoch(applicable_start, required=False)
        if existing is not None:
            binding = self._installed_refresh_bindings.get(applicable_start)
            if binding is None:
                raise RuntimeError(
                    "A preloaded score pool cannot be used as a refresh; "
                    "this trainer has no completed source-bound receipt"
                )
            current_sha = model_state_sha256(self.model)
            if current_sha != binding["model_state_tensor_sha256"]:
                raise RuntimeError("Current model state differs from the installed score-pool source")
            if _model_score_scale(self.model) != binding["score_scale"]:
                raise RuntimeError("Current model score scale differs from the installed score-pool source")
            installed_record = binding.get("installed_receipt")
            receipt_path = installed_record.get("path") if isinstance(installed_record, Mapping) else None
            if (not isinstance(receipt_path, str) or not Path(receipt_path).is_file()
                    or not isinstance(installed_record.get("sha256"), str)
                    or _sha256_file(Path(receipt_path)) != installed_record["sha256"]):
                raise RuntimeError("Installed score-pool receipt changed before duplicate boundary")
            state_path = binding.get("source_model_state_file_path")
            state_sha = binding.get("source_model_state_file_sha256")
            if (not isinstance(state_path, str) or not Path(state_path).is_file()
                    or not isinstance(state_sha, str) or _sha256_file(Path(state_path)) != state_sha):
                raise RuntimeError("Source model-state file changed before duplicate boundary")
            validate_score_pool_binding(
                existing,
                self.score_pool_index,
                expected_source_epoch=source_epoch,
                expected_applicable_epoch_start=applicable_start,
                expected_applicable_epoch_end=applicable_end,
                expected_checkpoint_sha256=current_sha,
                expected_negative_count=self.score_pool_index.negative_count,
                expected_top_pool_size=self.score_pool_index.top_pool_size,
                expected_hard_count=self.score_pool_index.hard_count,
                expected_score_scale=binding["score_scale"],
            )
            return
        if self.score_pool_refresher is None:
            self.score_pool_index.pool_for_epoch(applicable_start, required=True)
            return

        root = self.score_pool_refresh_root
        assert root is not None
        root.mkdir(parents=True, exist_ok=True)
        directory = root / f"source_epoch{source_epoch:03d}_epochs{applicable_start:03d}-{applicable_end:03d}"
        claimed = False
        attempt: dict[str, Any] = {
            "stage": stage_name,
            "requested_epoch": epoch,
            "source_epoch": source_epoch,
            "applicable_epoch_start": applicable_start,
            "applicable_epoch_end": applicable_end,
            "state": "claiming",
            "directory": str(directory),
        }
        self.score_pool_refresh_attempts.append(attempt)
        try:
            directory.mkdir(exist_ok=False)
            claimed = True
            attempt["state"] = "claimed"
            source_sha = model_state_sha256(self.model)
            score_scale = _model_score_scale(self.model)
            attempt.update({
                "binding_kind": "canonical_model_state_tensor_sha256",
                "model_state_tensor_sha256": source_sha,
                "score_scale": score_scale,
            })
            request = {
                "schema_version": 1,
                "policy": SCORE_POOL_POLICY,
                "stage": stage_name,
                "source_epoch": source_epoch,
                "applicable_epoch_start": applicable_start,
                "applicable_epoch_end": applicable_end,
                "binding_kind": "canonical_model_state_tensor_sha256",
                "model_state_tensor_sha256": source_sha,
                "score_scale": score_scale,
                "metadata_sha256": self.score_pool_index.provenance["sha256"],
                "device": str(self.device),
                "state": "claimed",
            }
            request_record = _write_json_exclusive(directory / "refresh_request.json", request)
            state_record = _write_state_snapshot(
                directory / "source_model_state.pth",
                self.model,
                {
                    "source_epoch": source_epoch,
                    "applicable_epoch_start": applicable_start,
                    "applicable_epoch_end": applicable_end,
                    "binding_kind": "canonical_model_state_tensor_sha256",
                    "model_state_tensor_sha256": source_sha,
                    "score_scale": score_scale,
                },
            )
            with preserve_training_state(self.model):
                self.model.eval()
                with torch.inference_mode():
                    refresh_result = self._invoke_refresher(
                        output_dir=directory,
                        source_epoch=source_epoch,
                        applicable_epoch_start=applicable_start,
                        applicable_epoch_end=applicable_end,
                        model_state_tensor_sha256=source_sha,
                        score_scale=score_scale,
                    )
            pool = refresh_result.pool
            forward_receipt = self._validate_forward_receipt(
                refresh_result.receipt,
                pool,
                source_epoch=source_epoch,
                applicable_epoch_start=applicable_start,
                applicable_epoch_end=applicable_end,
            )
            after_sha = model_state_sha256(self.model)
            if after_sha != source_sha:
                raise RuntimeError("Score-pool refresh changed model weights; refusing installation")
            if (_sha256_file(Path(state_record["path"])) != state_record["sha256"]):
                raise RuntimeError("Score-pool refresh changed the source model-state file")
            after_scale = _model_score_scale(self.model)
            if after_scale != score_scale:
                raise RuntimeError("Score-pool refresh changed model score scale; refusing installation")
            binding = validate_score_pool_binding(
                pool,
                self.score_pool_index,
                expected_source_epoch=source_epoch,
                expected_applicable_epoch_start=applicable_start,
                expected_applicable_epoch_end=applicable_end,
                expected_checkpoint_sha256=source_sha,
                expected_negative_count=self.score_pool_index.negative_count,
                expected_top_pool_size=self.score_pool_index.top_pool_size,
                expected_hard_count=self.score_pool_index.hard_count,
                expected_score_scale=score_scale,
            )
            pool_file = forward_receipt.get("pool_file")
            if isinstance(pool_file, Mapping):
                pool_path = pool_file.get("path")
                pool = read_score_pool(
                    pool_path,
                    expected_file_sha256=pool_file.get("sha256"),
                    expected_file_bytes=pool_file.get("bytes"),
                    expected_metadata_sha256=self.score_pool_index.provenance["sha256"],
                    expected_checkpoint_sha256=source_sha,
                    expected_source_epoch=source_epoch,
                    expected_applicable_epoch_start=applicable_start,
                    expected_applicable_epoch_end=applicable_end,
                )
                binding = validate_score_pool_binding(
                    pool,
                    self.score_pool_index,
                    expected_source_epoch=source_epoch,
                    expected_applicable_epoch_start=applicable_start,
                    expected_applicable_epoch_end=applicable_end,
                    expected_checkpoint_sha256=source_sha,
                    expected_negative_count=self.score_pool_index.negative_count,
                    expected_top_pool_size=self.score_pool_index.top_pool_size,
                    expected_hard_count=self.score_pool_index.hard_count,
                    expected_score_scale=score_scale,
                )
            elif self.require_forward_receipt:
                raise ValueError("Formal score-pool refresh requires a persisted pool_file receipt")
            pending_record = _write_json_exclusive(
                directory / "pool_binding.validated.json",
                {
                    "schema_version": 1,
                    "state": "validated_pending_install",
                    "request": request_record,
                    "source_model_state": state_record,
                    "pool": binding,
                    "forward_receipt": forward_receipt,
                },
            )
            installed = self.score_pool_index.install_pool(pool, artifact=pool_file)
            installed_record = _write_json_exclusive(
                directory / "pool_binding.installed.json",
                {
                    "schema_version": 1,
                    "state": "complete",
                    "request": request_record,
                    "source_model_state": state_record,
                    "validated": pending_record,
                    "pool": installed,
                    "forward_receipt": forward_receipt,
                    "model_state_after_refresh_sha256": after_sha,
                    "binding_kind": "canonical_model_state_tensor_sha256",
                    "model_state_tensor_sha256": source_sha,
                    "source_model_state_file_sha256": state_record["sha256"],
                    "score_scale": score_scale,
                },
            )
            attempt.update({
                "state": "complete",
                "pool_version": pool.pool_version,
                "binding_kind": "canonical_model_state_tensor_sha256",
                "model_state_tensor_sha256": source_sha,
                "source_model_state_file_path": state_record["path"],
                "source_model_state_file_sha256": state_record["sha256"],
                "score_scale": score_scale,
                "request": request_record,
                "source_model_state": state_record,
                "installed_receipt": installed_record,
            })
            self.score_pool_refreshes.append(dict(attempt))
            self._installed_refresh_bindings[applicable_start] = {
                "source_epoch": source_epoch,
                "applicable_epoch_start": applicable_start,
                "applicable_epoch_end": applicable_end,
                "model_state_tensor_sha256": source_sha,
                "source_model_state_file_path": state_record["path"],
                "source_model_state_file_sha256": state_record["sha256"],
                "score_scale": score_scale,
                "pool_version": pool.pool_version,
                "installed_receipt": installed_record,
            }
        except Exception as error:
            attempt.update({"state": "failed", "error": f"{type(error).__name__}: {error}"})
            if claimed:
                try:
                    _write_json_exclusive(
                        directory / "refresh_failure.json",
                        {"schema_version": 1, **attempt},
                    )
                except Exception as receipt_error:  # pragma: no cover - only exercised on I/O failure
                    logging.error("Could not write score-pool failure receipt: %s", receipt_error)
            raise

    def train_epoch(self, optimizer, epoch, stage_name):
        epoch = int(epoch)
        if self._refresh_boundary(epoch):
            self._refresh_before_epoch(epoch, stage_name)
        elif epoch > self._warmup_end:
            # Check before the parent creates workers, so a missing interval
            # cannot silently fall back inside a worker process.
            self.score_pool_index.pool_for_epoch(epoch, required=True)
        return super().train_epoch(optimizer, epoch, stage_name)

    def fit(self, epochs, optimizer, scheduler=None, stage_name="Stage", patience=5):
        result = super().fit(epochs, optimizer, scheduler=scheduler, stage_name=stage_name, patience=patience)
        self.stage_summaries[stage_name]["score_pool_training"] = {
            "policy": SCORE_POOL_POLICY,
            "warmup_end": self._warmup_end,
            "refresh_period": self._refresh_period,
            "negative_count": self.score_pool_index.negative_count,
            "top_pool_size": self.score_pool_index.top_pool_size,
            "hard_count": self.score_pool_index.hard_count,
            "refreshes": list(self.score_pool_refreshes),
            "attempts": list(self.score_pool_refresh_attempts),
            "metadata_sha256": self.score_pool_index.provenance["sha256"],
            "require_forward_receipt": self.require_forward_receipt,
        }
        return result


__all__ = [
    "ScorePoolCandidateTrainerAlign",
    "ScorePoolRefreshResult",
    "model_state_sha256",
    "preserve_training_state",
]
