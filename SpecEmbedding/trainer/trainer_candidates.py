"""Candidate-supervised alignment component; formal runner integration is separate."""

import hashlib
import json
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from SpecEmbedding.data.datasets_adduct import (
    forward_alignment_batch,
    validate_bound_adducts,
    validate_bound_spectrum_conditions,
)
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset, CandidateAlignmentBatch
from SpecEmbedding.loss_candidates import candidate_alignment_loss
from SpecEmbedding.trainer.trainer_align import TrainerAlign
from SpecEmbedding.utils.candidate_distillation import (
    DISTILLATION_LAMBDA,
    DISTILLATION_TAU,
    DISTILLATION_TEMPERATURE,
    TeacherScoreLookup,
    candidate_distillation_loss_flat,
    mix_teacher_cosines,
)
from SpecEmbedding.utils.candidate_partition import (
    PARTITION_CORRECTION,
    PARTITION_LOSS_NAME,
    population_binding,
    uniform_negative_population,
)
from SpecEmbedding.utils.candidate_training import LOSS_NAME
from SpecEmbedding.utils.fulltrain import sha256_file


@dataclass(frozen=True)
class CandidateDistillation:
    """Two fixed cosine teachers bound to the natural candidate source rows.

    Teacher matrices are loaded and verified by the external formal runner.
    The trainer only receives their strict lookup objects, so an enabled run
    cannot silently substitute an identity-max or reordered candidate score.
    """

    teacher_a12: TeacherScoreLookup
    teacher_a22: TeacherScoreLookup
    tau: float = DISTILLATION_TAU
    temperature: float = DISTILLATION_TEMPERATURE
    coefficient: float = DISTILLATION_LAMBDA
    provenance: dict | None = None

    def __post_init__(self):
        if not isinstance(self.teacher_a12, TeacherScoreLookup) or not isinstance(self.teacher_a22, TeacherScoreLookup):
            raise ValueError("Candidate distillation requires two verified TeacherScoreLookup objects")
        for value, name, expected in (
            (self.tau, "tau", DISTILLATION_TAU),
            (self.temperature, "temperature", DISTILLATION_TEMPERATURE),
            (self.coefficient, "coefficient", DISTILLATION_LAMBDA),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Candidate distillation {name} must be finite")
            if float(value) != expected:
                raise ValueError(f"Candidate distillation fixes {name} at {expected}")
        if self.teacher_a12.binding.candidate_metadata_sha256 != self.teacher_a22.binding.candidate_metadata_sha256:
            raise ValueError("Candidate distillation teachers must share candidate metadata")
        if self.provenance is not None and not isinstance(self.provenance, dict):
            raise ValueError("Candidate distillation provenance must be a mapping")

    def receipt(self):
        return {
            "tau": float(self.tau),
            "temperature": float(self.temperature),
            "coefficient": float(self.coefficient),
            "teacher_a12": self.teacher_a12.binding.to_mapping(),
            "teacher_a22": self.teacher_a22.binding.to_mapping(),
            **({"provenance": self.provenance} if self.provenance is not None else {}),
        }


def validate_candidate_distillation_settings(settings):
    """Validate the small config gate; teacher artifacts are passed separately."""

    if settings is None:
        return {"enabled": False, "tau": DISTILLATION_TAU,
                "temperature": DISTILLATION_TEMPERATURE, "coefficient": DISTILLATION_LAMBDA}
    if not isinstance(settings, dict) or set(settings) != {"enabled", "tau", "temperature", "coefficient"}:
        raise ValueError("Incomplete or unknown candidate-distillation configuration")
    if type(settings["enabled"]) is not bool:
        raise ValueError("candidate_distillation.enabled must be boolean")
    for key, expected in (("tau", DISTILLATION_TAU), ("temperature", DISTILLATION_TEMPERATURE),
                          ("coefficient", DISTILLATION_LAMBDA)):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"candidate_distillation.{key} must be finite")
        if float(value) != expected:
            raise ValueError(f"candidate_distillation fixes {key} at {expected}")
    return {"enabled": settings["enabled"], "tau": float(settings["tau"]),
            "temperature": float(settings["temperature"]), "coefficient": float(settings["coefficient"])}


class CandidateTrainerAlign(TrainerAlign):
    """Add a per-query candidate CE term while keeping the baseline validation path.

    No parameters or retrieval scoring change. Candidate graphs are encoded with
    gradients by the current molecular tower; no stale embedding cache is used.
    Full graph batches are retained for backward, so actual CUDA peak memory must
    be measured before a formal candidate trial is accepted.
    """

    def __init__(self, *args, candidate_loss_weight, partition_correction=None,
                 candidate_distillation: CandidateDistillation | None = None, **kwargs):
        if (not isinstance(candidate_loss_weight, Real) or isinstance(candidate_loss_weight, bool)
                or not math.isfinite(candidate_loss_weight) or candidate_loss_weight <= 0):
            raise ValueError("Candidate loss weight must be explicitly finite and positive")
        super().__init__(*args, **kwargs)
        if candidate_distillation is not None and type(self) is not CandidateTrainerAlign:
            raise ValueError("Candidate distillation is supported only by the plain candidate trainer")
        if not isinstance(self.train_loader.dataset, CandidateAlignDataset):
            raise ValueError("Candidate trainer requires the verified full-query candidate dataset")
        if self.train_loader.persistent_workers:
            raise ValueError("Recreate candidate workers each epoch so they receive the current sampling epoch")
        if self.train_loader.drop_last:
            raise ValueError("Candidate training cannot drop the final query batch")
        candidates = self.train_loader.dataset.candidates
        raw_indices = np.asarray(candidates.metadata["raw_query_indices"], dtype=np.int64)
        if raw_indices.ndim != 1 or len(raw_indices) != len(self.train_loader.dataset):
            raise ValueError("Candidate metadata does not provide a complete original query mapping")
        self._raw_to_local_position = {int(raw): position for position, raw in enumerate(raw_indices)}
        self.candidate_loss_weight = float(candidate_loss_weight)
        if candidate_distillation is not None and not isinstance(candidate_distillation, CandidateDistillation):
            raise ValueError("candidate_distillation must be a verified CandidateDistillation binding")
        self.candidate_distillation = candidate_distillation
        self._positive_candidate_indices = None
        self._positive_source_positions = None
        if self.candidate_distillation is not None:
            metadata = self.train_loader.dataset.candidates.metadata
            required = {
                "candidate_indices", "source_positions", "positive_mask", "query_target_rows",
                "target_smiles", "mol_smiles",
            }
            if not isinstance(metadata, dict) or not required.issubset(metadata):
                raise ValueError("Candidate distillation requires complete positive/source metadata")
            candidate_indices = np.asarray(metadata["candidate_indices"], dtype=np.int64)
            source_positions = np.asarray(metadata["source_positions"], dtype=np.int64)
            positive_mask = np.asarray(metadata["positive_mask"], dtype=bool)
            query_target_rows = np.asarray(metadata["query_target_rows"], dtype=np.int64)
            if (candidate_indices.ndim != 2 or source_positions.shape != candidate_indices.shape
                    or positive_mask.shape != candidate_indices.shape
                    or query_target_rows.ndim != 1 or len(query_target_rows) != len(raw_indices)):
                raise ValueError("Candidate distillation positive/source metadata has inconsistent shapes")
            target_smiles = metadata["target_smiles"]
            mol_smiles = metadata["mol_smiles"]
            if (not isinstance(target_smiles, (list, tuple, np.ndarray))
                    or not isinstance(mol_smiles, (list, tuple, np.ndarray))
                    or len(target_smiles) != len(positive_mask)
                    or any(not isinstance(value, str) for value in (*target_smiles, *mol_smiles))):
                raise ValueError("Candidate distillation requires complete target/candidate SMILES metadata")
            if np.any(query_target_rows < 0) or np.any(query_target_rows >= len(candidate_indices)):
                raise ValueError("Candidate distillation query_target_rows is out of range")
            positive_columns = np.full(len(raw_indices), -1, dtype=np.int64)
            for local, target_row in enumerate(query_target_rows.tolist()):
                row_candidates = candidate_indices[target_row]
                valid = row_candidates >= 0
                exact = np.zeros(row_candidates.shape, dtype=bool)
                exact[valid] = np.asarray(
                    [mol_smiles[int(candidate)] == target_smiles[target_row]
                     for candidate in row_candidates[valid]], dtype=bool
                )
                if exact.sum() != 1:
                    raise ValueError("Candidate distillation requires one exact target source per query")
                column = int(np.flatnonzero(exact)[0])
                if not positive_mask[target_row, column]:
                    raise ValueError("Exact target source is absent from the natural positive mask")
                positive_columns[local] = column
            positive_candidates = candidate_indices[query_target_rows, positive_columns]
            positive_sources = source_positions[query_target_rows, positive_columns]
            if np.any(positive_candidates < 0) or np.any(positive_sources < 0):
                raise ValueError("Candidate distillation positive source must be a valid candidate entry")
            self._positive_candidate_indices = positive_candidates
            self._positive_source_positions = positive_sources
        self.candidate_epoch_audits = []
        self._distillation_loss_sum = 0.0
        self._distillation_first_batch_data = None
        self._distillation_first_batch_receipt = None
        self._active_stage_name = None
        self._active_epoch = None
        if partition_correction not in (None, PARTITION_CORRECTION):
            raise ValueError('Unknown candidate partition correction')
        self.partition_population = self.partition_binding = None
        if partition_correction is not None:
            populations = uniform_negative_population(self.train_loader.dataset.candidates)
            self.partition_binding = population_binding(populations)
            self.partition_population = torch.from_numpy(populations.copy())

    def _local_positions(self, raw_query_indices):
        """Translate preserved source IDs to the compact epoch coverage array."""
        try:
            return torch.tensor([self._raw_to_local_position[int(raw)] for raw in raw_query_indices.tolist()],
                                dtype=torch.long)
        except KeyError as error:
            raise ValueError("Candidate batch contains a query outside its bound source subset") from error

    def additional_training_loss(self, batch, f_positive, base_loss, candidate_loss):
        """An explicitly configured training-only objective may reuse positive embeddings."""
        return None

    def _candidate_distillation_loss(self, f_spec, f_positive, f_negative, batch):
        if self.candidate_distillation is None:
            return None
        counts = (batch.negative_ptr[1:] - batch.negative_ptr[:-1]).tolist()
        n = len(counts)
        width = (max(counts) + 1) if counts else 1
        candidate_indices = torch.full((n, width), -1, dtype=torch.long)
        source_positions = torch.full((n, width), -1, dtype=torch.long)
        mask = torch.zeros((n, width), dtype=torch.bool)
        local = self._local_positions(batch.raw_query_indices).numpy()
        candidate_indices[:, 0] = torch.from_numpy(self._positive_candidate_indices[local])
        source_positions[:, 0] = torch.from_numpy(self._positive_source_positions[local])
        mask[:, 0] = True
        for row, (start, stop) in enumerate(zip(batch.negative_ptr[:-1].tolist(),
                                                  batch.negative_ptr[1:].tolist(), strict=True)):
            count = stop - start
            if count:
                candidate_indices[row, 1:count + 1] = batch.candidate_indices[start:stop]
                source_positions[row, 1:count + 1] = batch.source_positions[start:stop]
                mask[row, 1:count + 1] = True
        teacher = mix_teacher_cosines(
            self.candidate_distillation.teacher_a12,
            self.candidate_distillation.teacher_a22,
            batch.raw_query_indices,
            candidate_indices,
            source_positions,
            mask,
        ).to(device=f_spec.device, dtype=f_spec.dtype)
        normalized_spec = F.normalize(f_spec, dim=-1)
        normalized_positive = F.normalize(f_positive, dim=-1)
        student_positive = (normalized_spec * normalized_positive).sum(dim=-1)
        if f_negative.numel():
            negative_rows = torch.repeat_interleave(
                normalized_spec, torch.as_tensor(counts, device=f_spec.device), dim=0
            )
            student_negative = (negative_rows * F.normalize(f_negative, dim=-1)).sum(dim=-1)
        else:
            student_negative = f_spec.new_empty((0,))
        teacher_positive = teacher[:, 0]
        teacher_negative = torch.cat(
            [teacher[row, 1:count + 1] for row, count in enumerate(counts) if count], dim=0
        ) if any(counts) else teacher.new_empty((0,))
        loss = candidate_distillation_loss_flat(
            student_positive,
            student_negative,
            teacher_positive,
            teacher_negative,
            batch.negative_ptr,
            tau=self.candidate_distillation.tau,
            temperature=self.candidate_distillation.temperature,
            coefficient=self.candidate_distillation.coefficient,
        )
        if getattr(self, "_distillation_first_batch_data", None) is None:
            self._distillation_first_batch_data = {
                "raw_query_indices": batch.raw_query_indices.detach().cpu().clone(),
                "candidate_indices": candidate_indices.clone(),
                "source_positions": source_positions.clone(),
                "candidate_mask": mask.clone(),
                "negative_ptr": batch.negative_ptr.detach().cpu().clone(),
                "student_positive_cosines": student_positive.detach().cpu().clone(),
                "student_negative_cosines": student_negative.detach().cpu().clone(),
                "teacher_positive_cosines": teacher_positive.detach().cpu().clone(),
                "teacher_negative_cosines": teacher_negative.detach().cpu().clone(),
                "weighted_kl": float(loss.detach().cpu()),
            }
        return loss

    def _write_distillation_first_batch(self, *, base_loss, candidate_loss, total_loss):
        if self.candidate_distillation is None or self._distillation_first_batch_receipt is not None:
            return
        data = self._distillation_first_batch_data
        if data is None:
            return
        directory = Path(self.save_dir) / "candidate_distillation"
        directory.mkdir(exist_ok=True)
        npz_path = directory / "first_train_batch.npz"
        json_path = directory / "first_train_batch.json"
        arrays = {key: value.numpy() for key, value in data.items()
                  if isinstance(value, torch.Tensor)}
        with npz_path.open("xb") as handle:
            np.savez(handle, **arrays)
        payload = {
            "state": "complete_first_candidate_distillation_batch",
            "stage": self._active_stage_name,
            "epoch": self._active_epoch,
            "queries": int(data["raw_query_indices"].numel()),
            "raw_query_indices": data["raw_query_indices"].tolist(),
            "negative_ptr": data["negative_ptr"].tolist(),
            "candidate_distillation": self.candidate_distillation.receipt(),
            "base_loss": float(base_loss.detach().cpu()),
            "candidate_loss": float(candidate_loss.detach().cpu()),
            "candidate_loss_weight": self.candidate_loss_weight,
            "weighted_kl": data["weighted_kl"],
            "total_loss": float(total_loss.detach().cpu()),
            "score_semantics": "normalized_student_cosine; teacher_score_lookup_exact_candidate_source",
            "npz": {"path": str(npz_path.resolve()), "sha256": sha256_file(npz_path)},
        }
        with json_path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        self._distillation_first_batch_receipt = {
            "path": str(json_path.resolve()),
            "sha256": sha256_file(json_path),
            **payload,
        }

    def training_batch_loss(self, batch):
        if not isinstance(batch, CandidateAlignmentBatch):
            raise ValueError("Candidate trainer received an ordinary or malformed batch")
        n = batch.anchor[0].shape[0]
        raw = batch.raw_query_indices
        if raw.dtype != torch.long or raw.ndim != 1 or len(raw) != n or raw.device.type != "cpu" or raw.min() < 0:
            raise ValueError("Candidate batch has invalid original query indices")
        local = self._local_positions(raw)
        metadata = getattr(self.train_loader.dataset, 'spectrum_metadata', None)
        condition_metadata = getattr(self.train_loader.dataset, 'spectrum_condition_metadata', None)
        if condition_metadata is not None:
            validate_bound_spectrum_conditions(condition_metadata, raw, batch.adduct_ids,
                                               batch.collision_energy, batch.collision_energy_known)
            self._condition_order_hash.update(torch.stack(
                (raw, batch.adduct_ids, batch.collision_energy_known.to(torch.long)), dim=1
            ).numpy().astype('<i8').tobytes())
            self._condition_order_hash.update(batch.collision_energy.numpy().astype('<f4').tobytes())
        elif metadata is not None:
            validate_bound_adducts(metadata, raw, batch.adduct_ids)
            self._adduct_order_hash.update(torch.stack((raw, batch.adduct_ids), dim=1).numpy().astype('<i8').tobytes())
        elif batch.adduct_ids is not None or batch.collision_energy is not None or batch.collision_energy_known is not None:
            raise ValueError('Unbound candidate adduct input')
        (f_spec, f_positive, scale), labels, _ = forward_alignment_batch(
            self.model, batch.anchor, self.device, adduct_ids=batch.adduct_ids,
            collision_energy=batch.collision_energy,
            collision_energy_known=batch.collision_energy_known)
        f_negative = (f_positive[:0] if batch.negative_graphs is None
                      else self.model.encode_mol(batch.negative_graphs.to(self.device)))
        if len(f_negative) != len(batch.candidate_indices) or len(f_negative) != len(batch.source_positions):
            raise ValueError("Encoded negative graphs and source metadata differ")
        population = None
        if self.partition_population is not None:
            population = self.partition_population[local]
            expected = population.clamp(max=self.train_loader.dataset.negative_count)
            if not torch.equal(batch.negative_ptr[1:] - batch.negative_ptr[:-1], expected):
                raise ValueError('Candidate sample does not cover its registered uniform negative budget')
            self._partition_order_hash.update(torch.stack((raw, population), dim=1).numpy().astype('<i8').tobytes())
        candidate_loss = candidate_alignment_loss(f_spec, f_positive, f_negative, batch.negative_ptr, scale,
                                                  **({'negative_population': population} if population is not None else {}))
        base_loss, _ = self._inbatch_training_loss(f_spec, f_positive, scale, labels, batch)
        distillation_loss = self._candidate_distillation_loss(f_spec, f_positive, f_negative, batch)
        self._candidate_seen.index_add_(0, local, torch.ones_like(local))
        self._candidate_query_order.extend(raw.tolist())
        self._candidate_batch_sizes.append(n)
        counts = batch.negative_ptr[1:] - batch.negative_ptr[:-1]
        self._candidate_counts[local] = counts
        for value in (raw, batch.negative_ptr, batch.candidate_indices, batch.source_positions):
            self._candidate_sample_hash.update(len(value).to_bytes(8, "little"))
            self._candidate_sample_hash.update(value.numpy().astype("<i8").tobytes())
        self._candidate_loss_sum += float(candidate_loss.detach()) * n
        if distillation_loss is not None:
            self._distillation_loss_sum += float(distillation_loss.detach()) * n
        total = base_loss + self.candidate_loss_weight * candidate_loss
        if distillation_loss is not None:
            total = total + distillation_loss
        additional = self.additional_training_loss(batch, f_positive, base_loss, candidate_loss)
        final_total = total if additional is None else total + additional
        self._write_distillation_first_batch(
            base_loss=base_loss, candidate_loss=candidate_loss, total_loss=final_total
        )
        return final_total, n

    def train_epoch(self, optimizer, epoch, stage_name):
        dataset = self.train_loader.dataset
        dataset.set_epoch(epoch)
        self._candidate_seen = torch.zeros(len(dataset), dtype=torch.long)
        self._candidate_counts = torch.zeros(len(dataset), dtype=torch.long)
        self._candidate_sample_hash = hashlib.sha256()
        self._candidate_loss_sum = 0.0
        self._candidate_query_order = []
        self._candidate_batch_sizes = []
        self._adduct_order_hash = hashlib.sha256()
        self._condition_order_hash = hashlib.sha256()
        self._partition_order_hash = hashlib.sha256()
        self._distillation_loss_sum = 0.0
        self._active_stage_name = stage_name
        self._active_epoch = epoch
        loss = super().train_epoch(optimizer, epoch, stage_name)
        if not torch.all(self._candidate_seen == 1):
            raise RuntimeError("Candidate training did not visit each original training query exactly once")
        counts = self._candidate_counts
        directory = Path(self.save_dir) / "candidate_training"
        directory.mkdir(exist_ok=True)
        order_path = directory / f"{stage_name}_epoch{epoch:03d}.npy"
        with order_path.open("xb") as handle:
            np.save(handle, np.asarray(self._candidate_query_order, dtype=np.int64), allow_pickle=False)
        record = {
            "stage": stage_name, "epoch": epoch, "seed": dataset.seed, "queries": len(dataset),
            "unique_queries": len(dataset), "negative_samples": int(counts.sum()),
            "minimum_negatives": int(counts.min()), "maximum_negatives": int(counts.max()),
            "queries_without_negatives": int((counts == 0).sum()),
            "candidate_loss_query_mean": self._candidate_loss_sum / len(dataset),
            "observed_query_sample_order_sha256": self._candidate_sample_hash.hexdigest(),
            "batch_sizes": self._candidate_batch_sizes,
            "query_order_file": order_path.name, "query_order_sha256": sha256_file(order_path),
        }
        if self.candidate_distillation is not None:
            record["distillation_loss_query_mean"] = self._distillation_loss_sum / len(dataset)
        if hasattr(dataset, 'spectrum_metadata'):
            record['observed_adduct_order_sha256'] = self._adduct_order_hash.hexdigest()
        if hasattr(dataset, 'spectrum_condition_metadata'):
            record['observed_spectrum_condition_order_sha256'] = self._condition_order_hash.hexdigest()
        if self.partition_population is not None:
            record['observed_partition_population_sha256'] = self._partition_order_hash.hexdigest()
        with order_path.with_suffix(".json").open("x") as handle:
            json.dump(record, handle, indent=2, allow_nan=False)
            handle.write("\n")
        self.candidate_epoch_audits.append(record)
        return loss

    def fit(self, epochs, optimizer, scheduler=None, stage_name="Stage", patience=5):
        result = super().fit(epochs, optimizer, scheduler=scheduler, stage_name=stage_name, patience=patience)
        self.stage_summaries[stage_name]["candidate_training"] = {
            "loss": PARTITION_LOSS_NAME if self.partition_population is not None else LOSS_NAME,
            "candidate_loss_weight": self.candidate_loss_weight,
            "data": self.train_loader.dataset.provenance,
            "epochs": [record for record in self.candidate_epoch_audits if record["stage"] == stage_name],
        }
        if self.candidate_distillation is not None:
            self.stage_summaries[stage_name]["candidate_training"]["distillation"] = (
                self.candidate_distillation.receipt()
            )
            self.stage_summaries[stage_name]["candidate_training"]["first_batch"] = (
                self._distillation_first_batch_receipt
            )
        if self.partition_population is not None:
            self.stage_summaries[stage_name]['candidate_training']['partition_correction'] = self.partition_binding
        return result
