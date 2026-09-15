"""Candidate-supervised alignment component; formal runner integration is separate."""

import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np
import torch

from SpecEmbedding.data.datasets_adduct import (
    forward_alignment_batch,
    validate_bound_adducts,
    validate_bound_spectrum_conditions,
)
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset, CandidateAlignmentBatch
from SpecEmbedding.loss_candidates import candidate_alignment_loss
from SpecEmbedding.trainer.trainer_align import TrainerAlign
from SpecEmbedding.utils.candidate_partition import (
    PARTITION_CORRECTION,
    PARTITION_LOSS_NAME,
    population_binding,
    uniform_negative_population,
)
from SpecEmbedding.utils.candidate_training import LOSS_NAME
from SpecEmbedding.utils.fulltrain import sha256_file


class CandidateTrainerAlign(TrainerAlign):
    """Add a per-query candidate CE term while keeping the baseline validation path.

    No parameters or retrieval scoring change. Candidate graphs are encoded with
    gradients by the current molecular tower; no stale embedding cache is used.
    Full graph batches are retained for backward, so actual CUDA peak memory must
    be measured before a formal candidate trial is accepted.
    """

    def __init__(self, *args, candidate_loss_weight, partition_correction=None, **kwargs):
        if (not isinstance(candidate_loss_weight, Real) or isinstance(candidate_loss_weight, bool)
                or not math.isfinite(candidate_loss_weight) or candidate_loss_weight <= 0):
            raise ValueError("Candidate loss weight must be explicitly finite and positive")
        super().__init__(*args, **kwargs)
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
        self.candidate_epoch_audits = []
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
        self._candidate_seen.index_add_(0, local, torch.ones_like(local))
        self._candidate_query_order.extend(raw.tolist())
        self._candidate_batch_sizes.append(n)
        counts = batch.negative_ptr[1:] - batch.negative_ptr[:-1]
        self._candidate_counts[local] = counts
        for value in (raw, batch.negative_ptr, batch.candidate_indices, batch.source_positions):
            self._candidate_sample_hash.update(len(value).to_bytes(8, "little"))
            self._candidate_sample_hash.update(value.numpy().astype("<i8").tobytes())
        self._candidate_loss_sum += float(candidate_loss.detach()) * n
        total = base_loss + self.candidate_loss_weight * candidate_loss
        additional = self.additional_training_loss(batch, f_positive, base_loss, candidate_loss)
        return (total if additional is None else total + additional), n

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
        if self.partition_population is not None:
            self.stage_summaries[stage_name]['candidate_training']['partition_correction'] = self.partition_binding
        return result
