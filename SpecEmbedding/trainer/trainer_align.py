import json
import logging
import math
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from SpecEmbedding.data.datasets_adduct import (
    AdductAlignmentBatch,
    SpectrumConditionAlignmentBatch,
    forward_alignment_batch,
    validate_bound_adducts,
    validate_bound_spectrum_conditions,
)
from SpecEmbedding.loss_align import (
    LEGACY_INBATCH_LOSS,
    POSITIVE_MEAN_SIGMOID_LOSS,
    ContrastiveAlignmentLoss,
    calibrate_positive_mean_sigmoid_bias,
    validate_inbatch_sigmoid_settings,
)
from SpecEmbedding.models_align import SpecMolAlignModel
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.training_resources import EpochResources
from SpecEmbedding.utils.weight_averaging import (
    EpochWeightAverager,
    preserve_process_state,
    state_tensor_sha256,
    validate_weight_averaging_settings,
)


class TrainerAlign:
    """质谱-分子图对齐训练器"""
    def __init__(
        self,
        model: SpecMolAlignModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        save_dir: str = "./checkpoints",
        retrieval_validator=None,
        record_resources=False,
        weight_averaging=None,
        inbatch_loss=LEGACY_INBATCH_LOSS,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = save_dir
        self.inbatch_loss = inbatch_loss
        self.criterion = ContrastiveAlignmentLoss(inbatch_loss).to(device)
        model_settings = getattr(self.model, "inbatch_sigmoid", None)
        if inbatch_loss == POSITIVE_MEAN_SIGMOID_LOSS and model_settings is None:
            raise ValueError("positive_mean_sigmoid trainer requires model.inbatch_sigmoid")
        if inbatch_loss == LEGACY_INBATCH_LOSS and model_settings is not None:
            raise ValueError("model.inbatch_sigmoid requires the positive_mean_sigmoid trainer")
        self.inbatch_sigmoid_settings = (
            None if model_settings is None else validate_inbatch_sigmoid_settings(model_settings))
        self.inbatch_calibration_receipt = None
        self._inbatch_epoch_metrics = None
        self._inbatch_epoch_audits = []
        self.stage_summaries = {}
        self.expected_epoch_counts = None
        self.epoch_counts = []
        self.retrieval_validator = retrieval_validator
        self.record_resources = record_resources
        self.weight_averaging = validate_weight_averaging_settings(weight_averaging)
        
        os.makedirs(self.save_dir, exist_ok=True)

    @staticmethod
    def _bind_validator_state(validator, state_sha, *, kind, epoch, artifact):
        binder = getattr(validator, "bind_model_state", None)
        if binder is not None:
            binder(state_sha, checkpoint_kind=kind, epoch=epoch, artifact=artifact)

    @property
    def _uses_inbatch_sigmoid(self):
        return getattr(self, "inbatch_loss", LEGACY_INBATCH_LOSS) == POSITIVE_MEAN_SIGMOID_LOSS

    def _raw_query_indices(self, batch, count):
        raw = getattr(batch, "raw_query_indices", None)
        if raw is None:
            raw = getattr(batch, "raw_query_index", None)
        if raw is None:
            raise ValueError("A29 calibration batch is missing bound raw query indices")
        if not isinstance(raw, torch.Tensor) or raw.ndim != 1 or len(raw) != count:
            raise ValueError("A29 calibration batch must expose one raw query index per query")
        if raw.device.type != "cpu" or raw.dtype != torch.long:
            raise ValueError("A29 calibration raw query indices must be CPU int64")
        return raw.detach().numpy().astype(np.int64, copy=True)

    def _write_inbatch_calibration(self, logits, positive_mask, scale, batch, root, residual):
        directory = Path(self.save_dir) / "inbatch_sigmoid_calibration"
        directory.mkdir(exist_ok=True)
        npz_path = directory / "first_train_batch.npz"
        json_path = directory / "calibration.json"
        raw_query_indices = self._raw_query_indices(batch, logits.shape[0])
        scale_parameter = getattr(self.model, "logit_scale", None)
        if npz_path.exists() or json_path.exists():
            raise FileExistsError("A29 first-batch calibration receipt already exists")
        with npz_path.open("xb") as handle:
            np.savez(
                handle,
                raw_query_indices=raw_query_indices,
                logits=logits.detach().cpu().numpy(),
                positive_mask=positive_mask.detach().cpu().numpy().astype(np.bool_, copy=False),
            )
        npz_sha = sha256_file(npz_path)
        counts = positive_mask.sum(dim=1).detach().cpu().numpy().astype(np.int64)
        applied_bias = float(self.model.inbatch_bias.detach().cpu().item())
        applied_shift = logits.detach().cpu().to(torch.float64) + applied_bias
        positive = positive_mask.detach().cpu()
        negative = ~positive
        weights = positive.to(torch.float64) / torch.as_tensor(counts, dtype=torch.float64).unsqueeze(1)
        applied_residual = float((
            weights * (torch.sigmoid(applied_shift) - 1.0)
            + negative.to(torch.float64) * torch.sigmoid(applied_shift)
        ).sum().item())
        payload = {
            "state": "complete_first_train_batch_bias_calibration",
            "loss": self.inbatch_loss,
            "model_variant": "plain_gine",
            "reduction": self.inbatch_sigmoid_settings["reduction"],
            "bias_initialization": self.inbatch_sigmoid_settings["bias_initialization"],
            "calibration_steps": self.inbatch_sigmoid_settings["calibration_steps"],
            "bracket_margin": 80.0,
            "raw_query_indices": raw_query_indices.tolist(),
            "batch_size": int(logits.shape[0]),
            "positive_pairs": int(positive_mask.sum().item()),
            "negative_pairs": int((~positive_mask).sum().item()),
            "positive_count_min": int(counts.min()),
            "positive_count_max": int(counts.max()),
            "positive_count_mean": float(counts.mean()),
            "bias_root_float64": float(root),
            "root_residual_float64": float(residual),
            "bias_applied_float32": applied_bias,
            "applied_residual_float64": applied_residual,
            "scale": float(scale.detach().cpu().item()),
            "logits_dtype": str(logits.detach().cpu().numpy().dtype),
            "score_semantics": "normalized_f_spec_matmul_normalized_f_mol_transpose_times_model_get_logit_scale",
            "scale_provenance": {
                "parameter": "logit_scale",
                "parameter_dtype": str(scale_parameter.dtype if scale_parameter is not None else scale.dtype),
                "parameter_value": (None if scale_parameter is None
                                    else float(scale_parameter.detach().cpu().item())),
                "operation": "torch.exp",
                "clamp_max": 100,
            },
            "weight_definition": "positive=M/m_i, negative=1, aggregate=pair_sum/B",
            "npz": {"path": str(npz_path.resolve()), "sha256": npz_sha},
        }
        with json_path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        self.inbatch_calibration_receipt = {
            "path": str(json_path.resolve()),
            "sha256": sha256_file(json_path),
            **payload,
        }

    def _calibrate_first_batch(self, logits, positive_mask, scale, batch):
        if bool(self.model.inbatch_bias_calibrated.item()):
            return
        settings = self.inbatch_sigmoid_settings
        root, residual = calibrate_positive_mean_sigmoid_bias(
            logits.detach(), positive_mask.detach(), steps=settings["calibration_steps"])
        with torch.no_grad():
            self.model.inbatch_bias.copy_(torch.tensor(root, dtype=torch.float32, device=self.device))
            self.model.inbatch_bias_calibrated.fill_(True)
        self._write_inbatch_calibration(logits, positive_mask, scale, batch, root, residual)

    def _old_softmax_counterfactual(self, logits, positive_mask):
        counts = positive_mask.sum(dim=1).to(dtype=logits.dtype).clamp_min(1)
        weights = positive_mask.to(dtype=logits.dtype) / counts.unsqueeze(1)
        positive_float = positive_mask.to(dtype=logits.dtype)
        baseline = weights
        positive_mass = (torch.softmax(logits, dim=1) * positive_float).sum(dim=1)
        positive_loss = -(weights * torch.log_softmax(logits, dim=1)).sum() / logits.shape[0]
        repulsion_s2m = ((torch.softmax(logits, dim=1) - baseline).clamp_min(0) * positive_float).sum()
        repulsion_m2s = ((torch.softmax(logits.T, dim=1) - baseline.T).clamp_min(0) * positive_float.T).sum()
        denominator = float(logits.shape[0])
        return (float(positive_loss.detach()), float(positive_mass.mean().detach()),
                float((repulsion_s2m / denominator).detach()),
                float((repulsion_m2s / denominator).detach()))

    def _record_inbatch_batch(self, logits, positive_mask, components):
        if self._inbatch_epoch_metrics is None:
            return
        metrics = self._inbatch_epoch_metrics
        batch_size = logits.shape[0]
        counts = components["positive_counts"].detach().cpu().tolist()
        old_loss, old_mass, repulsion_s2m, repulsion_m2s = self._old_softmax_counterfactual(
            logits.detach(), positive_mask.detach())
        metrics["batches"] += 1
        metrics["queries"] += batch_size
        metrics["positive_loss_sum"] += float(components["positive_loss"].detach()) * batch_size
        metrics["negative_loss_sum"] += float(components["negative_loss"].detach()) * batch_size
        metrics["loss_sum"] += float(components["loss"].detach()) * batch_size
        metrics["positive_pairs"] += components["positive_pairs"]
        metrics["negative_pairs"] += components["negative_pairs"]
        metrics["old_softmax_positive_loss_sum"] += old_loss * batch_size
        metrics["old_softmax_positive_mass_sum"] += old_mass * batch_size
        metrics["old_softmax_repulsion_s2m_sum"] += repulsion_s2m * batch_size
        metrics["old_softmax_repulsion_m2s_sum"] += repulsion_m2s * batch_size
        metrics["positive_counts"].extend(int(value) for value in counts)
        for value in counts:
            key = str(int(value))
            metrics["positive_count_histogram"][key] = metrics["positive_count_histogram"].get(key, 0) + 1

    def _finish_inbatch_epoch(self, stage_name, epoch, bias_start):
        if self._inbatch_epoch_metrics is None:
            return None
        metrics = self._inbatch_epoch_metrics
        counts = metrics.pop("positive_counts")
        histogram = metrics.pop("positive_count_histogram")
        if not counts:
            raise RuntimeError("A29 training epoch had no in-batch rows")
        record = {
            "stage": stage_name,
            "epoch": epoch,
            "loss": metrics.pop("loss_sum") / metrics["queries"],
            "positive_loss": metrics.pop("positive_loss_sum") / metrics["queries"],
            "negative_loss": metrics.pop("negative_loss_sum") / metrics["queries"],
            "positive_pairs": metrics.pop("positive_pairs"),
            "negative_pairs": metrics.pop("negative_pairs"),
            "positive_count_min": min(counts),
            "positive_count_max": max(counts),
            "positive_count_mean": sum(counts) / len(counts),
            "positive_count_histogram": histogram,
            "old_softmax_positive_loss": metrics.pop("old_softmax_positive_loss_sum") / metrics["queries"],
            "old_softmax_positive_mass": metrics.pop("old_softmax_positive_mass_sum") / metrics["queries"],
            "old_softmax_positive_repulsion_s2m": (
                metrics.pop("old_softmax_repulsion_s2m_sum") / metrics["queries"]),
            "old_softmax_positive_repulsion_m2s": (
                metrics.pop("old_softmax_repulsion_m2s_sum") / metrics["queries"]),
            "bias_start": float(bias_start),
            "bias_end": float(self.model.inbatch_bias.detach().cpu().item()),
            "bias_calibrated": bool(self.model.inbatch_bias_calibrated.item()),
            "scale": float(self.model.get_logit_scale().detach().cpu().item()),
            "batches": metrics.pop("batches"),
            "queries": metrics.pop("queries"),
        }
        if metrics:
            raise RuntimeError(f"Unexpected A29 epoch audit fields: {sorted(metrics)}")
        self._inbatch_epoch_metrics = None
        return record

    def _write_inbatch_epoch_audit(self, record):
        directory = Path(self.save_dir) / "inbatch_sigmoid"
        directory.mkdir(exist_ok=True)
        path = directory / f"{record['stage']}_epoch{record['epoch']:03d}.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, allow_nan=False)
            handle.write("\n")
        record["path"] = str(path.resolve())
        record["sha256"] = sha256_file(path)

    def _inbatch_training_loss(self, f_spec, f_mol, scale, labels, batch):
        if not self._uses_inbatch_sigmoid:
            return self.criterion(f_spec, f_mol, scale, labels), None
        logits = self.criterion.compute_logits(f_spec, f_mol, scale, validate_finite=True)
        positive_mask = self.criterion._build_positive_mask(labels, logits.shape[0], logits.device)
        if not bool(self.model.inbatch_bias_calibrated.item()):
            self._calibrate_first_batch(logits, positive_mask, scale, batch)
        loss, components = self.criterion(
            f_spec, f_mol, scale, labels, bias=self.model.inbatch_bias, logits=logits,
            return_components=True)
        self._record_inbatch_batch(logits, positive_mask, components)
        return loss, components

    def training_batch_loss(self, batch):
        (f_spec, f_mol, scale), labels, count = forward_alignment_batch(self.model, batch, self.device)
        loss, _ = self._inbatch_training_loss(f_spec, f_mol, scale, labels, batch)
        return loss, count

    def after_backward(self, gradient_norm):
        """Optional diagnostics after the inherited global clipping operation."""

    def train_epoch(self, optimizer, epoch, stage_name):
        self.model.train()
        bias_start = (float(self.model.inbatch_bias.detach().cpu().item())
                      if self._uses_inbatch_sigmoid else None)
        if self._uses_inbatch_sigmoid:
            self._inbatch_epoch_metrics = {
                "batches": 0, "queries": 0, "loss_sum": 0.0,
                "positive_loss_sum": 0.0, "negative_loss_sum": 0.0,
                "positive_pairs": 0, "negative_pairs": 0,
                "old_softmax_positive_loss_sum": 0.0,
                "old_softmax_positive_mass_sum": 0.0,
                "old_softmax_repulsion_s2m_sum": 0.0,
                "old_softmax_repulsion_m2s_sum": 0.0,
                "positive_counts": [],
                "positive_count_histogram": {},
            }
        total_loss = 0
        seen = 0
        pbar = tqdm(self.train_loader, desc=f"[{stage_name}] Epoch {epoch} Training", ascii=True)
        
        for batch in pbar:
            optimizer.zero_grad()
            loss, query_count = self.training_batch_loss(batch)
            if self.expected_epoch_counts is not None and not torch.isfinite(loss):
                raise RuntimeError("Non-finite formal alignment training loss")
            
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.after_backward(gradient_norm)
            optimizer.step()
            
            total_loss += loss.item()
            seen += query_count
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        if self.expected_epoch_counts is not None:
            if seen != self.expected_epoch_counts["train"]:
                raise RuntimeError(f"Incomplete alignment epoch: trained {seen} spectra")
            self.epoch_counts.append({"stage": stage_name, "epoch": epoch, "train": seen})
            batch_audit = getattr(self.train_loader.batch_sampler, "last_audit", None)
            if batch_audit is not None:
                if batch_audit["queries"] != seen or batch_audit["unique_queries"] != seen:
                    raise RuntimeError("Training sampler coverage differs from observed query count")
                self.epoch_counts[-1]["batching"] = dict(batch_audit)
            logging.info("Formal alignment epoch %s trained all %s spectra", epoch, seen)
        audit = self._finish_inbatch_epoch(stage_name, epoch, bias_start)
        if audit is not None:
            self._write_inbatch_epoch_audit(audit)
            self._inbatch_epoch_audits.append(audit)
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self, epoch, stage_name):
        self.model.eval()
        total_loss = 0
        seen = 0
        metadata = getattr(self.val_loader.dataset, 'spectrum_metadata', None)
        condition_metadata = getattr(self.val_loader.dataset, 'spectrum_condition_metadata', None)
        adduct_queries = []
        condition_queries = []
        pbar = tqdm(self.val_loader, desc=f"[{stage_name}] Epoch {epoch} Validation", ascii=True)
        
        for batch in pbar:
            if condition_metadata is not None:
                if not isinstance(batch, SpectrumConditionAlignmentBatch):
                    raise ValueError('Validation lost its bound spectrum condition input')
                validate_bound_spectrum_conditions(condition_metadata, batch.raw_query_indices,
                                                  batch.adduct_ids, batch.collision_energy,
                                                  batch.collision_energy_known)
                condition_queries.extend(batch.raw_query_indices.tolist())
            elif metadata is not None:
                if not isinstance(batch, AdductAlignmentBatch):
                    raise ValueError('Validation lost its bound adduct input')
                validate_bound_adducts(metadata, batch.raw_query_indices, batch.adduct_ids)
                adduct_queries.extend(batch.raw_query_indices.tolist())
            elif isinstance(batch, (AdductAlignmentBatch, SpectrumConditionAlignmentBatch)):
                raise ValueError('Unbound validation adduct input')
            (f_spec, f_mol, scale), labels, count = forward_alignment_batch(self.model, batch, self.device)
            if self._uses_inbatch_sigmoid:
                loss = self.criterion(f_spec, f_mol, scale, labels, bias=self.model.inbatch_bias)
            else:
                loss = self.criterion(f_spec, f_mol, scale, labels)
            if self.expected_epoch_counts is not None and not torch.isfinite(loss):
                raise RuntimeError("Non-finite formal alignment validation loss")
            
            total_loss += loss.item()
            seen += count
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        if metadata is not None and sorted(adduct_queries) != metadata.raw_query_indices.tolist():
            raise RuntimeError('Adduct validation did not visit each eligible query exactly once')
        if condition_metadata is not None and sorted(condition_queries) != condition_metadata.raw_query_indices.tolist():
            raise RuntimeError('Spectrum condition validation did not visit each eligible query exactly once')
        if self.expected_epoch_counts is not None:
            if seen != self.expected_epoch_counts["val"]:
                raise RuntimeError(f"Incomplete alignment validation: evaluated {seen} spectra")
            self.epoch_counts[-1]["val"] = seen
            logging.info("Formal alignment epoch %s validated all %s spectra", epoch, seen)
        return total_loss / len(self.val_loader)

    def fit(self, epochs: int, optimizer: torch.optim.Optimizer, scheduler=None, stage_name="Stage", patience=5):
        best_val_loss = float('inf')
        best_epoch = None
        best_model_state = None
        patience_counter = 0
        stop_epoch = 0
        early_stopped = False
        validator = getattr(self, "retrieval_validator", None)
        record_resources = getattr(self, "record_resources", False)
        best_retrieval = None
        retrieval_history = []
        frontier = []
        resource_profiles = []
        averager = None
        weight_averaging = validate_weight_averaging_settings(getattr(self, "weight_averaging", None))
        if weight_averaging["enabled"]:
            if stage_name != weight_averaging["stage"]:
                raise ValueError("A23 weight averaging is bound to stage2")
            averager = EpochWeightAverager(self.model, self.save_dir, stage_name, weight_averaging["window_size"])
        
        for epoch in range(1, epochs + 1):
            stop_epoch = epoch
            resources = EpochResources(self.model, self.device) if record_resources else None
            train_loss = self.train_epoch(optimizer, epoch, stage_name)
            if resources is not None:
                resources.phase("train")
            averaged_epoch = None
            selection_state = self.model.state_dict()
            selection_kind = "student"
            if averager is not None:
                averaged_epoch = averager.capture(epoch)
                selection_state = averaged_epoch.state_dict
                selection_kind = "fixed_window_mean"
            selection_sha = state_tensor_sha256(selection_state) if averager is not None else None
            artifact = f"validation_retrieval/{stage_name}_epoch{epoch:03d}.pt" if averager is not None else None
            if averager is not None:
                self._bind_validator_state(validator, selection_sha, kind=selection_kind, epoch=epoch, artifact=artifact)
            if averaged_epoch is not None:
                student_model = self.model
                evaluation_model = deepcopy(student_model)
                evaluation_model.load_state_dict(selection_state, strict=True)
                try:
                    with preserve_process_state(student_model):
                        self.model = evaluation_model
                        val_loss = self.validate(epoch, stage_name)
                        if resources is not None:
                            resources.phase("contrastive_validation")
                        retrieval = validator(evaluation_model, self.device, epoch, stage_name) if validator is not None else None
                finally:
                    self.model = student_model
                student_model.eval()
                del evaluation_model
            else:
                val_loss = self.validate(epoch, stage_name)
                if resources is not None:
                    resources.phase("contrastive_validation")
                retrieval = validator(self.model, self.device, epoch, stage_name) if validator is not None else None
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise RuntimeError("Non-finite alignment epoch loss; refusing checkpoint selection")
            if resources is not None:
                resources.phase("retrieval_validation")
            if retrieval is not None:
                metrics = ("top1", "top5", "top10", "top20", "mrr")
                if any(not math.isfinite(retrieval[key]) or not 0 <= retrieval[key] <= 1 for key in metrics):
                    raise RuntimeError("Invalid retrieval metrics; refusing checkpoint selection")
                record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **retrieval}
                if averaged_epoch is not None:
                    record.update(checkpoint_kind=selection_kind, selection_state_tensor_sha256=selection_sha,
                                  validation_artifact=artifact)
                    record["weight_averaging_epoch"] = averaged_epoch.epoch
                    record["mean_validation_artifact"] = artifact
                vector = tuple(retrieval[key] for key in metrics)
                dominated = any(all(item["metrics"][key] >= retrieval[key] for key in metrics) for item in frontier)
                if not dominated:
                    frontier = [item for item in frontier if not all(retrieval[key] >= item["metrics"][key] for key in metrics)]
                    # Keep earlier candidate files as provenance even when they leave the frontier.
                    candidate_path = Path(self.save_dir) / f"candidate_{stage_name}_epoch{epoch:03d}.pth"
                    torch.save(selection_state, candidate_path)
                    frontier.append({"epoch": epoch, "checkpoint": candidate_path.name,
                                     "metrics": dict(zip(metrics, vector, strict=True))})
                    record["candidate_checkpoint"] = candidate_path.name
                retrieval_history.append(record)
            
            logging.info(f"[{stage_name}] Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
            
            if scheduler is not None:
                scheduler.step()
                
            improved = (val_loss < best_val_loss if retrieval is None else
                        best_retrieval is None or (retrieval["top1"], retrieval["mrr"]) > (best_retrieval["top1"], best_retrieval["mrr"]))
            if improved:
                best_val_loss = val_loss
                best_retrieval = retrieval
                best_epoch = epoch
                best_model_state = deepcopy(selection_state)
                patience_counter = 0 # reset patience
                
                save_path = os.path.join(self.save_dir, f"best_model_{stage_name.replace(' ', '_')}.pth")
                torch.save(best_model_state, save_path)
                logging.info("--> Saved best model: val_loss=%.4f retrieval=%s to %s", val_loss, retrieval, save_path)
            else:
                patience_counter += 1
                logging.info(f"EarlyStopping counter: {patience_counter} out of {patience}")
                if patience_counter >= patience:
                    logging.info("Early stopping triggered.")
                    early_stopped = True
            if resources is not None:
                observed = self.epoch_counts[-1] if self.expected_epoch_counts is not None else None
                profile = {"stage": stage_name, "epoch": epoch, **resources.finish(observed)}
                directory = Path(self.save_dir) / "resources"
                directory.mkdir(exist_ok=True)
                path = directory / f"{stage_name}_epoch{epoch:03d}.json"
                with path.open("x") as handle:
                    json.dump(profile, handle, indent=2, allow_nan=False)
                    handle.write("\n")
                resource_profiles.append(profile)
                logging.info("Epoch resource measurement: %s", json.dumps(profile, allow_nan=False))
            if early_stopped:
                break
                
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        self.stage_summaries[stage_name] = {
            "metric_for_best": "validation_top1_then_mrr" if validator is not None else "validation_contrastive_loss",
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "stop_epoch": stop_epoch,
            "early_stopped": early_stopped,
            "configured_epochs": epochs,
            "patience": patience,
        }
        if self._uses_inbatch_sigmoid:
            self.stage_summaries[stage_name]["inbatch_sigmoid"] = {
                "loss": self.inbatch_loss,
                "settings": dict(self.inbatch_sigmoid_settings),
                "calibration": self.inbatch_calibration_receipt,
                "epochs": [record for record in self._inbatch_epoch_audits
                            if record["stage"] == stage_name],
            }
        if validator is not None:
            self.stage_summaries[stage_name].update(best_retrieval=best_retrieval,
                                                   retrieval_history=retrieval_history, pareto_frontier=frontier)
        if averager is not None:
            self.stage_summaries[stage_name]["best_state_tensor_sha256"] = (
                None if best_model_state is None else state_tensor_sha256(best_model_state)
            )
            self.stage_summaries[stage_name]["weight_averaging"] = averager.summary()
        if record_resources:
            self.stage_summaries[stage_name]["resource_profiles"] = resource_profiles
            
        return best_val_loss
