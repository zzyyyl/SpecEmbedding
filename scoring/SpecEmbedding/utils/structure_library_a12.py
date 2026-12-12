"""Frozen A12 encoding for structure-library candidate ranking.

This adapter reconstructs the selected seed-42, epoch-22 A12 model from its
checkpoint and selection record. It deliberately exposes chunk-sized encoding
operations: callers own the stream order and must stop on any failed molecule
or shape. The score is the unscaled dot product of the two normalized float32
tower embeddings, matching ``AlignmentRetrievalValidator``.

Score compatibility checks in this module only compare caller-supplied
reference pairs under caller-supplied tolerances. They do not establish score
calibration for a new candidate pool.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from rdkit import rdBase
from torch_geometric.data import Batch

from SpecEmbedding.data.graph_utils import smiles_to_graph
from SpecEmbedding.data.tokenizer import Tokenizer
from SpecEmbedding.utils.formal_alignment import build_formal_alignment, formal_model_type
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.structure_library_a12_spec import (
    A12_BEST_EPOCH,
    A12_CHECKPOINT_SHA256,
    A12_EMBEDDING_DIM,
    A12_SEED,
    A12_SELECTION_SHA256,
    A12_TOKENIZER_MAX_LEN,
    FROZEN_A12_MODEL_CONFIG,
)

_A12_MODEL_CONFIG_JSON = json.dumps(FROZEN_A12_MODEL_CONFIG, sort_keys=True, separators=(",", ":"))


class A12AdapterError(ValueError):
    """Base error for a failed frozen-A12 binding or encoding operation."""


class A12BindingError(A12AdapterError):
    """The checkpoint, selection record, or frozen construction does not match."""


class A12BatchError(A12AdapterError):
    """An input batch exceeded its explicit bound or had an invalid shape."""


class A12GraphError(A12AdapterError):
    """A source molecule could not be encoded without dropping or reordering it."""


@dataclass(frozen=True)
class A12ExpectedBinding:
    """Caller-pinned A12 artifact identity and selection fields.

    All identity fields are required. ``rdkit_version`` is read from the
    selected record only after its expected SHA-256 has matched, then checked
    against the running RDKit version before any graph is built.
    """

    checkpoint_sha256: str
    selection_sha256: str
    seed: int
    best_epoch: int

    def __post_init__(self) -> None:
        for field_name in ("checkpoint_sha256", "selection_sha256"):
            value = getattr(self, field_name)
            if (not isinstance(value, str) or len(value) != 64
                    or set(value) - set("0123456789abcdef")):
                raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")
        if self.checkpoint_sha256 != A12_CHECKPOINT_SHA256:
            raise ValueError("Expected checkpoint SHA-256 is not the fixed A12 epoch-22 artifact")
        if self.selection_sha256 != A12_SELECTION_SHA256:
            raise ValueError("Expected selection SHA-256 is not the fixed A12 selection record")
        if type(self.seed) is not int or self.seed != A12_SEED:
            raise ValueError(f"A12 seed must be explicitly bound to {A12_SEED}")
        if type(self.best_epoch) is not int or self.best_epoch != A12_BEST_EPOCH:
            raise ValueError(f"A12 selected epoch must be explicitly bound to {A12_BEST_EPOCH}")


@dataclass(frozen=True)
class A12EncodingLimits:
    """Explicit per-call memory/shape bounds; no automatic chunk splitting."""

    max_spectra_per_batch: int
    max_raw_peaks_per_spectrum: int
    max_graphs_per_batch: int
    max_nodes_per_graph: int
    max_nodes_per_batch: int
    max_edges_per_batch: int
    max_smiles_chars: int
    max_reference_pairs: int

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be an explicitly supplied positive integer")


@dataclass(frozen=True)
class A12ScoreReference:
    """One supplied spectrum/source-SMILES pair and its archived score."""

    spectrum: Any
    source_smiles: str
    expected_score: float
    label: str


@dataclass(frozen=True)
class A12ScoreReferenceResult:
    label: str
    expected_score: float
    observed_score: float
    absolute_error: float
    within_tolerance: bool


@dataclass(frozen=True)
class A12ScoreCompatibilityReport:
    pair_count: int
    absolute_tolerance: float
    relative_tolerance: float
    passed: bool
    maximum_absolute_error: float
    pairs: tuple[A12ScoreReferenceResult, ...]


def _expected_value_at_path(value: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = value
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise A12BindingError(f"Selection record is missing required field {dotted_path!r}")
        current = current[part]
    return current


def _canonical_model_config() -> dict[str, Any]:
    return json.loads(_A12_MODEL_CONFIG_JSON)


def _validate_model_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise A12BindingError("Selection model_config must be an object")
    try:
        model_type = formal_model_type(value)
    except Exception as error:
        raise A12BindingError(f"Unsupported or incomplete A12 model configuration: {error}") from error
    if model_type != "gine":
        raise A12BindingError(f"Frozen A12 requires the plain GINE model, got {model_type!r}")
    normalized = dict(value)
    explicit_type = normalized.pop("type", "gine")
    if explicit_type != "gine" or normalized != _canonical_model_config():
        raise A12BindingError("Selection model_config differs from the frozen A12 construction")
    return value


def _validate_selection(selection: Any, binding: A12ExpectedBinding, *, checkpoint_path: Path) -> dict[str, Any]:
    if not isinstance(selection, dict):
        raise A12BindingError("A12 selection record must be a JSON object")
    required = (
        "checkpoint_sha256",
        "seed",
        "stages.stage2.best_epoch",
        "checkpoint",
        "model_config",
        "config_snapshot.model",
        "config_snapshot.data.tokenizer",
        "graph_policy",
        "rdkit_version",
    )
    for path in required:
        _expected_value_at_path(selection, path)

    if selection["checkpoint_sha256"] != binding.checkpoint_sha256:
        raise A12BindingError("Selection checkpoint digest differs from the expected frozen A12 digest")
    if type(selection["seed"]) is not int or selection["seed"] != binding.seed:
        raise A12BindingError("Selection seed differs from the explicitly expected A12 seed")
    best_epoch = selection["stages"]["stage2"]["best_epoch"]
    if type(best_epoch) is not int or best_epoch != binding.best_epoch:
        raise A12BindingError("Selection stage2 best_epoch differs from the explicitly expected A12 epoch")
    if not isinstance(selection["checkpoint"], str) or Path(selection["checkpoint"]).name != "best_model_stage2.pth":
        raise A12BindingError("Selection does not name the canonical best_model_stage2.pth artifact")
    if checkpoint_path.name != "best_model_stage2.pth":
        raise A12BindingError("Checkpoint path must identify best_model_stage2.pth")

    model_config = _validate_model_config(selection["model_config"])
    if selection["config_snapshot"]["model"] != model_config:
        raise A12BindingError("Selection model_config differs from its frozen config_snapshot")
    if selection["graph_policy"] != "rdkit_sanitized":
        raise A12BindingError("Selection graph policy is not rdkit_sanitized")
    if model_config["mol_encoder"]["graph_policy"] != "rdkit_sanitized":
        raise A12BindingError("A12 molecule model_config is not bound to rdkit_sanitized")
    if selection["rdkit_version"] != rdBase.rdkitVersion:
        raise A12BindingError(
            "Running RDKit version differs from the SHA-bound A12 selection record: "
            f"expected {selection['rdkit_version']!r}, observed {rdBase.rdkitVersion!r}"
        )

    tokenizer_config = selection["config_snapshot"]["data"]["tokenizer"]
    if (not isinstance(tokenizer_config, dict)
            or set(tokenizer_config) != {"max_len", "show_progress_bar"}
            or type(tokenizer_config["max_len"]) is not int
            or tokenizer_config["max_len"] != A12_TOKENIZER_MAX_LEN
            or type(tokenizer_config["show_progress_bar"]) is not bool):
        raise A12BindingError("Selection tokenizer configuration differs from the frozen A12 tokenizer")
    return {
        "checkpoint_sha256": binding.checkpoint_sha256,
        "selection_sha256": binding.selection_sha256,
        "seed": binding.seed,
        "best_epoch": binding.best_epoch,
        "model_config": json.loads(json.dumps(model_config)),
        "tokenizer_config": dict(tokenizer_config),
        "rdkit_version": rdBase.rdkitVersion,
        "graph_policy": "rdkit_sanitized",
    }


class A12FrozenEncoder:
    """Explicit-device inference adapter for the frozen A12 checkpoint."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        limits: A12EncodingLimits,
        binding_receipt: Mapping[str, Any],
    ) -> None:
        self.model = model
        self.device = device
        self.limits = limits
        self.binding_receipt = dict(binding_receipt)
        self.tokenizer = Tokenizer(max_len=A12_TOKENIZER_MAX_LEN, show_progress_bar=False)
        self.model.eval()

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device,
        expected: A12ExpectedBinding,
        limits: A12EncodingLimits,
    ) -> "A12FrozenEncoder":
        """Verify and load a real checkpoint with an explicit execution device."""
        if device is None:
            raise ValueError("An explicit device is required for frozen A12 inference")
        if not isinstance(expected, A12ExpectedBinding):
            raise TypeError("expected must be an A12ExpectedBinding")
        if not isinstance(limits, A12EncodingLimits):
            raise TypeError("limits must be an A12EncodingLimits")
        device = torch.device(device)
        if device.type == "cuda":
            if device.index is None:
                raise ValueError("CUDA device must name an explicit index, such as cuda:0")
            if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
                raise RuntimeError(f"Requested CUDA device {device} is unavailable")
        elif device.type != "cpu":
            raise ValueError(f"Unsupported inference device: {device}")

        checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        selection_path = checkpoint_path.parent / "alignment_selection.json"
        if not checkpoint_path.is_file() or not selection_path.is_file():
            raise FileNotFoundError("A12 checkpoint and sibling alignment_selection.json are both required")

        before_checkpoint_sha = sha256_file(checkpoint_path)
        before_selection_sha = sha256_file(selection_path)
        if before_checkpoint_sha != expected.checkpoint_sha256:
            raise A12BindingError("Checkpoint SHA-256 differs from the explicitly expected frozen A12 digest")
        if before_selection_sha != expected.selection_sha256:
            raise A12BindingError("Selection SHA-256 differs from the explicitly expected frozen A12 digest")
        try:
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise A12BindingError(f"Could not read the A12 selection record: {error}") from error
        receipt = _validate_selection(selection, expected, checkpoint_path=checkpoint_path)
        receipt["checkpoint_path"] = str(checkpoint_path)
        receipt["selection_path"] = str(selection_path.resolve())

        model = build_formal_alignment(receipt["model_config"])
        try:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except Exception as error:
            raise A12BindingError(f"Could not safely load the A12 state dictionary: {error}") from error
        if (not isinstance(state, dict) or not state
                or any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
                       for key, value in state.items())):
            raise A12BindingError("Checkpoint must contain only a nonempty tensor state dictionary")
        try:
            model.load_state_dict(state, strict=True)
        except Exception as error:
            raise A12BindingError(f"A12 state dictionary failed strict model loading: {error}") from error

        if (sha256_file(checkpoint_path) != before_checkpoint_sha
                or sha256_file(selection_path) != before_selection_sha):
            raise A12BindingError("A12 checkpoint or selection record changed during loading")
        model = model.to(device).eval()
        return cls(model, device=device, limits=limits, binding_receipt=receipt)

    def _check_spectrum_batch(self, spectra: Sequence[Any]) -> None:
        if not isinstance(spectra, Sequence) or isinstance(spectra, (str, bytes)) or not spectra:
            raise A12BatchError("Spectrum input must be a nonempty ordered sequence")
        if len(spectra) > self.limits.max_spectra_per_batch:
            raise A12BatchError(
                f"Spectrum batch has {len(spectra)} rows; limit is {self.limits.max_spectra_per_batch}"
            )
        for index, spectrum in enumerate(spectra):
            try:
                peak_count = len(spectrum.peaks.mz)
            except Exception as error:
                raise A12BatchError(f"Spectrum row {index} has no readable peak array") from error
            if peak_count < 1 or peak_count > self.limits.max_raw_peaks_per_spectrum:
                raise A12BatchError(
                    f"Spectrum row {index} has {peak_count} raw peaks; allowed range is "
                    f"1..{self.limits.max_raw_peaks_per_spectrum}"
                )

    @torch.inference_mode()
    def encode_spectra(self, spectra: Sequence[Any]) -> torch.Tensor:
        """Tokenize with the historical A12 Tokenizer and return CPU float32 vectors."""
        self._check_spectrum_batch(spectra)
        expected_smiles = [spectrum.get("smiles") for spectrum in spectra]
        try:
            sequences = self.tokenizer.tokenize_sequence(spectra)
        except Exception as error:
            raise A12BatchError(f"Historical A12 spectrum tokenization failed: {error}") from error
        if (len(sequences) != len(spectra)
                or [sequence["smiles"] for sequence in sequences] != expected_smiles):
            raise A12BatchError("Historical spectrum tokenization changed query count or order")
        try:
            mz = torch.as_tensor(np.stack([sequence["mz"] for sequence in sequences]), dtype=torch.float32,
                                 device=self.device)
            intensity = torch.as_tensor(
                np.stack([sequence["intensity"] for sequence in sequences]), dtype=torch.float32,
                device=self.device,
            )
            mask = torch.as_tensor(np.stack([sequence["mask"] for sequence in sequences]), dtype=torch.bool,
                                   device=self.device)
        except Exception as error:
            raise A12BatchError(f"Historical token sequence has an invalid shape: {error}") from error
        if (mz.shape != intensity.shape or mz.shape != mask.shape
                or mz.ndim != 2 or mz.shape[0] != len(spectra)
                or mz.shape[1] != A12_TOKENIZER_MAX_LEN or mask[:, 0].any()
                or not torch.isfinite(mz).all() or not torch.isfinite(intensity).all()):
            raise A12BatchError("Tokenized spectrum batch violates the frozen A12 shape/finite-value contract")
        try:
            encoded = self.model.encode_spec(mz, intensity, mask, normalize=True).float()
        except Exception as error:
            raise A12BatchError(f"A12 spectrum tower failed on the bounded token batch: {error}") from error
        return self._validated_embeddings(encoded, len(spectra), "spectrum").cpu()

    @torch.inference_mode()
    def encode_molecule_chunk(self, source_smiles: Sequence[str]) -> torch.Tensor:
        """Encode one ordered chunk of exact source SMILES; any bad row fails the chunk."""
        if (not isinstance(source_smiles, Sequence) or isinstance(source_smiles, (str, bytes))
                or not source_smiles):
            raise A12BatchError("Molecule input must be a nonempty ordered sequence of source SMILES")
        if len(source_smiles) > self.limits.max_graphs_per_batch:
            raise A12BatchError(
                f"Molecule chunk has {len(source_smiles)} rows; limit is {self.limits.max_graphs_per_batch}"
            )
        graphs = []
        total_nodes = 0
        total_edges = 0
        for index, source in enumerate(source_smiles):
            if not isinstance(source, str) or not source or len(source) > self.limits.max_smiles_chars:
                raise A12GraphError(
                    f"Source SMILES at chunk row {index} is empty, non-text, or exceeds "
                    f"{self.limits.max_smiles_chars} characters"
                )
            try:
                graph = smiles_to_graph(source, graph_policy="rdkit_sanitized")
            except Exception as error:
                raise A12GraphError(f"Sanitized graph construction failed at chunk row {index}: {error}") from error
            try:
                nodes = int(graph.x.shape[0])
                edges = int(graph.edge_index.shape[1])
                if (graph.x.ndim != 2 or graph.x.shape[1] != 6 or graph.x.dtype != torch.long
                        or graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2
                        or graph.edge_index.dtype != torch.long
                        or graph.edge_attr.ndim != 2 or graph.edge_attr.shape != (edges, 3)
                        or graph.edge_attr.dtype != torch.long
                        or graph.graph_size_features.shape != (2,)
                        or graph.graph_size_features.dtype != torch.float32
                        or not torch.isfinite(graph.graph_size_features).all()):
                    raise ValueError("graph tensors do not match the sanitized six-atom/three-bond feature schema")
                if nodes < 1 or nodes > self.limits.max_nodes_per_graph:
                    raise ValueError(
                        f"graph has {nodes} nodes; per-graph limit is {self.limits.max_nodes_per_graph}"
                    )
                if edges < 0:
                    raise ValueError("graph has a negative edge count")
                if graph.edge_index.numel() and (
                        int(graph.edge_index.min()) < 0 or int(graph.edge_index.max()) >= nodes):
                    raise ValueError("graph edge index is outside its node range")
            except Exception as error:
                raise A12GraphError(f"Sanitized graph shape check failed at chunk row {index}: {error}") from error
            total_nodes += nodes
            total_edges += edges
            if total_nodes > self.limits.max_nodes_per_batch:
                raise A12BatchError(
                    f"Molecule chunk exceeds total-node limit {self.limits.max_nodes_per_batch} at row {index}"
                )
            if total_edges > self.limits.max_edges_per_batch:
                raise A12BatchError(
                    f"Molecule chunk exceeds total-edge limit {self.limits.max_edges_per_batch} at row {index}"
                )
            graphs.append(graph)

        try:
            graph_batch = Batch.from_data_list(graphs).to(self.device)
            encoded = self.model.encode_mol(graph_batch, normalize=True).float()
        except Exception as error:
            raise A12GraphError(f"A12 molecule tower failed on the bounded graph chunk: {error}") from error
        return self._validated_embeddings(encoded, len(source_smiles), "molecule").cpu()

    @staticmethod
    def _validated_embeddings(encoded: torch.Tensor, count: int, tower: str) -> torch.Tensor:
        if (not isinstance(encoded, torch.Tensor) or encoded.dtype != torch.float32
                or encoded.shape != (count, A12_EMBEDDING_DIM)
                or not torch.isfinite(encoded).all()):
            raise A12BatchError(
                f"A12 {tower} tower output must be finite float32 with shape "
                f"({count}, {A12_EMBEDDING_DIM})"
            )
        norms = torch.linalg.vector_norm(encoded, ord=2, dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-4, rtol=1e-4):
            raise A12BatchError(f"A12 {tower} tower did not return unit-normalized embeddings")
        return encoded

    @torch.inference_mode()
    def score_embeddings(self, spectrum_embedding: torch.Tensor, molecule_embeddings: torch.Tensor) -> torch.Tensor:
        """Return unscaled cosine dot scores for one query and an ordered molecule chunk."""
        spectrum = torch.as_tensor(spectrum_embedding, dtype=torch.float32)
        molecules = torch.as_tensor(molecule_embeddings, dtype=torch.float32)
        if spectrum.ndim == 2 and spectrum.shape[0] == 1:
            spectrum = spectrum[0]
        if (spectrum.shape != (A12_EMBEDDING_DIM,) or molecules.ndim != 2
                or molecules.shape[1] != A12_EMBEDDING_DIM or len(molecules) < 1
                or len(molecules) > self.limits.max_graphs_per_batch
                or not torch.isfinite(spectrum).all() or not torch.isfinite(molecules).all()):
            raise A12BatchError("Score inputs violate the A12 single-query/ordered-candidate shape contract")
        if not torch.allclose(
            torch.linalg.vector_norm(spectrum),
            torch.ones((), dtype=torch.float32, device=spectrum.device),
            atol=1e-4,
            rtol=1e-4,
        ):
            raise A12BatchError("Spectrum score input is not unit-normalized")
        molecule_norms = torch.linalg.vector_norm(molecules, dim=-1)
        if not torch.allclose(molecule_norms, torch.ones_like(molecule_norms), atol=1e-4, rtol=1e-4):
            raise A12BatchError("Molecule score inputs are not unit-normalized")
        scores = torch.einsum(
            "d,nd->n", spectrum.to(self.device), molecules.to(self.device)
        ).float()
        if not torch.isfinite(scores).all():
            raise A12BatchError("A12 dot scoring produced non-finite values")
        return scores.cpu()

    @torch.inference_mode()
    def score_paired_embeddings(
        self,
        spectrum_embeddings: torch.Tensor,
        molecule_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Return one unscaled dot score per aligned query/candidate pair."""
        spectra = torch.as_tensor(spectrum_embeddings, dtype=torch.float32)
        molecules = torch.as_tensor(molecule_embeddings, dtype=torch.float32)
        if (spectra.ndim != 2 or spectra.shape[1] != A12_EMBEDDING_DIM
                or molecules.shape != spectra.shape or len(spectra) < 1
                or len(spectra) > min(self.limits.max_spectra_per_batch, self.limits.max_graphs_per_batch)
                or not torch.isfinite(spectra).all() or not torch.isfinite(molecules).all()):
            raise A12BatchError("Paired score inputs violate the bounded A12 embedding shape contract")
        spectrum_norms = torch.linalg.vector_norm(spectra, dim=-1)
        molecule_norms = torch.linalg.vector_norm(molecules, dim=-1)
        if (not torch.allclose(spectrum_norms, torch.ones_like(spectrum_norms), atol=1e-4, rtol=1e-4)
                or not torch.allclose(molecule_norms, torch.ones_like(molecule_norms), atol=1e-4, rtol=1e-4)):
            raise A12BatchError("Paired score inputs are not unit-normalized")
        scores = torch.einsum("bd,bd->b", spectra.to(self.device), molecules.to(self.device)).float()
        if not torch.isfinite(scores).all():
            raise A12BatchError("A12 paired dot scoring produced non-finite values")
        return scores.cpu()

    def fixed_shortlist_scorer(
        self,
        spectrum_embedding: torch.Tensor,
        source_smiles_by_identity: Mapping[str, str],
    ):
        """Build a scorer callback accepted by ``rank_and_rerank_query``.

        Candidate IDs only select an exact source SMILES from the caller's
        mapping. Identity strings are never converted into molecular inputs.
        """
        mapping = dict(source_smiles_by_identity)
        if any(not isinstance(key, str) or not key for key in mapping):
            raise ValueError("source_smiles_by_identity keys must be nonempty identity strings")
        if any(not isinstance(value, str) or not value for value in mapping.values()):
            raise ValueError("source_smiles_by_identity values must be exact nonempty source SMILES")

        def score(records):
            records = tuple(records)
            if not records:
                return ()
            if len(records) > self.limits.max_graphs_per_batch:
                raise A12BatchError("Fixed shortlist exceeds the configured graph-count limit")
            if any(not isinstance(record, (tuple, list)) or len(record) != 2 for record in records):
                raise A12BatchError("Fixed shortlist records must be (candidate identity, base score) pairs")
            identities = [record[0] for record in records]
            if any(not isinstance(identity, str) or not identity for identity in identities):
                raise A12BatchError("Fixed shortlist candidate identities must be nonempty strings")
            if len(set(identities)) != len(identities):
                raise A12BatchError("Fixed shortlist contains repeated candidate identities")
            try:
                smiles = [mapping[candidate_id] for candidate_id in identities]
            except KeyError as error:
                raise A12GraphError(
                    f"No exact source SMILES supplied for shortlist identity {error.args[0]!r}"
                ) from error
            encoded = self.encode_molecule_chunk(smiles)
            return tuple(float(value) for value in self.score_embeddings(spectrum_embedding, encoded).tolist())

        return score

    def fixed_shortlist_scorer_for_spectrum(self, spectrum: Any, source_smiles_by_identity: Mapping[str, str]):
        embedding = self.encode_spectra([spectrum])[0]
        return self.fixed_shortlist_scorer(embedding, source_smiles_by_identity)

    def check_score_compatibility_pairs(
        self,
        references: Sequence[A12ScoreReference],
        *,
        absolute_tolerance: float,
        relative_tolerance: float,
    ) -> A12ScoreCompatibilityReport:
        """Compare small caller-supplied re-encoded pairs under explicit tolerances.

        A passing report is limited to the supplied pairs and tolerance; it is
        not a candidate-pool calibration result.
        """
        if (not isinstance(references, Sequence) or isinstance(references, (str, bytes))
                or not references or len(references) > self.limits.max_reference_pairs):
            raise A12BatchError(
                f"Reference pairs must contain 1..{self.limits.max_reference_pairs} rows"
            )
        for name, tolerance in (("absolute_tolerance", absolute_tolerance),
                                ("relative_tolerance", relative_tolerance)):
            if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
                    or not math.isfinite(tolerance) or tolerance < 0):
                raise ValueError(f"{name} must be explicitly supplied as a finite nonnegative number")
        if any(not isinstance(pair, A12ScoreReference) for pair in references):
            raise TypeError("Every reference must be an A12ScoreReference")
        if any(not isinstance(pair.label, str) or not pair.label for pair in references):
            raise ValueError("Every reference pair must have a nonempty label")
        if any(not isinstance(pair.source_smiles, str) or not pair.source_smiles for pair in references):
            raise ValueError("Every reference pair must carry its exact source SMILES")
        if any(isinstance(pair.expected_score, bool) for pair in references):
            raise ValueError("Reference scores must be finite numeric values, not booleans")
        expected = torch.tensor([float(pair.expected_score) for pair in references], dtype=torch.float32)
        if not torch.isfinite(expected).all():
            raise ValueError("Reference scores must be finite")

        results = []
        chunk_size = min(
            self.limits.max_spectra_per_batch,
            self.limits.max_graphs_per_batch,
            self.limits.max_reference_pairs,
        )
        for start in range(0, len(references), chunk_size):
            chunk = references[start:start + chunk_size]
            spectra = self.encode_spectra([pair.spectrum for pair in chunk])
            molecules = self.encode_molecule_chunk([pair.source_smiles for pair in chunk])
            observed = self.score_paired_embeddings(spectra, molecules)
            for pair, expected_score, observed_score in zip(
                    chunk, expected[start:start + len(chunk)], observed, strict=True):
                expected_value = float(expected_score)
                observed_value = float(observed_score)
                error = abs(observed_value - expected_value)
                within = math.isclose(
                    observed_value,
                    expected_value,
                    rel_tol=float(relative_tolerance),
                    abs_tol=float(absolute_tolerance),
                )
                results.append(A12ScoreReferenceResult(
                    label=pair.label,
                    expected_score=expected_value,
                    observed_score=observed_value,
                    absolute_error=error,
                    within_tolerance=within,
                ))
        return A12ScoreCompatibilityReport(
            pair_count=len(results),
            absolute_tolerance=float(absolute_tolerance),
            relative_tolerance=float(relative_tolerance),
            passed=all(result.within_tolerance for result in results),
            maximum_absolute_error=max(result.absolute_error for result in results),
            pairs=tuple(results),
        )


__all__ = [
    "A12AdapterError",
    "A12BatchError",
    "A12BindingError",
    "A12EncodingLimits",
    "A12ExpectedBinding",
    "A12FrozenEncoder",
    "A12GraphError",
    "A12ScoreCompatibilityReport",
    "A12ScoreReference",
    "A12ScoreReferenceResult",
    "A12_CHECKPOINT_SHA256",
    "A12_SELECTION_SHA256",
    "A12_SEED",
    "A12_BEST_EPOCH",
    "A12_TOKENIZER_MAX_LEN",
    "A12_EMBEDDING_DIM",
    "FROZEN_A12_MODEL_CONFIG",
]
