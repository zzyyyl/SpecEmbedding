"""Candidate-level teacher distillation with immutable source bindings.

The helper in this module only consumes cosine scores that have already been
computed by the caller.  It does not encode spectra or molecules, sample
candidates, or infer a positive from a target label.  A candidate row is
represented by column zero for its single positive source entry followed by at
most sixteen natural, identity-distinct negative source entries.  Padding is
explicitly masked and never enters the softmax.

The lookup class is deliberately separate from the differentiable loss.  A
teacher artifact can therefore be checked against its query order, candidate
source positions, candidate metadata and checkpoint before its scores are
used.  In particular, aliases are looked up by their exact
``(candidate_index, source_position)`` pair; no identity maximum or forcing is
performed here.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

import torch

DISTILLATION_TAU = 0.07
DISTILLATION_TEMPERATURE = 2.0
DISTILLATION_LAMBDA = 0.5
MAX_NEGATIVE_COUNT = 16
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def tensor_sha256(value: Any) -> str:
    """Hash a tensor including its dtype and shape, matching audit conventions."""

    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(repr(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _sha256(value: Any, name: str) -> str:
    _require(isinstance(value, str) and _SHA256.fullmatch(value) is not None,
             f"{name} must be a lowercase SHA-256 digest")
    return value


def _cpu_long(value: Any, name: str, *, ndim: int | None = None) -> torch.Tensor:
    _require(torch.is_tensor(value), f"{name} must be a torch tensor")
    _require(value.device.type == "cpu" and value.dtype == torch.long,
             f"{name} must be CPU int64")
    _require(ndim is None or value.ndim == ndim, f"{name} has the wrong rank")
    return value.detach().contiguous()


def _cpu_bool(value: Any, name: str) -> torch.Tensor:
    _require(torch.is_tensor(value) and value.device.type == "cpu" and value.dtype == torch.bool,
             f"{name} must be CPU bool")
    _require(value.ndim == 2, f"{name} must be two-dimensional")
    return value.detach().contiguous()


def _validate_fixed_settings(tau: float, temperature: float, coefficient: float) -> None:
    for value, name in ((tau, "tau"), (temperature, "temperature"), (coefficient, "coefficient")):
        _require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
                 f"{name} must be finite")
    _require(float(tau) == DISTILLATION_TAU, "Candidate distillation fixes tau at 0.07")
    _require(float(temperature) == DISTILLATION_TEMPERATURE, "Candidate distillation fixes T at 2")
    _require(float(coefficient) in (0.0, DISTILLATION_LAMBDA),
             "Candidate distillation fixes lambda at 0.5 (0 is only an explicit disabled loss)")


def _validate_score_matrix(value: Any, name: str) -> torch.Tensor:
    _require(torch.is_tensor(value) and value.ndim == 2 and value.shape[0] > 0 and value.shape[1] > 0,
             f"{name} must be a nonempty two-dimensional tensor")
    _require(value.is_floating_point(), f"{name} must be floating point")
    _require(torch.isfinite(value).all().item(), f"{name} contains non-finite scores")
    return value


def _validate_score_shape(value: Any, name: str) -> torch.Tensor:
    _require(torch.is_tensor(value) and value.ndim == 2 and value.shape[0] > 0 and value.shape[1] > 0,
             f"{name} must be a nonempty two-dimensional tensor")
    _require(value.is_floating_point(), f"{name} must be floating point")
    return value


def _validate_candidate_mask(mask: Any, shape: torch.Size, *, name: str = "candidate_mask") -> torch.Tensor:
    _require(torch.is_tensor(mask) and mask.dtype == torch.bool and mask.ndim == 2,
             f"{name} must be a two-dimensional bool tensor")
    _require(mask.shape == shape, f"{name} shape does not match cosine scores")
    _require(bool(mask[:, 0].all()), "Every query must contain its positive column")
    _require(bool((mask[:, 1:].sum(dim=1) <= MAX_NEGATIVE_COUNT).all()),
             "Candidate distillation accepts at most sixteen negative columns per query")
    return mask


def candidate_distillation_loss(
    student_cosines: torch.Tensor,
    teacher_cosines: torch.Tensor,
    candidate_mask: torch.Tensor | None = None,
    *,
    tau: float = DISTILLATION_TAU,
    temperature: float = DISTILLATION_TEMPERATURE,
    coefficient: float = DISTILLATION_LAMBDA,
) -> torch.Tensor:
    """Return the mean candidate KL loss over every query.

    Both matrices contain cosine scores, with column zero the exact positive
    source entry.  ``candidate_mask`` marks real columns and may describe a
    variable-size negative pool.  Invalid padded values still have to be
    finite so that a corrupt artifact cannot be hidden behind a mask.  The
    returned scalar is

    ``coefficient * temperature**2 * mean(KL(p_teacher || p_student))``

    where both distributions use ``cosine / (tau * temperature)``.  Teacher
    scores are detached; the student matrix remains differentiable.  A row
    with only its positive has KL zero and remains in the mean denominator.
    ``coefficient=0`` is accepted only as an explicit disabled-loss smoke
    path; formal A31/A32 settings use the fixed value 0.5.
    """

    _validate_fixed_settings(tau, temperature, coefficient)
    student = _validate_score_matrix(student_cosines, "student_cosines")
    teacher = _validate_score_matrix(teacher_cosines, "teacher_cosines")
    _require(student.shape == teacher.shape, "Student and teacher cosine matrices must have equal shape")
    _require(student.device == teacher.device, "Student and teacher cosine matrices must share a device")
    if candidate_mask is None:
        mask = torch.ones(student.shape, dtype=torch.bool, device=student.device)
        mask = _validate_candidate_mask(mask, student.shape)
    else:
        _require(candidate_mask.device == student.device, "Candidate mask must share the score device")
        mask = _validate_candidate_mask(candidate_mask, student.shape)

    scale = float(tau) * float(temperature)
    masked_student = student / scale
    masked_teacher = teacher.detach() / scale
    neg_inf = torch.tensor(-torch.inf, dtype=student.dtype, device=student.device)
    masked_student = torch.where(mask, masked_student, neg_inf)
    masked_teacher = torch.where(mask, masked_teacher, neg_inf)
    student_log_prob = torch.log_softmax(masked_student, dim=1)
    teacher_log_prob = torch.log_softmax(masked_teacher, dim=1)
    teacher_prob = teacher_log_prob.exp()
    finite_teacher_prob = torch.isfinite(teacher_prob) & (teacher_prob > 0) & mask
    terms = torch.where(
        finite_teacher_prob,
        teacher_prob * (teacher_log_prob - student_log_prob),
        torch.zeros_like(teacher_prob),
    )
    row_kl = terms.sum(dim=1)
    result = row_kl.mean() * (float(coefficient) * float(temperature) ** 2)
    _require(torch.isfinite(result).item(), "Candidate distillation produced a non-finite loss")
    return result


def pack_candidate_scores(
    positive_cosines: torch.Tensor,
    negative_cosines: torch.Tensor,
    negative_ptr: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack the trainer's flat CSR candidate scores into positive-first rows.

    ``negative_ptr`` is the same CPU int64 pointer carried by
    :class:`CandidateAlignmentBatch`.  This function only reshapes already
    computed scores; it does not inspect molecules or perform a model forward.
    """

    _require(torch.is_tensor(positive_cosines), "positive_cosines must be a tensor")
    positive = _validate_score_matrix(positive_cosines.reshape(-1, 1), "positive_cosines")[:, 0]
    _require(torch.is_tensor(negative_cosines) and negative_cosines.ndim == 1 and negative_cosines.is_floating_point(),
             "negative_cosines must be a flat floating tensor")
    _require(torch.isfinite(negative_cosines).all().item(), "negative_cosines contains non-finite scores")
    _require(negative_cosines.device == positive.device, "Positive and negative scores must share a device")
    ptr = _cpu_long(negative_ptr, "negative_ptr", ndim=1)
    _require(ptr.numel() == positive.numel() + 1 and ptr[0].item() == 0,
             "negative_ptr must have one boundary per query")
    _require(ptr[-1].item() == negative_cosines.numel() and bool((ptr[1:] >= ptr[:-1]).all()),
             "negative_ptr does not cover flat negative scores")
    counts = ptr[1:] - ptr[:-1]
    _require(bool((counts <= MAX_NEGATIVE_COUNT).all()), "A query has more than sixteen negative scores")
    width = int(counts.max().item()) + 1 if counts.numel() else 1
    packed = positive.new_zeros((positive.numel(), width))
    mask = torch.zeros((positive.numel(), width), dtype=torch.bool, device=positive.device)
    packed[:, 0] = positive
    mask[:, 0] = True
    for row, (start, stop) in enumerate(zip(ptr[:-1].tolist(), ptr[1:].tolist(), strict=True)):
        count = stop - start
        if count:
            packed[row, 1:count + 1] = negative_cosines[start:stop]
            mask[row, 1:count + 1] = True
    return packed, mask


def candidate_distillation_loss_flat(
    student_positive: torch.Tensor,
    student_negative: torch.Tensor,
    teacher_positive: torch.Tensor,
    teacher_negative: torch.Tensor,
    negative_ptr: torch.Tensor,
    *,
    tau: float = DISTILLATION_TAU,
    temperature: float = DISTILLATION_TEMPERATURE,
    coefficient: float = DISTILLATION_LAMBDA,
) -> torch.Tensor:
    """Apply :func:`candidate_distillation_loss` to flat trainer outputs."""

    student, mask = pack_candidate_scores(student_positive, student_negative, negative_ptr)
    teacher, teacher_mask = pack_candidate_scores(teacher_positive, teacher_negative, negative_ptr)
    _require(torch.equal(mask, teacher_mask), "Student and teacher candidate pointers differ")
    return candidate_distillation_loss(
        student,
        teacher,
        mask,
        tau=tau,
        temperature=temperature,
        coefficient=coefficient,
    )


@dataclass(frozen=True)
class TeacherMatrixBinding:
    """Manifest binding for one persisted teacher cosine matrix.

    Array hashes use :func:`tensor_sha256`; ``matrix_file_sha256`` is reserved
    for the raw on-disk artifact digest, while ``matrix_sha256`` is the logical
    tensor digest.  ``candidate_indices`` and
    ``source_positions`` are rectangular arrays with ``-1`` in padded cells.
    The positive is column zero.  ``candidate_metadata_sha256`` and
    ``checkpoint_sha256`` are external provenance bindings and are checked
    against the expected values supplied to :class:`TeacherScoreLookup`.
    """

    matrix_sha256: str
    shape: tuple[int, int]
    dtype: str
    raw_query_indices_sha256: str
    candidate_indices_sha256: str
    source_positions_sha256: str
    candidate_metadata_sha256: str
    checkpoint_sha256: str
    source_commit: str
    matrix_path: str | None = None
    matrix_file_sha256: str | None = None
    query_target_rows_sha256: str | None = None
    query_binding_sha256: str | None = None

    def __post_init__(self) -> None:
        for value, name in (
            (self.matrix_sha256, "matrix_sha256"),
            (self.raw_query_indices_sha256, "raw_query_indices_sha256"),
            (self.candidate_indices_sha256, "candidate_indices_sha256"),
            (self.source_positions_sha256, "source_positions_sha256"),
            (self.candidate_metadata_sha256, "candidate_metadata_sha256"),
            (self.checkpoint_sha256, "checkpoint_sha256"),
        ):
            _sha256(value, name)
        if self.matrix_file_sha256 is not None:
            _sha256(self.matrix_file_sha256, "matrix_file_sha256")
        if self.query_target_rows_sha256 is not None:
            _sha256(self.query_target_rows_sha256, "query_target_rows_sha256")
        if self.query_binding_sha256 is not None:
            _sha256(self.query_binding_sha256, "query_binding_sha256")
        _require(isinstance(self.shape, tuple) and len(self.shape) == 2
                 and all(isinstance(item, int) and item > 0 for item in self.shape),
                 "Teacher matrix shape must be a positive (rows, columns) tuple")
        _require(isinstance(self.dtype, str) and self.dtype.startswith("torch."),
                 "Teacher matrix dtype must use a torch dtype name")
        _require(isinstance(self.source_commit, str) and self.source_commit.strip(),
                 "Teacher source commit is required")
        if self.matrix_path is not None:
            _require(isinstance(self.matrix_path, str) and self.matrix_path.strip(),
                     "Teacher matrix path must be a nonempty string")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TeacherMatrixBinding":
        """Parse the flat JSON manifest schema without loading score files."""

        _require(isinstance(value, Mapping), "Teacher binding must be a mapping")
        try:
            shape = tuple(int(item) for item in value["shape"])
            return cls(
                matrix_sha256=value["matrix_sha256"],
                shape=shape,
                dtype=value["dtype"],
                raw_query_indices_sha256=value["raw_query_indices_sha256"],
                candidate_indices_sha256=value["candidate_indices_sha256"],
                source_positions_sha256=value["source_positions_sha256"],
                candidate_metadata_sha256=value["candidate_metadata_sha256"],
                checkpoint_sha256=value["checkpoint_sha256"],
                source_commit=value["source_commit"],
                matrix_path=value.get("matrix_path"),
                matrix_file_sha256=value.get("matrix_file_sha256"),
                query_target_rows_sha256=value.get("query_target_rows_sha256"),
                query_binding_sha256=value.get("query_binding_sha256"),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Incomplete teacher matrix binding manifest") from error

    def to_mapping(self) -> dict[str, Any]:
        return {
            "matrix_sha256": self.matrix_sha256,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "raw_query_indices_sha256": self.raw_query_indices_sha256,
            "candidate_indices_sha256": self.candidate_indices_sha256,
            "source_positions_sha256": self.source_positions_sha256,
            "candidate_metadata_sha256": self.candidate_metadata_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "source_commit": self.source_commit,
            **({"matrix_path": self.matrix_path} if self.matrix_path is not None else {}),
            **({"matrix_file_sha256": self.matrix_file_sha256}
               if self.matrix_file_sha256 is not None else {}),
            **({"query_target_rows_sha256": self.query_target_rows_sha256}
               if self.query_target_rows_sha256 is not None else {}),
            **({"query_binding_sha256": self.query_binding_sha256}
               if self.query_binding_sha256 is not None else {}),
        }


class TeacherScoreLookup:
    """Validate and query one teacher matrix by exact source entry."""

    def __init__(
        self,
        scores: torch.Tensor,
        raw_query_indices: torch.Tensor,
        candidate_indices: torch.Tensor,
        source_positions: torch.Tensor,
        candidate_mask: torch.Tensor,
        binding: TeacherMatrixBinding,
        *,
        query_target_rows: torch.Tensor | None = None,
        query_binding: torch.Tensor | None = None,
        expected_candidate_metadata_sha256: str,
        expected_checkpoint_sha256: str,
        expected_source_commit: str,
        expected_matrix_file_sha256: str | None = None,
    ) -> None:
        matrix = _validate_score_shape(scores, "teacher scores")
        _require(matrix.device.type == "cpu", "Teacher score matrices must remain CPU resident")
        raw = _cpu_long(raw_query_indices, "raw_query_indices", ndim=1)
        candidates = _cpu_long(candidate_indices, "candidate_indices", ndim=2)
        sources = _cpu_long(source_positions, "source_positions", ndim=2)
        mask = _cpu_bool(candidate_mask, "candidate_mask")
        _require(len(raw) == matrix.shape[0], "Teacher raw query order length differs from matrix rows")
        _require(len(torch.unique(raw)) == len(raw), "Teacher raw query order contains duplicates")
        _require(binding.shape == tuple(matrix.shape) and binding.dtype == str(matrix.dtype),
                 "Teacher matrix shape or dtype differs from its binding")
        _require(candidates.shape == sources.shape == mask.shape and candidates.shape[1] == matrix.shape[1],
                 "Teacher candidate arrays must share columns with the score matrix")
        if query_target_rows is None:
            _require(candidates.shape == matrix.shape,
                     "Raw-query teacher metadata must have one row per score row")
            target_rows = torch.arange(len(raw), dtype=torch.long)
            _require(binding.query_target_rows_sha256 is None,
                     "Unexpected target-row binding for raw-query teacher metadata")
            _require(binding.query_binding_sha256 is None and query_binding is None,
                     "Unexpected query_binding for raw-query teacher metadata")
        else:
            target_rows = _cpu_long(query_target_rows, "query_target_rows", ndim=1)
            _require(len(target_rows) == len(raw), "query_target_rows must cover every raw query")
            _require(bool((target_rows >= 0).all()) and bool((target_rows < candidates.shape[0]).all()),
                     "query_target_rows contains an out-of-range target row")
            _require(binding.query_target_rows_sha256 is not None
                     and tensor_sha256(target_rows) == binding.query_target_rows_sha256,
                     "Teacher query_target_rows SHA-256 mismatch")
            if binding.query_binding_sha256 is not None:
                query_order = _cpu_long(query_binding, "query_binding", ndim=2)
                _require(query_order.shape == (len(raw), 2)
                         and torch.equal(query_order[:, 0], raw)
                         and torch.equal(query_order[:, 1], target_rows),
                         "Teacher query_binding does not match raw query and target-row order")
                _require(tensor_sha256(query_order) == binding.query_binding_sha256,
                         "Teacher query_binding SHA-256 mismatch")
            else:
                _require(query_binding is None, "query_binding requires a bound query_binding_sha256")
        _require(binding.query_target_rows_sha256 is None or query_target_rows is not None,
                 "Teacher target-row binding requires query_target_rows")
        _require(binding.matrix_sha256 == tensor_sha256(matrix), "Teacher matrix SHA-256 mismatch")
        for value, expected, name in (
            (raw, binding.raw_query_indices_sha256, "raw query order"),
            (candidates, binding.candidate_indices_sha256, "candidate indices"),
            (sources, binding.source_positions_sha256, "source positions"),
        ):
            _require(tensor_sha256(value) == expected, f"Teacher {name} SHA-256 mismatch")
        _require(binding.candidate_metadata_sha256 == expected_candidate_metadata_sha256,
                 "Teacher candidate metadata binding mismatch")
        _require(binding.checkpoint_sha256 == expected_checkpoint_sha256,
                 "Teacher checkpoint binding mismatch")
        _require(binding.source_commit == expected_source_commit, "Teacher source commit binding mismatch")
        if binding.matrix_file_sha256 is not None:
            _require(expected_matrix_file_sha256 == binding.matrix_file_sha256,
                     "Teacher matrix file SHA-256 binding mismatch")
        else:
            _require(expected_matrix_file_sha256 is None,
                     "An expected teacher matrix file SHA requires a bound matrix_file_sha256")
        _require(bool(mask.any(dim=1).all()), "Every teacher metadata row must contain a valid source")
        _require(bool(((candidates[mask] >= 0) & (sources[mask] >= 0)).all()),
                 "Valid teacher columns must have nonnegative candidate/source positions")
        invalid = ~mask
        _require(bool((candidates[invalid] == -1).all() and (sources[invalid] == -1).all()),
                 "Teacher padding must use -1 candidate/source sentinels")
        valid_score = mask[target_rows]
        _require(bool(torch.isfinite(matrix)[valid_score.to(matrix.device)].all()),
                 "Teacher valid source scores contain non-finite values")
        self.scores = matrix.detach().clone()
        self.raw_query_indices = raw.clone()
        self.candidate_indices = candidates.clone()
        self.source_positions = sources.clone()
        self.candidate_mask = mask.clone()
        self.query_target_rows = target_rows.clone()
        self.binding = binding
        self._rows = {int(value): row for row, value in enumerate(raw.tolist())}
        self._target_rows = self.query_target_rows
        self._valid_metadata = self.candidate_mask

    def lookup(
        self,
        raw_query_indices: torch.Tensor,
        candidate_indices: torch.Tensor,
        source_positions: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return teacher scores for exact requested source entries.

        Inputs use the same positive-first rectangular layout as the loss.
        Positive source positions must be supplied by the caller; this method
        never selects a candidate by identity or forces one into the row.
        Invalid requested cells must contain ``-1`` in both index arrays and
        are returned as finite zero padding for safe loss masking.
        """

        raw = _cpu_long(raw_query_indices, "requested raw_query_indices", ndim=1)
        candidates = _cpu_long(candidate_indices, "requested candidate_indices", ndim=2)
        sources = _cpu_long(source_positions, "requested source_positions", ndim=2)
        mask = _cpu_bool(candidate_mask, "requested candidate_mask")
        _require(candidates.shape == sources.shape == mask.shape and candidates.shape[0] == len(raw),
                 "Requested teacher arrays have inconsistent shape")
        _require(bool(mask[:, 0].all()), "Requested teacher rows must contain their positive column")
        _require(bool((mask[:, 1:].sum(dim=1) <= MAX_NEGATIVE_COUNT).all()),
                 "Requested teacher rows contain more than sixteen negatives")
        invalid = ~mask
        _require(bool((candidates[invalid] == -1).all() and (sources[invalid] == -1).all()),
                 "Requested padding must use -1 candidate/source sentinels")
        _require(bool(((candidates[mask] >= 0) & (sources[mask] >= 0)).all()),
                 "Requested valid columns must have nonnegative candidate/source positions")
        _require(len(torch.unique(raw)) == len(raw), "Requested raw query order contains duplicates")
        score_rows = []
        for query in raw.tolist():
            query_row = self._rows.get(int(query))
            _require(query_row is not None, f"Teacher matrix misses raw query {query}")
            score_rows.append(query_row)
        score_rows = torch.tensor(score_rows, dtype=torch.long)
        target_rows = self._target_rows[score_rows]
        metadata_candidates = self.candidate_indices[target_rows]
        metadata_sources = self.source_positions[target_rows]
        metadata_mask = self._valid_metadata[target_rows]
        matches = (
            (metadata_candidates.unsqueeze(2) == candidates.unsqueeze(1))
            & (metadata_sources.unsqueeze(2) == sources.unsqueeze(1))
            & metadata_mask.unsqueeze(2)
        )
        match_counts = matches.sum(dim=1)
        _require(bool((match_counts[mask] == 1).all()),
                 "Requested candidate/source entry is absent or repeated in teacher metadata")
        chosen_columns = matches.to(torch.int64).argmax(dim=1)
        result = self.scores.new_zeros(candidates.shape)
        valid_rows, valid_columns = torch.nonzero(mask, as_tuple=True)
        result[valid_rows, valid_columns] = self.scores[
            score_rows[valid_rows], chosen_columns[valid_rows, valid_columns]
        ]
        return result


def mix_teacher_cosines(
    a12: TeacherScoreLookup,
    a22: TeacherScoreLookup,
    raw_query_indices: torch.Tensor,
    candidate_indices: torch.Tensor,
    source_positions: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> torch.Tensor:
    """Average two bound teacher checkpoints on the exact requested sources."""

    _require(a12.binding.candidate_metadata_sha256 == a22.binding.candidate_metadata_sha256,
             "Teacher checkpoints use different candidate metadata")
    first = a12.lookup(raw_query_indices, candidate_indices, source_positions, candidate_mask)
    second = a22.lookup(raw_query_indices, candidate_indices, source_positions, candidate_mask)
    _require(first.shape == second.shape, "Teacher lookup shapes differ")
    # Keep the explicit float64 average used by the audited score comparisons;
    # candidate_distillation_loss converts only as required by the student.
    return (first.to(torch.float64) + second.to(torch.float64)) * 0.5


__all__ = [
    "DISTILLATION_LAMBDA",
    "DISTILLATION_TAU",
    "DISTILLATION_TEMPERATURE",
    "MAX_NEGATIVE_COUNT",
    "TeacherMatrixBinding",
    "TeacherScoreLookup",
    "candidate_distillation_loss",
    "candidate_distillation_loss_flat",
    "mix_teacher_cosines",
    "pack_candidate_scores",
    "tensor_sha256",
]
