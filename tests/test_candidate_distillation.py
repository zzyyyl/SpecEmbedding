from dataclasses import replace

import pytest
import torch

from SpecEmbedding.utils.candidate_distillation import (
    TeacherMatrixBinding,
    TeacherScoreLookup,
    candidate_distillation_loss,
    candidate_distillation_loss_flat,
    mix_teacher_cosines,
    pack_candidate_scores,
    tensor_sha256,
)


def _digest(char: str) -> str:
    return char * 64


def _make_lookup(scores=None, *, checkpoint="b"):
    if scores is None:
        scores = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=torch.float32)
    raw = torch.tensor([10, 11], dtype=torch.long)
    candidates = torch.tensor([[7, 7, -1], [8, 9, 10]], dtype=torch.long)
    sources = torch.tensor([[20, 21, -1], [30, 31, 32]], dtype=torch.long)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    binding = TeacherMatrixBinding(
        matrix_sha256=tensor_sha256(scores),
        shape=tuple(scores.shape),
        dtype=str(scores.dtype),
        raw_query_indices_sha256=tensor_sha256(raw),
        candidate_indices_sha256=tensor_sha256(candidates),
        source_positions_sha256=tensor_sha256(sources),
        candidate_metadata_sha256=_digest("a"),
        checkpoint_sha256=_digest(checkpoint),
        source_commit="teacher-commit",
    )
    return TeacherScoreLookup(
        scores,
        raw,
        candidates,
        sources,
        mask,
        binding,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_checkpoint_sha256=_digest(checkpoint),
        expected_source_commit="teacher-commit",
    )


def test_candidate_kl_matches_hand_calculation_and_gradient():
    student = torch.tensor([[0.4, -0.2, 0.1]], dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor([[0.1, 0.3, -0.4]], dtype=torch.float64)
    mask = torch.ones((1, 3), dtype=torch.bool)
    result = candidate_distillation_loss(student, teacher, mask)
    scale = 0.07 * 2.0
    teacher_prob = torch.softmax(teacher / scale, dim=1)
    student_prob = torch.softmax(student / scale, dim=1)
    expected = 0.5 * 4.0 * torch.sum(teacher_prob * (teacher_prob.log() - student_prob.log()))
    assert torch.allclose(result, expected, atol=1e-12, rtol=0)
    result.backward()
    expected_gradient = 0.5 * 4.0 * (student_prob - teacher_prob) / scale
    assert torch.allclose(student.grad, expected_gradient, atol=1e-12, rtol=0)


def test_equal_teacher_and_student_have_zero_kl():
    scores = torch.tensor([[0.2, -0.3], [0.1, 0.4]], dtype=torch.float32)
    mask = torch.tensor([[True, True], [True, False]])
    result = candidate_distillation_loss(scores, scores.clone(), mask)
    assert float(result) == pytest.approx(0.0, abs=1e-12)


def test_variable_negative_pools_use_all_queries_in_mean_denominator():
    student_positive = torch.tensor([0.2, 0.1, -0.2], dtype=torch.float64)
    teacher_positive = student_positive.clone()
    student_negative = torch.tensor([0.6, -0.3, 0.4], dtype=torch.float64)
    teacher_negative = torch.tensor([0.2, 0.1, -0.1], dtype=torch.float64)
    pointer = torch.tensor([0, 0, 1, 3], dtype=torch.long)
    result = candidate_distillation_loss_flat(
        student_positive, student_negative, teacher_positive, teacher_negative, pointer
    )
    student, mask = pack_candidate_scores(student_positive, student_negative, pointer)
    teacher, _ = pack_candidate_scores(teacher_positive, teacher_negative, pointer)
    scale = 0.14
    row_kl = []
    for row in range(3):
        valid = mask[row]
        p_teacher = torch.softmax(teacher[row, valid] / scale, dim=0)
        p_student = torch.softmax(student[row, valid] / scale, dim=0)
        row_kl.append(torch.sum(p_teacher * (p_teacher.log() - p_student.log())))
    expected = 0.5 * 4.0 * torch.stack(row_kl).mean()
    assert torch.allclose(result, expected, atol=1e-12, rtol=0)


def test_flat_pack_rejects_malformed_pointer_and_more_than_sixteen_negatives():
    positive = torch.zeros(1)
    negative = torch.zeros(1)
    with pytest.raises(ValueError, match="negative_ptr"):
        pack_candidate_scores(positive, negative, torch.tensor([1, 1], dtype=torch.long))
    pointer = torch.tensor([0, 17], dtype=torch.long)
    with pytest.raises(ValueError, match="sixteen"):
        pack_candidate_scores(positive, torch.zeros(17), pointer)


def test_padding_is_masked_but_nonfinite_padding_is_rejected():
    student = torch.tensor([[0.2, 0.4, 11.0]], dtype=torch.float64)
    teacher = torch.tensor([[0.1, 0.3, -19.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False]])
    baseline = candidate_distillation_loss(student, teacher, mask)
    altered_padding = candidate_distillation_loss(
        torch.tensor([[0.2, 0.4, -123.0]], dtype=torch.float64),
        torch.tensor([[0.1, 0.3, 44.0]], dtype=torch.float64),
        mask,
    )
    assert torch.allclose(baseline, altered_padding, atol=0, rtol=0)
    with pytest.raises(ValueError, match="non-finite"):
        candidate_distillation_loss(
            torch.tensor([[0.2, 0.4, float("nan")]], dtype=torch.float64), teacher, mask
        )
    with pytest.raises(ValueError, match="positive"):
        candidate_distillation_loss(student, teacher, torch.tensor([[False, True, False]]))


def test_zero_lambda_does_not_consume_rng_or_create_nonzero_gradient():
    torch.manual_seed(17)
    state = torch.random.get_rng_state()
    student = torch.tensor([[0.2, -0.1]], dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor([[-0.3, 0.6]], dtype=torch.float64)
    result = candidate_distillation_loss(
        student, teacher, coefficient=0.0
    )
    assert torch.equal(state, torch.random.get_rng_state())
    assert float(result) == 0.0
    result.backward()
    assert torch.equal(student.grad, torch.zeros_like(student))


def test_teacher_lookup_uses_exact_alias_source_not_identity_max():
    lookup = _make_lookup()
    raw = torch.tensor([10], dtype=torch.long)
    candidates = torch.tensor([[7, 7]], dtype=torch.long)
    sources = torch.tensor([[20, 21]], dtype=torch.long)
    mask = torch.tensor([[True, True]])
    result = lookup.lookup(raw, candidates, sources, mask)
    assert torch.equal(result, torch.tensor([[0.1, 0.2]], dtype=torch.float32))
    with pytest.raises(ValueError, match="absent"):
        lookup.lookup(raw, candidates, torch.tensor([[20, 99]], dtype=torch.long), mask)


def test_teacher_binding_rejects_order_source_checkpoint_and_padding_changes():
    lookup = _make_lookup()
    scores = lookup.scores
    raw = torch.tensor([11, 10], dtype=torch.long)
    candidates = lookup.candidate_indices
    sources = lookup.source_positions
    mask = lookup.candidate_mask
    with pytest.raises(ValueError, match="raw query"):
        TeacherScoreLookup(
            scores, raw, candidates, sources, mask, lookup.binding,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_checkpoint_sha256=_digest("b"),
            expected_source_commit="teacher-commit",
        )
    with pytest.raises(ValueError, match="checkpoint"):
        TeacherScoreLookup(
            lookup.scores,
            lookup.raw_query_indices,
            lookup.candidate_indices,
            lookup.source_positions,
            lookup.candidate_mask,
            lookup.binding,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_checkpoint_sha256=_digest("c"),
            expected_source_commit="teacher-commit",
        )
    bad_sources = sources.clone()
    bad_sources[0, 1] = 99
    bad_mask = mask.clone()
    with pytest.raises(ValueError, match="source positions SHA"):
        TeacherScoreLookup(
            scores, lookup.raw_query_indices, candidates, bad_sources, bad_mask, lookup.binding,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_checkpoint_sha256=_digest("b"),
            expected_source_commit="teacher-commit",
        )


def test_mixed_bound_teachers_average_same_source_columns():
    first = _make_lookup()
    second = _make_lookup(torch.tensor([[0.3, 0.7, 0.5], [0.8, 0.2, 0.6]]), checkpoint="c")
    raw = torch.tensor([10], dtype=torch.long)
    candidates = torch.tensor([[7, 7]], dtype=torch.long)
    sources = torch.tensor([[20, 21]], dtype=torch.long)
    mask = torch.tensor([[True, True]])
    mixed = mix_teacher_cosines(first, second, raw, candidates, sources, mask)
    assert torch.allclose(mixed, torch.tensor([[0.2, 0.45]], dtype=torch.float64), atol=1e-8, rtol=0)


def test_teacher_lookup_binds_raw_scores_to_target_row_metadata():
    scores = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, float("nan")]], dtype=torch.float32)
    raw = torch.tensor([100, 101], dtype=torch.long)
    target_rows = torch.tensor([1, 0], dtype=torch.long)
    query_binding = torch.stack((raw, target_rows), dim=1)
    candidates = torch.tensor([[1, 2, -1], [3, 4, 5]], dtype=torch.long)
    sources = torch.tensor([[10, 11, -1], [20, 21, 22]], dtype=torch.long)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    binding = TeacherMatrixBinding(
        matrix_sha256=tensor_sha256(scores),
        shape=tuple(scores.shape),
        dtype=str(scores.dtype),
        raw_query_indices_sha256=tensor_sha256(raw),
        candidate_indices_sha256=tensor_sha256(candidates),
        source_positions_sha256=tensor_sha256(sources),
        candidate_metadata_sha256=_digest("a"),
        checkpoint_sha256=_digest("b"),
        source_commit="teacher-commit",
        query_target_rows_sha256=tensor_sha256(target_rows),
        query_binding_sha256=tensor_sha256(query_binding),
    )
    lookup = TeacherScoreLookup(
        scores, raw, candidates, sources, mask, binding,
        query_target_rows=target_rows,
        query_binding=query_binding,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_checkpoint_sha256=_digest("b"),
        expected_source_commit="teacher-commit",
    )
    requested_raw = torch.tensor([100, 101], dtype=torch.long)
    requested_candidates = torch.tensor([[3, 4], [1, 2]], dtype=torch.long)
    requested_sources = torch.tensor([[20, 21], [10, 11]], dtype=torch.long)
    requested_mask = torch.ones((2, 2), dtype=torch.bool)
    result = lookup.lookup(requested_raw, requested_candidates, requested_sources, requested_mask)
    assert torch.equal(result, torch.tensor([[0.1, 0.2], [0.4, 0.5]], dtype=torch.float32))
    bad_scores = scores.clone()
    bad_scores[0, 0] = float("nan")
    bad_binding = replace(binding, matrix_sha256=tensor_sha256(bad_scores))
    with pytest.raises(ValueError, match="valid source scores"):
        TeacherScoreLookup(
            bad_scores, raw, candidates, sources, mask, bad_binding,
            query_target_rows=target_rows,
            query_binding=query_binding,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_checkpoint_sha256=_digest("b"),
            expected_source_commit="teacher-commit",
        )


def test_teacher_lookup_keeps_compact_arrays_without_candidate_object_table():
    query_count, candidate_count = 96, 32
    scores = torch.arange(query_count * candidate_count, dtype=torch.float32).reshape(query_count, candidate_count)
    raw = torch.arange(50_000, 50_000 + query_count, dtype=torch.long)
    candidates = torch.arange(query_count * candidate_count, dtype=torch.long).reshape(query_count, candidate_count)
    sources = candidates + 100_000
    mask = torch.ones((query_count, candidate_count), dtype=torch.bool)
    binding = TeacherMatrixBinding(
        matrix_sha256=tensor_sha256(scores),
        shape=tuple(scores.shape),
        dtype=str(scores.dtype),
        raw_query_indices_sha256=tensor_sha256(raw),
        candidate_indices_sha256=tensor_sha256(candidates),
        source_positions_sha256=tensor_sha256(sources),
        candidate_metadata_sha256=_digest("a"),
        checkpoint_sha256=_digest("b"),
        source_commit="teacher-commit",
    )
    lookup = TeacherScoreLookup(
        scores, raw, candidates, sources, mask, binding,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_checkpoint_sha256=_digest("b"),
        expected_source_commit="teacher-commit",
    )
    request_raw = raw[:4]
    request_candidates = candidates[:4, :17]
    request_sources = sources[:4, :17]
    request_mask = torch.ones((4, 17), dtype=torch.bool)
    observed = lookup.lookup(request_raw, request_candidates, request_sources, request_mask)
    assert torch.equal(observed, scores[:4, :17])
    assert not hasattr(lookup, "_locations")
    assert len(lookup._rows) == query_count


def test_teacher_lookup_owns_target_row_and_metadata_clones():
    base = _make_lookup()
    target_rows = torch.tensor([1, 0], dtype=torch.long)
    binding = replace(base.binding, query_target_rows_sha256=tensor_sha256(target_rows))
    lookup = TeacherScoreLookup(
        base.scores, base.raw_query_indices, base.candidate_indices,
        base.source_positions, base.candidate_mask, binding,
        query_target_rows=target_rows,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_checkpoint_sha256=_digest("b"),
        expected_source_commit="teacher-commit",
    )
    target_rows[0] = 0
    base.candidate_mask[1, 0] = False
    requested = lookup.lookup(
        torch.tensor([10]), torch.tensor([[8]]), torch.tensor([[30]]),
        torch.ones((1, 1), dtype=torch.bool),
    )
    assert torch.equal(requested, torch.tensor([[0.1]], dtype=torch.float32))


def test_binding_manifest_round_trip_and_duplicate_exact_source_rejection():
    lookup = _make_lookup()
    manifest = lookup.binding.to_mapping()
    assert TeacherMatrixBinding.from_mapping(manifest) == lookup.binding
    candidates = lookup.candidate_indices.clone()
    sources = lookup.source_positions.clone()
    candidates[0, 1] = candidates[0, 0]
    sources[0, 1] = sources[0, 0]
    binding = replace(
        lookup.binding,
        candidate_indices_sha256=tensor_sha256(candidates),
        source_positions_sha256=tensor_sha256(sources),
    )
    duplicate_lookup = TeacherScoreLookup(
        lookup.scores, lookup.raw_query_indices, candidates, sources, lookup.candidate_mask, binding,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_checkpoint_sha256=_digest("b"),
        expected_source_commit="teacher-commit",
    )
    with pytest.raises(ValueError, match="absent or repeated"):
        duplicate_lookup.lookup(
            torch.tensor([10], dtype=torch.long),
            torch.tensor([[7, 7]], dtype=torch.long),
            torch.tensor([[20, 20]], dtype=torch.long),
            torch.tensor([[True, True]]),
        )


def test_matrix_file_sha_is_distinct_from_logical_tensor_digest():
    lookup = _make_lookup()
    binding = replace(lookup.binding, matrix_file_sha256=_digest("c"))
    with pytest.raises(ValueError, match="matrix file"):
        TeacherScoreLookup(
            lookup.scores, lookup.raw_query_indices, lookup.candidate_indices, lookup.source_positions,
            lookup.candidate_mask, binding,
            expected_candidate_metadata_sha256=_digest("a"),
            expected_checkpoint_sha256=_digest("b"),
            expected_source_commit="teacher-commit",
            expected_matrix_file_sha256=_digest("d"),
        )
    verified = TeacherScoreLookup(
        lookup.scores, lookup.raw_query_indices, lookup.candidate_indices, lookup.source_positions,
        lookup.candidate_mask, binding,
        expected_candidate_metadata_sha256=_digest("a"),
        expected_checkpoint_sha256=_digest("b"),
        expected_source_commit="teacher-commit",
        expected_matrix_file_sha256=_digest("c"),
    )
    assert verified.binding.matrix_sha256 == tensor_sha256(verified.scores)
