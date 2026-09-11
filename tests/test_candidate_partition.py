"""The A21 loss component; formal dataset/runner integration is tested separately."""

import itertools
import math

import pytest
import torch

from SpecEmbedding.loss_candidates import candidate_alignment_loss


def features(dtype=torch.float64):
    generator = torch.Generator().manual_seed(810)
    return [torch.randn(size, 4, generator=generator, dtype=dtype, requires_grad=True)
            for size in (3, 3, 5)]


def scalar_reference(spec, positive, negative, ptr, scale, population):
    def cosine(left, right):
        return (left * right).sum() / (left.norm().clamp_min(1e-12) * right.norm().clamp_min(1e-12))

    losses = []
    for row, n in enumerate(population):
        k = int(ptr[row + 1] - ptr[row])
        pos = cosine(spec[row], positive[row]) * scale
        # Include the zero-loss empty query in the gradient graph and denominator.
        logits = [pos]
        for i in range(int(ptr[row]), int(ptr[row + 1])):
            logits.append(cosine(spec[row], negative[i]) * scale + math.log(n / k))
        losses.append(torch.logsumexp(torch.stack(logits), 0) - pos)
    return torch.stack(losses).mean()


def test_corrected_ce_and_all_gradients_match_independent_scalar_reference():
    spec, positive, negative = features()
    ptr = torch.tensor([0, 2, 2, 5])
    population = torch.tensor([11, 0, 255])
    scale = torch.tensor(4., dtype=torch.float64, requires_grad=True)
    args = (spec, positive, negative, scale)
    actual = candidate_alignment_loss(spec, positive, negative, ptr, scale, negative_population=population)
    expected = scalar_reference(spec, positive, negative, ptr, scale, population.tolist())
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
    grads = torch.autograd.grad(actual, args, retain_graph=True)
    reference_grads = torch.autograd.grad(expected, args)
    for grad, reference in zip(grads, reference_grads, strict=True):
        torch.testing.assert_close(grad, reference, rtol=1e-12, atol=1e-12)
    assert grads[0][1].count_nonzero() == 0  # empty query
    assert grads[1][1].count_nonzero() == 0
    assert all(torch.isfinite(g).all() and g.count_nonzero() for g in grads)


def test_full_sample_recovers_original_loss_and_gradients_exactly():
    spec, positive, negative = features()
    ptr = torch.tensor([0, 1, 3, 5])
    scale = torch.tensor(20., dtype=torch.float64, requires_grad=True)
    original = candidate_alignment_loss(spec, positive, negative, ptr, scale)
    explicit_off = candidate_alignment_loss(spec, positive, negative, ptr, scale, negative_population=None)
    corrected = candidate_alignment_loss(spec, positive, negative, ptr, scale,
                                         negative_population=ptr[1:] - ptr[:-1])
    assert torch.equal(original, corrected) and torch.equal(original, explicit_off)
    arguments = (spec, positive, negative, scale)
    old = torch.autograd.grad(original, arguments, retain_graph=True)
    new = torch.autograd.grad(corrected, arguments)
    assert all(torch.equal(a, b) for a, b in zip(old, new, strict=True))


def test_all_empty_pools_retain_zero_loss_and_full_query_denominator():
    spec, positive, _ = features()
    scale = torch.tensor(100., dtype=torch.float64, requires_grad=True)
    loss = candidate_alignment_loss(spec, positive, spec[:0], torch.zeros(4, dtype=torch.long), scale,
                                    negative_population=torch.zeros(3, dtype=torch.long))
    assert loss.item() == 0
    grads = torch.autograd.grad(loss, (spec, positive, scale))
    assert all(torch.isfinite(g).all() and not g.count_nonzero() for g in grads)


@pytest.mark.parametrize('bad', [
    [11, 0, 255], torch.tensor([11., 0., 255.]), torch.tensor([True, False, True]),
    torch.tensor([11, 0, 255], dtype=torch.int32), torch.tensor([[11, 0, 255]]),
    torch.tensor([11, 0]), torch.tensor([-1, 0, 255]), torch.tensor([1, 0, 255]),
    torch.tensor([11, 1, 255]), torch.tensor([11, 0, 2]),
])
def test_invalid_or_incomplete_population_is_rejected(bad):
    spec, positive, negative = features()
    with pytest.raises(ValueError, match='population'):
        candidate_alignment_loss(spec, positive, negative, torch.tensor([0, 2, 2, 5]), 3.,
                                 negative_population=bad)


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.float64])
def test_extreme_cosines_and_supported_dtypes_remain_finite(dtype):
    spec = torch.tensor([[1., 0.], [1., 0.]], dtype=dtype, requires_grad=True)
    positive = torch.tensor([[-1., 0.], [1., 0.]], dtype=dtype, requires_grad=True)
    negative = torch.tensor([[1., 0.], [-1., 0.]], dtype=dtype, requires_grad=True)
    scale = torch.tensor(100., dtype=dtype, requires_grad=True)
    loss = candidate_alignment_loss(spec, positive, negative, torch.tensor([0, 1, 2]), scale,
                                    negative_population=torch.tensor([255, 255]))
    assert loss.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert torch.isfinite(loss)
    assert float(loss) > 100
    for grad in torch.autograd.grad(loss, (spec, positive, negative, scale)):
        assert torch.isfinite(grad).all()


def test_uniform_subset_and_alias_partition_expectation_is_unbiased_but_loss_is_not():
    spec = torch.tensor([[1., 0.]], dtype=torch.float64)
    positive = torch.tensor([[.8, .6]], dtype=torch.float64)
    groups = [torch.tensor([[.6, .8], [.8, .6]], dtype=torch.float64),
              torch.tensor([[-1., 0.]], dtype=torch.float64),
              torch.tensor([[0., 1.], [.6, -.8]], dtype=torch.float64)]
    scale = 3.
    n, k = len(groups), 2
    positive_exp = math.exp(float((spec * positive).sum()) * scale)
    full_partition = positive_exp + sum(float(torch.exp(group[:, 0] * scale).mean()) for group in groups)
    expected_partition, expected_loss = 0., 0.
    for subset in itertools.combinations(range(n), k):
        for aliases in itertools.product(*(range(len(groups[g])) for g in subset)):
            probability = 1 / (math.comb(n, k) * math.prod(len(groups[g]) for g in subset))
            negative = torch.stack([groups[g][a] for g, a in zip(subset, aliases, strict=True)])
            loss = candidate_alignment_loss(spec, positive, negative, torch.tensor([0, k]), scale,
                                            negative_population=torch.tensor([n]))
            expected_loss += probability * float(loss)
            expected_partition += probability * math.exp(float(loss)) * positive_exp
    assert math.isclose(expected_partition, full_partition, rel_tol=1e-13)
    full_loss = math.log(full_partition / positive_exp)
    assert expected_loss < full_loss - 1e-3


def test_two_step_optimization_updates_both_towers_and_scale_without_changing_rng():
    spec_tower, mol_tower = torch.nn.Linear(4, 5), torch.nn.Linear(4, 5)
    scale = torch.nn.Parameter(torch.tensor(2.))
    parameters = [*spec_tower.parameters(), *mol_tower.parameters(), scale]
    original = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=.001)
    data = [item.detach().float() for item in features()]
    for _ in range(2):
        optimizer.zero_grad()
        rng = torch.random.get_rng_state()
        loss = candidate_alignment_loss(spec_tower(data[0]), mol_tower(data[1]), mol_tower(data[2]),
                                        torch.tensor([0, 2, 2, 5]), scale.exp(),
                                        negative_population=torch.tensor([11, 0, 255]))
        assert torch.equal(torch.random.get_rng_state(), rng)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in parameters)
        optimizer.step()
    assert all(not torch.equal(p, old) for p, old in zip(parameters, original, strict=True))
