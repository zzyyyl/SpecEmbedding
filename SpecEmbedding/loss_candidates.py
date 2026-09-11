"""Per-query contrastive supervision from naturally occurring training candidates."""

import torch
from torch.nn import functional as F


def candidate_alignment_loss(f_spec, f_positive, f_negative, negative_ptr, logit_scale, *, negative_population=None):
    """Mean query CE: one positive against that query's distinct-identity negatives.

    ``negative_ptr`` delimits the flattened negative embeddings (CSR layout).
    The audited sampler must exclude *all* positive 2D aliases before encoding.
    Queries with no negatives contribute zero but remain in the mean denominator.
    This term can supplement the existing bidirectional in-batch loss; it does
    not change the model's cosine retrieval score or the evaluation candidate pool.

    An explicit ``negative_population`` enables the registered uniform-identity
    partition correction: each negative logit gets log(N / K), positive logits
    stay unchanged. The caller must bind N to the query's complete negative 2D
    identity pool and verify uniform sampling without replacement. This is not
    valid for structural/hard-negative sampling. N=K=0 contributes zero; N=K
    retains the original sampled CE. The negative partition estimate is unbiased
    under that sampling rule, but the loss and gradient generally are not.
    """
    features = (f_spec, f_positive, f_negative)
    if (any(not torch.is_tensor(value) or value.ndim != 2 or not value.is_floating_point() for value in features)
            or f_spec.shape != f_positive.shape or f_spec.shape[0] == 0 or f_spec.shape[1] == 0
            or f_negative.shape[1] != f_spec.shape[1]
            or any(value.device != f_spec.device for value in features)):
        raise ValueError("Candidate loss requires compatible nonempty query/positive and flat negative embeddings")
    batch = f_spec.shape[0]
    if (not torch.is_tensor(negative_ptr) or negative_ptr.dtype != torch.long or negative_ptr.ndim != 1
            or negative_ptr.numel() != batch + 1 or negative_ptr[0] != 0
            or negative_ptr[-1] != f_negative.shape[0] or (negative_ptr[1:] < negative_ptr[:-1]).any()):
        raise ValueError("Candidate negative pointers must cover the flattened negatives in query order")
    dtype = torch.float64 if any(value.dtype == torch.float64 for value in features) else torch.float32
    scale = torch.as_tensor(logit_scale, device=f_spec.device, dtype=dtype)
    if scale.ndim != 0 or not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Candidate logit scale must be a finite positive scalar")
    if any(not torch.isfinite(value).all() for value in features):
        raise ValueError("Non-finite candidate embeddings")
    spec, positive, negative = (F.normalize(value.to(dtype), dim=-1) for value in features)
    ptr = negative_ptr.to(f_spec.device)
    counts = ptr[1:] - ptr[:-1]
    population = None
    if negative_population is not None:
        if (not torch.is_tensor(negative_population) or negative_population.dtype != torch.long
                or negative_population.ndim != 1 or len(negative_population) != batch):
            raise ValueError("Candidate negative population must be one int64 identity count per query")
        population = negative_population.to(f_spec.device)
        if (population < counts).any() or ((counts == 0) != (population == 0)).any():
            raise ValueError("Candidate sample counts are inconsistent with complete negative populations")
    owners = torch.repeat_interleave(torch.arange(batch, device=f_spec.device), counts)
    columns = torch.arange(len(negative), device=f_spec.device) - ptr[owners] + 1
    logits = f_spec.new_full((batch, int(counts.max()) + 1), -torch.inf, dtype=dtype)
    logits[:, 0] = (spec * positive).sum(dim=-1) * scale
    logits[owners, columns] = (spec[owners] * negative).sum(dim=-1) * scale
    if population is not None:
        # Only owners with a sampled negative are indexed, so empty pools never
        # enter a log(0 / 0), and padded/positive logits remain untouched.
        logits[owners, columns] += (population[owners].to(dtype) / counts[owners]).log()
    return F.cross_entropy(logits, torch.zeros(batch, dtype=torch.long, device=f_spec.device))
