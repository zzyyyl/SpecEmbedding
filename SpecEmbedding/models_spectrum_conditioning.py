"""Global spectrum-level conditioning for the A26 alignment trial.

The condition branch is deliberately kept after the complete spectrum encoder.  It
does not alter peak tokens, attention, pooling, or the molecular tower.  Missing
collision energy is represented by a separate learned vector and an explicit mask;
the reported numeric value is never used for an unknown row.
"""

import torch
from torch import nn

ADDUCTS = ["[M+H]+", "[M+Na]+"]
ADDUCT_UNKNOWN_ID = 2
CONDITIONING_FIELDS = {
    "adducts", "adduct_dim", "adduct_unknown_id", "adduct_unknown_policy",
    "collision_energy_dim", "collision_energy_encoding", "collision_energy_transform",
    "collision_energy_unknown_policy", "initialization_seed",
}
CONDITIONING_SCHEMA = "global_spectrum_conditioning_v1"
CE_ENCODING = "sinusoidal"
CE_TRANSFORM = "raw_reported_identity"
CONDITION_INITIALIZATION_SEED_OFFSET = 2_600_000


def validate_spectrum_conditioning(settings):
    """Validate the pinned A26 global condition configuration."""
    if not isinstance(settings, dict) or set(settings) != CONDITIONING_FIELDS:
        raise ValueError("Incomplete global spectrum conditioning configuration")
    if settings["adducts"] != ADDUCTS:
        raise ValueError("Global spectrum conditioning requires the ordered H/Na adduct vocabulary")
    if type(settings["adduct_dim"]) is not int or settings["adduct_dim"] <= 0:
        raise ValueError("Global adduct embedding dimension must be a positive integer")
    if settings["adduct_unknown_id"] != ADDUCT_UNKNOWN_ID:
        raise ValueError("Global adduct unknown_id must be 2")
    if settings["adduct_unknown_policy"] != "learned":
        raise ValueError("Global adduct unknown policy must be learned")
    if type(settings["collision_energy_dim"]) is not int or settings["collision_energy_dim"] <= 0:
        raise ValueError("Collision-energy encoding dimension must be a positive integer")
    if settings["collision_energy_dim"] % 2:
        raise ValueError("Collision-energy sinusoidal dimension must be even")
    if settings["collision_energy_encoding"] != CE_ENCODING:
        raise ValueError("Only the pinned sinusoidal collision-energy encoding is supported")
    if settings["collision_energy_transform"] != CE_TRANSFORM:
        raise ValueError("Collision energy must use raw_reported_identity")
    if settings["collision_energy_unknown_policy"] != "learned":
        raise ValueError("Collision-energy unknown policy must be learned")
    if (type(settings["initialization_seed"]) is not int
            or settings["initialization_seed"] < 0):
        raise ValueError("Condition initialization_seed must be a non-negative integer")
    return settings


def _independent_standard_normal(shape, generator):
    """Draw from the A26 derived CPU stream without consuming the caller RNG."""
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def _replace_first_projection(linear, input_dim, *, output_dim):
    """Widen an A12 projection while preserving its old weights and global RNG."""
    if not isinstance(linear, nn.Linear) or linear.in_features >= input_dim:
        raise ValueError("Expected an unconditioned first spectrum projection")
    old_rng = torch.get_rng_state()
    # The temporary module is deliberately initialized in an isolated CPU RNG
    # region.  Its added columns are overwritten below, so no new RNG stream is
    # part of the formal initialization receipt.
    with torch.random.fork_rng(devices=[]):
        widened = nn.Linear(input_dim, output_dim, bias=linear.bias is not None,
                            device=linear.weight.device, dtype=linear.weight.dtype)
    torch.set_rng_state(old_rng)
    with torch.no_grad():
        widened.weight.zero_()
        widened.weight[:, :linear.in_features].copy_(linear.weight)
        if linear.bias is not None:
            widened.bias.copy_(linear.bias)
    return widened


class GlobalSpectrumConditioning(nn.Module):
    """Encode adduct and reported collision energy into a fixed global vector."""

    def __init__(self, settings):
        super().__init__()
        validate_spectrum_conditioning(settings)
        self.settings = dict(settings)
        generator = torch.Generator(device="cpu").manual_seed(settings["initialization_seed"])
        adduct_weight = _independent_standard_normal((3, settings["adduct_dim"]), generator)
        ce_unknown = _independent_standard_normal((settings["collision_energy_dim"],), generator)
        self.adduct_embedding = nn.Embedding.from_pretrained(adduct_weight, freeze=False)
        self.ce_unknown = nn.Parameter(ce_unknown)
        pair_count = settings["collision_energy_dim"] // 2
        exponent = torch.arange(pair_count, dtype=torch.float64) * (2.0 / settings["collision_energy_dim"])
        # The fixed encoding uses the standard Transformer denominator
        # 10000^(2i/d), while the argument remains the raw reported value.
        self.register_buffer("ce_denominators", (10000.0 ** exponent).to(torch.float32), persistent=False)

    @property
    def output_dim(self):
        return self.settings["adduct_dim"] + self.settings["collision_energy_dim"]

    def _validate_ids(self, adduct_ids, batch_size, device):
        if (not isinstance(adduct_ids, torch.Tensor) or adduct_ids.device != device
                or adduct_ids.dtype != torch.long or adduct_ids.shape != (batch_size,)):
            raise ValueError("Global spectrum conditioning requires one long adduct ID per query")
        if bool((adduct_ids < 0).any()) or bool((adduct_ids > ADDUCT_UNKNOWN_ID).any()):
            raise ValueError("Global spectrum conditioning received an invalid adduct ID")

    def _collision_energy(self, values, known, batch_size, device, dtype):
        if (not isinstance(values, torch.Tensor) or not isinstance(known, torch.Tensor)
                or values.device != device or known.device != device
                or values.shape != (batch_size,) or known.shape != (batch_size,)
                or not values.is_floating_point() or known.dtype is not torch.bool):
            raise ValueError("Global spectrum conditioning requires CE values and a boolean known mask")
        known_values = known.nonzero(as_tuple=False).flatten()
        result = self.ce_unknown.to(device=device, dtype=dtype).expand(batch_size, -1).clone()
        if known_values.numel():
            raw = values[known_values]
            if not bool(torch.isfinite(raw).all()):
                raise ValueError("Known collision-energy values must be finite")
            phase = raw.to(dtype=dtype).unsqueeze(-1) / self.ce_denominators.to(device=device, dtype=dtype)
            encoded = torch.empty((known_values.numel(), self.settings["collision_energy_dim"]),
                                  device=device, dtype=dtype)
            encoded[:, 0::2] = phase.sin()
            encoded[:, 1::2] = phase.cos()
            result[known_values] = encoded
        return result

    def forward(self, adduct_ids, collision_energy, collision_energy_known):
        if not isinstance(adduct_ids, torch.Tensor) or adduct_ids.ndim != 1:
            raise ValueError("Global spectrum conditioning requires a one-dimensional adduct batch")
        batch_size, device = adduct_ids.shape[0], adduct_ids.device
        self._validate_ids(adduct_ids, batch_size, device)
        adduct = self.adduct_embedding(adduct_ids)
        ce = self._collision_energy(collision_energy, collision_energy_known, batch_size, device, adduct.dtype)
        output = torch.cat((adduct, ce), dim=-1)
        if not bool(torch.isfinite(output).all()):
            raise ValueError("Global spectrum conditioning produced non-finite features")
        return output


def widen_spec_projection(spec_proj, *, spec_dim, condition_dim):
    """Replace only the first A12 projection layer with a zero-added-column copy."""
    if not isinstance(spec_proj, nn.Sequential) or len(spec_proj) != 4:
        raise ValueError("Unexpected spectrum projection structure")
    first = spec_proj[0]
    if first.in_features != spec_dim:
        raise ValueError("Spectrum projection input shape is not the unconditioned A12 shape")
    spec_proj[0] = _replace_first_projection(first, spec_dim + condition_dim,
                                             output_dim=first.out_features)
    return spec_proj


def condition_initialization_descriptor(model, settings, *, alignment_seed):
    """Describe the A26-only initialization performed by the training constructor."""
    validate_spectrum_conditioning(settings)
    if type(alignment_seed) is not int or alignment_seed < 0:
        raise ValueError("Condition initialization audit requires a non-negative alignment seed")
    expected_seed = alignment_seed + CONDITION_INITIALIZATION_SEED_OFFSET
    if settings["initialization_seed"] != expected_seed:
        raise ValueError("Condition initialization_seed must equal alignment seed plus 2600000")
    condition = getattr(model, "spectrum_conditioning", None)
    if not isinstance(condition, GlobalSpectrumConditioning):
        raise ValueError("Condition initialization audit requires the global condition module")
    projection = getattr(model, "spec_proj", None)
    if not isinstance(projection, nn.Sequential) or not isinstance(projection[0], nn.Linear):
        raise ValueError("Condition initialization audit requires the first spectrum projection")
    first = projection[0]
    added = condition.output_dim
    if first.in_features <= added:
        raise ValueError("Condition initialization audit found no copied spectrum projection columns")
    added_columns = first.weight[:, first.in_features - added:]
    nonzero = int(torch.count_nonzero(added_columns).item())
    if nonzero:
        raise ValueError("Condition initialization audit found non-zero added projection columns")
    return {
        "schema": CONDITIONING_SCHEMA,
        "alignment_seed": alignment_seed,
        "initialization_seed": settings["initialization_seed"],
        "seed_rule": "alignment_seed+2600000",
        "stream": "single_cpu_generator_sequential",
        "distribution": "standard_normal_float32",
        "draw_order": ["adduct_embedding.weight", "ce_unknown"],
        "condition_features": added,
        "projection": {
            "layer": "spec_proj.0",
            "copied_input_features": first.in_features - added,
            "added_input_features": added,
            "added_columns_zero": nonzero == 0,
            "added_columns_nonzero": nonzero,
            "bias_copied": True,
        },
    }
