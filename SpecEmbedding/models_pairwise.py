"""Pairwise mass-difference attention for an isolated spectrum tower.

This module is a downstream component for the stock :class:`SiameseModel`.
It deliberately keeps the parent embedding, Transformer weights and decoder
weights intact, and adds only a shared pairwise Fourier MLP plus one zero
initialised head projection per encoder layer.  The parent model is freshly
constructed by ``build_pairwise_spectrum_encoder``; no pretrained module is
modified in place.

The pairwise bias follows the mechanism in Pairwise Attention, J. Proteome
Res. 2025, Methods Eq. (3), (4a), and (9)--(11)::

    delta[i, j] = mz[i] - mz[j]
    bias[l] = g_l(MLP(Fourier(delta)))
    attention = softmax(Q K^T / sqrt(head_dim) + bias[l])

The Fourier features follow the official ``FourierFeatures`` implementation
(``models/model_parts.py``, blob ``2455792b84fcbdff31ecc91d9cd748f000d59f2b``):
it forms ``x = arange(dim // 2) / (dim // 2 - 1)``,
``denom = (min_wavelength / (2*pi)) * (max_wavelength / min_wavelength)**x``,
then concatenates ``sin(delta / denom)`` before ``cos(delta / denom)``.  The
denominator is retained so the arithmetic order can be checked against that
source implementation in the tiny numerical test.

Only the stock, pre-norm, batch-first encoder used by A12 is accepted.  The
wrapper uses an explicit layer loop so ``TransformerEncoder``'s fused
fastpath cannot bypass the added attention mask.  Pairwise spectra retain all
input tokens, including token zero (the mother-ion position); m/z differences
are signed raw m/z differences and are not charge-corrected neutral losses.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping

import torch
from torch import nn

from SpecEmbedding.models import SiameseModel

PARENT_FIELDS = frozenset(
    {
        "embedding_dim",
        "n_head",
        "n_layer",
        "dim_feedward",
        "dim_target",
        "feedward_activation",
    }
)
PAIR_FIELDS = frozenset(
    {
        "fourier_dim",
        "hidden_dim",
        "min_wavelength",
        "max_wavelength",
        "init_seed",
        "initialization",
        "max_tokens",
        "max_batch_size",
    }
)


def _positive_int(value: Any, field: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")


def validate_parent_config(config: Mapping[str, Any]) -> None:
    """Validate the exact stock A12 spectral configuration.

    Optional forward overrides are intentionally rejected.  In particular,
    this component cannot be combined with Q/K normalization, precursor
    deltas, adduct conditioning, attention gates, or learned pooling.
    """

    if not isinstance(config, Mapping) or set(config) != PARENT_FIELDS:
        raise ValueError(
            "Pairwise attention requires exactly the stock pre-LN spectrum "
            "configuration fields"
        )
    for field in ("embedding_dim", "n_head", "n_layer", "dim_feedward", "dim_target"):
        _positive_int(config[field], field)
    if config["embedding_dim"] % config["n_head"]:
        raise ValueError("embedding_dim must be divisible by n_head")
    if not isinstance(config["feedward_activation"], str) or config["feedward_activation"] not in {
        "relu",
        "selu",
        "gelu",
    }:
        raise ValueError("feedward_activation must be relu, selu, or gelu")


def _pair_fourier_denominators(fourier_dim: int, min_wavelength: float, max_wavelength: float) -> torch.Tensor:
    """Build the official endpoint-normalized Fourier denominator vector."""

    x = torch.arange(fourier_dim // 2).type(torch.float32)
    x /= fourier_dim // 2 - 1
    return (min_wavelength / (2 * math.pi)) * (max_wavelength / min_wavelength) ** x


def validate_pair_config(config: Mapping[str, Any]) -> None:
    """Validate all pairwise settings without supplying silent defaults."""

    if not isinstance(config, Mapping) or set(config) != PAIR_FIELDS:
        raise ValueError(
            "Pairwise attention requires the complete explicit configuration "
            "including max_tokens and max_batch_size"
        )
    _positive_int(config["fourier_dim"], "fourier_dim")
    if config["fourier_dim"] < 4 or config["fourier_dim"] % 2:
        raise ValueError("fourier_dim must be even and at least 4 for endpoint-normalized Fourier features")
    _positive_int(config["hidden_dim"], "hidden_dim")
    _positive_int(config["max_tokens"], "max_tokens")
    _positive_int(config["max_batch_size"], "max_batch_size")
    if type(config["init_seed"]) is not int or config["init_seed"] < 0:
        raise ValueError("init_seed must be a non-negative integer")
    if config["initialization"] != "zero_head_projection":
        raise ValueError("initialization must be zero_head_projection")
    for field in ("min_wavelength", "max_wavelength"):
        value = config[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{field} must be finite and positive")
    if config["max_wavelength"] <= config["min_wavelength"]:
        raise ValueError("max_wavelength must be greater than min_wavelength")

    denominators = _pair_fourier_denominators(
        config["fourier_dim"], float(config["min_wavelength"]), float(config["max_wavelength"])
    )
    if not bool((torch.isfinite(denominators) & (denominators > 0)).all()):
        raise ValueError("Fourier denominators must be representable as positive finite float32 values")


def _isolated_pair_modules(
    fourier_dim: int,
    hidden_dim: int,
    n_head: int,
    n_layer: int,
    init_seed: int,
) -> tuple[nn.Sequential, nn.ModuleList]:
    """Construct pair modules with an isolated CPU RNG stream.

    ``SiameseModel`` has already been constructed when this function runs,
    so its stock initialization stream is preserved.  The temporary seed is
    applied through the CPU default generator only; CUDA RNG state is never
    touched.  Restoring the CPU state also leaves callers' Python/NumPy RNGs
    untouched because neither is consulted here.
    """

    cpu_state = torch.random.get_rng_state()
    try:
        # Do not use torch.manual_seed: it also touches CUDA generators on
        # installations where CUDA is initialized.
        torch.random.default_generator.manual_seed(init_seed)
        pair_mlp = nn.Sequential(
            nn.Linear(fourier_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        projections = nn.ModuleList(nn.Linear(hidden_dim, n_head) for _ in range(n_layer))
        for projection in projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
    finally:
        torch.random.default_generator.set_state(cpu_state)
    return pair_mlp, projections


def _padding_mask(mask: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    if mask.dtype is not torch.bool or mask.shape != shape:
        raise ValueError("Pairwise attention requires a matching boolean padding mask")
    return mask


class PairwiseTransformerEncoderLayer(nn.Module):
    """A stock pre-LN layer with an explicit per-head pairwise attention mask."""

    def __init__(self, original: nn.TransformerEncoderLayer) -> None:
        super().__init__()
        if type(original) is not nn.TransformerEncoderLayer:
            raise ValueError("Pairwise attention requires fresh stock TransformerEncoderLayer objects")
        attention = original.self_attn
        if (
            not original.norm_first
            or not attention.batch_first
            or not attention._qkv_same_embed_dim
            or attention.bias_k is not None
            or attention.bias_v is not None
            or attention.add_zero_attn
        ):
            raise ValueError("Pairwise attention requires stock pre-LN batch-first attention")
        if original.norm1.normalized_shape != (attention.embed_dim,):
            raise ValueError("Pairwise attention requires the stock first LayerNorm")

        # Keep a non-registered reference for the exact no-bias path.  The
        # registered attributes below own the actual shared parent modules,
        # so state_dict keys remain one copy of every inherited weight.
        object.__setattr__(self, "_original", original)
        for name in (
            "self_attn",
            "linear1",
            "linear2",
            "norm1",
            "norm2",
            "dropout",
            "dropout1",
            "dropout2",
        ):
            setattr(self, name, getattr(original, name))
        self.activation = original.activation
        self.norm_first = True

    def train(self, mode: bool = True) -> "PairwiseTransformerEncoderLayer":
        # _original is deliberately not registered, therefore synchronize its
        # training flag explicitly for the exact stock fallback below.
        super().train(mode)
        self._original.train(mode)
        return self

    def forward(
        self,
        src: torch.Tensor,
        *,
        pair_bias: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        if src.ndim != 3 or src.shape[0] == 0 or src.shape[1] == 0 or src.shape[-1] != self.self_attn.embed_dim:
            raise ValueError("Pairwise layer requires nonempty batch-first tokens of the configured width")
        if pair_bias is None:
            # No pair branch means exactly the inherited stock layer path.
            return self._original(
                src,
                src_mask=src_mask,
                src_key_padding_mask=src_key_padding_mask,
                is_causal=is_causal,
            )
        if src_mask is not None or is_causal:
            raise ValueError("Pairwise attention supports only full bidirectional attention with padding")
        if (
            pair_bias.ndim != 4
            or pair_bias.shape[:2] != (src.shape[0], self.self_attn.num_heads)
            or pair_bias.shape[2:] != (src.shape[1], src.shape[1])
        ):
            raise ValueError("Pairwise head bias shape differs from the token batch")
        if pair_bias.device != src.device or not pair_bias.is_floating_point():
            raise ValueError("Pairwise head bias must be floating point on the token device")
        if not bool(torch.isfinite(pair_bias).all()):
            raise ValueError("Pairwise head bias must be finite before padding is applied")

        padding = None
        clean_src = src
        if src_key_padding_mask is not None:
            padding = _padding_mask(src_key_padding_mask, src.shape[:2])
            if padding.device != src.device:
                raise ValueError("Pairwise padding mask must share the token device")
            if bool(padding.all(dim=1).any()):
                raise ValueError("Every spectrum must contain a valid peak")
            # Prevent NaNs in a padded query from entering the explicit path;
            # padded rows are removed again below and never contribute as keys.
            clean_src = src.masked_fill(padding.unsqueeze(-1), 0)

        normalized = self.norm1(clean_src)
        # MultiheadAttention accepts a [B*H, N, N] additive mask.  Padding is
        # included in this same mask so there is no bool/float mask merge that
        # could alter the pairwise logits or trigger an encoder fastpath.
        attention_mask = pair_bias.to(dtype=src.dtype)
        if padding is not None:
            attention_mask = attention_mask.masked_fill(padding[:, None, None, :], -torch.inf)
        attention_mask = attention_mask.reshape(
            src.shape[0] * self.self_attn.num_heads, src.shape[1], src.shape[1]
        )
        attended = self.self_attn(
            normalized,
            normalized,
            normalized,
            attn_mask=attention_mask,
            need_weights=False,
            is_causal=False,
        )[0]
        x = clean_src + self.dropout1(attended)
        x = x + self.dropout2(
            self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x)))))
        )
        return x if padding is None else x.masked_fill(padding.unsqueeze(-1), 0)


class PairwiseSpectrumEncoder(nn.Module):
    """Fresh stock spectrum tower plus a learnable mass-difference bias."""

    def __init__(
        self,
        base: SiameseModel,
        parent_config: Mapping[str, Any],
        pair_config: Mapping[str, Any],
    ) -> None:
        super().__init__()
        validate_parent_config(parent_config)
        validate_pair_config(pair_config)
        if type(base) is not SiameseModel:
            raise ValueError("Pairwise attention requires a fresh stock SiameseModel parent")
        if base._encoder.enable_nested_tensor or base._encoder.norm is not None:
            raise ValueError("Pairwise attention requires a non-nested stock encoder without a final norm")
        if not base._encoder.layers or any(type(layer) is not nn.TransformerEncoderLayer for layer in base._encoder.layers):
            raise ValueError("Pairwise attention requires only stock TransformerEncoderLayer layers")
        if any(not layer.norm_first or not layer.self_attn.batch_first for layer in base._encoder.layers):
            raise ValueError("Pairwise attention requires stock pre-LN batch-first layers")

        self.base = base
        self.parent_config = copy.deepcopy(dict(parent_config))
        self.pair_config = copy.deepcopy(dict(pair_config))
        self.pairwise_enabled = True

        pair_mlp, projections = _isolated_pair_modules(
            pair_config["fourier_dim"],
            pair_config["hidden_dim"],
            parent_config["n_head"],
            parent_config["n_layer"],
            pair_config["init_seed"],
        )
        self.pair_mlp = pair_mlp
        self.head_projections = projections

        denominators = _pair_fourier_denominators(
            pair_config["fourier_dim"],
            float(pair_config["min_wavelength"]),
            float(pair_config["max_wavelength"]),
        )
        self.register_buffer("pair_denominators", denominators, persistent=True)

        # Replace the registered encoder layer list with wrappers around the
        # exact parent layers.  We then iterate it manually in forward, which
        # prevents TransformerEncoder's fused layer path from skipping bias.
        self.base._encoder.layers = nn.ModuleList(
            PairwiseTransformerEncoderLayer(layer) for layer in self.base._encoder.layers
        )

    @property
    def embedding(self) -> nn.Module:
        return self.base.embedding

    @property
    def _encoder(self) -> nn.TransformerEncoder:
        return self.base._encoder

    @property
    def _decoder(self) -> nn.Module:
        return self.base._decoder

    @property
    def _activation(self) -> nn.Module:
        return self.base._activation

    def construction_config(self) -> dict[str, dict[str, Any]]:
        """Return the complete strict factory configuration for checkpoints."""

        return {
            "parent_config": copy.deepcopy(self.parent_config),
            "pair_config": copy.deepcopy(self.pair_config),
        }

    def get_config(self) -> dict[str, dict[str, Any]]:
        return self.construction_config()

    def set_pairwise_enabled(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise ValueError("pairwise_enabled must be boolean")
        self.pairwise_enabled = enabled

    def pair_fourier_features(self, mz: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return official masked ``sin/cos(delta / denominator)`` pair features."""

        if mz.ndim != 2 or mz.shape[0] == 0 or mz.shape[1] == 0 or not mz.is_floating_point():
            raise ValueError("Pairwise features require a nonempty floating m/z batch")
        _padding_mask(mask, mz.shape)
        if mask.device != mz.device:
            raise ValueError("Pairwise m/z values and padding mask must share a device")
        if mz.shape[0] > self.pair_config["max_batch_size"]:
            raise ValueError("Pairwise spectrum batch exceeds max_batch_size")
        if mz.shape[1] > self.pair_config["max_tokens"]:
            raise ValueError("Pairwise spectrum length exceeds max_tokens")
        safe_mz = mz.masked_fill(mask, 0)
        if not bool(torch.isfinite(safe_mz).all()):
            raise ValueError("Pairwise m/z values must be finite at unmasked peaks")
        delta = safe_mz.unsqueeze(2) - safe_mz.unsqueeze(1)
        denominators = self.pair_denominators.to(device=mz.device, dtype=mz.dtype)
        phase = delta.unsqueeze(-1) / denominators
        features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        if not bool(torch.isfinite(features).all()):
            raise ValueError("Pairwise m/z differences are not representable as finite Fourier features")
        pair_padding = mask.unsqueeze(2) | mask.unsqueeze(1)
        return features.masked_fill(pair_padding.unsqueeze(-1), 0)

    # Alias kept short for diagnostic callers without changing the public
    # semantics of pair_fourier_features.
    pair_features = pair_fourier_features

    def _validate_inputs(
        self, mz: torch.Tensor, intensity: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            mz.ndim != 2
            or intensity.shape != mz.shape
            or mask.shape != mz.shape
            or mask.dtype is not torch.bool
            or not mz.is_floating_point()
            or not intensity.is_floating_point()
            or mz.shape[0] == 0
            or mz.shape[1] == 0
        ):
            raise ValueError(
                "Pairwise spectrum encoder requires nonempty equally shaped floating peaks and boolean padding"
            )
        if intensity.device != mz.device or mask.device != mz.device:
            raise ValueError("m/z, intensity, and padding must share a device")
        # This check must precede embedding and pair allocation: it is a hard
        # shape guard for accidental full-dataset calls.
        if mz.shape[0] > self.pair_config["max_batch_size"]:
            raise ValueError("Pairwise spectrum batch exceeds max_batch_size")
        if mz.shape[1] > self.pair_config["max_tokens"]:
            raise ValueError("Pairwise spectrum length exceeds max_tokens")
        if bool(mask[:, 0].any()):
            raise ValueError("Pairwise spectrum encoder requires an unmasked mother-ion token at index zero")
        safe_mz = mz.masked_fill(mask, 0)
        safe_intensity = intensity.masked_fill(mask, 0)
        if not bool((torch.isfinite(safe_mz) & torch.isfinite(safe_intensity)).all()):
            raise ValueError("Pairwise spectrum encoder received non-finite unmasked peaks")
        return safe_mz, safe_intensity

    def forward(self, mz: torch.Tensor, intensity: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mz, intensity = self._validate_inputs(mz, intensity, mask)
        hidden = self.embedding(mz, intensity)
        if not self.pairwise_enabled:
            for layer in self._encoder.layers:
                hidden = layer(hidden, pair_bias=None, src_key_padding_mask=mask)
        else:
            pair_hidden = self.pair_mlp(self.pair_fourier_features(mz, mask))
            for layer, projection in zip(self._encoder.layers, self.head_projections, strict=True):
                pair_bias = projection(pair_hidden).permute(0, 3, 1, 2).contiguous()
                hidden = layer(hidden, pair_bias=pair_bias, src_key_padding_mask=mask)
        pooled = hidden.masked_fill(mask.unsqueeze(-1), 0).sum(dim=1)
        pooled = pooled / (~mask).sum(dim=1, keepdim=True)
        return self._activation(self._decoder(pooled))


def build_pairwise_spectrum_encoder(
    parent_config: Mapping[str, Any], pair_config: Mapping[str, Any]
) -> PairwiseSpectrumEncoder:
    """Build an isolated downstream pairwise spectrum encoder.

    The parent is always a fresh stock :class:`SiameseModel`; callers load a
    checkpoint into the returned module and do not mutate a shared pretrained
    model.  No defaults are applied to either configuration.
    """

    validate_parent_config(parent_config)
    validate_pair_config(pair_config)
    base = SiameseModel(**{field: parent_config[field] for field in PARENT_FIELDS})
    return PairwiseSpectrumEncoder(base, parent_config, pair_config)


__all__ = [
    "PAIR_FIELDS",
    "PARENT_FIELDS",
    "PairwiseSpectrumEncoder",
    "PairwiseTransformerEncoderLayer",
    "build_pairwise_spectrum_encoder",
    "validate_pair_config",
    "validate_parent_config",
]
