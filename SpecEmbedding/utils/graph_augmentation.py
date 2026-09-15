"""Small, validated helpers for molecular graph edge augmentation."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


EDGE_MASK_MODES = ("independent_rows", "bond_pairs")
DEFAULT_EDGE_MASK_MODE = "independent_rows"


def validate_edge_mask_mode(mode: object | None) -> str:
    """Return a supported edge-mask mode, keeping missing legacy values valid."""
    if mode is None:
        return DEFAULT_EDGE_MASK_MODE
    if mode not in EDGE_MASK_MODES:
        allowed = ", ".join(repr(value) for value in EDGE_MASK_MODES)
        raise ValueError(f"Unknown augmentation.edge_mask_mode {mode!r}; expected one of {allowed}")
    return mode


def _validated_bond_pair_rows(edge_index, edge_attr):
    """Return reciprocal row indices grouped by canonical undirected endpoint."""
    import torch

    if not isinstance(edge_index, torch.Tensor) or edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("bond-pair edge masking requires edge_index with shape [2, E]")

    num_edges = int(edge_index.shape[1])
    if edge_attr is not None and (edge_attr.ndim == 0 or int(edge_attr.shape[0]) != num_edges):
        raise ValueError("bond-pair edge masking requires edge_attr to have one row per edge")
    if num_edges and bool((edge_index[0] == edge_index[1]).any()):
        raise ValueError("bond-pair edge masking does not support self-loop rows")

    # Sorting each edge's endpoints makes the grouping independent of directed
    # row order.  Counts and reciprocal/attribute checks are all tensorized.
    canonical = torch.sort(edge_index, dim=0).values.t()
    _, inverse, counts = torch.unique(
        canonical,
        dim=0,
        sorted=True,
        return_inverse=True,
        return_counts=True,
    )
    if counts.numel() and bool((counts != 2).any()):
        raise ValueError("bond-pair edge masking requires exactly two reciprocal rows for every bond")

    pair_rows = torch.argsort(inverse, stable=True).reshape(-1, 2)
    if pair_rows.numel():
        first, second = pair_rows.unbind(dim=1)
        reciprocal = (
            (edge_index[0, first] == edge_index[1, second])
            & (edge_index[1, first] == edge_index[0, second])
        )
        if not bool(reciprocal.all()):
            raise ValueError("bond-pair edge masking found non-reciprocal duplicate rows")
        if edge_attr is not None and not torch.equal(edge_attr[first], edge_attr[second]):
            raise ValueError("bond-pair edge masking found inconsistent edge_attr for a bond")
    return pair_rows


def bond_pair_groups(
    edge_index,
    edge_attr=None,
) -> tuple[tuple[int, int], ...]:
    """Validate and return reciprocal directed rows for every undirected bond.

    Grouping uses canonical endpoint pairs, so reciprocal rows may appear in any
    order.  Every row must occur exactly once in a two-row reciprocal group, and
    reciprocal edge attributes must match exactly when present.
    """
    pair_rows = _validated_bond_pair_rows(edge_index, edge_attr)
    return tuple(tuple(pair) for pair in pair_rows.cpu().tolist())


def sample_edge_mask(
    edge_index,
    edge_attr,
    edge_mask_rate: float,
    mode: object | None,
) -> torch.Tensor:
    """Sample an edge mask for one augmentation call.

    The pair mode consumes ``E`` random values, matching the legacy draw count,
    and assigns the first value for each canonical bond group to both rows.
    Unused draws are intentionally consumed to avoid shifting unrelated random
    streams more than necessary when comparing the two modes.
    """
    import torch

    normalized_mode = validate_edge_mask_mode(mode)
    num_edges = int(edge_index.shape[1])
    if normalized_mode == "bond_pairs":
        pair_rows = _validated_bond_pair_rows(edge_index, edge_attr)
    else:
        pair_rows = None

    if edge_mask_rate <= 0 or num_edges == 0:
        return torch.ones(num_edges, dtype=torch.bool, device=edge_index.device)

    keep_prob = 1 - edge_mask_rate
    draws = torch.rand(num_edges, device=edge_index.device)
    if normalized_mode == "independent_rows":
        return draws < keep_prob

    mask = torch.zeros(num_edges, dtype=torch.bool, device=edge_index.device)
    pair_keep = draws[:pair_rows.shape[0]] < keep_prob
    mask[pair_rows.reshape(-1)] = pair_keep.repeat_interleave(2)
    return mask
