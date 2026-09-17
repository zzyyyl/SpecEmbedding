"""A small Graphormer molecular tower for the A33 controlled experiment.

The implementation follows the structural part of Graphormer (arXiv:2106.05234,
sections 3.1--3.2): categorical node features are augmented with in/out degree
embeddings, shortest-path distances are a per-head attention bias, and the edge
features on a shortest path are combined with a learned hop-wise mixing matrix.
The graph token is used for graph-level readout.  Relation tensors are prepared
outside the model (on CPU, and optionally cached) by the A33 relation-preparation
code.  In particular, this module never moves a CUDA graph back to CPU to run a
graph search during ``forward``.

The module deliberately keeps the local categorical atom and bond schema used by
``GINEEncoder``.  Bond categories in ``gr_path_edges`` are one-based, with zero
reserved for path padding.  Relation tensors are accepted in a packed form
(``sum(N_i ** 2)`` rows) or in a padded per-graph form; this makes the model work
with both a single ``Data`` object and a PyG ``Batch`` without teaching PyG a
new tensor concatenation policy.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from SpecEmbedding.data.graph_utils import ATOM_FEATURES, BOND_FEATURES
from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
from SpecEmbedding.models_precursor_delta import build_spectrum_encoder
from SpecEmbedding.utils.graphormer_execution import (
    GraphormerExecutionSettings,
    encode_graph_batch_in_chunks,
    normalize_graphormer_execution,
)

# These values are part of the A33 relation-cache schema.  Values below
# ``max_distance`` are real shortest-path distances.  The other three values
# are intentionally distinct so a missing/padded relation cannot look like a
# valid distance.
DEFAULT_MAX_DISTANCE = 128
DISTANCE_OVERFLOW = DEFAULT_MAX_DISTANCE + 1
DISTANCE_UNREACHABLE = DEFAULT_MAX_DISTANCE + 2
DISTANCE_PADDING = DEFAULT_MAX_DISTANCE + 3
DEFAULT_MAX_HOPS = 10


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_positive(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


GRAPHORMER_CONFIG_FIELDS = {
    "hidden_dim", "n_layers", "n_heads", "ffn_dim", "dropout_rate",
    "size_feature_dim", "norm_type", "norm_eps", "max_distance", "max_degree",
    "max_hops", "initialization_seed", "initialization_scheme", "graph_policy",
}


def normalize_graphormer_config(settings: dict | None, *, parent_mol_config: dict | None = None) -> dict:
    """Return the strict, checkpoint-friendly Graphormer construction settings.

    Formal A33 configuration is deliberately strict.  The returned mapping has
    one canonical spelling and is what ``construction_config`` records.  Alias
    spellings are not accepted here: a checkpoint must bind every architectural
    detail, including the relation-cache bucket limits and the independent
    molecular initialization seed.
    """

    if settings is None or not isinstance(settings, dict):
        raise ValueError("Graphormer settings must be a mapping")
    unknown = set(settings) - GRAPHORMER_CONFIG_FIELDS
    missing = GRAPHORMER_CONFIG_FIELDS - set(settings)
    if unknown:
        raise ValueError(f"Unknown Graphormer settings: {sorted(unknown)!r}")
    if missing:
        raise ValueError(f"Incomplete Graphormer settings; missing {sorted(missing)!r}")
    hidden_dim = settings["hidden_dim"]
    n_layers = settings["n_layers"]
    n_heads = settings["n_heads"]
    ffn_dim = settings["ffn_dim"]
    dropout_rate = settings["dropout_rate"]
    size_feature_dim = settings["size_feature_dim"]
    norm_type = settings["norm_type"]
    norm_eps = settings["norm_eps"]
    max_distance = settings["max_distance"]
    max_degree = settings["max_degree"]
    max_hops = settings["max_hops"]
    initialization_seed = settings["initialization_seed"]
    initialization_scheme = settings["initialization_scheme"]
    graph_policy = settings["graph_policy"]

    _positive_int(hidden_dim, "hidden_dim")
    _positive_int(n_layers, "n_layers")
    _positive_int(n_heads, "n_heads")
    _positive_int(ffn_dim, "ffn_dim")
    _positive_int(size_feature_dim, "size_feature_dim")
    _positive_int(max_distance, "max_distance")
    _positive_int(max_degree, "max_degree")
    _positive_int(max_hops, "max_hops")
    _positive_int(initialization_seed, "initialization_seed")
    if initialization_scheme != "graphormer_v1":
        raise ValueError("A33 Graphormer requires initialization_scheme='graphormer_v1'")
    if hidden_dim % n_heads:
        raise ValueError("hidden_dim must be divisible by n_heads")
    if norm_type not in {"layernorm", "layer_norm"}:
        raise ValueError("Graphormer currently supports only layernorm")
    norm_eps = _finite_positive(norm_eps, "norm_eps")
    if isinstance(dropout_rate, bool) or not isinstance(dropout_rate, (int, float)) or not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be in [0, 1)")
    if graph_policy != "rdkit_sanitized":
        raise ValueError("A33 Graphormer requires the rdkit_sanitized graph policy")
    return {
        "hidden_dim": int(hidden_dim),
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "ffn_dim": int(ffn_dim),
        "dropout_rate": float(dropout_rate),
        "size_feature_dim": int(size_feature_dim),
        "norm_type": "layernorm",
        "norm_eps": norm_eps,
        "max_distance": int(max_distance),
        "max_degree": int(max_degree),
        "max_hops": int(max_hops),
        "initialization_seed": int(initialization_seed),
        "initialization_scheme": initialization_scheme,
        "graph_policy": graph_policy,
    }


class _GraphormerBlock(nn.Module):
    """Pre-LN self-attention block with a per-head additive relation bias."""

    def __init__(self, hidden_dim: int, n_heads: int, ffn_dim: int, dropout_rate: float, norm_eps: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.norm1 = nn.LayerNorm(hidden_dim, eps=norm_eps)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout_rate)
        self.out_dropout = nn.Dropout(dropout_rate)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=norm_eps)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.ffn_dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, attention_bias: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        residual = x
        normalized = self.norm1(x)
        batch_size, sequence_length, _ = normalized.shape
        qkv = self.qkv(normalized).reshape(batch_size, sequence_length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores + attention_bias
        # A key-padding mask is deliberately applied after adding the learned
        # bias.  Padded nodes therefore cannot leak through any relation code.
        scores = scores.masked_fill(key_padding_mask[:, None, None, :], torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1)
        attention = self.attn_dropout(attention)
        attended = torch.matmul(attention, v).transpose(1, 2).reshape(batch_size, sequence_length, self.hidden_dim)
        x = residual + self.out_dropout(self.out_proj(attended))
        x = x + self.ffn_dropout(self.ffn(self.norm2(x)))
        return x


class GraphormerEncoder(nn.Module):
    """Small Graphormer molecular encoder with the local SpecEmbedding schema.

    ``gr_distance``, ``gr_path_edges`` and ``gr_path_length`` must be generated
    from the same graph view as ``x``.  They may be supplied as packed tensors
    (one row block per graph) or as a list/tuple of per-graph tensors.  This
    encoder only performs tensor operations in ``forward``; shortest paths are a
    responsibility of the relation-preparation/cache layer.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        n_layers: int = 4,
        n_heads: int = 8,
        ffn_dim: int = 512,
        dropout_rate: float = 0.2,
        size_feature_dim: int = 32,
        norm_type: str = "layernorm",
        norm_eps: float = 1e-5,
        max_distance: int = DEFAULT_MAX_DISTANCE,
        max_degree: int = DEFAULT_MAX_DISTANCE,
        max_hops: int = DEFAULT_MAX_HOPS,
        graph_policy: str = "rdkit_sanitized",
        initialization_seed: int = 33042,
        initialization_scheme: str = "graphormer_v1",
    ):
        super().__init__()
        settings = normalize_graphormer_config({
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "ffn_dim": ffn_dim,
            "dropout_rate": dropout_rate,
            "size_feature_dim": size_feature_dim,
            "norm_type": norm_type,
            "norm_eps": norm_eps,
            "max_distance": max_distance,
            "max_degree": max_degree,
            "max_hops": max_hops,
            "initialization_seed": initialization_seed,
            "initialization_scheme": initialization_scheme,
            "graph_policy": graph_policy,
        })
        self.settings = copy.deepcopy(settings)
        self.emb_dim = settings["hidden_dim"]
        self.dropout_rate = settings["dropout_rate"]
        self.norm_type = settings["norm_type"]
        self.norm_eps = settings["norm_eps"]
        self.max_distance = settings["max_distance"]
        self.max_degree = settings["max_degree"]
        self.max_hops = settings["max_hops"]
        self.n_heads = settings["n_heads"]

        self.atom_embeddings = nn.ModuleList()
        atom_input_dim = 0
        for values in ATOM_FEATURES.values():
            dim = 4 if len(values) <= 2 else 20
            self.atom_embeddings.append(nn.Embedding(len(values), dim))
            atom_input_dim += dim
        self.atom_proj = nn.Linear(atom_input_dim, self.emb_dim)

        # The same categorical bond schema is used for each shortest-path hop.
        # Zero is reserved for padding; actual graph_utils values are shifted by
        # one by relation preparation before entering these embeddings.
        self.bond_path_embeddings = nn.ModuleList([
            nn.Embedding(len(values) + 1, self.n_heads, padding_idx=0)
            for values in BOND_FEATURES.values()
        ])
        # Graphormer's multi-hop ``edge_dis_encoder`` is a learned
        # hop-specific HxH map.  Keeping the full head mixing (rather than a
        # scalar per hop) is important: it is the part that turns each path
        # hop's categorical edge encoding into a per-attention-head bias.
        self.edge_dis_encoder = nn.Parameter(torch.empty(self.max_hops, self.n_heads, self.n_heads))
        nn.init.normal_(self.edge_dis_encoder, mean=0.0, std=0.02)

        # The formal A33 relation schema uses max_distance=max_degree=128,
        # giving overflow/unreachable/padding distance codes 129/130/131.
        # Keeping the limits in metadata also permits a separately bound small
        # synthetic schema without silently reusing the wrong embedding table.
        self.distance_overflow = self.max_distance + 1
        self.distance_unreachable = self.max_distance + 2
        self.distance_padding = self.max_distance + 3
        self.degree_overflow = self.max_degree + 1
        degree_bins = self.degree_overflow + 1
        self.in_degree_embedding = nn.Embedding(degree_bins, self.emb_dim)
        self.out_degree_embedding = nn.Embedding(degree_bins, self.emb_dim)
        distance_bins = self.distance_padding + 1
        self.distance_embedding = nn.Embedding(distance_bins, self.n_heads, padding_idx=self.distance_padding)
        self.graph_token = nn.Parameter(torch.zeros(self.emb_dim))
        self.graph_token_virtual_distance = nn.Parameter(torch.zeros(self.n_heads))

        self.layers = nn.ModuleList([
            _GraphormerBlock(self.emb_dim, self.n_heads, settings["ffn_dim"], self.dropout_rate, self.norm_eps)
            for _ in range(settings["n_layers"])
        ])
        # The reference encoder applies one embedding dropout after adding the
        # graph token and degree features, before the transformer stack.  Keep
        # this separate from the per-block residual/dropout paths so the
        # pre-LN block still follows the official execution order.
        self.input_dropout = nn.Dropout(self.dropout_rate)
        self.size_proj = nn.Sequential(
            nn.Linear(2, settings["size_feature_dim"]),
            nn.ReLU(),
            nn.Linear(settings["size_feature_dim"], settings["size_feature_dim"]),
        )
        self.readout = nn.Linear(self.emb_dim + settings["size_feature_dim"], self.emb_dim)
        self._initialize_graphormer_parameters(settings["n_layers"])

    def _initialize_graphormer_parameters(self, n_layers: int) -> None:
        """Use the initialization specified by Graphormer v1's source.

        Linear weights use N(0, .02/sqrt(n_layers)); embedding weights use
        N(0, .02), and every declared embedding padding row is restored to
        zero.  The local categorical adapters use the same explicit scheme so
        no PyTorch-version default becomes part of an A33 checkpoint.
        """
        linear_std = 0.02 / math.sqrt(n_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=linear_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
        nn.init.normal_(self.edge_dis_encoder, mean=0.0, std=0.02)
        nn.init.normal_(self.graph_token, mean=0.0, std=0.02)
        nn.init.normal_(self.graph_token_virtual_distance, mean=0.0, std=0.02)

    @property
    def construction_config(self) -> dict:
        return copy.deepcopy(self.settings)

    def _relation(self, graph, name: str, *, required: bool = True):
        if graph is None:
            if required:
                raise ValueError(f"Graphormer relation '{name}' is required")
            return None
        if isinstance(graph, dict):
            value = graph.get(name)
        else:
            value = getattr(graph, name, None)
        if value is None and required:
            raise ValueError(f"Graphormer relation '{name}' is missing; prepare it before forward")
        return value

    @staticmethod
    def _counts(batch: torch.Tensor, graph_size_features: torch.Tensor) -> torch.Tensor:
        if batch.ndim != 1 or batch.dtype != torch.long:
            raise ValueError("Graphormer batch must be a one-dimensional int64 tensor")
        if batch.numel() == 0:
            raise ValueError("Graphormer cannot encode an empty node batch")
        num_graphs = graph_size_features.numel() // 2
        if graph_size_features.numel() % 2 or num_graphs <= 0:
            raise ValueError("graph_size_features must contain two values per graph")
        counts = torch.bincount(batch, minlength=num_graphs)
        return counts

    @staticmethod
    def _packed_square(value, counts_cpu: list[int], *, name: str, trailing_shape: tuple[int, ...] = ()) -> torch.Tensor:
        """Return packed relation rows without a per-graph device loop.

        PyG's default concatenation gives the formal relation cache exactly the
        first dimension used here: ``sum_i N_i**2``.  A padded tensor or a
        per-graph sequence remains accepted for synthetic callers and is
        normalized on the host before one tensor is moved to the model device.
        """
        if isinstance(value, (list, tuple)):
            if len(value) != len(counts_cpu):
                raise ValueError(f"{name} list length differs from graph count")
            return torch.cat([item.reshape(-1, *trailing_shape) for item in value], dim=0)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{name} must be a tensor or per-graph sequence")
        total_square = sum(int(n) * int(n) for n in counts_cpu)
        if value.ndim >= 1 and value.shape[0] == total_square:
            return value.reshape(total_square, *trailing_shape)
        max_nodes = max(int(n) for n in counts_cpu)
        if value.ndim >= 3 and value.shape[0] == len(counts_cpu) and value.shape[1:3] == (max_nodes, max_nodes):
            return torch.cat([
                value[index, :n, :n].reshape(int(n) * int(n), *trailing_shape)
                for index, n in enumerate(counts_cpu)
            ], dim=0)
        if len(counts_cpu) == 1 and value.shape[:2] == (counts_cpu[0], counts_cpu[0]):
            return value.reshape(total_square, *trailing_shape)
        raise ValueError(f"{name} shape {tuple(value.shape)} cannot be packed for graph sizes {counts_cpu}")

    @staticmethod
    def _packed_nodes(value, counts_cpu: list[int], *, name: str) -> torch.Tensor:
        if isinstance(value, (list, tuple)):
            if len(value) != len(counts_cpu):
                raise ValueError(f"{name} list length differs from graph count")
            return torch.cat(list(value), dim=0)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{name} must be a tensor or per-graph sequence")
        total = sum(int(n) for n in counts_cpu)
        if value.ndim >= 1 and value.shape[0] == total:
            return value
        max_nodes = max(int(n) for n in counts_cpu)
        if value.ndim >= 2 and value.shape[0] == len(counts_cpu) and value.shape[1] == max_nodes:
            return torch.cat([value[index, :n] for index, n in enumerate(counts_cpu)], dim=0)
        if len(counts_cpu) == 1 and value.shape[0] == counts_cpu[0]:
            return value
        raise ValueError(f"{name} shape {tuple(value.shape)} cannot be packed for graph sizes {counts_cpu}")

    def _validate_distances(self, distances: torch.Tensor) -> torch.Tensor:
        if distances.dtype != torch.long:
            distances = distances.to(torch.long)
        return distances

    def _path_bias(self, path_edges: torch.Tensor, path_length: torch.Tensor) -> torch.Tensor:
        if path_edges.ndim != 3 or path_edges.shape[-1] != len(BOND_FEATURES):
            raise ValueError("gr_path_edges must have shape [N*N, max_hops, bond_features]")
        if path_edges.shape[1] != self.max_hops:
            raise ValueError("gr_path_edges max_hops differs from model configuration")
        if path_edges.dtype != torch.long:
            path_edges = path_edges.to(torch.long)
        if path_length.ndim != 1 or path_length.shape[0] != path_edges.shape[0]:
            raise ValueError("gr_path_length must be packed as [N*N]")
        # Accumulate one hop at a time rather than explicitly stacking a
        # [pairs, hops, heads] path representation. Autograd may still retain
        # intermediate values; activation checkpointing controls that lifetime.
        path_bias = torch.zeros(
            (path_edges.shape[0], self.n_heads),
            dtype=self.edge_dis_encoder.dtype,
            device=path_edges.device,
        )
        edge_dis_encoder = self.edge_dis_encoder.to(dtype=path_bias.dtype)
        for hop in range(self.max_hops):
            hop_repr = torch.zeros_like(path_bias)
            for feature_index, embedding in enumerate(self.bond_path_embeddings):
                hop_repr = hop_repr + embedding(path_edges[:, hop, feature_index])
            hop_repr = hop_repr / len(self.bond_path_embeddings)
            path_bias = path_bias + torch.matmul(hop_repr, edge_dis_encoder[hop])
        # The relation preparer caps this value at max_hops.  Clamping here
        # keeps the model faithful to Graphormer's truncated-path denominator
        # even for an explicitly supplied long-path diagnostic tensor.
        length = path_length.to(dtype=path_bias.dtype).clamp_min(1).clamp_max(self.max_hops).unsqueeze(-1)
        return path_bias / length

    def _make_attention_bias(self, distances, path_edges, path_length, counts, counts_cpu, *, device, dtype):
        distance = self._packed_square(distances, counts_cpu, name="gr_distance").to(device=device, dtype=torch.long)
        path = self._packed_square(
            path_edges, counts_cpu, name="gr_path_edges",
            trailing_shape=(self.max_hops, len(BOND_FEATURES)),
        ).to(device=device, dtype=torch.long)
        length = self._packed_square(path_length, counts_cpu, name="gr_path_length").to(device=device)
        counts_device = counts.to(device=device)
        batch_size = len(counts_cpu)
        max_nodes = max(counts_cpu)
        sequence_length = max_nodes + 1
        # Keep the head dimension last while scattering packed pairs.  A
        # permuted non-contiguous view would otherwise be copied by ``reshape``
        # and silently lose the indexed updates.
        bias_flat = torch.zeros(
            (batch_size, sequence_length, sequence_length, self.n_heads),
            device=device, dtype=dtype,
        )
        bias_values = bias_flat.view(-1, self.n_heads)
        pair_counts = counts_device.square()
        graph_index = torch.repeat_interleave(torch.arange(batch_size, device=device), pair_counts)
        graph_offsets = torch.cat((torch.zeros(1, device=device, dtype=torch.long), pair_counts.cumsum(0)[:-1]))
        pair_offset = torch.repeat_interleave(graph_offsets, pair_counts)
        pair_local = torch.arange(distance.shape[0], device=device) - pair_offset
        pair_nodes = torch.repeat_interleave(counts_device, pair_counts)
        row = pair_local // pair_nodes
        column = pair_local.remainder(pair_nodes)
        spatial = self.distance_embedding(self._validate_distances(distance))
        relation_bias = spatial + self._path_bias(path, length)
        pair_index = ((graph_index * sequence_length + row + 1) * sequence_length + column + 1)
        bias_values[pair_index] = relation_bias
        node_counts = counts_device
        node_graph = torch.repeat_interleave(torch.arange(batch_size, device=device), node_counts)
        node_offsets = torch.cat((torch.zeros(1, device=device, dtype=torch.long), node_counts.cumsum(0)[:-1]))
        node_offset = torch.repeat_interleave(node_offsets, node_counts)
        node_local = torch.arange(sum(counts_cpu), device=device) - node_offset
        virtual = self.graph_token_virtual_distance.to(dtype=dtype)
        target_index = ((node_graph * sequence_length + node_local + 1) * sequence_length)
        source_index = (node_graph * sequence_length * sequence_length) + (node_local + 1)
        bias_values[target_index] = virtual
        bias_values[source_index] = virtual
        token_index = torch.arange(batch_size, device=device) * (sequence_length * sequence_length)
        bias_values[token_index] = virtual
        return bias_flat.permute(0, 3, 1, 2).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        graph_size_features: torch.Tensor,
        *,
        gr_node_ids=None,
        gr_num_nodes=None,
        gr_degree=None,
        gr_in_degree=None,
        gr_out_degree=None,
        gr_distance=None,
        gr_path_edges=None,
        gr_path_length=None,
    ) -> torch.Tensor:
        if x.ndim != 2 or x.dtype != torch.long or x.shape[1] != len(ATOM_FEATURES):
            raise ValueError("Graphormer x must be [nodes, local atom feature count] int64")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype != torch.long:
            raise ValueError("Graphormer edge_index must be [2, edges] int64")
        if edge_attr.ndim != 2 or edge_attr.shape[1] != len(BOND_FEATURES) or edge_attr.dtype != torch.long:
            raise ValueError("Graphormer edge_attr must use the local bond feature schema")
        counts = self._counts(batch, graph_size_features)
        counts_cpu = counts.detach().cpu().tolist()
        if any(int(count) <= 0 for count in counts_cpu):
            raise ValueError("Graphormer batch IDs must be contiguous and every graph nonempty")
        if sum(int(count) for count in counts_cpu) != x.shape[0]:
            raise ValueError("Graphormer batch IDs are not contiguous with the node tensor")
        if gr_degree is None and gr_in_degree is not None and gr_out_degree is not None:
            gr_degree = torch.stack((gr_in_degree, gr_out_degree), dim=-1)
        if gr_degree is None:
            raise ValueError("Graphormer relation 'gr_degree' or gr_in_degree/gr_out_degree is required")
        if gr_distance is None or gr_path_edges is None or gr_path_length is None:
            raise ValueError("Graphormer distance/path relations are required; prepare them before forward")

        node_features = torch.cat([embedding(x[:, index]) for index, embedding in enumerate(self.atom_embeddings)], dim=-1)
        h_node = self.atom_proj(node_features)
        degree = self._packed_nodes(gr_degree, counts_cpu, name="gr_degree")
        if degree.ndim == 1:
            degree = torch.stack((degree, degree), dim=-1)
        if degree.shape != (x.shape[0], 2):
            raise ValueError("gr_degree must contain [in_degree, out_degree] for each node")
        degree = degree.to(device=x.device, dtype=torch.long).clamp_min(0)
        degree = torch.where(degree > self.max_degree,
                             torch.full_like(degree, self.degree_overflow), degree)
        in_degree, out_degree = degree[:, 0], degree[:, 1]
        h_node = h_node + self.in_degree_embedding(in_degree) + self.out_degree_embedding(out_degree)

        batch_size = counts.numel()
        counts_device = counts.to(device=x.device)
        max_nodes = max(counts_cpu)
        sequence_length = max_nodes + 1
        padded = h_node.new_zeros((batch_size, sequence_length, self.emb_dim))
        graph_index = torch.repeat_interleave(torch.arange(batch_size, device=x.device), counts_device)
        node_offsets = torch.cat((torch.zeros(1, device=x.device, dtype=torch.long), counts_device.cumsum(0)[:-1]))
        node_offset = torch.repeat_interleave(node_offsets, counts_device)
        node_local = torch.arange(x.shape[0], device=x.device) - node_offset
        padded[:, 0] = self.graph_token
        padded[graph_index, node_local + 1] = h_node
        padded = self.input_dropout(padded)
        valid_nodes = torch.arange(max_nodes, device=x.device).unsqueeze(0) < counts_device.unsqueeze(1)
        padding_mask = torch.cat((torch.zeros((batch_size, 1), dtype=torch.bool, device=x.device), ~valid_nodes), dim=1)
        attention_bias = self._make_attention_bias(
            gr_distance, gr_path_edges, gr_path_length, counts, counts_cpu,
            device=x.device, dtype=padded.dtype,
        )
        for layer in self.layers:
            padded = layer(padded, attention_bias, padding_mask)
        graph_repr = padded[:, 0]
        sizes = graph_size_features.view(batch_size, -1).to(device=x.device, dtype=graph_repr.dtype)
        if sizes.shape[1] != 2:
            raise ValueError("graph_size_features must contain exactly two values per graph")
        graph_repr = torch.cat((graph_repr, self.size_proj(sizes)), dim=-1)
        return F.gelu(self.readout(graph_repr))


class GraphormerAlignmentModel(SpecMolAlignModel):
    """The A33 Graphormer molecule tower with the A12 spectrum tower intact."""

    def __init__(
        self,
        *,
        parent_model_config: dict,
        graphormer_config: dict | None = None,
        graphormer_execution: dict | None = None,
    ):
        if not isinstance(parent_model_config, dict):
            raise ValueError("parent_model_config must be a mapping")
        if parent_model_config.get("type") in {"graphormer", "graphormer_alignment"}:
            raise ValueError("Graphormer parent must be the original GINE construction")
        parent = copy.deepcopy(parent_model_config)
        if not isinstance(parent.get("spec_encoder"), dict) or not isinstance(parent.get("align"), dict):
            raise ValueError("Graphormer parent is missing spec_encoder or align configuration")
        parent_mol = parent.get("mol_encoder")
        if not isinstance(parent_mol, dict):
            raise ValueError("Graphormer parent is missing mol_encoder configuration")
        settings = normalize_graphormer_config(graphormer_config, parent_mol_config=parent_mol)
        align = parent["align"]
        # The graph policy is a source/data binding, not an optional model
        # shortcut.  Keep it in the molecule metadata even though the encoder
        # itself receives already-tokenized graphs.
        if settings["hidden_dim"] != parent_mol.get("emb_dim"):
            raise ValueError("A33 Graphormer hidden_dim must match the parent molecular embedding width")
        execution = normalize_graphormer_execution(graphormer_execution)
        execution_settings = (
            GraphormerExecutionSettings.from_dict(execution) if execution is not None else None
        )

        # A12's fresh constructor consumes RNG in the order molecule -> spectrum
        # -> projection heads.  Construct that reference once, retain every
        # non-molecule initial tensor, then construct the new molecule under an
        # isolated, explicitly seeded CPU RNG scope.  The scope is restored on
        # exit, so the caller's RNG stream is exactly where a fresh A12 model
        # would have left it; no pretrained or parent weight is loaded here.
        parent_molecule = GINEEncoder(**{key: value for key, value in parent_mol.items() if key != "graph_policy"})
        parent_spectrum = build_spectrum_encoder(parent["spec_encoder"])
        fresh_parent = SpecMolAlignModel(
            spec_encoder=parent_spectrum,
            mol_encoder=parent_molecule,
            spec_dim=parent["spec_encoder"]["dim_target"],
            hidden_dim=align["final_dim"],
            final_dim=align["final_dim"],
            dropout_rate=align["dropout_rate"],
            tau=align["tau"],
            spectrum_conditioning=parent.get("spectrum_conditioning"),
            inbatch_sigmoid=parent.get("inbatch_sigmoid"),
        )

        with torch.random.fork_rng(devices=[]):
            # Seed only the CPU default generator.  ``torch.manual_seed`` also
            # calls CUDA manual_seed_all, which would perturb a caller's GPU
            # RNG stream even though all construction below is on CPU.
            torch.random.default_generator.manual_seed(settings["initialization_seed"])
            molecule = GraphormerEncoder(**{
                key: value for key, value in settings.items()
                if key != "graph_policy"
            })
            spectrum = build_spectrum_encoder(parent["spec_encoder"])
            candidate = SpecMolAlignModel(
                spec_encoder=spectrum,
                mol_encoder=molecule,
                spec_dim=parent["spec_encoder"]["dim_target"],
                hidden_dim=align["final_dim"],
                final_dim=align["final_dim"],
                dropout_rate=align["dropout_rate"],
                tau=align["tau"],
                spectrum_conditioning=parent.get("spectrum_conditioning"),
                inbatch_sigmoid=parent.get("inbatch_sigmoid"),
            )

            # Keep A12's freshly initialized spectrum tower, both projection
            # heads, temperature and optional scalar/buffer state.  Only the
            # molecular encoder is replaced by the seeded Graphormer.
            parent_state = fresh_parent.state_dict()
            candidate_state = candidate.state_dict()
            inherited = {
                key: value for key, value in parent_state.items()
                if not key.startswith("mol_encoder.") and key in candidate_state
            }
            missing, unexpected = candidate.load_state_dict(inherited, strict=False)
            allowed_missing = {key for key in candidate_state if key.startswith("mol_encoder.")}
            if set(missing) != allowed_missing or unexpected:
                raise RuntimeError("Graphormer construction failed to preserve the A12 non-molecule state")

        # Avoid calling the parent constructor a second time: it would consume
        # another initialization stream and would silently invalidate the A12
        # RNG-equivalence guarantee above.  Register the already constructed
        # modules/parameters directly on this module instead.
        nn.Module.__init__(self)
        self.spec_encoder = candidate.spec_encoder
        self.mol_encoder = candidate.mol_encoder
        self.spec_proj = candidate.spec_proj
        self.mol_proj = candidate.mol_proj
        self.logit_scale = candidate.logit_scale
        self.inbatch_sigmoid = candidate.inbatch_sigmoid
        if hasattr(candidate, "inbatch_bias"):
            self.inbatch_bias = candidate.inbatch_bias
            self.register_buffer("inbatch_bias_calibrated", candidate.inbatch_bias_calibrated)
        self.spectrum_conditioning = candidate.spectrum_conditioning
        self.graphormer_execution = execution_settings
        self._construction_config = {
            **parent,
            "type": "graphormer",
            # Keep the parent GINE schema intact.  Formal model metadata binds
            # the replacement backbone in its separate ``graphormer`` field;
            # merging the two would make the parent fields ambiguous and would
            # fail the strict checkpoint validator.
            "mol_encoder": copy.deepcopy(parent_mol),
            "graphormer": copy.deepcopy(settings),
        }
        if execution is not None:
            self._construction_config["graphormer_execution"] = execution

    def construction_config(self) -> dict:
        return copy.deepcopy(self._construction_config)

    def _encode_mol_dense(self, mol_graph):
        relation_kwargs = {
            name: getattr(mol_graph, name, None)
            for name in (
                "gr_node_ids", "gr_num_nodes", "gr_degree", "gr_distance",
                "gr_in_degree", "gr_out_degree",
                "gr_path_edges", "gr_path_length",
            )
        }
        result = self.mol_encoder(
            mol_graph.x,
            mol_graph.edge_index,
            mol_graph.edge_attr,
            mol_graph.batch,
            mol_graph.graph_size_features,
            **relation_kwargs,
        )
        return self.mol_proj(result)

    def encode_mol(self, mol_graph, normalize: bool = False):
        execution = self.graphormer_execution
        if execution is None or not execution.enabled:
            result = self._encode_mol_dense(mol_graph)
        else:
            checkpoint_active = (
                execution.activation_checkpoint and self.training and torch.is_grad_enabled()
            )
            result = encode_graph_batch_in_chunks(
                mol_graph,
                self._encode_mol_dense,
                settings=execution,
                device=self.mol_proj[0].weight.device,
                checkpoint_active=checkpoint_active,
            )
        return F.normalize(result, dim=-1) if normalize else result


__all__ = [
    "DEFAULT_MAX_DISTANCE",
    "DISTANCE_OVERFLOW",
    "DISTANCE_UNREACHABLE",
    "DISTANCE_PADDING",
    "DEFAULT_MAX_HOPS",
    "normalize_graphormer_config",
    "GraphormerEncoder",
    "GraphormerAlignmentModel",
]
