import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool

from SpecEmbedding.data.graph_utils import ATOM_FEATURES, BOND_FEATURES
from SpecEmbedding.loss_align import validate_inbatch_sigmoid_settings
from SpecEmbedding.models import SiameseModel


def build_norm(norm_type: str, emb_dim: int, eps: float = 1e-5) -> nn.Module:
    norm_type = norm_type.lower()
    if norm_type == "layernorm":
        return nn.LayerNorm(emb_dim, eps=eps)
    if norm_type == "rmsnorm":
        return nn.RMSNorm(emb_dim, eps=eps)
    raise ValueError(f"Unsupported norm_type: {norm_type}. Use 'layernorm' or 'rmsnorm'.")


class GINEEncoder(nn.Module):
    """基于 GINE (Graph Isomorphism Network with Edge features) 的分子编码器"""
    def __init__(
        self,
        emb_dim: int,
        n_layers: int,
        dropout_rate: float,
        size_feature_dim: int = 32,
        norm_type: str = "layernorm",
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.dropout_rate = dropout_rate
        self.norm_type = norm_type
        self.norm_eps = norm_eps
        if size_feature_dim <= 0:
            raise ValueError("size_feature_dim must be greater than 0")

        # 1. 节点特征嵌入：根据类别数分配较小维度，拼接后投影 (避免维度冗余)
        self.atom_embeddings = nn.ModuleList()
        atom_emb_dim = 0
        for values in ATOM_FEATURES.values():
            n_cat = len(values)
            dim = 4 if n_cat <= 2 else 20
            self.atom_embeddings.append(nn.Embedding(n_cat, dim))
            atom_emb_dim += dim
        
        self.atom_proj = nn.Linear(atom_emb_dim, emb_dim)

        # 2. 边特征嵌入
        self.bond_embeddings = nn.ModuleList()
        total_bond_feat_dim = 0
        for values in BOND_FEATURES.values():
            n_cat = len(values)
            dim = 4 if n_cat <= 2 else 20
            self.bond_embeddings.append(nn.Embedding(n_cat, dim))
            total_bond_feat_dim += dim
            
        self.bond_proj = nn.Linear(total_bond_feat_dim, emb_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            # GINEConv 需要一个 MLP 
            mlp = nn.Sequential(
                nn.Linear(emb_dim, emb_dim * 2),
                nn.ReLU(),
                nn.Linear(emb_dim * 2, emb_dim)
            )
            self.convs.append(GINEConv(nn=mlp, train_eps=True))
            self.norms.append(build_norm(norm_type, emb_dim, eps=norm_eps))

        # 使用 mean pooling 表示结构信息，并通过显式规模特征补充 size signal
        self.size_proj = nn.Sequential(
            nn.Linear(2, size_feature_dim),
            nn.ReLU(),
            nn.Linear(size_feature_dim, size_feature_dim),
        )
        self.fc = nn.Linear(emb_dim + size_feature_dim, emb_dim)

    def _after_local_update(self, h_node, batch, layer_index, num_graphs):
        """Downstream variants may exchange graph context between local layers."""
        return h_node

    def forward(self, x, edge_index, edge_attr, batch, graph_size_features):
        # 1. 节点与边特征的拼接与投影
        h_node = torch.cat([
            emb(x[:, i]) for i, emb in enumerate(self.atom_embeddings)
        ], dim=-1)
        h_node = self.atom_proj(h_node)

        h_edge = torch.cat([
            emb(edge_attr[:, i]) for i, emb in enumerate(self.bond_embeddings)
        ], dim=-1)
        h_edge = self.bond_proj(h_edge)

        # 2. GINE 消息传递
        num_graphs = graph_size_features.numel() // 2
        for layer_index, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h_res = h_node
            h_node = norm(h_node)
            h_node = conv(h_node, edge_index, edge_attr=h_edge)
            h_node = F.relu(h_node)
            h_node = F.dropout(h_node, p=self.dropout_rate, training=self.training)
            h_node = h_node + h_res
            if layer_index + 1 < len(self.convs):
                h_node = self._after_local_update(h_node, batch, layer_index, num_graphs)

        # 3. 全局池化 (Graph-level representation): Mean + explicit size feature
        graph_mean = global_mean_pool(h_node, batch)
        graph_size_features = graph_size_features.view(graph_mean.size(0), -1).to(
            device=graph_mean.device,
            dtype=graph_mean.dtype,
        )
        size_repr = self.size_proj(graph_size_features)
        graph_repr = torch.cat([graph_mean, size_repr], dim=-1)

        return F.relu(self.fc(graph_repr))

class SpecMolAlignModel(nn.Module):
    """质谱-分子对齐模型：双塔结构 (Spec Siamese + Mol GINE)"""
    def __init__(
        self,
        spec_encoder: SiameseModel,
        mol_encoder: GINEEncoder,
        spec_dim: int,
        hidden_dim: int,
        final_dim: int,
        dropout_rate: float,
        tau: float,
        spectrum_conditioning=None,
        inbatch_sigmoid=None,
    ):
        super().__init__()
        self.spec_encoder = spec_encoder
        self.mol_encoder = mol_encoder

        self.spec_proj = nn.Sequential(
            nn.Linear(spec_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, final_dim)
        )

        self.mol_proj = nn.Sequential(
            nn.Linear(mol_encoder.emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, final_dim)
        )

        if tau <= 0:
            raise ValueError("tau must be greater than 0")
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / tau), dtype=torch.float32))

        # A29's bias is a scalar state item rather than an embedding or an
        # output feature.  Zero construction consumes no RNG and leaves all
        # legacy model state absent when the option is not explicitly bound.
        self.inbatch_sigmoid = None
        if inbatch_sigmoid is not None:
            self.inbatch_sigmoid = validate_inbatch_sigmoid_settings(inbatch_sigmoid)
            self.inbatch_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.register_buffer("inbatch_bias_calibrated", torch.zeros((), dtype=torch.bool))

        # Construct every A12 projection parameter first.  The optional branch
        # then widens only the first spectrum projection under an isolated RNG
        # context and initializes its added columns to zero.
        self.spectrum_conditioning = None
        if spectrum_conditioning is not None:
            from SpecEmbedding.models_spectrum_conditioning import (
                GlobalSpectrumConditioning,
                validate_spectrum_conditioning,
                widen_spec_projection,
            )

            validate_spectrum_conditioning(spectrum_conditioning)
            if hasattr(spec_encoder, "conditioning"):
                raise ValueError("Global spectrum conditioning cannot combine with peak-level adduct conditioning")
            conditioner = GlobalSpectrumConditioning(spectrum_conditioning)
            widen_spec_projection(self.spec_proj, spec_dim=spec_dim,
                                  condition_dim=conditioner.output_dim)
            self.spectrum_conditioning = conditioner

    def encode_spec(self, spec_mz, spec_intensity, spec_mask, normalize: bool = False, *, adduct_ids=None,
                    collision_energy=None, collision_energy_known=None):
        from SpecEmbedding.models_adduct import AdductConditionedEncoder

        if isinstance(self.spec_encoder, AdductConditionedEncoder):
            f_spec = self.spec_encoder(spec_mz, spec_intensity, spec_mask, adduct_ids)
        else:
            if adduct_ids is not None and self.spectrum_conditioning is None:
                raise ValueError('Adduct input supplied to an unconditioned spectrum tower')
            f_spec = self.spec_encoder(spec_mz, spec_intensity, spec_mask)
        if self.spectrum_conditioning is None:
            if collision_energy is not None or collision_energy_known is not None:
                raise ValueError('Collision-energy input supplied to an unconditioned alignment model')
        elif self.spectrum_conditioning.mode == "ce_only":
            if adduct_ids is not None:
                raise ValueError('CE-only spectrum conditioning rejects adduct model inputs')
            if collision_energy is None or collision_energy_known is None:
                raise ValueError('CE-only spectrum conditioning requires CE and an explicit known mask')
            condition = self.spectrum_conditioning(
                collision_energy=collision_energy.to(f_spec.device),
                collision_energy_known=collision_energy_known.to(f_spec.device),
            )
            f_spec = torch.cat((f_spec, condition.to(dtype=f_spec.dtype)), dim=-1)
        else:
            if adduct_ids is None or collision_energy is None or collision_energy_known is None:
                raise ValueError('Global spectrum conditioning requires adduct, CE and explicit CE mask inputs')
            condition = self.spectrum_conditioning(adduct_ids.to(f_spec.device),
                                                   collision_energy.to(f_spec.device),
                                                   collision_energy_known.to(f_spec.device))
            f_spec = torch.cat((f_spec, condition.to(dtype=f_spec.dtype)), dim=-1)
        f_spec = self.spec_proj(f_spec)
        if normalize:
            f_spec = F.normalize(f_spec, dim=-1)
        return f_spec

    def encode_mol(self, mol_graph, normalize: bool = False):
        f_mol = self.mol_encoder(
            mol_graph.x,
            mol_graph.edge_index,
            mol_graph.edge_attr,
            mol_graph.batch,
            mol_graph.graph_size_features,
        )
        f_mol = self.mol_proj(f_mol)
        if normalize:
            f_mol = F.normalize(f_mol, dim=-1)
        return f_mol

    def get_logit_scale(self):
        return self.logit_scale.exp().clamp(max=100)

    def forward(self, spec_mz, spec_intensity, spec_mask, mol_graph, *, adduct_ids=None,
                collision_energy=None, collision_energy_known=None):
        kwargs = {}
        if adduct_ids is not None:
            kwargs['adduct_ids'] = adduct_ids
        if collision_energy is not None:
            kwargs['collision_energy'] = collision_energy
        if collision_energy_known is not None:
            kwargs['collision_energy_known'] = collision_energy_known
        f_spec = self.encode_spec(spec_mz, spec_intensity, spec_mask, **kwargs)
        f_mol = self.encode_mol(mol_graph)

        return f_spec, f_mol, self.get_logit_scale()
