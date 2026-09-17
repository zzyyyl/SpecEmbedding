from collections import OrderedDict

import numpy as np
import torch
from torch_geometric.data import Batch

from SpecEmbedding.data.datasets import TrainDataset
from SpecEmbedding.data.graph_utils import smiles_to_graph
from SpecEmbedding.utils.graph_augmentation import sample_edge_mask, validate_edge_mask_mode
from SpecEmbedding.utils.graphormer_relations import (
    GraphormerRelationCache,
    GraphormerRelationSettings,
    prepare_graph,
)


class AlignGraphDataset(TrainDataset):
    """
    质谱-分子图对齐数据集。
    将 SMILES 转换为 PyG 的 Data 对象，用于 GNN (如 GINE) 训练。
    """
    def __init__(self, *args, graph_cache_size: int = 0, full_spectra: bool = False, graph_policy=None,
                 graphormer_settings=None, graphormer_cache=None, **kwargs):
        super().__init__(*args, **kwargs)
        if graph_cache_size < -1:
            raise ValueError("graph_cache_size must be -1, 0, or a positive integer")
        self.graph_cache_size = graph_cache_size
        self.graph_policy = graph_policy
        if graphormer_settings is None and graphormer_cache is not None:
            raise ValueError("Graphormer relation cache requires explicit relation settings")
        if graphormer_settings is not None:
            self.graphormer_settings = (
                graphormer_settings if isinstance(graphormer_settings, GraphormerRelationSettings)
                else GraphormerRelationSettings(**dict(graphormer_settings))
            )
            if graphormer_cache is None:
                raise ValueError("Graphormer relation cache capacity must be explicit")
            if not isinstance(graphormer_cache, GraphormerRelationCache):
                raise TypeError("graphormer_cache must be a GraphormerRelationCache")
            if graphormer_cache.settings != self.graphormer_settings:
                raise ValueError("Graphormer relation cache/settings differ")
        else:
            self.graphormer_settings = None
        self.graphormer_cache = graphormer_cache
        self.edge_mask_mode = validate_edge_mask_mode(self.augment_config.get("edge_mask_mode"))
        self._mol_cache = OrderedDict()
        self.full_spectra = full_spectra
        self._spectrum_indices = []
        if full_spectra:
            if self._n_views != 1:
                raise ValueError("Full-spectrum alignment requires exactly one view per spectrum")
            if len(set(self._keys)) != len(self._keys) or set(self._keys) != set(self._data):
                raise ValueError("Full-spectrum alignment keys must cover every molecule exactly once")
            self._spectrum_indices = [(key, offset) for key in self._keys for offset in range(len(self._data[key]))]

    def __len__(self):
        return len(self._spectrum_indices) if self.full_spectra else super().__len__()

    def get_mol_graph(self, label, smiles=None):
        cache_key = label if smiles is None else (label, smiles)
        if self.graph_cache_size != 0 and cache_key in self._mol_cache:
            mol = self._mol_cache.pop(cache_key)
            self._mol_cache[cache_key] = mol
            return mol

        smiles = self._data[label][0]["smiles"] if smiles is None else smiles
        mol = smiles_to_graph(smiles, graph_policy=self.graph_policy)

        if self.graph_cache_size != 0:
            self._mol_cache[cache_key] = mol
            if self.graph_cache_size > 0 and len(self._mol_cache) > self.graph_cache_size:
                self._mol_cache.popitem(last=False)

        return mol

    def aug_mol(self, item):
        """
        数据增强：图结构扰动
        """
        mol_graph = item.clone()
        if getattr(self, "graphormer_settings", None) is not None and not hasattr(mol_graph, "stable_node_ids"):
            mol_graph.stable_node_ids = torch.arange(mol_graph.x.shape[0], dtype=torch.long)
        # [新增] 图结构扰动 (Graph Structure Perturbation)
        # A. 节点丢弃 (Node Dropping)
        if self.augment_config.get("node_drop_rate", 0) > 0:
            num_nodes = mol_graph.x.size(0)
            if num_nodes > 1: # 至少保留一个节点
                # 生成保留节点的掩码
                keep_prob = 1 - self.augment_config["node_drop_rate"]
                node_mask = torch.rand(num_nodes) < keep_prob

                # 确保至少保留一个节点，防止空图
                if not node_mask.any():
                    node_mask[np.random.randint(0, num_nodes)] = True

                # 更新节点特征
                mol_graph.x = mol_graph.x[node_mask]
                if hasattr(mol_graph, 'stable_node_ids'):
                    mol_graph.stable_node_ids = mol_graph.stable_node_ids[node_mask]
                if hasattr(mol_graph, 'node_mass'):
                    mol_graph.node_mass = mol_graph.node_mass[node_mask]

                # 更新边索引 (过滤掉包含被删除节点的边)
                # 1. 创建节点索引映射
                assoc = torch.full((num_nodes,), -1, dtype=torch.long)
                assoc[node_mask] = torch.arange(node_mask.sum())

                # 2. 过滤并重映射 edge_index
                row, col = mol_graph.edge_index
                mask = node_mask[row] & node_mask[col]
                mol_graph.edge_index = assoc[mol_graph.edge_index[:, mask]]
                if mol_graph.edge_attr is not None:
                    mol_graph.edge_attr = mol_graph.edge_attr[mask]

        # B. 边遮盖 (Edge Masking / Dropping)
        edge_mask_rate = self.augment_config.get("edge_mask_rate", 0)
        if self.edge_mask_mode == "bond_pairs" or (edge_mask_rate > 0 and mol_graph.edge_index.size(1) > 0):
            edge_mask = sample_edge_mask(
                mol_graph.edge_index,
                getattr(mol_graph, "edge_attr", None),
                edge_mask_rate,
                self.edge_mask_mode,
            )
            mol_graph.edge_index = mol_graph.edge_index[:, edge_mask]
            if getattr(mol_graph, "edge_attr", None) is not None:
                mol_graph.edge_attr = mol_graph.edge_attr[edge_mask]
        return mol_graph

    def prepare_mol_graph(self, graph, *, augmented: bool):
        """Attach Graphormer relations after augmentation, in the worker process.

        The ordinary GINE path returns a clone with the historical fields only.
        The Graphormer path prepares CPU relations from the exact graph view so
        node dropping/edge masking cannot reuse canonical relations.
        """
        graph = graph.clone()
        if getattr(self, "graphormer_settings", None) is None:
            return graph
        if not hasattr(graph, "stable_node_ids"):
            graph.stable_node_ids = torch.arange(graph.x.shape[0], dtype=torch.long)
        return prepare_graph(graph, cache=self.graphormer_cache, settings=self.graphormer_settings)

    def full_spectrum_item(self, index):
        """Read one complete-spectrum item with the existing spectral augmentation."""
        if not self.full_spectra:
            raise ValueError("Full-spectrum access requires full_spectra=True")
        label, offset = self._spectrum_indices[index]
        sequence = self._data[label][offset]
        if self.is_augment and np.random.random() < self.augment_config["prob"]:
            sequence = self.aug(sequence)
        return sequence, label

    def __getitem__(self, index):
        if self.full_spectra:
            sequence, label = self.full_spectrum_item(index)
            spec_views = [[sequence["mz"], sequence["intensity"], sequence["mask"]]]
        else:
            spec_views, label = super().__getitem__(index)
        mol = self.get_mol_graph(label, sequence["smiles"] if self.full_spectra else None)

        mzs, ints, masks, mols = [], [], [], []

        for spec_view in spec_views:
            mzs.append(torch.tensor(spec_view[0], dtype=torch.float32))
            ints.append(torch.tensor(spec_view[1], dtype=torch.float32))
            masks.append(torch.tensor(spec_view[2], dtype=torch.bool))

            if getattr(self, "graphormer_settings", None) is None:
                # Keep the legacy GINE graph object/RNG path byte-for-byte: the
                # relation opt-in must not add a clone or a transient PyG key.
                mols.append(self.aug_mol(mol) if self.is_augment and np.random.random() < self.augment_config["prob"]
                            else mol.clone())
            elif self.is_augment and np.random.random() < self.augment_config["prob"]:
                mols.append(self.prepare_mol_graph(self.aug_mol(mol), augmented=True))
            else:
                mols.append(self.prepare_mol_graph(mol, augmented=False))

        mzs = torch.stack(mzs, dim=0)
        ints = torch.stack(ints, dim=0)
        masks = torch.stack(masks, dim=0)
        labels = [label] * len(mols)

        # Tuple[Tensor, Tensor, Tensor, List[Graph], List[str]]
        return mzs, ints, masks, mols, labels

def align_collate_fn(batch):
    """
    自定义 Collate 函数，支持多视图展开。
    """
    mzs, ints, masks, graphs, labels = zip(*batch)

    # 质谱数据组装
    mzs = torch.cat(mzs, dim=0)
    ints = torch.cat(ints, dim=0)
    masks = torch.cat(masks, dim=0)
    graphs = [g for views in graphs for g in views]
    labels = [label for views in labels for label in views]
    label_to_id = {label: idx for idx, label in enumerate(dict.fromkeys(labels))}
    labels = torch.tensor([label_to_id[label] for label in labels], dtype=torch.long)

    # 分子图数据组装 (使用 PyG Batch.from_data_list)
    mols = Batch.from_data_list(graphs)

    return mzs, ints, masks, mols, labels
