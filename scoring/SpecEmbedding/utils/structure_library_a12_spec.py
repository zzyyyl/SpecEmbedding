"""Lightweight immutable identity and construction spec for the frozen A12 model."""

from __future__ import annotations

from typing import Any

A12_CHECKPOINT_SHA256 = "dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584"
A12_SELECTION_SHA256 = "28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af"
A12_SEED = 42
A12_BEST_EPOCH = 22
A12_TOKENIZER_MAX_LEN = 100
A12_EMBEDDING_DIM = 512

FROZEN_A12_MODEL_CONFIG: dict[str, Any] = {
    "spec_encoder": {
        "embedding_dim": 512,
        "n_head": 16,
        "n_layer": 4,
        "dim_feedward": 512,
        "dim_target": 512,
        "feedward_activation": "selu",
    },
    "mol_encoder": {
        "emb_dim": 128,
        "n_layers": 4,
        "dropout_rate": 0.2,
        "size_feature_dim": 32,
        "norm_type": "layernorm",
        "norm_eps": 1e-5,
        "graph_policy": "rdkit_sanitized",
    },
    "align": {"final_dim": 512, "dropout_rate": 0.2, "tau": 0.07},
}
