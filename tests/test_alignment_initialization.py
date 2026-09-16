import hashlib
import json
import random

import numpy as np
import pytest
import torch
from torch import nn

from SpecEmbedding.utils.alignment_initialization import (
    load_alignment_parent,
    validate_alignment_initialization,
    write_alignment_initialization_receipt,
)
from train_align import _write_optimizer_initialization_receipt


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_config():
    return {
        "type": "gine",
        "spec_encoder": {
            "embedding_dim": 8,
            "n_head": 2,
            "n_layer": 1,
            "dim_feedward": 8,
            "dim_target": 8,
            "feedward_activation": "gelu",
        },
        "mol_encoder": {
            "emb_dim": 4,
            "n_layers": 2,
            "dropout_rate": 0.2,
            "size_feature_dim": 2,
            "norm_type": "layernorm",
            "norm_eps": 1e-5,
            "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.2, "tau": 0.07},
    }


class _PlainSynthetic(nn.Module):
    def __init__(self):
        super().__init__()
        self.spec_encoder = nn.Linear(3, 3)
        self.mol_encoder = nn.Linear(3, 3)
        self.spec_proj = nn.Linear(3, 3)
        self.mol_proj = nn.Linear(3, 3)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.spectrum_conditioning = None
        self.spectrum_auxiliary = None
        self.inbatch_sigmoid = None


def _settings(checkpoint, selection):
    return {
        "enabled": True,
        "parent_checkpoint": str(checkpoint),
        "parent_checkpoint_sha256": _sha256(checkpoint),
        "parent_selection": str(selection),
        "parent_selection_sha256": _sha256(selection),
        "optimizer_reset": True,
    }


def _artifacts(tmp_path):
    source = _PlainSynthetic()
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(0.25)
    checkpoint = tmp_path / "parent.pth"
    torch.save(source.state_dict(), checkpoint)
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "model_config": _model_config(),
    }) + "\n", encoding="utf-8")
    return source, checkpoint, selection


def _rng_snapshot():
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state()


def _assert_rng_equal(before, after):
    assert before[0] == after[0]
    assert before[1][0] == after[1][0]
    assert np.array_equal(before[1][1], after[1][1])
    assert before[1][2:] == after[1][2:]
    assert torch.equal(before[2], after[2])


def test_complete_parent_load_is_strict_and_optimizer_is_reset(tmp_path):
    source, checkpoint, selection = _artifacts(tmp_path)
    settings = _settings(checkpoint, selection)
    target = _PlainSynthetic()
    before = _rng_snapshot()
    binding = validate_alignment_initialization(settings, model_config=_model_config())
    receipt = load_alignment_parent(target, settings, model_config=_model_config())
    after = _rng_snapshot()

    assert binding["parent_checkpoint_sha256"] == _sha256(checkpoint)
    assert receipt["state"] == "complete_parent_alignment_initialization"
    assert receipt["optimizer_reset"] is True
    assert receipt["scheduler_restored"] is False
    assert receipt["inherited_weights"] is True
    assert receipt["state_tensor_sha256"]
    assert all(torch.equal(left, right) for left, right in zip(source.parameters(), target.parameters(), strict=True))
    _assert_rng_equal(before, after)

    artifact = write_alignment_initialization_receipt(receipt, tmp_path / "run")
    assert artifact["sha256"] == _sha256(tmp_path / "run" / "initialization_receipt.json")
    with pytest.raises(FileExistsError):
        write_alignment_initialization_receipt(receipt, tmp_path / "run")


def test_disabled_parent_binding_is_inert_and_does_not_read_paths():
    settings = {
        "enabled": False,
        "parent_checkpoint": None,
        "parent_checkpoint_sha256": None,
        "parent_selection": None,
        "parent_selection_sha256": None,
        "optimizer_reset": True,
    }
    before = _rng_snapshot()
    assert validate_alignment_initialization(settings, model_config={"not": "read"}) == {
        "enabled": False,
        "optimizer_reset": True,
    }
    after = _rng_snapshot()
    _assert_rng_equal(before, after)


def test_parent_binding_rejects_hash_model_and_nested_optimizer_changes(tmp_path):
    source, checkpoint, selection = _artifacts(tmp_path)
    settings = _settings(checkpoint, selection)
    with pytest.raises(ValueError, match="checkpoint SHA"):
        validate_alignment_initialization({**settings, "parent_checkpoint_sha256": "0" * 64},
                                         model_config=_model_config())

    changed = json.loads(selection.read_text(encoding="utf-8"))
    changed["model_config"]["type"] = "fingerprint"
    selection.write_text(json.dumps(changed) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="selection SHA"):
        validate_alignment_initialization(settings, model_config=_model_config())

    selection.write_text(json.dumps({
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "model_config": _model_config(),
    }) + "\n", encoding="utf-8")
    nested = tmp_path / "nested.pth"
    torch.save({"state_dict": source.state_dict(), "optimizer": {}}, nested)
    nested_settings = _settings(nested, selection)
    selection_data = json.loads(selection.read_text(encoding="utf-8"))
    selection_data["checkpoint"] = str(nested)
    selection_data["checkpoint_sha256"] = _sha256(nested)
    selection.write_text(json.dumps(selection_data) + "\n", encoding="utf-8")
    nested_settings["parent_selection_sha256"] = _sha256(selection)
    with pytest.raises(ValueError, match="optimizer/scheduler"):
        load_alignment_parent(_PlainSynthetic(), nested_settings, model_config=_model_config())


def test_parent_schema_rejects_non_plain_or_incomplete_settings(tmp_path):
    _, checkpoint, selection = _artifacts(tmp_path)
    settings = _settings(checkpoint, selection)
    with pytest.raises(ValueError, match="unknown fields"):
        validate_alignment_initialization({**settings, "unexpected": True}, model_config=_model_config())
    with pytest.raises(ValueError, match="optimizer_reset"):
        validate_alignment_initialization({**settings, "optimizer_reset": False}, model_config=_model_config())
    with pytest.raises(ValueError, match="plain GINE"):
        validate_alignment_initialization(settings, model_config={**_model_config(), "type": "fingerprint"})


def test_fresh_optimizer_receipt_covers_all_trainable_parameters(tmp_path):
    model = _PlainSynthetic()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    receipt = _write_optimizer_initialization_receipt(model, optimizer, scheduler, tmp_path)
    assert receipt["optimizer_state_entries"] == 0
    assert receipt["scheduler_tmax"] == 100
    assert receipt["all_trainable"] is True
    payload = json.loads((tmp_path / "optimizer_initialization_receipt.json").read_text())
    assert {name for group in payload["parameter_groups"] for name in group["parameter_names"]} == {
        name for name, _ in model.named_parameters()
    }
