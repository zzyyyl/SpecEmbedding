import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import rdBase
from torch.utils.data import DataLoader

from SpecEmbedding.data.datasets_adduct import forward_alignment_batch
from SpecEmbedding.data.datasets_align import align_collate_fn
from SpecEmbedding.data.datasets_candidates import candidate_align_collate_fn
from SpecEmbedding.loss_align import (
    POSITIVE_MEAN_SIGMOID_LOSS,
    calibrate_positive_mean_sigmoid_bias,
    positive_mean_sigmoid_components,
    resolve_inbatch_loss_binding,
)
from SpecEmbedding.loss_candidates import candidate_alignment_loss
from SpecEmbedding.models import SiameseModel
from SpecEmbedding.models_align import GINEEncoder, SpecMolAlignModel
from SpecEmbedding.trainer.trainer_align import TrainerAlign
from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.utils.formal_alignment import build_formal_alignment, formal_model_type, load_formal_alignment
from SpecEmbedding.utils.fulltrain import sha256_file
from tests.test_candidate_alignment import candidate_dataset as make_candidate_dataset

SIGMOID_SETTINGS = {
    "reduction": "positive_mean_negative_sum",
    "bias_initialization": "first_train_batch_root",
    "calibration_steps": 80,
}


def _model_config():
    return {
        "type": "gine",
        "spec_encoder": {
            "embedding_dim": 8, "n_head": 2, "n_layer": 1, "dim_feedward": 8,
            "dim_target": 8, "feedward_activation": "selu",
        },
        "mol_encoder": {
            "emb_dim": 8, "n_layers": 1, "dropout_rate": 0., "size_feature_dim": 4,
            "norm_type": "layernorm", "norm_eps": 1e-5, "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0., "tau": .2},
        "inbatch_sigmoid": dict(SIGMOID_SETTINGS),
    }


def test_positive_mean_sigmoid_hand_oracle_and_singleton_tail():
    logits = torch.tensor([[2., 0., -1.], [0., 1., -2.], [-1., -2., 3.]])
    mask = torch.eye(3, dtype=torch.bool)
    result = positive_mean_sigmoid_components(logits, mask)
    positive = torch.nn.functional.softplus(-torch.diag(logits)).sum() / 3
    negative = torch.nn.functional.softplus(logits[~mask]).sum() / 3
    assert result["positive_pairs"] == 3 and result["negative_pairs"] == 6
    torch.testing.assert_close(result["loss"], positive + negative)

    all_positive = positive_mean_sigmoid_components(torch.tensor([[1.]]), torch.ones((1, 1), dtype=torch.bool))
    torch.testing.assert_close(all_positive["loss"], torch.nn.functional.softplus(torch.tensor(-1.)))

    repeated_logits = torch.tensor([[1., .5, -1.], [.2, -.4, .7], [-.3, .8, 1.2]], requires_grad=True)
    repeated_mask = torch.tensor([[True, True, False], [True, True, False], [False, False, True]])
    repeated = positive_mean_sigmoid_components(repeated_logits, repeated_mask, bias=.2)
    weights = repeated_mask.to(torch.float64) / repeated_mask.sum(dim=1, keepdim=True)
    expected = (
        (weights * torch.nn.functional.softplus(-(repeated_logits.double() + .2))).sum()
        + ((~repeated_mask) * torch.nn.functional.softplus(repeated_logits.double() + .2)).sum()
    ) / 3
    torch.testing.assert_close(repeated["loss"].double(), expected)
    repeated["loss"].backward()
    epsilon = 1e-4
    plus = positive_mean_sigmoid_components(repeated_logits.detach() + epsilon, repeated_mask, bias=.2)["loss"]
    minus = positive_mean_sigmoid_components(repeated_logits.detach() - epsilon, repeated_mask, bias=.2)["loss"]
    torch.testing.assert_close(repeated_logits.grad.sum(), (plus - minus) / (2 * epsilon), atol=2e-3, rtol=2e-3)


def test_sigmoid_mask_and_binding_are_fail_closed():
    logits = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="bool"):
        positive_mean_sigmoid_components(logits, torch.ones(2, 2))
    asymmetric = torch.tensor([[True, True], [False, True]])
    with pytest.raises(ValueError, match="symmetric"):
        positive_mean_sigmoid_components(logits, asymmetric)
    with pytest.raises(ValueError, match="negative"):
        calibrate_positive_mean_sigmoid_bias(torch.zeros(2, 2), torch.ones(2, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="requires model"):
        resolve_inbatch_loss_binding({}, {"inbatch_loss": POSITIVE_MEAN_SIGMOID_LOSS})
    with pytest.raises(ValueError, match="requires train"):
        resolve_inbatch_loss_binding({"inbatch_sigmoid": dict(SIGMOID_SETTINGS)}, {})
    bad = dict(SIGMOID_SETTINGS, calibration_steps=79)
    with pytest.raises(ValueError, match="registered value 80"):
        resolve_inbatch_loss_binding({"inbatch_sigmoid": bad}, {"inbatch_loss": POSITIVE_MEAN_SIGMOID_LOSS})
    bad_float = dict(SIGMOID_SETTINGS, calibration_steps=80.0)
    with pytest.raises(ValueError, match="registered value 80"):
        resolve_inbatch_loss_binding({"inbatch_sigmoid": bad_float}, {"inbatch_loss": POSITIVE_MEAN_SIGMOID_LOSS})


def test_calibration_root_and_rng_are_stable():
    logits = torch.tensor([[2., 0., -1.], [0., 1., -2.], [-1., -2., 3.]])
    mask = torch.eye(3, dtype=torch.bool)
    torch.manual_seed(17)
    before = torch.get_rng_state()
    root, residual = calibrate_positive_mean_sigmoid_bias(logits, mask)
    after = torch.get_rng_state()
    assert torch.equal(before, after)
    assert root < 0 and abs(residual) < 1e-12


def test_numpy_oracle_checks_each_pair_gradient_and_transpose():
    from SpecEmbedding.utils.sigmoid_audit import evaluate

    logits = np.asarray([[1., .5, -1.], [.2, -.4, .7], [-.3, .8, 1.2]], dtype=np.float32)
    mask = np.asarray([[True, True, False], [True, True, False], [False, False, True]])
    bias = .2
    report = evaluate(logits, mask, bias)
    shifted = logits.astype(np.float64) + bias
    probability = 1. / (1. + np.exp(-shifted))
    weights = mask.astype(np.float64) / mask.sum(axis=1, keepdims=True)
    expected_gradient = (weights * (probability - 1.) + (~mask) * probability) / 3.
    np.testing.assert_allclose(report["gradient"], expected_gradient, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(report["positive_gradient"], expected_gradient[mask], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(report["negative_gradient"], expected_gradient[~mask], rtol=1e-12, atol=1e-12)
    assert report["loss"] == pytest.approx(evaluate(logits.T, mask.T, bias)["loss"], abs=1e-12)

    def check_torch(scores, positive, expected):
        scores_t = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
        mask_t = torch.as_tensor(positive, dtype=torch.bool)
        bias_t = torch.tensor(bias, dtype=torch.float64, requires_grad=True)
        result = positive_mean_sigmoid_components(scores_t, mask_t, bias=bias_t)
        result["loss"].backward()
        np.testing.assert_allclose(result["loss"].detach().numpy(), expected["loss"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scores_t.grad.numpy(), expected["gradient"], rtol=1e-12, atol=1e-12)
        assert bias_t.grad.item() == pytest.approx(expected["gradient"].sum(), abs=1e-12)

    check_torch(logits, mask, report)
    transpose_report = evaluate(logits.T, mask.T, bias)
    check_torch(logits.T, mask.T, transpose_report)


def test_a29_constructor_only_adds_bias_state_without_rng_change():
    torch.manual_seed(44)
    legacy = build_formal_alignment({key: value for key, value in _model_config().items()
                                     if key != "inbatch_sigmoid"})
    torch.manual_seed(44)
    sigmoid = build_formal_alignment(_model_config())
    assert formal_model_type(_model_config()) == "gine"
    assert set(sigmoid.state_dict()) == set(legacy.state_dict()) | {"inbatch_bias", "inbatch_bias_calibrated"}
    for name, value in legacy.state_dict().items():
        torch.testing.assert_close(value, sigmoid.state_dict()[name], rtol=0, atol=0)
    assert sigmoid.inbatch_bias.dtype == torch.float32
    assert sigmoid.inbatch_bias_calibrated.dtype == torch.bool


class _DummyA29Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inbatch_sigmoid = dict(SIGMOID_SETTINGS)
        self.inbatch_bias = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("inbatch_bias_calibrated", torch.zeros((), dtype=torch.bool))
        self.anchor = torch.nn.Parameter(torch.ones(()))

    def get_logit_scale(self):
        return torch.tensor(2.)


def _small_a29_candidate_model():
    return SpecMolAlignModel(
        SiameseModel(embedding_dim=8, n_head=2, n_layer=1, dim_feedward=8, dim_target=8,
                     feedward_activation="selu", dropout=0.),
        GINEEncoder(emb_dim=8, n_layers=2, dropout_rate=0., size_feature_dim=4),
        spec_dim=8, hidden_dim=8, final_dim=8, dropout_rate=0., tau=.2,
        inbatch_sigmoid=dict(SIGMOID_SETTINGS),
    )


def test_trainer_calibrates_once_updates_bias_and_writes_receipts(monkeypatch, tmp_path):
    batches = [
        SimpleNamespace(raw_query_indices=torch.tensor([11, 12, 13], dtype=torch.long)),
        SimpleNamespace(raw_query_indices=torch.tensor([14, 15, 16], dtype=torch.long)),
    ]
    loader = DataLoader(batches, batch_size=1, collate_fn=lambda values: values[0])
    model = _DummyA29Model()

    def fake_forward(current_model, batch, device):
        features = torch.eye(3)
        if int(batch.raw_query_indices[0]) == 14:
            features = features * torch.tensor([1., 1., -1.])[:, None]
        return (features, torch.eye(3), torch.tensor(2.)), torch.tensor([0, 0, 1]), 3

    monkeypatch.setattr("SpecEmbedding.trainer.trainer_align.forward_alignment_batch", fake_forward)
    trainer = TrainerAlign(model, loader, loader, torch.device("cpu"), save_dir=str(tmp_path),
                           inbatch_loss=POSITIVE_MEAN_SIGMOID_LOSS)
    class RecordingSGD(torch.optim.SGD):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.bias_steps = []

        def step(self, closure=None):
            before = self.param_groups[0]["params"][0].detach().clone()
            result = super().step(closure)
            after = self.param_groups[0]["params"][0].detach().clone()
            self.bias_steps.append((before, after))
            return result

    optimizer = RecordingSGD(model.parameters(), lr=.1)
    trainer.train_epoch(optimizer, 1, "stage2")
    assert bool(model.inbatch_bias_calibrated.item())
    assert len(optimizer.bias_steps) == 2
    assert not torch.equal(optimizer.bias_steps[1][0], optimizer.bias_steps[1][1])
    calibration = tmp_path / "inbatch_sigmoid_calibration"
    with (calibration / "calibration.json").open() as handle:
        payload = json.load(handle)
    assert payload["raw_query_indices"] == [11, 12, 13]
    arrays = np.load(calibration / "first_train_batch.npz")
    assert arrays["logits"].dtype == np.float32
    assert (tmp_path / "inbatch_sigmoid" / "stage2_epoch001.json").is_file()


def test_candidate_trainer_runs_two_batches_without_biasing_candidate_ce(monkeypatch, tmp_path):
    dataset = make_candidate_dataset(monkeypatch)
    loader = DataLoader(dataset, batch_size=2, num_workers=0, collate_fn=candidate_align_collate_fn)
    val_loader = DataLoader(dataset.base, batch_size=2, num_workers=0, collate_fn=align_collate_fn)
    model = _small_a29_candidate_model()
    dataset.set_epoch(1)
    first_batch = next(iter(loader))

    def candidate_gradients(bias_value):
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.inbatch_bias.fill_(bias_value)
        (f_spec, f_positive, scale), _, _ = forward_alignment_batch(
            model, first_batch.anchor, torch.device("cpu"))
        f_negative = model.encode_mol(first_batch.negative_graphs)
        ce = candidate_alignment_loss(f_spec, f_positive, f_negative, first_batch.negative_ptr, scale)
        ce.backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if name != "inbatch_bias" and parameter.grad is not None
        }
        return ce.detach(), gradients, model.inbatch_bias.grad

    model.eval()
    ce_zero, gradients_zero, bias_gradient_zero = candidate_gradients(0.)
    ce_shifted, gradients_shifted, bias_gradient_shifted = candidate_gradients(17.)
    torch.testing.assert_close(ce_zero, ce_shifted, rtol=0, atol=0)
    assert bias_gradient_zero is None and bias_gradient_shifted is None
    assert gradients_zero.keys() == gradients_shifted.keys()
    for name in gradients_zero:
        torch.testing.assert_close(gradients_zero[name], gradients_shifted[name], rtol=0, atol=0)

    model.train()
    trainer = CandidateTrainerAlign(
        model, loader, val_loader, torch.device("cpu"), save_dir=str(tmp_path), candidate_loss_weight=.5,
        inbatch_loss=POSITIVE_MEAN_SIGMOID_LOSS,
    )
    calibration_calls = []
    original_calibration = trainer._calibrate_first_batch

    def record_calibration(*args, **kwargs):
        calibration_calls.append(1)
        return original_calibration(*args, **kwargs)

    monkeypatch.setattr(trainer, "_calibrate_first_batch", record_calibration)
    trainer.train_epoch(torch.optim.SGD(model.parameters(), lr=.01), 1, "stage2")
    assert len(calibration_calls) == 1
    assert bool(model.inbatch_bias_calibrated.item())

    query_order = np.load(tmp_path / "candidate_training" / "stage2_epoch001.npy")
    assert query_order.tolist() == dataset.raw_query_indices.tolist()
    with (tmp_path / "candidate_training" / "stage2_epoch001.json").open() as handle:
        candidate_record = json.load(handle)
    assert candidate_record["queries"] == candidate_record["unique_queries"] == 3
    assert candidate_record["batch_sizes"] == [2, 1]
    with (tmp_path / "inbatch_sigmoid" / "stage2_epoch001.json").open() as handle:
        inbatch_record = json.load(handle)
    assert inbatch_record["queries"] == 3 and inbatch_record["batches"] == 2
    assert inbatch_record["bias_calibrated"] is True


def test_validation_does_not_calibrate(monkeypatch, tmp_path):
    batches = [SimpleNamespace(raw_query_indices=torch.tensor([11, 12, 13], dtype=torch.long))]
    loader = DataLoader(batches, batch_size=1, collate_fn=lambda values: values[0])
    model = _DummyA29Model()

    def fake_forward(current_model, batch, device):
        features = torch.eye(3)
        return (features, features, torch.tensor(2.)), torch.tensor([0, 0, 1]), 3

    monkeypatch.setattr("SpecEmbedding.trainer.trainer_align.forward_alignment_batch", fake_forward)
    trainer = TrainerAlign(model, loader, loader, torch.device("cpu"), save_dir=str(tmp_path),
                           inbatch_loss=POSITIVE_MEAN_SIGMOID_LOSS)
    trainer.validate(1, "stage2")
    assert not bool(model.inbatch_bias_calibrated.item())
    assert not (tmp_path / "inbatch_sigmoid_calibration").exists()


def test_encode_paths_do_not_read_bias_and_legacy_model_has_no_bias():
    torch.manual_seed(9)
    model = SpecMolAlignModel(
        SiameseModel(embedding_dim=8, n_head=2, n_layer=1, dim_feedward=8, dim_target=8,
                     feedward_activation="selu"),
        GINEEncoder(emb_dim=8, n_layers=1, dropout_rate=0., size_feature_dim=4),
        spec_dim=8, hidden_dim=8, final_dim=8, dropout_rate=0., tau=.2,
        inbatch_sigmoid=dict(SIGMOID_SETTINGS),
    ).eval()
    mz = torch.rand(2, 4)
    intensity = torch.rand(2, 4)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    before = model.encode_spec(mz, intensity, mask)
    with torch.no_grad():
        model.inbatch_bias.fill_(23.)
    after = model.encode_spec(mz, intensity, mask)
    torch.testing.assert_close(before, after)
    legacy = SpecMolAlignModel(
        SiameseModel(embedding_dim=8, n_head=2, n_layer=1, dim_feedward=8, dim_target=8,
                     feedward_activation="selu"),
        GINEEncoder(emb_dim=8, n_layers=1, dropout_rate=0., size_feature_dim=4),
        spec_dim=8, hidden_dim=8, final_dim=8, dropout_rate=0., tau=.2,
    )
    assert not hasattr(legacy, "inbatch_bias")


def test_formal_loader_rejects_uncalibrated_or_malformed_a29_state(tmp_path):
    definition = _model_config()
    model = build_formal_alignment(definition)
    checkpoint = tmp_path / "best_model_stage2.pth"
    torch.save(model.state_dict(), checkpoint)
    protocol = {
        "dataset_outputs": {"train": "synthetic-train"},
        "dataset_manifest_sha256": "a" * 64,
        "tokenizer_config": {"max_len": 4, "show_progress_bar": False},
        "expected_counts": {"train": 3, "val": 4},
        "exclusions": [],
    }
    selection = {
        "checkpoint_sha256": sha256_file(checkpoint), "seed": 42,
        "graph_policy": "rdkit_sanitized", "rdkit_version": rdBase.rdkitVersion,
        "model_config": definition, "training_config": {"inbatch_loss": POSITIVE_MEAN_SIGMOID_LOSS},
        "config_snapshot": {"model": definition, "data": {"tokenizer": protocol["tokenizer_config"]}},
        "exclude_val_query_indices": [],
        "fulltrain_audit": {
            "formal_fulltrain": True, "dataset_version": "1.5",
            "input_outputs": protocol["dataset_outputs"],
            "dataset_manifest_sha256": protocol["dataset_manifest_sha256"],
            "expected_epoch_counts": protocol["expected_counts"],
        },
    }
    (tmp_path / "alignment_selection.json").write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="before first-train-batch"):
        load_formal_alignment(checkpoint, torch.device("cpu"), **protocol)
    state = torch.load(checkpoint, weights_only=True)
    state["inbatch_bias"] = torch.tensor(float("nan"), dtype=torch.float32)
    state["inbatch_bias_calibrated"] = torch.ones((), dtype=torch.bool)
    torch.save(state, checkpoint)
    selection["checkpoint_sha256"] = sha256_file(checkpoint)
    (tmp_path / "alignment_selection.json").write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="invalid inbatch_bias"):
        load_formal_alignment(checkpoint, torch.device("cpu"), **protocol)

    state["inbatch_bias"] = torch.tensor(0.125, dtype=torch.float32)
    state["inbatch_bias_calibrated"] = torch.ones((), dtype=torch.bool)
    torch.save(state, checkpoint)
    selection["checkpoint_sha256"] = sha256_file(checkpoint)
    (tmp_path / "alignment_selection.json").write_text(json.dumps(selection))
    loaded, _, receipt = load_formal_alignment(checkpoint, torch.device("cpu"), **protocol)
    reference = build_formal_alignment(definition).eval()
    reference.load_state_dict(state, strict=True)
    assert receipt["checkpoint_sha256"] == sha256_file(checkpoint)
    for name, value in state.items():
        torch.testing.assert_close(loaded.state_dict()[name].cpu(), value.cpu(), rtol=0, atol=0)
    mz = torch.rand(2, 4)
    intensity = torch.rand(2, 4)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    with torch.inference_mode():
        torch.testing.assert_close(loaded.encode_spec(mz, intensity, mask),
                                   reference.encode_spec(mz, intensity, mask), rtol=0, atol=0)

    state["inbatch_bias_calibrated"] = torch.tensor(1, dtype=torch.int64)
    torch.save(state, checkpoint)
    selection["checkpoint_sha256"] = sha256_file(checkpoint)
    (tmp_path / "alignment_selection.json").write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="before first-train-batch"):
        load_formal_alignment(checkpoint, torch.device("cpu"), **protocol)
