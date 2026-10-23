import copy
import hashlib
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import rdBase
from torch.utils.data import DataLoader

import SpecEmbedding.utils.candidate_training as candidate_training_module
from SpecEmbedding.data.datasets_adduct import (
    SpectrumConditionAlignmentDataset,
    bind_candidate_spectrum_conditions,
    spectrum_condition_align_collate_fn,
    validate_bound_spectrum_conditions,
)
from SpecEmbedding.data.datasets_align import AlignGraphDataset
from SpecEmbedding.data.datasets_candidates import CandidateAlignDataset, candidate_align_collate_fn
from SpecEmbedding.data.tokenizer import Tokenizer
from SpecEmbedding.models_spectrum_conditioning import (
    GlobalSpectrumConditioning,
    condition_initialization_descriptor,
)
from SpecEmbedding.trainer.trainer_candidates import CandidateTrainerAlign
from SpecEmbedding.utils.formal_alignment import (
    build_formal_alignment,
    formal_model_type,
    load_formal_alignment,
    read_formal_alignment_checkpoint,
)
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.massspecgym_v15 import identity
from SpecEmbedding.utils.retrieval_validation import AlignmentRetrievalValidator, build_validation_index
from SpecEmbedding.utils.spectrum_condition_metadata import (
    audit_spectrum_condition_cache,
    load_spectrum_condition_cache,
    prepare_spectrum_condition_cache,
    validate_selection_spectrum_conditions,
)
from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex, validate_training_candidate_metadata


def base_config():
    return {
        "spec_encoder": {
            "embedding_dim": 8, "n_head": 2, "n_layer": 1, "dim_feedward": 8,
            "dim_target": 8, "feedward_activation": "selu",
        },
        "mol_encoder": {
            "emb_dim": 8, "n_layers": 1, "dropout_rate": 0.0, "size_feature_dim": 4,
            "norm_type": "layernorm", "norm_eps": 1e-5, "graph_policy": "rdkit_sanitized",
        },
        "align": {"final_dim": 8, "dropout_rate": 0.0, "tau": 0.2},
    }


def condition_settings():
    return {
        "adducts": ["[M+H]+", "[M+Na]+"],
        "adduct_dim": 4,
        "adduct_unknown_id": 2,
        "adduct_unknown_policy": "learned",
        "collision_energy_dim": 4,
        "collision_energy_encoding": "sinusoidal",
        "collision_energy_transform": "raw_reported_identity",
        "collision_energy_unknown_policy": "learned",
        "initialization_seed": 2600042,
    }


def ce_only_settings():
    return {
        "schema": "msalign_v2_ce_only_v1",
        "collision_energy_dim": 64,
        "collision_energy_encoding": "sinusoidal",
        "collision_energy_input": "raw_reported_float32",
        "collision_energy_scale_divisor": 100.0,
        "collision_energy_unknown_policy": "learned",
        "collision_energy_unknown_std": 0.02,
        "initialization_seed": 3500042,
    }


def test_condition_cache_cli_presets_keep_a26_default_schema_and_select_ce_only_explicitly():
    from prepare_spectrum_condition_cache import condition_settings_for_preset
    from SpecEmbedding.config import config

    a26 = condition_settings_for_preset("a26_global_adduct_ce")
    a35 = condition_settings_for_preset("a35_ce_only")
    assert set(a26) == {
        "adducts", "adduct_dim", "adduct_unknown_id", "adduct_unknown_policy",
        "collision_energy_dim", "collision_energy_encoding", "collision_energy_transform",
        "collision_energy_unknown_policy", "initialization_seed",
    }
    assert a26 == config.spectrum_conditioning_encoder.to_dict()
    assert a35 == config.ce_only_spectrum_conditioning_encoder.to_dict()
    assert a35 == ce_only_settings()
    with pytest.raises(ValueError, match="Unknown spectrum-condition preset"):
        condition_settings_for_preset("inferred")
    with pytest.raises(ValueError, match="absent from the active config"):
        condition_settings_for_preset("a35_ce_only", SimpleNamespace())


def peaks():
    mz = torch.tensor([[300.0, 45.0, 80.0, 0.0], [400.0, 70.0, 120.0, 160.0]])
    intensity = torch.tensor([[2.0, 0.4, 1.0, 0.0], [2.0, 0.2, 1.0, 0.7]])
    return mz, intensity, intensity == 0


def test_condition_configuration_is_strict_and_unknown_is_not_zero():
    settings = condition_settings()
    condition = GlobalSpectrumConditioning(settings)
    values = torch.tensor([30.0, float("nan"), 0.0])
    known = torch.tensor([True, False, True])
    encoded = condition(torch.tensor([0, 2, 1]), values, known)
    assert torch.isfinite(encoded).all()
    assert torch.equal(encoded[1, condition.settings["adduct_dim"]:], condition.ce_unknown)
    assert torch.count_nonzero(condition.ce_unknown) > 0
    zero_known = condition(torch.tensor([0]), torch.tensor([0.0]), torch.tensor([True]))
    zero_missing = condition(torch.tensor([0]), torch.tensor([0.0]), torch.tensor([False]))
    assert not torch.equal(zero_known, zero_missing)
    with pytest.raises(ValueError, match="boolean known mask"):
        condition(torch.tensor([0]), torch.tensor([1.0]), torch.tensor([1]))
    with pytest.raises(ValueError, match="invalid adduct ID"):
        condition(torch.tensor([3]), torch.tensor([1.0]), torch.tensor([True]))


def test_ce_only_schema_matches_msalign_v2_float32_formula_and_rejects_adduct():
    import SpecEmbedding.models_spectrum_conditioning as conditioning_module

    settings = ce_only_settings()
    conditioning_module.validate_spectrum_conditioning(settings)
    condition = GlobalSpectrumConditioning(settings)
    values = torch.tensor([100.0, 0.0, float("nan")], dtype=torch.float32)
    known = torch.tensor([True, True, False])
    encoded = condition(collision_energy=values, collision_energy_known=known)

    # Independent transcription of the official d=64 float32 formula.
    exponent = torch.arange(0, 64, 2, dtype=torch.float32) / 64
    denominator = 10000.0 ** exponent
    phase = (torch.tensor(100.0, dtype=torch.float32) / 100.0) / denominator
    expected = torch.empty(64, dtype=torch.float32)
    expected[0::2], expected[1::2] = phase.sin(), phase.cos()
    torch.testing.assert_close(encoded[0], expected, rtol=0, atol=1e-7)
    torch.testing.assert_close(encoded[0, :2], torch.tensor([0.84147096, 0.54030228]),
                                rtol=0, atol=1e-7)
    assert torch.equal(encoded[1, 0::2], torch.zeros(32))
    assert torch.equal(encoded[1, 1::2], torch.ones(32))
    assert torch.equal(encoded[2], condition.ce_unknown)
    assert condition.output_dim == 64
    assert not hasattr(condition, "adduct_embedding")
    assert not torch.equal(encoded[1], encoded[2])
    with pytest.raises(ValueError, match="rejects adduct"):
        condition(torch.tensor([0]), values[:1], known[:1])
    with pytest.raises(ValueError, match="must be finite"):
        condition(collision_energy=torch.tensor([float("inf")]),
                  collision_energy_known=torch.tensor([True]))
    with pytest.raises(ValueError, match="exactly 64"):
        conditioning_module.validate_spectrum_conditioning({**settings, "collision_energy_dim": 128})
    with pytest.raises(ValueError, match="Incomplete or ambiguous"):
        conditioning_module.validate_spectrum_conditioning({**settings, "adducts": ["[M+H]+", "[M+Na]+"]})
    with pytest.raises(ValueError, match="Incomplete or ambiguous"):
        conditioning_module.validate_spectrum_conditioning({**condition_settings(), "schema": "a35"})


def test_ce_only_forward_helper_keeps_adduct_metadata_out_of_model_kwargs():
    from SpecEmbedding.data.datasets_adduct import forward_alignment_batch

    class Model:
        spectrum_conditioning = SimpleNamespace(mode="ce_only")

        def __call__(self, mz, intensity, mask, molecules, **kwargs):
            self.kwargs = kwargs
            return (torch.zeros((len(mz), 2)), torch.zeros((len(molecules), 2)), torch.tensor(1.0))

    model = Model()
    anchor = (
        torch.ones((2, 3)), torch.ones((2, 3)), torch.zeros((2, 3), dtype=torch.bool),
        torch.zeros((2, 1), dtype=torch.long), torch.arange(2),
    )
    forward_alignment_batch(
        model, anchor, torch.device("cpu"), adduct_ids=torch.tensor([0, 1]),
        collision_energy=torch.tensor([30.0, float("nan")]),
        collision_energy_known=torch.tensor([True, False]),
    )
    assert "adduct_ids" not in model.kwargs
    assert model.kwargs["collision_energy"].tolist()[0] == 30.0
    assert torch.isnan(model.kwargs["collision_energy"][1])
    assert model.kwargs["collision_energy_known"].tolist() == [True, False]


def test_ce_only_projection_preserves_a12_init_rng_and_uses_private_unknown_stream():
    parent_config = base_config()
    conditioned_config = {**copy.deepcopy(parent_config), "spectrum_conditioning": ce_only_settings()}
    torch.manual_seed(42)
    parent = build_formal_alignment(parent_config).eval()
    parent_rng = torch.get_rng_state().clone()
    torch.manual_seed(42)
    conditioned = build_formal_alignment(conditioned_config).eval()
    assert torch.equal(parent_rng, torch.get_rng_state())
    assert conditioned.spec_proj[0].weight.shape == (8, 72)
    torch.testing.assert_close(conditioned.spec_proj[0].weight[:, :8], parent.spec_proj[0].weight)
    torch.testing.assert_close(conditioned.spec_proj[0].bias, parent.spec_proj[0].bias)
    torch.testing.assert_close(conditioned.spec_proj[3].weight, parent.spec_proj[3].weight)
    torch.testing.assert_close(conditioned.mol_proj[0].weight, parent.mol_proj[0].weight)
    assert not any("adduct_embedding" in name for name in conditioned.state_dict())

    generator = torch.Generator(device="cpu").manual_seed(3_500_042)
    expected_unknown = torch.randn((64,), generator=generator, dtype=torch.float32) * 0.02
    assert torch.equal(conditioned.spectrum_conditioning.ce_unknown.detach(), expected_unknown)
    mz, intensity, mask = peaks()
    unconditioned = parent.encode_spec(mz, intensity, mask)
    conditioned_out = conditioned.encode_spec(
        mz, intensity, mask, collision_energy=torch.tensor([30.0, float("nan")]),
        collision_energy_known=torch.tensor([True, False]),
    )
    torch.testing.assert_close(conditioned_out, unconditioned, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="rejects adduct"):
        conditioned.encode_spec(
            mz, intensity, mask, adduct_ids=torch.tensor([0, 1]),
            collision_energy=torch.tensor([30.0, 40.0]),
            collision_energy_known=torch.tensor([True, True]),
        )
    descriptor = condition_initialization_descriptor(
        conditioned, ce_only_settings(), alignment_seed=42)
    assert descriptor["schema"] == "msalign_v2_ce_only_v1"
    assert descriptor["stream"] == "independent_cpu_generator_single_draw"
    assert descriptor["distribution"] == "normal_float32_std_0.02"
    assert descriptor["draw_order"] == ["ce_unknown"]
    assert descriptor["condition_features"] == 64
    assert descriptor["projection"]["added_columns_zero"] is True


def test_ce_only_checkpoint_round_trip_and_a26_strict_state_keys():
    a26 = {**base_config(), "spectrum_conditioning": condition_settings()}
    a35 = {**base_config(), "spectrum_conditioning": ce_only_settings()}
    model_a26 = build_formal_alignment(a26)
    model_a35 = build_formal_alignment(a35)
    assert set(model_a26.state_dict()) >= {
        "spectrum_conditioning.adduct_embedding.weight", "spectrum_conditioning.ce_unknown",
    }
    assert set(model_a35.state_dict()) >= {"spectrum_conditioning.ce_unknown"}
    assert "spectrum_conditioning.adduct_embedding.weight" not in model_a35.state_dict()
    restored_a26 = build_formal_alignment(a26)
    restored_a26.load_state_dict(model_a26.state_dict(), strict=True)
    restored_a35 = build_formal_alignment(a35)
    restored_a35.load_state_dict(model_a35.state_dict(), strict=True)
    assert all(torch.equal(value, restored_a26.state_dict()[key])
               for key, value in model_a26.state_dict().items())
    assert all(torch.equal(value, restored_a35.state_dict()[key])
               for key, value in model_a35.state_dict().items())


def test_ce_only_initialization_receipt_is_audited_with_preserved_a12_projection(tmp_path):
    from SpecEmbedding.utils.optimization_audit import audit_condition_initialization
    from SpecEmbedding.utils.weight_averaging import (
        canonical_state_dict_sha256,
        parameter_names_sha256,
        state_tensor_sha256,
    )

    parent_config = base_config()
    conditioned_config = {**copy.deepcopy(parent_config), "spectrum_conditioning": ce_only_settings()}
    torch.manual_seed(42)
    parent = build_formal_alignment(parent_config)
    torch.manual_seed(42)
    conditioned = build_formal_alignment(conditioned_config)
    torch.testing.assert_close(conditioned.spec_proj[0].weight[:, :8], parent.spec_proj[0].weight,
                                rtol=0, atol=0)
    torch.testing.assert_close(conditioned.spec_proj[0].bias, parent.spec_proj[0].bias, rtol=0, atol=0)

    state = conditioned.state_dict()
    names = [name for name, _ in conditioned.named_parameters()]
    descriptor = condition_initialization_descriptor(conditioned, ce_only_settings(), alignment_seed=42)
    assert descriptor["projection"]["copied_input_features"] == 8
    audit_dir = tmp_path / "audit_run" / "alignment42_topk256"
    audit_dir.mkdir(parents=True)
    receipt = {
        "state": "complete_random_initialization_audit", "protocol": "full_v15_conditioned",
        "profile": None, "formal_fulltrain": True, "formal_profile": False,
        "simulation_profile": None, "seed": 42, "parent_checkpoint": None,
        "parent_selection": None, "inherited_weights": False, "pretrained_spec": None,
        "loaded_checkpoint_paths": [], "initialization_sources": [],
        "state_dict_sha256": canonical_state_dict_sha256(state),
        "state_tensor_sha256": state_tensor_sha256(state),
        "parameter_names": names, "parameter_names_sha256": parameter_names_sha256(names),
        "model_type": "gine", "construction": [
            "GINEEncoder", "build_spectrum_encoder", "SpecMolAlignModel(ce_only_spectrum_conditioning)",
        ], "construction_order_note": "synthetic CE-only initialization receipt",
        "model_config": conditioned_config, "condition_initialization": descriptor,
    }
    receipt_path = audit_dir / "initialization_receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    selection = {"seed": 42, "model_config": conditioned_config, "initialization": {
        "path": str(receipt_path.resolve()), "sha256": sha256_file(receipt_path),
        "state_dict_sha256": receipt["state_dict_sha256"],
        "state_tensor_sha256": receipt["state_tensor_sha256"],
        "parameter_names": names, "parameter_names_sha256": receipt["parameter_names_sha256"],
        "condition_initialization": descriptor,
    }}
    report, hashes = audit_condition_initialization(tmp_path / "audit_run", selection)
    assert report["condition_initialization"] == descriptor
    assert hashes[str(receipt_path.resolve())] == selection["initialization"]["sha256"]


def test_prepared_ce_float64_rounding_requires_float32_equivalence(tmp_path, monkeypatch):
    from matchms import Spectrum

    import SpecEmbedding.utils.spectrum_condition_metadata as metadata_module

    raw_text = "20.660423198760157"
    tokenizer_config = {"max_len": 8, "show_progress_bar": False}
    settings = condition_settings()

    def make_spectrum(prepared_value):
        return Spectrum(
            mz=np.asarray([30.0, 40.0], dtype=np.float32),
            intensities=np.asarray([0.3, 1.0], dtype=np.float32),
            metadata={"identifier": "q0", "smiles": "CCO", "identity_2d": identity("CCO"),
                      "precursor_mz": 80.0,
                      "adduct": "[M+H]+", "collision_energy": prepared_value},
            metadata_harmonization=False)

    monkeypatch.setattr(
        metadata_module, "_tsv_metadata",
        lambda data_path, split: ({"path": "synthetic.tsv", "sha256": "0" * 64}, [{
            "identifier": "q0", "adduct": "[M+H]+", "collision_energy": raw_text,
        }]),
    )
    equivalent = metadata_module._condition_rows(
        [make_spectrum(20.66042319876016)], "train", [], tokenizer_config, settings, data_path=tmp_path)
    comparison = equivalent["collision_energy_prepared_comparison"]
    assert comparison["value_difference_count"] == 1
    assert comparison["float32_equivalent_count"] == 1
    assert comparison["float32_difference_count"] == 0
    assert equivalent["rows"][0]["collision_energy_input_float32"] == float(np.float32(float(raw_text)))

    with pytest.raises(ValueError, match="at float32 input"):
        metadata_module._condition_rows(
            [make_spectrum(20.660425)], "train", [], tokenizer_config, settings, data_path=tmp_path)


def test_global_projection_preserves_a12_parameters_rng_and_initial_function():
    parent_config = base_config()
    conditioned_config = {**copy.deepcopy(parent_config), "spectrum_conditioning": condition_settings()}
    torch.manual_seed(42)
    parent = build_formal_alignment(parent_config).eval()
    parent_rng = torch.get_rng_state().clone()
    torch.manual_seed(42)
    conditioned = build_formal_alignment(conditioned_config).eval()
    assert torch.equal(parent_rng, torch.get_rng_state())
    assert conditioned.spec_proj[0].weight.shape == (8, 16)
    torch.testing.assert_close(conditioned.spec_proj[0].weight[:, :8], parent.spec_proj[0].weight)
    torch.testing.assert_close(conditioned.spec_proj[0].bias, parent.spec_proj[0].bias)
    torch.testing.assert_close(conditioned.spec_proj[3].weight, parent.spec_proj[3].weight)
    torch.testing.assert_close(conditioned.mol_proj[0].weight, parent.mol_proj[0].weight)
    mz, intensity, mask = peaks()
    unconditioned = parent.encode_spec(mz, intensity, mask)
    conditioned_out = conditioned.encode_spec(
        mz, intensity, mask, adduct_ids=torch.tensor([0, 1]),
        collision_energy=torch.tensor([30.0, float("nan")]),
        collision_energy_known=torch.tensor([True, False]),
    )
    torch.testing.assert_close(conditioned_out, unconditioned, rtol=0, atol=1e-6)
    descriptor = condition_initialization_descriptor(
        conditioned, condition_settings(), alignment_seed=42)
    assert descriptor["stream"] == "single_cpu_generator_sequential"
    assert descriptor["draw_order"] == ["adduct_embedding.weight", "ce_unknown"]
    assert descriptor["projection"]["added_columns_zero"] is True


def test_condition_path_receives_gradients_after_zero_added_columns():
    config = {**base_config(), "spectrum_conditioning": condition_settings()}
    torch.manual_seed(7)
    model = build_formal_alignment(config)
    mz, intensity, mask = peaks()
    adduct = torch.tensor([0, 1])
    ce = torch.tensor([30.0, float("nan")])
    known = torch.tensor([True, False])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    for step in range(2):
        optimizer.zero_grad()
        output = model.encode_spec(mz, intensity, mask, adduct_ids=adduct,
                                   collision_energy=ce, collision_energy_known=known)
        output.square().mean().backward()
        if step == 0:
            assert torch.equal(model.spectrum_conditioning.adduct_embedding.weight.grad,
                               torch.zeros_like(model.spectrum_conditioning.adduct_embedding.weight.grad))
        optimizer.step()
    assert torch.count_nonzero(model.spec_proj[0].weight.grad[:, 8:]) > 0
    # A subsequent gradient reaches both learned condition vectors after the
    # initially zero added projection columns have moved.
    assert torch.count_nonzero(model.spectrum_conditioning.adduct_embedding.weight.grad) > 0
    assert torch.count_nonzero(model.spectrum_conditioning.ce_unknown.grad) > 0


def test_formal_checkpoint_round_trip_and_rejects_peak_adduct_mix(tmp_path):
    config = {**base_config(), "spectrum_conditioning": condition_settings()}
    formal_model_type(config)
    model = build_formal_alignment(config)
    checkpoint = tmp_path / "model.pth"
    torch.save(model.state_dict(), checkpoint)
    restored = build_formal_alignment(config)
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items())
    invalid = copy.deepcopy(config)
    invalid["spec_encoder"]["adduct_conditioning"] = {
        "adducts": ["[M+H]+", "[M+Na]+"], "unknown_id": 2, "unknown_policy": "identity",
    }
    with pytest.raises(ValueError, match="plain GINE|cannot combine"):
        formal_model_type(invalid)


def test_condition_cache_preserves_raw_ce_mask_and_complete_order(tmp_path, monkeypatch):
    from matchms import Spectrum

    import SpecEmbedding.utils.spectrum_condition_metadata as metadata_module

    data = tmp_path / "data"
    root = tmp_path / "condition"
    data.mkdir()
    rows = []
    for index, (smiles, adduct, ce) in enumerate((
            ("CCO", "[M+H]+", "30.0"), ("CC", "[M+Na]+", ""),
            ("CCC", "[M+H]+", "0.0"))):
        rows.append(Spectrum(
            mz=torch.tensor([30.0, 40.0]).numpy(), intensities=torch.tensor([0.3, 1.0]).numpy(),
            metadata={"smiles": smiles, "precursor_mz": 80.0, "identity_2d": identity(smiles),
                      "identifier": f"q{index}", "adduct": adduct, "collision_energy": ce},
            metadata_harmonization=False))
    for split in ("train", "val"):
        with (data / f"{split}.pkl").open("wb") as handle:
            pickle.dump(rows, handle)
    source_tsv = data / "MassSpecGym1.5.tsv"
    with source_tsv.open("w", encoding="utf-8") as handle:
        handle.write("identifier\tfold\tadduct\tcollision_energy\n")
        for split in ("train", "val"):
            for index, (adduct, ce) in enumerate((("[M+H]+", "30.0"), ("[M+Na]+", ""),
                                                  ("[M+H]+", "0.0"))):
                handle.write(f"q{index}\t{split}\t{adduct}\t{ce}\n")
    digest = hashlib.sha256(source_tsv.read_bytes()).hexdigest()
    (data / "dataset_manifest.json").write_text(json.dumps({
        "sources": {"MassSpecGym1.5.tsv": {"path": str(source_tsv), "sha256": digest}}
    }))
    monkeypatch.setattr(metadata_module, "verify_dataset", lambda *args: {})
    settings = condition_settings()
    options = ({"train": 3, "val": 3, "test": 0}, [1],
               {"max_len": 8, "show_progress_bar": False}, settings)
    prepare_spectrum_condition_cache(data, root, *options)
    audit_spectrum_condition_cache(data, root, *options)
    train = load_spectrum_condition_cache(data, root, "train", *options)
    val = load_spectrum_condition_cache(data, root, "val", *options)
    assert train.raw_query_indices.tolist() == [0, 1, 2]
    assert train.collision_energy_known.tolist() == [True, False, True]
    assert train.payload["queries"] == 3
    assert train.payload["collision_energy_counts"] == {"known": 2, "missing": 1}
    assert train.payload["collision_energy_prepared_loss_count"] == 0
    assert train.payload["collision_energy_prepared_comparison"]["raw_source"] == (
        "original_tsv_collision_energy_text_parsed_float64")
    assert train.payload["collision_energy_prepared_comparison"]["value_difference_count"] == 0
    assert train.payload["rows"][1]["collision_energy_raw_text"] == ""
    assert train.payload["rows"][1]["collision_energy_input_float32"] is None
    assert val.raw_query_indices.tolist() == [0, 2]
    assert val.collision_energy.tolist() == [30.0, 0.0]

    # The CE-only cache is a separate schema/fingerprint while retaining the
    # original raw CE input and explicit missingness mask.
    ce_only_root = tmp_path / "condition_ce_only"
    ce_only_options = (*options[:3], ce_only_settings())
    prepare_spectrum_condition_cache(data, ce_only_root, *ce_only_options)
    audit_spectrum_condition_cache(data, ce_only_root, *ce_only_options)
    ce_only_train = load_spectrum_condition_cache(data, ce_only_root, "train", *ce_only_options)
    ce_only_val = load_spectrum_condition_cache(data, ce_only_root, "val", *ce_only_options)
    assert ce_only_train.provenance["source"]["settings"] == ce_only_settings()
    assert ce_only_train.collision_energy_known.tolist() == [True, False, True]
    assert ce_only_train.payload["rows"][0]["collision_energy_input_float32"] == 30.0
    assert ce_only_train.payload["rows"][1]["collision_energy_raw_text"] == ""
    assert ce_only_train.payload["rows"][1]["collision_energy_input_float32"] is None
    with pytest.raises(ValueError, match="provenance mismatch"):
        load_spectrum_condition_cache(data, root, "train", *ce_only_options)
    selection = {
        "data_path": str(data),
        "model_config": {"spectrum_conditioning": settings},
        "spectrum_condition_metadata": {
            "train": train.provenance,
            "val": val.provenance,
        },
    }
    assert validate_selection_spectrum_conditions(
        selection, dataset_manifest_sha256=sha256_file(data / "dataset_manifest.json"),
        tokenizer_config=options[2], expected_counts={"train": 3, "val": 2}, exclusions=[1],
    ) == selection["spectrum_condition_metadata"]

    tokenizer = Tokenizer(**options[2])
    index = {
        "raw_query_indices": [0, 2],
        "dataset_manifest_sha256": sha256_file(data / "dataset_manifest.json"),
        "tokenizer_config": options[2],
        "sequences": [tokenizer.tokenize(rows[position]) for position in (0, 2)],
    }
    bound = load_spectrum_condition_cache(data, root, "val", *options, index=index)
    assert bound.raw_query_indices.tolist() == [0, 2]
    shuffled = dict(index, raw_query_indices=[2, 0])
    with pytest.raises(ValueError, match="source/order mismatch"):
        load_spectrum_condition_cache(data, root, "val", *options, index=shuffled)
    changed = dict(index, sequences=[{**index["sequences"][0], "smiles": "CO"}, index["sequences"][1]])
    with pytest.raises(ValueError, match="token binding mismatch"):
        load_spectrum_condition_cache(data, root, "val", *options, index=changed)
    from SpecEmbedding.data.datasets_adduct import SpectrumConditionValidationSpectra
    ce_only_validation_spectra = SpectrumConditionValidationSpectra(
        [{"query": 0}, {"query": 2}], index, ce_only_val)
    assert "adduct_id" not in ce_only_validation_spectra[0]
    assert ce_only_validation_spectra[0]["collision_energy"] == 30.0
    assert ce_only_validation_spectra[1]["collision_energy_known"] is True

    # Exercise the production checkpoint reader with the condition receipts,
    # then verify that an old unconditioned parent cannot consume them.
    conditioned_config = {**base_config(), "spectrum_conditioning": settings}
    conditioned_model = build_formal_alignment(conditioned_config).eval()
    checkpoint = tmp_path / "best_model_stage2.pth"
    torch.save(conditioned_model.state_dict(), checkpoint)
    manifest_sha = sha256_file(data / "dataset_manifest.json")
    outputs = {"synthetic": "condition-unit"}
    formal_protocol = {
        "dataset_outputs": outputs,
        "dataset_manifest_sha256": manifest_sha,
        "tokenizer_config": options[2],
        "expected_counts": {"train": 3, "val": 2},
        "exclusions": [1],
    }
    selection = {
        "data_path": str(data),
        "checkpoint_sha256": sha256_file(checkpoint),
        "seed": 42,
        "graph_policy": "rdkit_sanitized",
        "rdkit_version": rdBase.rdkitVersion,
        "model_config": conditioned_config,
        "config_snapshot": {"model": conditioned_config, "data": {"tokenizer": options[2]}},
        "exclude_val_query_indices": [1],
        "fulltrain_audit": {"formal_fulltrain": True, "dataset_version": "1.5",
                             "input_outputs": outputs, "dataset_manifest_sha256": manifest_sha,
                             "expected_epoch_counts": {"train": 3, "val": 2}},
        "spectrum_condition_metadata": {"train": train.provenance, "val": val.provenance},
    }
    (tmp_path / "alignment_selection.json").write_text(json.dumps(selection))
    restored, _, receipt = load_formal_alignment(checkpoint, torch.device("cpu"), **formal_protocol)
    assert receipt["spectrum_condition_metadata"] == selection["spectrum_condition_metadata"]
    assert all(torch.equal(value, restored.state_dict()[key])
               for key, value in conditioned_model.state_dict().items())

    parent_config = base_config()
    parent_model = build_formal_alignment(parent_config).eval()
    parent_checkpoint = tmp_path / "parent_model.pth"
    torch.save(parent_model.state_dict(), parent_checkpoint)
    parent_selection = copy.deepcopy(selection)
    parent_selection.update(checkpoint_sha256=sha256_file(parent_checkpoint), model_config=parent_config)
    parent_selection["config_snapshot"]["model"] = parent_config
    (tmp_path / "alignment_selection.json").write_text(json.dumps(parent_selection))
    with pytest.raises(ValueError, match="Unexpected spectrum condition"):
        read_formal_alignment_checkpoint(parent_checkpoint, **formal_protocol)

    # Bind the same cache to the candidate training dataset and collate a real
    # candidate batch, including the missing CE row and its explicit mask.
    candidate_smiles = [row.get("smiles") for row in rows]
    candidate_keys = [identity(smiles) for smiles in candidate_smiles]
    candidate_sources = {smiles: list(candidate_smiles) for smiles in candidate_smiles}
    candidate_metadata = {
        "schema_version": 1, "kind": "diagnostic_candidate_metadata", "split": "train",
        "candidate_type": "mass", "forcing": False, "graph_policy": "rdkit_sanitized",
        "target_smiles": candidate_smiles, "target_identity_2d": candidate_keys,
        "mol_smiles": candidate_smiles, "mol_identity_2d": candidate_keys,
        "candidate_indices": np.array([[0, 1, 2]] * 3, dtype="int32"),
        "source_positions": np.array([[0, 1, 2]] * 3, dtype="int16"),
        "positive_mask": np.array([
            [True, False, False], [False, True, False], [False, False, True]], dtype=bool),
        "query_target_rows": np.arange(3, dtype="int32"),
        "raw_query_indices": np.arange(3, dtype="int32"),
        "graph_rejections": [],
    }
    validate_training_candidate_metadata(candidate_metadata, rows, candidate_sources, {}, 3)
    candidate_index = TrainingCandidateIndex(
        candidate_metadata, {"dataset_manifest_sha256": manifest_sha}, pool_cache_size=1)
    tokenized = [tokenizer.tokenize(row) for row in rows]
    candidate_data = {key: [sequence] for key, sequence in zip(candidate_keys, tokenized, strict=True)}
    candidate_base = AlignGraphDataset(
        data=candidate_data, keys=candidate_keys, full_spectra=True, n_views=1,
        graph_policy="rdkit_sanitized", graph_cache_size=1,
        augment_config={"prob": 0.0, "node_drop_rate": 0.0, "edge_mask_rate": 0.0,
                        "removal_max": 0.0, "removal_intensity": 0.0, "rate_intensity": 0.0})
    candidate_dataset = CandidateAlignDataset(
        candidate_base, candidate_index, dataset_manifest_sha256=manifest_sha,
        negative_count=1, seed=42, graph_cache_size=1)
    bind_candidate_spectrum_conditions(candidate_dataset, train)
    candidate_dataset.set_epoch(1)
    batch = candidate_align_collate_fn([candidate_dataset[index] for index in range(3)])
    assert batch.collision_energy_known.tolist() == [True, False, True]
    assert torch.isnan(batch.collision_energy[1])
    validate_bound_spectrum_conditions(
        train, batch.raw_query_indices, batch.adduct_ids,
        batch.collision_energy, batch.collision_energy_known)

    # The independent retrieval validator receives the condition fields from
    # its wrapped validation dataset and forwards them into encode_spec.
    validation_index = build_validation_index(
        rows, candidate_sources, [1], {}, options[2])
    validation_index["dataset_manifest_sha256"] = manifest_sha
    validator = AlignmentRetrievalValidator(
        validation_index,
        SimpleNamespace(mol_batch_size=2, spec_batch_size=2, num_workers=0, top_k=(1, 5, 10, 20)),
        tmp_path / "condition_validation", spectrum_condition_metadata=val)
    result = validator(restored, torch.device("cpu"), 1, "synthetic")
    assert result["queries"] == 2
    assert "spectrum_condition_metadata" in validator.snapshot_metadata()
    ce_only_model = build_formal_alignment(
        {**base_config(), "spectrum_conditioning": ce_only_settings()}).eval()
    ce_only_validator = AlignmentRetrievalValidator(
        validation_index,
        SimpleNamespace(mol_batch_size=2, spec_batch_size=2, num_workers=0, top_k=(1, 5, 10, 20)),
        tmp_path / "condition_ce_only_validation", spectrum_condition_metadata=ce_only_val)
    ce_only_result = ce_only_validator(ce_only_model, torch.device("cpu"), 1, "synthetic")
    assert ce_only_result["queries"] == 2
    assert "adduct_id" not in ce_only_validator.spectra[0]

    from SpecEmbedding.utils.optimization_audit import audit_condition_initialization
    from SpecEmbedding.utils.weight_averaging import canonical_state_dict_sha256, parameter_names_sha256

    audit_root = tmp_path / "audit_run" / "alignment42_topk256"
    audit_root.mkdir(parents=True)
    descriptor = condition_initialization_descriptor(
        conditioned_model, settings, alignment_seed=42)
    state = conditioned_model.state_dict()
    receipt = {
        "state": "complete_random_initialization_audit",
        "protocol": "full_v15_conditioned", "profile": None,
        "formal_fulltrain": True, "formal_profile": False, "simulation_profile": None,
        "seed": 42, "parent_checkpoint": None, "parent_selection": None,
        "inherited_weights": False, "pretrained_spec": None,
        "loaded_checkpoint_paths": [], "initialization_sources": [],
        "state_dict_sha256": canonical_state_dict_sha256(state),
        "state_tensor_sha256": canonical_state_dict_sha256(state),
        "parameter_names": list(state),
        "parameter_names_sha256": parameter_names_sha256(list(state)),
        "model_type": "gine", "construction": [
            "GINEEncoder", "build_spectrum_encoder",
            "SpecMolAlignModel(global_spectrum_conditioning)",
        ], "construction_order_note": "synthetic actual train_align construction receipt",
        "model_config": conditioned_config,
        "condition_initialization": descriptor,
    }
    initialization_path = audit_root / "initialization_receipt.json"
    initialization_path.write_text(json.dumps(receipt))
    selection["initialization"] = {
        "path": str(initialization_path.resolve()),
        "sha256": sha256_file(initialization_path),
        "state_dict_sha256": receipt["state_dict_sha256"],
        "state_tensor_sha256": receipt["state_tensor_sha256"],
        "parameter_names": receipt["parameter_names"],
        "parameter_names_sha256": receipt["parameter_names_sha256"],
        "condition_initialization": descriptor,
    }
    audit_report, audit_hashes = audit_condition_initialization(tmp_path / "audit_run", selection)
    assert audit_report["condition_initialization"] == descriptor
    assert audit_hashes[str(initialization_path.resolve())] == selection["initialization"]["sha256"]
    broken_selection = copy.deepcopy(selection)
    broken_selection["initialization"]["condition_initialization"]["initialization_seed"] += 1
    with pytest.raises(ValueError, match="does not bind its initialization receipt"):
        audit_condition_initialization(tmp_path / "audit_run", broken_selection)

    assert set(train.provenance["source"]["construction_sha256"]) >= {
        "utils/spectrum_condition_metadata.py", "models_spectrum_conditioning.py",
        "utils/adduct_metadata.py", "data/tokenizer.py", "data/const.py",
    }
    original_sha256 = metadata_module.sha256_file

    def changed_construction(path):
        observed = original_sha256(path)
        return "0" * 64 if str(path).endswith("data/const.py") else observed

    monkeypatch.setattr(metadata_module, "sha256_file", changed_construction)
    with pytest.raises(ValueError, match="provenance mismatch"):
        load_spectrum_condition_cache(data, root, "train", *options)
    monkeypatch.setattr(metadata_module, "sha256_file", original_sha256)
    with pytest.raises(ValueError, match="payload changed"):
        payload = json.loads((root / "train.json").read_text())
        payload["rows"][0]["collision_energy_raw"] = 31.0
        (root / "train.json").write_text(json.dumps(payload))
        load_spectrum_condition_cache(data, root, "train", *options)


def test_grouped_condition_receipt_records_forwarded_float32_value():
    from SpecEmbedding.utils.grouped_retrieval_prediction import prediction_conditions

    raw_text = "0.1234567890123"
    manifest = {"queries": [{"adduct": "[M+H]+", "collision_energy_raw_text": raw_text}]}
    observed = prediction_conditions(manifest, spectrum_conditioning=condition_settings())[0]
    raw = float(raw_text)
    expected = float(torch.tensor(raw, dtype=torch.float32).item())
    assert observed["collision_energy_actual"] == expected
    assert observed["collision_energy_actual"] != raw
    assert observed["collision_energy_source"] == "raw_reported"


@pytest.mark.parametrize("settings_factory", [condition_settings, ce_only_settings],
                         ids=["a26_adduct_ce", "a35_ce_only"])
def test_candidate_trainer_conditioned_epoch_and_auditor_replay(tmp_path, monkeypatch, settings_factory):
    from matchms import Spectrum

    import SpecEmbedding.utils.spectrum_condition_metadata as metadata_module

    data = tmp_path / "data"
    condition_root = tmp_path / "condition"
    data.mkdir()
    smiles = ["CCO", "CC", "CCC"]
    condition_rows = [("[M+H]+", "30.0"), ("[M+Na]+", ""), ("[M+H]+", "0.0")]
    spectra = []
    for index, (smile, (adduct, collision_energy)) in enumerate(zip(smiles, condition_rows, strict=True)):
        spectra.append(Spectrum(
            mz=np.asarray([30.0, 40.0], dtype=np.float32),
            intensities=np.asarray([0.3, 1.0], dtype=np.float32),
            metadata={"smiles": smile, "precursor_mz": 80.0, "identity_2d": identity(smile),
                      "identifier": f"q{index}", "adduct": adduct,
                      "collision_energy": collision_energy},
            metadata_harmonization=False))
    for split in ("train", "val"):
        with (data / f"{split}.pkl").open("wb") as handle:
            pickle.dump(spectra, handle)
    source_tsv = data / "MassSpecGym1.5.tsv"
    with source_tsv.open("w", encoding="utf-8") as handle:
        handle.write("identifier\tfold\tadduct\tcollision_energy\n")
        for split in ("train", "val"):
            for index, (adduct, collision_energy) in enumerate(condition_rows):
                handle.write(f"q{index}\t{split}\t{adduct}\t{collision_energy}\n")
    source_sha = hashlib.sha256(source_tsv.read_bytes()).hexdigest()
    (data / "dataset_manifest.json").write_text(json.dumps({
        "sources": {"MassSpecGym1.5.tsv": {"path": str(source_tsv), "sha256": source_sha}}
    }))
    monkeypatch.setattr(metadata_module, "verify_dataset", lambda *args: {})
    expected_counts = {"train": 3, "val": 3, "test": 0}
    exclusions = [1]
    tokenizer_config = {"max_len": 8, "show_progress_bar": False}
    settings = settings_factory()
    prepare_spectrum_condition_cache(data, condition_root, expected_counts, exclusions,
                                     tokenizer_config, settings)
    audit_spectrum_condition_cache(data, condition_root, expected_counts, exclusions,
                                   tokenizer_config, settings)
    train_conditions = load_spectrum_condition_cache(
        data, condition_root, "train", expected_counts, exclusions, tokenizer_config, settings)
    val_conditions = load_spectrum_condition_cache(
        data, condition_root, "val", expected_counts, exclusions, tokenizer_config, settings)

    candidate_smiles = list(smiles)
    candidate_keys = [identity(value) for value in candidate_smiles]
    candidate_sources = {value: list(candidate_smiles) for value in candidate_smiles}
    candidate_metadata = {
        "schema_version": 1, "kind": "diagnostic_candidate_metadata", "split": "train",
        "candidate_type": "mass", "forcing": False, "graph_policy": "rdkit_sanitized",
        "target_smiles": candidate_smiles, "target_identity_2d": candidate_keys,
        "mol_smiles": candidate_smiles, "mol_identity_2d": candidate_keys,
        "candidate_indices": np.array([[0, 1, 2]] * 3, dtype="int32"),
        "source_positions": np.array([[0, 1, 2]] * 3, dtype="int16"),
        "positive_mask": np.array([
            [True, False, False], [False, True, False], [False, False, True]], dtype=bool),
        "query_target_rows": np.arange(3, dtype="int32"),
        "raw_query_indices": np.arange(3, dtype="int32"),
        "graph_rejections": [],
    }
    validate_training_candidate_metadata(candidate_metadata, spectra, candidate_sources, {}, 3)
    manifest_sha = sha256_file(data / "dataset_manifest.json")
    candidate_file = tmp_path / "candidate_metadata.pkl"
    candidate_file.write_bytes(pickle.dumps(candidate_metadata))
    receipt_file = candidate_file.parent / "receipt.json"
    verification_file = candidate_file.parent / "verification.json"
    receipt_file.write_text("receipt")
    verification_file.write_text("verification")
    candidate_provenance = {
        "path": str(candidate_file.resolve()), "sha256": sha256_file(candidate_file),
        "receipt_sha256": sha256_file(receipt_file), "verification_sha256": sha256_file(verification_file),
        "dataset_manifest_sha256": manifest_sha,
    }
    candidate_index = TrainingCandidateIndex(candidate_metadata, candidate_provenance, pool_cache_size=1)
    tokenizer = Tokenizer(**tokenizer_config)
    tokenized = [tokenizer.tokenize(spectrum) for spectrum in spectra]
    candidate_data = {key: [sequence] for key, sequence in zip(candidate_keys, tokenized, strict=True)}
    graph_options = {
        "graph_policy": "rdkit_sanitized", "graph_cache_size": 1,
        "augment_config": {"prob": 0.0, "node_drop_rate": 0.0, "edge_mask_rate": 0.0,
                            "removal_max": 0.0, "removal_intensity": 0.0, "rate_intensity": 0.0},
    }
    candidate_base = AlignGraphDataset(
        data=candidate_data, keys=candidate_keys, full_spectra=True, n_views=1, **graph_options)
    candidate_dataset = CandidateAlignDataset(
        candidate_base, candidate_index, dataset_manifest_sha256=manifest_sha,
        negative_count=1, seed=42, graph_cache_size=1)
    bind_candidate_spectrum_conditions(candidate_dataset, train_conditions)
    train_loader = DataLoader(
        candidate_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=candidate_align_collate_fn)

    val_positions = (0, 2)
    val_keys = [candidate_keys[index] for index in val_positions]
    val_data = {key: [tokenized[index]] for key, index in zip(val_keys, val_positions, strict=True)}
    val_base = AlignGraphDataset(data=val_data, keys=val_keys, full_spectra=True, n_views=1, **graph_options)
    val_dataset = SpectrumConditionAlignmentDataset(val_base, val_conditions)
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=spectrum_condition_align_collate_fn)

    config = {**base_config(), "spectrum_conditioning": settings}
    torch.manual_seed(19)
    model = build_formal_alignment(config)
    trainer = CandidateTrainerAlign(
        model, train_loader, val_loader, torch.device("cpu"), str(tmp_path / "run"), candidate_loss_weight=1.0)
    trainer.expected_epoch_counts = {"train": 3, "val": 2}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    condition_parameters = dict(model.spectrum_conditioning.named_parameters())
    before = {name: value.detach().clone() for name, value in condition_parameters.items()}
    optimizer_parameter_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert all(id(parameter) in optimizer_parameter_ids for parameter in condition_parameters.values())
    train_loss = trainer.train_epoch(optimizer, 1, "stage2")
    val_loss = trainer.validate(1, "stage2")
    assert np.isfinite(train_loss) and np.isfinite(val_loss)
    assert trainer.epoch_counts[-1]["train"] == 3 and trainer.epoch_counts[-1]["val"] == 2
    assert all(not torch.equal(before[name], parameter) for name, parameter in condition_parameters.items())

    expected_condition_hash = hashlib.sha256()
    for index in range(len(candidate_dataset)):
        raw = torch.tensor([int(candidate_dataset.raw_query_indices[index])], dtype=torch.long)
        adduct = torch.tensor([int(candidate_dataset.adduct_ids_by_dataset[index])], dtype=torch.long)
        known = torch.tensor([bool(candidate_dataset.collision_energy_known_by_dataset[index])], dtype=torch.bool)
        collision_energy = torch.tensor([float(candidate_dataset.collision_energy_by_dataset[index])], dtype=torch.float32)
        expected_condition_hash.update(torch.stack((raw, adduct, known.to(torch.long)), dim=1)
                                       .numpy().astype("<i8").tobytes())
        expected_condition_hash.update(collision_energy.numpy().astype("<f4").tobytes())
    epoch_record = trainer.candidate_epoch_audits[0]
    assert epoch_record["queries"] == epoch_record["unique_queries"] == 3
    assert epoch_record["batch_sizes"] == [1, 1, 1]
    assert epoch_record["observed_spectrum_condition_order_sha256"] == expected_condition_hash.hexdigest()
    with pytest.raises(ValueError, match="binding mismatch"):
        validate_bound_spectrum_conditions(
            train_conditions, torch.tensor([1]), torch.tensor([1]),
            torch.tensor([0.0], dtype=torch.float32), torch.tensor([True]))

    candidate_settings = {
        "enabled": True, "negative_count": 1, "loss_weight": 1.0,
        "pool_cache_size": 1, "graph_cache_size": 1,
    }
    input_receipt = {
        "schema_version": 1, "state": "verified_training_candidates", "settings": candidate_settings,
        "provenance": candidate_index.provenance,
        "dataset_to_raw_query_sha256": hashlib.sha256(np.arange(3, dtype="<i8").tobytes()).hexdigest(),
    }

    def fake_read_candidate_training_input(*args):
        return candidate_index, input_receipt, {
            "path": str(candidate_file.resolve()), "sha256": sha256_file(candidate_file),
        }

    monkeypatch.setattr(candidate_training_module, "read_candidate_training_input",
                        fake_read_candidate_training_input)
    stage = {
        "stop_epoch": 1,
        "candidate_training": {
            "loss": candidate_training_module.LOSS_NAME,
            "candidate_loss_weight": 1.0,
            "data": candidate_dataset.provenance,
            "epochs": [epoch_record],
        },
    }
    audit_report, audit_hashes = candidate_training_module.audit_candidate_training(
        tmp_path / "run", stage, candidate_file, candidate_settings, 42, 1, data,
        {"train": 3}, [], spectrum_condition_metadata=train_conditions)
    assert audit_report["state"] == "verified_full_candidate_replay"
    assert str(candidate_file.resolve()) in audit_hashes
