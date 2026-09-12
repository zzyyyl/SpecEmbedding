"""Runner/entry integration checks for the explicit A22 score-pool opt-in."""

import json
import shutil
from types import SimpleNamespace

import pytest

import run_massspecgym_v15 as runner
import SpecEmbedding.utils.score_pool_alignment_inputs as inputs
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.score_pool_alignment_inputs import (
    DEFAULT_SCORE_POOL_SETTINGS,
    build_score_pool_alignment_input,
    build_score_pool_refresher,
    read_score_pool_alignment_input,
)
from tests.test_score_pool_alignment_inputs import (
    TOKENIZER_CONFIG,
    _candidate_index,
    _candidate_receipt,
    _data_path,
)


def test_runner_adds_score_pool_receipt_and_refresh_root_only_when_opted_in(tmp_path):
    args = SimpleNamespace(
        output_root=tmp_path / "run",
        source_dir=tmp_path / "sources",
        legacy_tsv=tmp_path / "legacy.tsv",
        gpu=1,
        device="cuda:1",
        optimize_alignment=True,
        baseline_checkpoint=tmp_path / "parent.pth",
        alignment_training_candidates=tmp_path / "candidate.pkl",
        score_pool_training=True,
        score_pool_training_input=None,
    )
    alignment = runner.commands(args)[-1]["command"]
    assert alignment[alignment.index("--score-pool-training-input") + 1] == str(
        args.output_root / "score_pool_training_input.json"
    )
    assert alignment[alignment.index("--score-pool-refresh-root") + 1] == str(
        args.output_root / "score_pool_refresh"
    )


def test_runner_legacy_command_has_no_score_pool_flags(tmp_path):
    args = SimpleNamespace(
        output_root=tmp_path / "run",
        source_dir=tmp_path / "sources",
        legacy_tsv=tmp_path / "legacy.tsv",
        gpu=1,
        device="cuda:1",
    )
    alignment = runner.commands(args)[1]["command"]
    assert "--score-pool-training-input" not in alignment
    assert "--score-pool-refresh-root" not in alignment


def test_imported_runtime_input_keeps_prepared_sources_and_refresher_contract(monkeypatch, tmp_path):
    (tmp_path / "prepared").mkdir()
    prepared = _data_path(tmp_path / "prepared")
    index = _candidate_index(tmp_path / "prepared")
    candidate_path = tmp_path / "prepared" / "candidate.pkl"
    candidate_path.write_bytes(b"candidate metadata")
    preparation = candidate_path.parent / "receipt.json"
    verification = candidate_path.parent / "verification.json"
    preparation.write_text("{}\n", encoding="utf-8")
    verification.write_text("{}\n", encoding="utf-8")
    manifest_sha = sha256_file(prepared / "dataset_manifest.json")
    index.provenance.update(
        path=str(candidate_path), sha256=sha256_file(candidate_path),
        receipt_sha256=sha256_file(preparation), verification_sha256=sha256_file(verification),
        dataset_manifest_sha256=manifest_sha,
    )
    candidate = _candidate_receipt(index)
    graph_directory = tmp_path / "graph-cache"
    graph_directory.mkdir()
    graph_files = {}
    for name, payload in (("graph.bin", b"graph"),):
        path = graph_directory / name
        path.write_bytes(payload)
        graph_files[name] = {"filename": name, "sha256": sha256_file(path)}
    (graph_directory / "manifest.json").write_text("{}\n", encoding="utf-8")
    (graph_directory / "audit.json").write_text("{}\n", encoding="utf-8")
    graph = {
        "directory": str(graph_directory),
        "manifest_sha256": sha256_file(graph_directory / "manifest.json"),
        "audit_sha256": sha256_file(graph_directory / "audit.json"),
        "provenance": {
            "index_sha256": index.provenance["sha256"],
            "dataset_manifest_sha256": manifest_sha,
            "graph_source_sha256": "1" * 64,
            "molecule_order_sha256": "2" * 64,
            "graph_policy": "rdkit_sanitized",
        },
        "files": graph_files,
    }
    fake_graph = type("GraphCache", (), {
        "__len__": lambda self: len(index.metadata["mol_smiles"]),
        "__getitem__": lambda self, item: item,
    })()
    monkeypatch.setattr(inputs, "_expected_graph_receipt", lambda *_: (fake_graph, graph))
    settings = {**DEFAULT_SCORE_POOL_SETTINGS, "enabled": True}
    receipt = build_score_pool_alignment_input(
        index, candidate, data_path=prepared, graph_cache_path=graph_directory,
        settings=settings, tokenizer_config=TOKENIZER_CONFIG,
    )
    score_input = tmp_path / "prepared" / "score_pool_training_input.json"
    score_input.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    runtime = tmp_path / "run" / "data" / "MassSpecGym"
    shutil.copytree(prepared, runtime)
    loaded, fingerprint = read_score_pool_alignment_input(
        score_input, index, candidate, data_path=runtime,
        candidate_settings=candidate["settings"], settings=settings,
        tokenizer_config=TOKENIZER_CONFIG,
    )
    assert loaded.data_path == runtime.resolve()
    assert fingerprint["path"] == str(score_input.resolve())
    config_path = tmp_path / "run" / "runtime_params.yaml"
    config_path.write_text("score_pool: synthetic\n", encoding="utf-8")
    refresher = build_score_pool_refresher(
        loaded,
        spectrum_dataset=type("Spectra", (), {"__len__": lambda self: len(index)})(),
        config_path=config_path,
        strict_cuda=False,
    )
    assert set(refresher.source_files_sha256).isdisjoint(refresher.input_files_sha256)
    assert any(path.endswith("trainer_score_pool.py") for path in refresher.source_files_sha256)
    assert any(path.endswith("train.pkl") for path in refresher.input_files_sha256)
    (runtime / "train.pkl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed|differ"):
        read_score_pool_alignment_input(
            score_input, index, candidate, data_path=runtime,
            candidate_settings=candidate["settings"], settings=settings,
            tokenizer_config=TOKENIZER_CONFIG,
        )
