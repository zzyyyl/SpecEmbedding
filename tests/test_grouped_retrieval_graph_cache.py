import builtins
import hashlib
import json

import pytest

from SpecEmbedding.utils import grouped_retrieval_graph_cache as preparation


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_inputs(tmp_path, monkeypatch):
    import torch

    from SpecEmbedding.utils import grouped_retrieval_inputs as input_api
    from SpecEmbedding.utils import grouped_retrieval_io as input_io
    from SpecEmbedding.utils import massspecgym_v15

    monkeypatch.setattr(preparation, "OFFICIAL_TEST_QUERY_COUNT", 2)
    monkeypatch.setitem(input_io.OFFICIAL_COUNTS, "test", 2)

    inputs_dir = tmp_path / "prepared-test-inputs"
    source_dir = tmp_path / "source"
    inputs_dir.mkdir()
    source_dir.mkdir()
    manifest_path = tmp_path / "query_manifest.json"
    queries = [{"query_id": "synthetic-q0"}, {"query_id": "synthetic-q1"}]
    manifest = {
        "split_counts": dict(input_io.OFFICIAL_COUNTS),
        "queries": queries,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    input_files = {}
    for name, content in (
        ("dataset_manifest.json", b'{"dataset":"synthetic"}\n'),
        ("test.pkl", b"synthetic-test-index-source"),
        ("candidates_mass.pkl", b"synthetic-natural-candidates"),
        ("invalid_graph_mass.jsonl", b""),
    ):
        path = source_dir / name
        path.write_bytes(content)
        input_files[str(path)] = _sha256(path)

    index_path = inputs_dir / "index.pt"
    index_path.write_bytes(b"synthetic-serialized-index")
    construction = input_api.construction_provenance()
    dataset_sha256 = input_files[str(source_dir / "dataset_manifest.json")]
    manifest_sha256 = _sha256(manifest_path)
    index_sha256 = _sha256(index_path)

    index = {
        "split": "test",
        "candidate_type": "mass",
        "protocol": input_api.PROTOCOL,
        "identity_policy": massspecgym_v15.IDENTITY_POLICY,
        "graph_policy": "rdkit_sanitized",
        "raw_query_indices": [0, 1],
        "excluded_query_indices": [],
        "source_query_count": 2,
        "query_manifest_sha256": manifest_sha256,
        "dataset_manifest_sha256": dataset_sha256,
        "construction": construction,
        "sequences": [{"synthetic": 0}, {"synthetic": 1}],
        "query_metadata": [
            {"query_id": "synthetic-q0", "candidate_count": 2, "eligible_candidate_count": 2},
            {"query_id": "synthetic-q1", "candidate_count": 2, "eligible_candidate_count": 2},
        ],
        "mol_smiles": ["CCO", "CC"],
        "mol_identity_2d": ["synthetic-identity-0", "synthetic-identity-1"],
        "candidate_indices": torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        "source_positions": torch.tensor([[0, 1], [0, 1]], dtype=torch.int64),
        "positive_mask": torch.tensor([[True, False], [False, True]], dtype=torch.bool),
    }
    receipt = {
        "state": "complete_test_index_no_model_predictions",
        "split": "test",
        "candidate_type": "mass",
        "queries": 2,
        "molecules": 2,
        "protocol": input_api.PROTOCOL,
        "index_sha256": index_sha256,
        "query_manifest_sha256": manifest_sha256,
        "input_sha256": input_files,
        "construction": construction,
        "source_candidates": 4,
        "eligible_candidates": 4,
        "excluded_test_queries": [],
        "forcing": False,
        "limit": 0,
        "test_used_for_selection": False,
    }
    (inputs_dir / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(input_api, "load_test_inputs", lambda *_args: (index, manifest, receipt))
    return {
        "input_api": input_api,
        "input_io": input_io,
        "index": index,
        "manifest": manifest,
        "receipt": receipt,
        "inputs_dir": inputs_dir,
        "manifest_path": manifest_path,
        "source_dir": source_dir,
        "output": tmp_path / "graph-cache",
    }


def _run(context):
    return preparation.prepare_grouped_retrieval_graph_cache(
        inputs_dir=context["inputs_dir"],
        query_manifest=context["manifest_path"],
        output_dir=context["output"],
        candidate_type="mass",
        chunk_size=2,
        max_seconds=30,
    )


def test_guard_is_required_before_input_loader_or_project_import(monkeypatch, tmp_path):
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    monkeypatch.delenv("SPECEMBED_MEMORY_BUDGET_PROTOCOL", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    imported = []
    original_import = builtins.__import__

    def watch_import(name, *args, **kwargs):
        if name.startswith("SpecEmbedding.utils.grouped_retrieval_inputs"):
            imported.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", watch_import)
    with pytest.raises(preparation.GraphCachePreparationError, match="run_with_memory_budget.py"):
        preparation.prepare_grouped_retrieval_graph_cache(
            inputs_dir=inputs_dir,
            query_manifest=manifest_path,
            output_dir=tmp_path / "output",
            candidate_type="mass",
            chunk_size=2,
            max_seconds=30,
        )
    assert imported == []
    assert not (tmp_path / "output").exists()


def test_existing_output_is_refused_before_guard(monkeypatch, tmp_path):
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    output = tmp_path / "existing"
    output.mkdir()
    monkeypatch.setattr(preparation, "_verify_guarded_main", lambda: pytest.fail("guard should not run"))
    with pytest.raises(FileExistsError, match="Refusing existing"):
        preparation.prepare_grouped_retrieval_graph_cache(
            inputs_dir=inputs_dir,
            query_manifest=manifest_path,
            output_dir=output,
            candidate_type="mass",
            chunk_size=2,
            max_seconds=30,
        )


def test_production_cli_refuses_a_non_data1_output(tmp_path):
    import prepare_grouped_retrieval_graph_cache as entry

    with pytest.raises(preparation.GraphCachePreparationError, match="below /data1"):
        entry._production_output_path(tmp_path / "external-output")


@pytest.mark.parametrize(
    "change, message",
    [
        ("wrong_split", "natural 2D test protocol"),
        ("wrong_candidate", "natural 2D test protocol"),
        ("forcing", "no-forcing full-test protocol"),
        ("limited", "no-forcing full-test protocol"),
        ("selected", "no-forcing full-test protocol"),
        ("truncated_pool", "truncated or reordered"),
        ("identity", "natural 2D test protocol"),
    ],
)
def test_protocol_mismatches_fail_before_graph_build(monkeypatch, tmp_path, change, message):
    context = _synthetic_inputs(tmp_path, monkeypatch)
    from SpecEmbedding.utils import molecule_graph_cache as cache_api

    monkeypatch.setattr(
        preparation,
        "_verify_guarded_main",
        lambda: {
            "verified": True,
            "max_owned_children": 0,
            "identity": {"pid": 123, "starttime": 456, "sid": 123},
            "rlimit_as_bytes": [1024, 1024],
            "rlimit_data_bytes": [512, 512],
            "pdeathsig": "SIGKILL",
        },
    )
    calls = []
    monkeypatch.setattr(cache_api, "build_graph_cache", lambda *args, **kwargs: calls.append("build"))
    if change == "wrong_split":
        context["index"]["split"] = "val"
    elif change == "wrong_candidate":
        context["index"]["candidate_type"] = "formula"
    elif change == "forcing":
        context["receipt"]["forcing"] = True
    elif change == "limited":
        context["receipt"]["limit"] = 10
    elif change == "selected":
        context["receipt"]["test_used_for_selection"] = True
    elif change == "identity":
        context["index"]["identity_policy"] = "canonical-smiles-only"
    elif change == "truncated_pool":
        context["index"]["query_metadata"][0]["eligible_candidate_count"] = 1

    with pytest.raises(preparation.GraphCachePreparationError, match=message):
        _run(context)
    assert calls == []
    assert not context["output"].exists()


def test_single_process_build_retains_zero_candidate_query_and_loads_cache(monkeypatch, tmp_path):
    context = _synthetic_inputs(tmp_path, monkeypatch)
    context["index"]["query_metadata"][0].update(
        candidate_count=0,
        eligible_candidate_count=0,
    )
    context["index"]["candidate_indices"][0].fill_(-1)
    context["index"]["source_positions"][0].fill_(-1)
    context["index"]["positive_mask"][0].fill_(False)
    context["receipt"]["source_candidates"] = 2
    context["receipt"]["eligible_candidates"] = 2
    monkeypatch.setattr(
        preparation,
        "_verify_guarded_main",
        lambda: {
            "verified": True,
            "max_owned_children": 0,
            "identity": {"pid": 123, "starttime": 456, "sid": 123},
            "rlimit_as_bytes": [1024, 1024],
            "rlimit_data_bytes": [512, 512],
            "pdeathsig": "SIGKILL",
        },
    )

    from SpecEmbedding.utils import molecule_graph_cache as cache_api

    monkeypatch.setattr(
        cache_api.multiprocessing,
        "get_context",
        lambda *_args, **_kwargs: pytest.fail("workers=1 must not create a process pool"),
    )
    receipt = _run(context)
    saved = json.loads((context["output"] / "preparation.json").read_text(encoding="utf-8"))
    graph_inputs = json.loads((context["output"] / "inputs.json").read_text(encoding="utf-8"))

    assert receipt["state"] == "complete_test_graph_cache_preparation"
    assert receipt["query_count"] == 2
    assert context["index"]["raw_query_indices"] == [0, 1]
    assert [row["query_id"] for row in context["index"]["query_metadata"]] == [
        "synthetic-q0",
        "synthetic-q1",
    ]
    assert context["index"]["query_metadata"][0]["candidate_count"] == 0
    assert context["index"]["query_metadata"][0]["eligible_candidate_count"] == 0
    assert context["index"]["candidate_indices"][0].tolist() == [-1, -1]
    assert context["index"]["source_positions"][0].tolist() == [-1, -1]
    assert not context["index"]["positive_mask"][0].any().item()
    assert context["receipt"]["source_candidates"] == 2
    assert context["receipt"]["eligible_candidates"] == 2
    assert receipt["molecule_count"] == 2
    assert receipt["workers"] == graph_inputs["workers"] == 1
    assert graph_inputs["chunk_size"] == 2
    assert receipt["forcing"] is False and receipt["limit"] == 0
    assert receipt["model_loaded"] is False and receipt["scores_or_predictions_created"] is False
    assert receipt["inputs"]["construction_sha256"] == _sha256_json(context["receipt"]["construction"])
    assert receipt["graph_cache"]["provenance"]["molecule_order_sha256"]
    assert receipt["graph_cache"]["audited_molecules"] == 2
    assert receipt["graph_cache"]["manifest_sha256"] == saved["graph_cache"]["manifest_sha256"]
    assert len(receipt["graph_cache"]["source_bindings_sha256"]) >= 7
    assert (context["output"] / "audit.json").is_file()

    # The public loader reopens only the verified cache and returns the same order.
    store, loaded = cache_api.load_graph_cache(
        context["index"]["mol_smiles"],
        context["output"],
        receipt["graph_cache"]["provenance"],
    )
    assert len(store) == 2
    assert loaded["manifest_sha256"] == receipt["graph_cache"]["manifest_sha256"]


def test_zero_eligible_candidates_with_source_entries_are_valid(monkeypatch, tmp_path):
    context = _synthetic_inputs(tmp_path, monkeypatch)
    context["index"]["query_metadata"][0]["eligible_candidate_count"] = 0
    context["index"]["candidate_indices"][0].fill_(-1)
    context["index"]["source_positions"][0].fill_(-1)
    context["index"]["positive_mask"][0].fill_(False)
    context["receipt"]["eligible_candidates"] = 2

    from SpecEmbedding.utils import massspecgym_v15

    query_count, _, _ = preparation._validate_full_test_index(
        context["index"],
        context["manifest"],
        context["receipt"],
        "mass",
        context["input_api"],
        context["input_io"],
        massspecgym_v15,
    )

    assert query_count == 2
    assert context["index"]["raw_query_indices"] == [0, 1]
    assert [row["query_id"] for row in context["index"]["query_metadata"]] == [
        "synthetic-q0",
        "synthetic-q1",
    ]
    assert context["index"]["query_metadata"][0]["candidate_count"] == 2
    assert context["index"]["query_metadata"][0]["eligible_candidate_count"] == 0
    assert context["receipt"]["source_candidates"] == 4
    assert context["receipt"]["eligible_candidates"] == 2
    assert context["receipt"]["forcing"] is False and context["receipt"]["limit"] == 0


def test_wall_clock_bound_rejects_zero_before_guard(monkeypatch, tmp_path):
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(preparation, "_verify_guarded_main", lambda: pytest.fail("guard should not run"))
    with pytest.raises(preparation.GraphCachePreparationError, match="max_seconds"):
        preparation.prepare_grouped_retrieval_graph_cache(
            inputs_dir=inputs_dir,
            query_manifest=manifest_path,
            output_dir=tmp_path / "output",
            candidate_type="mass",
            chunk_size=2,
            max_seconds=0,
        )


def _sha256_json(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
