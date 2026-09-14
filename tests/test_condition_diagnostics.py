"""Synthetic CPU contract tests for validation condition diagnostics."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from SpecEmbedding.utils.condition_diagnostics import (
    PROTOCOL,
    _condition_row,
    _pair_contrast,
    analyze_condition_artifacts,
    load_validation_metadata,
    sha256_file,
    write_condition_diagnostic,
)
from SpecEmbedding.utils.retrieval_validation import retrieval_metrics


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_metadata(path: Path, *, identities: list[str], include_test: bool = False) -> None:
    fields = [
        "split", "raw_query_index", "identifier", "identity_2d", "adduct", "instrument",
        "collision_energy_available", "collision_energy",
    ]
    rows = []
    for index, identity in enumerate(identities):
        rows.append({
            "split": "val", "raw_query_index": str(index), "identifier": f"q{index}",
            "identity_2d": identity, "adduct": "[M+H]+" if index % 2 == 0 else "[M+Na]+",
            "instrument": "Orbitrap" if index < 3 else "QTOF",
            "collision_energy_available": "True" if index in {0, 2, 3} else "False",
            "collision_energy": "30" if index in {0, 2, 3} else "",
        })
    rows.insert(0, {field: ("test" if field == "split" else "test-row" if field == "identifier" else "")
                    for field in fields}) if include_test else None
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _write_index(path: Path, identities: list[str], *, candidates: np.ndarray | None = None,
                 positives: np.ndarray | None = None, source_count: int | None = None) -> None:
    count = len(identities)
    if candidates is None:
        candidates = np.asarray([[0, 1, 2] if identity == "A" else [3, 4, 5]
                                 for identity in identities], dtype=np.int64)
    if positives is None:
        positives = np.asarray([[True, False, False] for _ in identities], dtype=np.bool_)
    payload = {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "split": "val",
        "source_query_count": count if source_count is None else source_count,
        "excluded_query_indices": [],
        "raw_query_indices": list(range(count)),
        "target_identity_2d": identities,
        "candidate_indices": torch.as_tensor(candidates, dtype=torch.long),
        "positive_mask": torch.as_tensor(positives, dtype=torch.bool),
    }
    with path.open("wb") as handle:
        torch.save(payload, handle)


def _write_scores(path: Path, ranks: list[int], index_path: Path) -> None:
    index = torch.load(index_path, map_location="cpu", weights_only=False)
    candidates = index["candidate_indices"]
    positives = index["positive_mask"]
    valid = candidates >= 0
    scores = torch.full(candidates.shape, -10.0, dtype=torch.float32)
    for row, rank in enumerate(ranks):
        order = list(range(int(valid[row].sum())))
        positive_position = int(torch.nonzero(positives[row], as_tuple=False)[0])
        order.remove(positive_position)
        order.insert(rank - 1, positive_position)
        for score, column in enumerate(order[::-1]):
            scores[row, column] = float(score)
    _, computed = retrieval_metrics(scores, positives, valid)
    with path.open("wb") as handle:
        torch.save({
            "metrics": {}, "ranks": computed, "scores": scores,
            "raw_query_indices": list(range(len(ranks))), "protocol": PROTOCOL,
        }, handle)


def _fixture(tmp_path: Path):
    identities = ["A", "A", "A", "B", "B"]
    metadata = tmp_path / "metadata.tsv"
    _write_metadata(metadata, identities=identities, include_test=True)
    a13_index = tmp_path / "a13_index.pt"
    fresh_index = tmp_path / "fresh_index.pt"
    a12_index = tmp_path / "a12_index.pt"
    _write_index(a13_index, identities)
    _write_index(fresh_index, identities)
    _write_index(a12_index, identities)
    a13_score = tmp_path / "a13_score.pt"
    fresh_score = tmp_path / "fresh_score.pt"
    a12_score = tmp_path / "a12_score.pt"
    _write_scores(a13_score, [1, 2, 3, 1, 2], a13_index)
    _write_scores(fresh_score, [2, 1, 3, 2, 1], fresh_index)
    _write_scores(a12_score, [1, 3, 2, 1, 3], a12_index)
    return {
        "metadata_tsv": metadata, "a13_index": a13_index, "fresh_a04_index": fresh_index,
        "a12_index": a12_index, "a13_score": a13_score, "fresh_a04_score": fresh_score,
        "a12_score": a12_score,
    }


def _analyze(paths: dict[str, Path]):
    return analyze_condition_artifacts(
        **paths, fixture=True, expected_source_query_count=5, expected_validation_queries=5, exclusions=()
    )


def test_full_metrics_groups_and_test_rows_are_validation_only(tmp_path):
    paths = _fixture(tmp_path)
    report = _analyze(paths)
    assert report["test_evaluated"] is False
    assert report["source_split_policy"]["test_rows_skipped"] == 1
    assert report["validation"]["queries"] == 5
    assert report["models"]["a13"]["metrics"]["top1"] == pytest.approx(0.4)
    assert report["models"]["a13"]["metrics"]["top5"] == pytest.approx(1.0)
    groups = report["models"]["a13"]["groups"]
    assert len(groups["ce_adduct"]) == 6
    assert sum(item["queries"] for item in groups["ce_adduct"]) == 5
    assert any(item["queries"] == 0 for item in groups["ce_adduct"])
    assert sum(item["queries"] for item in groups["instrument"]) == 5
    assert len(report["per_query_rows"]) == 5
    assert all("a13_gain_top1" in row and "a13_loss_top1" in row for row in report["per_query_rows"])


def test_a13_fresh_parent_requires_exact_candidates_labels_and_masks(tmp_path):
    paths = _fixture(tmp_path)
    payload = torch.load(paths["fresh_a04_index"], map_location="cpu", weights_only=False)
    payload["positive_mask"][0, 1] = True
    with paths["fresh_a04_index"].open("wb") as handle:
        torch.save(payload, handle)
    with pytest.raises(ValueError, match="positive_mask"):
        _analyze(paths)


def test_different_candidate_aliases_do_not_merge_matched_clusters(tmp_path):
    paths = _fixture(tmp_path)
    payload = torch.load(paths["a12_index"], map_location="cpu", weights_only=False)
    payload["candidate_indices"][1] = torch.tensor([0, 2, 1])
    with paths["a12_index"].open("wb") as handle:
        torch.save(payload, handle)
    report = _analyze(paths)
    coverage = report["models"]["a12_epoch022"]["matched"]["coverage"]
    assert coverage["repeated_candidate_identity_clusters"] == 2
    assert coverage["repeated_queries"] == 4


def test_positive_mask_differences_split_identity_clusters(tmp_path):
    paths = _fixture(tmp_path)
    payload = torch.load(paths["a12_index"], map_location="cpu", weights_only=False)
    payload["positive_mask"][1] = torch.tensor([False, True, False])
    with paths["a12_index"].open("wb") as handle:
        torch.save(payload, handle)
    score_payload = torch.load(paths["a12_score"], map_location="cpu", weights_only=False)
    valid = payload["candidate_indices"] >= 0
    _, score_payload["ranks"] = retrieval_metrics(score_payload["scores"], payload["positive_mask"], valid)
    with paths["a12_score"].open("wb") as handle:
        torch.save(score_payload, handle)
    report = _analyze(paths)
    coverage = report["models"]["a12_epoch022"]["matched"]["coverage"]
    assert coverage["repeated_candidate_identity_clusters"] == 2
    assert coverage["repeated_queries"] == 4


def test_identity_equal_metrics_are_not_query_weighted(tmp_path):
    paths = _fixture(tmp_path)
    text = paths["metadata_tsv"].read_text(encoding="utf-8")
    text = text.replace("val\t3\tq3\tB\t[M+Na]+\tQTOF\tTrue",
                        "val\t3\tq3\tB\t[M+H]+\tQTOF\tTrue")
    paths["metadata_tsv"].write_text(text, encoding="utf-8")
    report = _analyze(paths)
    known = next(group for group in report["models"]["a13"]["groups"]["ce_adduct"]
                 if group["conditions"] == {"ce_group": "known", "adduct_group": "H"})
    # Known H rows are A0/A2 and B3.  Identity balancing gives (0.5 + 1) / 2,
    # rather than weighting the repeated A identity three-to-one by queries.
    assert known["identity_equal_metrics"]["top1"] == pytest.approx(0.75)


def test_missing_ce_is_retained_and_empty_or_small_contrasts_are_descriptive(tmp_path):
    paths = _fixture(tmp_path)
    # Give identity A two measurements with the same fixed adduct/instrument
    # so the CE known/missing contrast has one exact candidate-set cluster.
    text = paths["metadata_tsv"].read_text(encoding="utf-8")
    text = text.replace("val\t1\tq1\tA\t[M+Na]+\tOrbitrap\tFalse",
                        "val\t1\tq1\tA\t[M+H]+\tOrbitrap\tFalse")
    paths["metadata_tsv"].write_text(text, encoding="utf-8")
    report = _analyze(paths)
    contrast = next(item for item in report["models"]["a13"]["matched"]["contrasts"]
                    if item["name"] == "ce_known_vs_missing")
    assert contrast["status"] == "matched"
    assert contrast["descriptive_insufficient"] is True
    assert contrast["descriptive_limit"] == (
        "fewer than 20 identities or 100 queries in the matched union"
    )
    assert contrast["a_queries"] > 0 and contrast["b_queries"] > 0
    empty = next(item for item in report["models"]["a13"]["matched"]["contrasts"]
                 if item["name"] == "orbitrap_vs_qtof")
    assert empty["status"] in {"matched", "no_overlap"}


def test_a12_is_independently_bound_and_not_cross_parented(tmp_path):
    paths = _fixture(tmp_path)
    payload = torch.load(paths["a12_index"], map_location="cpu", weights_only=False)
    payload["candidate_indices"][0] = torch.tensor([2, 1, 0])
    with paths["a12_index"].open("wb") as handle:
        torch.save(payload, handle)
    report = _analyze(paths)
    assert report["bindings"]["a12_independent_index_binding"] is True
    assert report["models"]["a12_epoch022"]["matched"]


def test_bad_sha_query_order_missing_input_and_test_artifact_are_rejected(tmp_path):
    paths = _fixture(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        analyze_condition_artifacts(
            **paths, fixture=True, expected_shas={"a13_score": "0" * 64}, expected_source_query_count=5,
            expected_validation_queries=5, exclusions=()
        )
    missing = dict(paths)
    missing["a12_score"] = tmp_path / "missing.pt"
    with pytest.raises(ValueError, match="missing"):
        _analyze(missing)
    test_score = tmp_path / "test_scores.pt"
    test_score.write_bytes(paths["a13_score"].read_bytes())
    test_paths = dict(paths)
    test_paths["a13_score"] = test_score
    with pytest.raises(ValueError, match="Test artifact"):
        _analyze(test_paths)
    bad_metadata = tmp_path / "bad.tsv"
    bad_metadata.write_text(
        "split\traw_query_index\tidentifier\tidentity_2d\tcollision_energy_available\n"
        "val\t0\tq0\tA\tFalse\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="neither the full val source"):
        load_validation_metadata(bad_metadata, expected_source_query_count=2,
                                 expected_validation_queries=2, exclusions=())


def test_output_directory_is_exclusive_and_manifest_hashes_outputs(tmp_path):
    paths = _fixture(tmp_path)
    report = _analyze(paths)
    output = tmp_path / "output"
    written = write_condition_diagnostic(report, output, command=["synthetic"])
    assert Path(written["manifest"]).is_file()
    manifest = json.loads(Path(written["manifest"]).read_text(encoding="utf-8"))
    assert manifest["outputs"]["summary.json"]["sha256"] == sha256_file(written["summary"])
    assert manifest["identity_audit"]["annotation_mismatches"] == 0
    with pytest.raises(FileExistsError):
        write_condition_diagnostic(report, output)


def test_descriptive_threshold_uses_matched_union_not_each_side():
    identities = tuple(f"I{i // 2}" for i in range(100))
    index = {
        "raw_query_indices": np.arange(100, dtype=np.int64),
        "identities": identities,
        "candidate_indices": np.asarray([[i // 2] for i in range(100)], dtype=np.int64),
        "valid_mask": np.ones((100, 1), dtype=np.bool_),
        "positive_mask": np.ones((100, 1), dtype=np.bool_),
    }
    rows = [
        {"ce_group": "known" if i % 2 == 0 else "missing",
         "adduct_group": "H", "instrument_group": "Orbitrap"}
        for i in range(100)
    ]
    result = _pair_contrast(index, rows, np.ones(100, dtype=np.int64),
                            name="ce_known_vs_missing", a_label="known", b_label="missing",
                            fixed_fields=("adduct_group", "instrument_group"),
                            varying_field="ce_group", effect_a13=None)
    assert result["a_queries"] == result["b_queries"] == 50
    assert result["matched_union_denominator_coverage"] == pytest.approx(1.0)
    assert result["descriptive_insufficient"] is False
    assert result["descriptive_limit"] is None


def test_library_requires_all_seven_sha_bindings_unless_fixture_is_explicit(tmp_path):
    paths = _fixture(tmp_path)
    with pytest.raises(ValueError, match="Seven expected input SHA-256 bindings"):
        analyze_condition_artifacts(**paths, expected_source_query_count=5,
                                    expected_validation_queries=5, exclusions=())


def test_official_tsv_without_raw_query_index_uses_val_order_before_exclusions(tmp_path):
    path = tmp_path / "MassSpecGym1.5.tsv"
    fields = ["identifier", "smiles", "inchikey", "adduct", "instrument_type",
              "collision_energy", "fold"]
    rows = [
        {"identifier": "tr", "smiles": "CC", "inchikey": "TR", "adduct": "[M+H]+",
         "instrument_type": "Orbitrap", "collision_energy": "20", "fold": "train"},
        {"identifier": "v0", "smiles": "CC", "inchikey": "A", "adduct": "[M+H]+",
         "instrument_type": "Orbitrap", "collision_energy": "20", "fold": "val"},
        {"identifier": "v1", "smiles": "CC", "inchikey": "B", "adduct": "[M+H]+",
         "instrument_type": "Orbitrap", "collision_energy": "", "fold": "val"},
        {"identifier": "v2", "smiles": "CC", "inchikey": "C", "adduct": "[M+Na]+",
         "instrument_type": "QTOF", "collision_energy": "30", "fold": "val"},
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    result = load_validation_metadata(path, expected_source_query_count=3,
                                      expected_validation_queries=2, exclusions=(1,))
    assert [row["raw_query_index"] for row in result["rows"]] == [0, 2]
    assert result["train_rows_read"] == 1
    assert result["raw_query_index_source"] == "official_val_order"

    with pytest.raises(ValueError, match="19429 source"):
        load_validation_metadata(path, expected_source_query_count=4,
                                 expected_validation_queries=2, exclusions=(1,))


def test_adduct_groups_are_exact_and_missing_or_unsupported_are_other():
    base = {"identifier": "q", "identity_2d": "A", "collision_energy_available": "False"}
    assert _condition_row({**base, "adduct": "[M+H]+"}, 0)["adduct_group"] == "H"
    assert _condition_row({**base, "adduct": "[M+Na]+"}, 0)["adduct_group"] == "Na"
    assert _condition_row({**base, "adduct": "[M+H-H2O]+"}, 0)["adduct_group"] == "other"
    assert _condition_row({**base, "adduct": "nan"}, 0)["adduct_group"] == "other"
    assert _condition_row({**base, "adduct": "[M+K]+"}, 0)["adduct_group"] == "other"


def test_collision_energy_requires_finite_numeric_value_and_consistent_flag():
    base = {"identifier": "q", "identity_2d": "A", "adduct": "[M+H]+"}
    with pytest.raises(ValueError, match="numeric finite"):
        _condition_row({**base, "collision_energy": "abc"}, 0)
    with pytest.raises(ValueError, match="finite"):
        _condition_row({**base, "collision_energy": "inf"}, 0)
    with pytest.raises(ValueError, match="disagrees"):
        _condition_row({**base, "collision_energy": "nan", "collision_energy_available": "True"}, 0)
    with pytest.raises(ValueError, match="disagrees"):
        _condition_row({**base, "collision_energy": "30", "collision_energy_available": "False"}, 0)


def test_d14_flag_only_ce_is_accepted_but_missing_both_is_rejected():
    base = {"identifier": "q", "identity_2d": "A", "adduct": "[M+H]+"}
    assert _condition_row({**base, "collision_energy_available": "True"}, 0)["ce_group"] == "known"
    assert _condition_row({**base, "collision_energy_available": "False"}, 0)["ce_group"] == "missing"
    with pytest.raises(ValueError, match="neither collision_energy"):
        _condition_row(base, 0)


def test_metadata_identity_is_required_or_derived_from_smiles():
    base = {"identifier": "q", "adduct": "[M+H]+", "collision_energy": "30"}
    with pytest.raises(ValueError, match="2D identity"):
        _condition_row(base, 0)
    derived = _condition_row({**base, "smiles": "CC"}, 0)
    assert len(derived["metadata_identity_2d"]) == 14


def test_smiles_graph_identity_precedes_inconsistent_annotation():
    base = {"identifier": "q", "adduct": "[M+H]+", "collision_energy": "30", "smiles": "CC"}
    row = _condition_row({**base, "inchikey": "ANNOTATED"}, 0)
    assert row["identity_source"] == "smiles_graph"
    assert row["annotated_identity_2d"] == "ANNOTATED"
    assert row["identity_annotation_match"] is False
    assert row["metadata_identity_2d"] != row["annotated_identity_2d"]


def test_validation_metadata_reports_all_effective_identity_annotation_mismatches(tmp_path):
    path = tmp_path / "metadata.tsv"
    fields = ["identifier", "smiles", "inchikey", "adduct", "instrument_type",
              "collision_energy", "fold"]
    rows = [
        {"identifier": "v0", "smiles": "CC", "inchikey": "BAD0", "adduct": "[M+H]+",
         "instrument_type": "Orbitrap", "collision_energy": "20", "fold": "val"},
        {"identifier": "v1", "smiles": "CCC", "inchikey": "BAD1", "adduct": "[M+Na]+",
         "instrument_type": "QTOF", "collision_energy": "", "fold": "val"},
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    result = load_validation_metadata(path, expected_source_query_count=2,
                                      expected_validation_queries=2, exclusions=())
    audit = result["identity_audit"]
    assert audit["effective_validation_rows"] == 2
    assert audit["rows_with_smiles_graph_identity"] == 2
    assert audit["annotation_compared_rows"] == 2
    assert audit["annotation_mismatches"] == 2
    assert [row["raw_query_index"] for row in audit["mismatch_records"]] == [0, 1]
