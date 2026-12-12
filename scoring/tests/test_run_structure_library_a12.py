"""Synthetic checks for the A12 structure-library CLI wiring."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analysis import run_structure_library_a12 as runner
from SpecEmbedding.utils.structure_library_candidate_context import iter_candidate_context
from SpecEmbedding.utils.structure_library_rank_analysis import (
    ArmQueryObservation,
    ArmRankingObservation,
    CandidateCoverageRecord,
    PairedQueryObservation,
)
from SpecEmbedding.utils.structure_library_rank_receipts import (
    RankReceiptError,
    read_paired_rank_receipts,
)
from SpecEmbedding.utils.structure_library_rank_report import build_structure_library_rank_report
from SpecEmbedding.utils.structure_library_vector_bank import (
    EMBEDDING_DIM,
    MANIFEST_BUDGET_BYTES,
    StructureLibraryVectorBank,
)

CHECKPOINT_SHA = runner.A12_CHECKPOINT_SHA256
COVERAGE_SHA = "1" * 64
RAW_SHA = runner.EXPECTED_RAW_VALIDATION_SHA256
VECTOR_SHA = "2" * 64
TARGET = "TTTTTTTTTTTTTT"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _single_query_observation() -> PairedQueryObservation:
    arms = {}
    for name in ("official", "library"):
        coverage = CandidateCoverageRecord("query-synthetic", TARGET, 1, True)
        ranking = ArmRankingObservation("query-synthetic", 1, True, 1, 1, (TARGET,), (TARGET,))
        arms[name] = ArmQueryObservation(coverage=coverage, ranking=ranking)
    return PairedQueryObservation(query_id="query-synthetic", arms=arms)


class RunStructureLibraryA12Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="a12-cli-test-")
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _config(self, *, command: str = "build-bank") -> dict[str, object]:
        input_dir = self.root / "inputs"
        checkpoint_dir = input_dir / "alignment42_topk256"
        coverage_dir = input_dir / "coverage"
        storage = self.root / "storage"
        bank = storage / "vector_bank"
        for directory in (checkpoint_dir, coverage_dir, storage, bank):
            directory.mkdir(parents=True, exist_ok=True)
        files = {
            "raw_validation_tsv": input_dir / "MassSpecGym1.5.tsv",
            "official_candidate_json": input_dir / "official.json",
            "structure_library_tsv": input_dir / "pubchem.tsv",
            "checkpoint": checkpoint_dir / "best_model_stage2.pth",
            "selection": checkpoint_dir / "alignment_selection.json",
            "runtime_params": input_dir / "runtime_params.yaml",
        }
        for path in files.values():
            path.write_bytes(b"synthetic placeholder\n")
        paths: dict[str, str] = {
            "coverage_run_dir": str(coverage_dir),
            **{key: str(value) for key, value in files.items()},
            "storage_root": str(storage),
            "vector_bank_dir": str(bank),
        }
        fingerprints: dict[str, str] = {
            "coverage_summary_sha256": COVERAGE_SHA,
            "raw_validation_tsv_sha256": runner.EXPECTED_RAW_VALIDATION_SHA256,
            "official_candidate_json_sha256": runner.EXPECTED_OFFICIAL_CANDIDATE_SHA256,
            "structure_library_tsv_sha256": runner.EXPECTED_STRUCTURE_LIBRARY_SHA256,
            "structure_library_index_sha256": "3" * 64,
            "checkpoint_sha256": runner.A12_CHECKPOINT_SHA256,
            "selection_sha256": runner.A12_SELECTION_SHA256,
            "runtime_params_sha256": runner.EXPECTED_RUNTIME_PARAMS_SHA256,
            "encoder_spec_sha256": runner.EXPECTED_ENCODER_SPEC_SHA256,
        }
        if command in {"replay", "verify"}:
            if command == "replay":
                spool = storage / "spool"
                spool.mkdir()
                paths["spool_directory"] = str(spool)
            paths["rank_receipt"] = str(storage / "ranks.jsonl")
            paths["rank_metadata"] = str(storage / "ranks.json")
            fingerprints["vector_bank_manifest_sha256"] = VECTOR_SHA
            if command == "verify":
                Path(paths["rank_receipt"]).write_bytes(b"receipt")
                Path(paths["rank_metadata"]).write_bytes(b"metadata")
        disk_budget = runner.EXPECTED_LIBRARY_ROWS * (EMBEDDING_DIM * 4 + 8) + MANIFEST_BUDGET_BYTES
        return {
            "schema_version": 1,
            "paths": paths,
            "fingerprints": fingerprints,
            "protocol": {
                "expected_total_source_rows": runner.EXPECTED_TOTAL_SOURCE_ROWS,
                "raw_validation_rows": runner.EXPECTED_RAW_VALIDATION_ROWS,
                "retained_validation_rows": runner.EXPECTED_RETAINED_VALIDATION_ROWS,
                "excluded_validation_indices": list(runner.EXPECTED_EXCLUSIONS),
                "shortlist_k": runner.EXPECTED_SHORTLIST_K,
                "selected_cutoff": runner.EXPECTED_SELECTED_CUTOFF,
                "ppm": runner.EXPECTED_PPM,
                "vector_bank_row_count": runner.EXPECTED_LIBRARY_ROWS,
            },
            "limits": {
                "sqlite_cache_mib": 64,
                "max_spectra_per_batch": 1,
                "max_raw_peaks_per_spectrum": 512,
                "max_graphs_per_batch": 8,
                "max_nodes_per_graph": 128,
                "max_nodes_per_batch": 1024,
                "max_edges_per_batch": 4096,
                "max_smiles_chars": 65536,
                "max_reference_pairs": 1,
                "vector_chunk_rows": 4,
                "vector_max_read_rows": 8,
                "replay_chunk_size": 8,
                "max_line_bytes": 1048576,
                "max_columns": 128,
                "max_identifier_chars": 1024,
                "max_adduct_chars": 256,
            },
            "budgets": {
                "max_vector_bank_disk_bytes": disk_budget,
                "max_replay_spool_bytes": 8 * 1024 * 1024,
            },
        }

    def test_config_fixes_a12_protocol_and_explicit_input_fingerprints(self) -> None:
        config = runner._validate_config(self._config(), command="build-bank")
        self.assertEqual(config["protocol"]["shortlist_k"], 256)
        self.assertEqual(config["protocol"]["retained_validation_rows"], 19_423)
        wrong_k = self._config()
        wrong_k["protocol"]["shortlist_k"] = 40
        with self.assertRaisesRegex(runner.A12RunnerError, "shortlist_k"):
            runner._validate_config(wrong_k, command="build-bank")
        wrong_fingerprint = self._config()
        wrong_fingerprint["fingerprints"]["raw_validation_tsv_sha256"] = "f" * 64
        with self.assertRaisesRegex(runner.A12RunnerError, "fixed L02/A12"):
            runner._validate_config(wrong_fingerprint, command="build-bank")

    def test_formal_device_requires_an_indexed_cuda_device(self) -> None:
        self.assertEqual(runner._require_formal_device("cuda:0"), "cuda:0")
        with self.assertRaisesRegex(runner.A12RunnerError, "cuda:N"):
            runner._require_formal_device("cuda")
        with self.assertRaisesRegex(runner.A12RunnerError, "cuda:N"):
            runner._require_formal_device("cpu")

    def test_complete_query_axis_checks_order_exclusions_and_digest(self) -> None:
        query_file = self.root / "query_coverage.tsv"
        query_file.write_text("validation_index\tquery_id\n0\tq-0\n2\tq-2\n", encoding="utf-8")
        axis = runner.read_ordered_query_axis(
            query_file,
            expected_sha256=_sha(query_file),
            expected_size_bytes=query_file.stat().st_size,
            raw_validation_rows=3,
            retained_validation_rows=2,
            excluded_validation_indices=(1,),
        )
        self.assertEqual(axis, ("q-0", "q-2"))
        query_file.write_text("validation_index\tquery_id\n2\tq-2\n0\tq-0\n", encoding="utf-8")
        with self.assertRaisesRegex(runner.A12RunnerError, "axis order mismatch"):
            runner.read_ordered_query_axis(
                query_file,
                expected_sha256=_sha(query_file),
                expected_size_bytes=query_file.stat().st_size,
                raw_validation_rows=3,
                retained_validation_rows=2,
                excluded_validation_indices=(1,),
            )

    def test_v4_report_and_one_approved_recovery_row_make_full_vector_axis(self) -> None:
        report = {"candidate_source_rows": 17_618_970}
        recovery = {
            "inserted_rows": [102_301_088],
            "row_decisions": [{
                "source_row": 102_301_088,
                "disposition": "inserted_exact_mass_recovery",
                "identity_status": "ok",
                "rdkit_exact_mass_in_union": True,
                "target_link": False,
            }],
        }
        self.assertEqual(runner._validate_recovered_candidate_row_count(report, recovery), 17_618_971)
        recovery["inserted_rows"] = [102_301_088, 5]
        with self.assertRaisesRegex(runner.A12RunnerError, "only the audited source row"):
            runner._validate_recovered_candidate_row_count(report, recovery)

    def test_bank_adapter_uses_bounded_existing_vector_bank_builder(self) -> None:
        source = self.root / "source.sqlite"
        source.write_bytes(b"fixed synthetic SQLite input\n")
        bank_dir = self.root / "bank"
        bank_dir.mkdir()
        calls: list[tuple[str, ...]] = []

        class Encoder:
            def encode_molecule_chunk(self, smiles):
                ordered = tuple(smiles)
                calls.append(ordered)
                vectors = np.zeros((len(ordered), EMBEDDING_DIM), dtype=np.float32)
                for row, value in enumerate(ordered):
                    vectors[row, int(value[-1])] = 1.0
                return vectors

        rows = ((1, "M0"), (4, "M1"), (9, "M2"))
        disk_budget = len(rows) * (EMBEDDING_DIM * 4 + 8) + MANIFEST_BUDGET_BYTES
        manifest = runner.build_vector_bank_artifact(
            bank_dir, source, iter(rows), Encoder(),
            expected_row_count=len(rows),
            expected_source_sha256=_sha(source),
            expected_model_sha256=CHECKPOINT_SHA,
            expected_encoder_spec_sha256=runner.EXPECTED_ENCODER_SPEC_SHA256,
            chunk_rows=2,
            max_disk_bytes=disk_budget,
        )
        self.assertEqual(calls, [("M0", "M1"), ("M2",)])
        with StructureLibraryVectorBank(
            bank_dir,
            expected_manifest_sha256=manifest["manifest_sha256"],
            expected_source_sha256=_sha(source),
            expected_model_sha256=CHECKPOINT_SHA,
            expected_encoder_spec_sha256=runner.EXPECTED_ENCODER_SPEC_SHA256,
            expected_row_count=3,
            max_read_rows=2,
        ) as bank:
            vectors = bank.read_rows([9, 1])
        self.assertEqual(np.argmax(vectors, axis=1).tolist(), [2, 0])

    def test_cli_persists_and_independently_reads_paired_receipt(self) -> None:
        receipt = self.root / "rank.jsonl"
        metadata = self.root / "rank.json"
        observation = _single_query_observation()
        with patch.object(runner, "iter_a12_mass_replay", return_value=iter((observation,))) as replay_call:
            written = runner.persist_paired_replay(
                replay=object(),
                spectra=object(),
                encoder=object(),
                library_bank=object(),
                encoder_spec_sha256=runner.EXPECTED_ENCODER_SPEC_SHA256,
                spool_directory=str(self.root),
                max_spool_bytes=4096,
                chunk_size=1,
                shortlist_k=256,
                receipt_path=receipt,
                metadata_path=metadata,
                checkpoint_sha256=CHECKPOINT_SHA,
                coverage_summary_sha256=COVERAGE_SHA,
                raw_validation_tsv_sha256=RAW_SHA,
                vector_bank_manifest_sha256=VECTOR_SHA,
                expected_query_ids=("query-synthetic",),
                selected_cutoff=1,
            )
        replay_call.assert_called_once()
        self.assertEqual(replay_call.call_args.kwargs["shortlist_k"], 256)
        self.assertEqual(
            replay_call.call_args.kwargs["expected_encoder_spec_sha256"],
            runner.EXPECTED_ENCODER_SPEC_SHA256,
        )
        self.assertEqual(written["query_count"], 1)

        verified = runner.verify_rank_receipts(
            receipt_path=receipt,
            metadata_path=metadata,
            checkpoint_sha256=CHECKPOINT_SHA,
            coverage_summary_sha256=COVERAGE_SHA,
            raw_validation_tsv_sha256=RAW_SHA,
            vector_bank_manifest_sha256=VECTOR_SHA,
            shortlist_k=256,
            expected_query_ids=("query-synthetic",),
            selected_cutoff=1,
        )
        self.assertEqual(verified["receipt_sha256"], written["receipt_sha256"])
        self.assertEqual(verified["aggregate"]["query_count"], 1)
        public = runner._public_run_summary("verify", verified)
        self.assertNotIn("ordered_query_ids", public)
        self.assertNotIn("query_audit", public)
        with self.assertRaisesRegex(RankReceiptError, "input bindings"):
            read_paired_rank_receipts(
                receipt,
                metadata,
                checkpoint_sha256="9" * 64,
                coverage_summary_sha256=COVERAGE_SHA,
                raw_validation_tsv_sha256=RAW_SHA,
                vector_bank_manifest_sha256=VECTOR_SHA,
                expected_shortlist_k=256,
                expected_query_ids=("query-synthetic",),
                expected_selected_cutoff=1,
            )

    def test_report_joins_real_receipt_and_context_readers_and_rejects_wrong_binding(self) -> None:
        receipt = self.root / "paired.jsonl"
        metadata = self.root / "paired.json"
        with patch.object(
            runner,
            "iter_a12_mass_replay",
            return_value=iter((_single_query_observation(),)),
        ):
            written = runner.persist_paired_replay(
                replay=object(),
                spectra=object(),
                encoder=object(),
                library_bank=object(),
                encoder_spec_sha256=runner.EXPECTED_ENCODER_SPEC_SHA256,
                spool_directory=str(self.root),
                max_spool_bytes=4096,
                chunk_size=1,
                shortlist_k=256,
                receipt_path=receipt,
                metadata_path=metadata,
                checkpoint_sha256=CHECKPOINT_SHA,
                coverage_summary_sha256=COVERAGE_SHA,
                raw_validation_tsv_sha256=RAW_SHA,
                vector_bank_manifest_sha256=VECTOR_SHA,
                expected_query_ids=("query-synthetic",),
                selected_cutoff=1,
            )
        readback = read_paired_rank_receipts(
            receipt,
            metadata,
            checkpoint_sha256=CHECKPOINT_SHA,
            coverage_summary_sha256=COVERAGE_SHA,
            raw_validation_tsv_sha256=RAW_SHA,
            vector_bank_manifest_sha256=VECTOR_SHA,
            expected_shortlist_k=256,
            expected_query_ids=("query-synthetic",),
            expected_selected_cutoff=1,
        )
        context_path = self.root / "candidate_context.jsonl"
        row = {
            "query_id": "query-synthetic",
            "target_id": TARGET,
            "official_candidate_count": 1,
            "library_candidate_count": 1,
            "shared_candidate_identity_count": 1,
            "library_target_present": True,
            "library_target_eligible": True,
            "library_target_in_window": True,
            "official_same_formula_competitor_count": 0,
            "library_same_formula_competitor_count": 0,
        }
        context_path.write_bytes(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        )
        context_sha = _sha(context_path)
        report = build_structure_library_rank_report(
            readback,
            iter_candidate_context(context_path, expected_sha256=context_sha, expected_query_count=1),
            candidate_context_source=f"candidate_context.jsonl sha256={context_sha}",
            evaluator_source=f"paired.jsonl sha256={written['receipt_sha256']}",
        )
        self.assertEqual(report["query_count"], 1)
        self.assertEqual(report["denominators"], {"full": 1, "both_arms_reachable": 1})
        self.assertEqual(
            set(report["markdown_tables"]),
            {"candidate_environment_comparison", "error_decomposition"},
        )

        binding = {
            "coverage_run_id": "coverage-run",
            "coverage_summary_sha256": COVERAGE_SHA,
            "coverage_artifact_sha256": {"structure_library_index": "3" * 64},
            "raw_validation_tsv_sha256": RAW_SHA,
        }
        summary = {
            "schema_version": 1,
            "kind": "structure_library_candidate_context",
            "status": "complete",
            "query_count": 1,
            "expected_query_count": 1,
            "context_file": "candidate_context.jsonl",
            "field_order": list(runner._CANDIDATE_CONTEXT_FIELDS),
            "context_sha256": context_sha,
            "input_binding": binding,
            "input_sha256": hashlib.sha256(runner._canonical_json(binding)).hexdigest(),
            "candidate_order_fingerprints": {"official": "4" * 64, "library": "5" * 64},
        }
        self.assertEqual(
            runner._validate_candidate_context_summary(
                summary,
                expected_coverage_summary_sha256=COVERAGE_SHA,
                expected_raw_validation_sha256=RAW_SHA,
                expected_structure_library_index_sha256="3" * 64,
                expected_coverage_run_id="coverage-run",
                expected_query_count=1,
            ),
            (context_sha, summary["input_sha256"]),
        )
        with self.assertRaisesRegex(runner.A12RunnerError, "coverage summary differs"):
            runner._validate_candidate_context_summary(
                summary,
                expected_coverage_summary_sha256="9" * 64,
                expected_raw_validation_sha256=RAW_SHA,
                expected_structure_library_index_sha256="3" * 64,
                expected_coverage_run_id="coverage-run",
                expected_query_count=1,
            )


if __name__ == "__main__":
    unittest.main()
