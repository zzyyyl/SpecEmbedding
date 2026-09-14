"""Independent, source-bound adduct/collision-energy metadata for A26.

The existing observed-adduct cache remains an A13 artifact.  This module keeps
the A26 cache schema separate so a checkpoint cannot accidentally consume an
adduct-only cache or silently drop collision energy.
"""

import copy
import csv
import json
import logging
import math
import pickle
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from SpecEmbedding.data.tokenizer import Tokenizer
from SpecEmbedding.models_spectrum_conditioning import (
    ADDUCT_UNKNOWN_ID,
    ADDUCTS,
    validate_spectrum_conditioning,
)
from SpecEmbedding.utils.adduct_metadata import require, sequence_sha256
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.massspecgym_v15 import verify_dataset

SCHEMA_VERSION = 1
CONDITION_CACHE_PREFIX = "spectrum_condition_metadata"


def _raw_ce(value):
    """Return (exact-ish source text, float64 value, known) without imputation."""
    if value is None or (isinstance(value, (float, np.floating)) and math.isnan(value)):
        return "", None, False
    if isinstance(value, str):
        text = value
        if not text.strip() or text.strip().lower() in ("nan", "na", "n/a", "null"):
            return text, None, False
        try:
            numeric = float(text)
        except (TypeError, ValueError) as error:
            raise ValueError("Collision energy contains a non-numeric nonempty value") from error
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        numeric = float(value)
        text = repr(value)
    else:
        raise ValueError("Collision energy must be numeric, an original text value, or missing")
    if not math.isfinite(numeric):
        raise ValueError("Collision energy must be finite when present")
    return text, numeric, True


def _manifest_ce_source(data_path):
    manifest_path = Path(data_path) / "dataset_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest.get("sources", {}).get("MassSpecGym1.5.tsv", {})
    path = source.get("path")
    if not isinstance(path, str) or not path:
        return None
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = Path(data_path) / path
    path = path.resolve()
    if not path.is_file():
        return None
    expected_sha = source.get("sha256")
    observed_sha = sha256_file(path)
    if expected_sha is not None and observed_sha != expected_sha:
        raise ValueError("MassSpecGym TSV source SHA-256 differs from dataset manifest")
    return {"path": str(path), "sha256": observed_sha}


def _tsv_metadata(data_path, split):
    """Read original TSV text for train/val when its manifest source is available."""
    source = _manifest_ce_source(data_path)
    if source is None:
        return None
    rows = []
    with Path(source["path"]).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("fold") == split:
                rows.append(row)
    return source, rows


def _condition_rows(raw, split, exclusions, tokenizer_config, settings, *, data_path):
    validate_spectrum_conditioning(settings)
    require(split in ("train", "val") and len(raw) > 0,
            "Condition metadata preparation is limited to complete train/val")
    require(isinstance(exclusions, list) and all(type(i) is int and 0 <= i < len(raw) for i in exclusions)
            and exclusions == sorted(set(exclusions)) and (split != "train" or not exclusions),
            "Invalid condition metadata exclusions")
    tsv = _tsv_metadata(data_path, split)
    require(tsv is not None,
            "Original MassSpecGym TSV source is unavailable; refusing to infer raw collision energy from prepared metadata")
    if len(tsv[1]) != len(raw):
        raise ValueError("Original TSV fold does not match prepared split count")
    tokenizer = Tokenizer(**tokenizer_config)
    excluded = set(exclusions)
    rows, identifiers, adduct_counts, ce_counts = [], set(), Counter(), Counter()
    prepared_ce_counts, ce_loss_count = Counter(), 0
    prepared_ce_value_difference_count = 0
    prepared_ce_float32_equivalent_count = 0
    prepared_ce_float32_difference_count = 0
    unknown_adduct, unknown_ce = Counter(), Counter()
    for index, spectrum in enumerate(raw):
        if index in excluded:
            continue
        identifier, identity, smiles = (spectrum.get(key) for key in ("identifier", "identity_2d", "smiles"))
        require(all(isinstance(value, str) and value for value in (identifier, identity, smiles))
                and identifier not in identifiers, "Missing or duplicate raw query identity")
        identifiers.add(identifier)
        source_row = tsv[1][index]
        if source_row.get("identifier") != identifier:
            raise ValueError("Original TSV and prepared query order differ")
        ce_input = source_row.get("collision_energy", "")
        adduct_input = source_row.get("adduct")
        prepared_adduct = spectrum.get("adduct")
        if prepared_adduct is not None and not (isinstance(prepared_adduct, float) and math.isnan(prepared_adduct)):
            require(prepared_adduct == adduct_input,
                    "Prepared metadata adduct differs from the original TSV source")
        _, prepared_ce_value, prepared_ce_known = _raw_ce(spectrum.get("collision_energy"))
        prepared_ce_counts["known" if prepared_ce_known else "missing"] += 1
        if adduct_input is None or (isinstance(adduct_input, float) and math.isnan(adduct_input)):
            observed_adduct, adduct_id = None, ADDUCT_UNKNOWN_ID
        else:
            require(isinstance(adduct_input, str), "Observed adduct must be a string or explicitly missing")
            observed_adduct = adduct_input
            adduct_id = ADDUCTS.index(adduct_input) if adduct_input in ADDUCTS else ADDUCT_UNKNOWN_ID
        ce_text, ce_value, ce_known = _raw_ce(ce_input)
        if prepared_ce_known and not ce_known:
            raise ValueError("Prepared metadata reports CE where the original TSV is missing")
        if prepared_ce_known and ce_known and prepared_ce_value != ce_value:
            prepared_ce_value_difference_count += 1
            if np.float32(prepared_ce_value) != np.float32(ce_value):
                prepared_ce_float32_difference_count += 1
                raise ValueError(
                    "Prepared metadata collision energy differs from the original TSV source at float32 input"
                )
            prepared_ce_float32_equivalent_count += 1
        if ce_known and not prepared_ce_known:
            ce_loss_count += 1
        # JSON has no portable NaN representation.  Keep the missing input
        # explicitly null; the in-memory tensor is reconstructed as NaN and
        # the boolean mask selects the learned unknown vector before any
        # sinusoid is evaluated.
        ce_float32 = float(np.float32(ce_value)) if ce_known else None
        adduct_counts[str(adduct_id)] += 1
        ce_counts["known" if ce_known else "missing"] += 1
        if adduct_id == ADDUCT_UNKNOWN_ID:
            unknown_adduct[json.dumps(observed_adduct, ensure_ascii=False)] += 1
        if not ce_known:
            unknown_ce[json.dumps(ce_text, ensure_ascii=False)] += 1
        sequence = tokenizer.tokenize(spectrum)
        require(sequence["smiles"] == smiles, "Tokenization changed the query target binding")
        rows.append({
            "raw_query_index": index,
            "identifier": identifier,
            "identity_2d": identity,
            "smiles": smiles,
            "observed_adduct": observed_adduct,
            "adduct_id": adduct_id,
            "collision_energy_raw_text": ce_text,
            "collision_energy_raw": ce_value,
            "collision_energy_input_float32": ce_float32,
            "collision_energy_known": ce_known,
            "collision_energy_source": "raw_reported" if ce_known else "missing_unknown",
            "sequence_sha256": sequence_sha256(sequence),
        })
        if len(rows) % 16384 == 0:
            logging.info("Spectrum condition metadata %s: %s queries", split, len(rows))
    require(bool(rows), "Condition metadata exclusions removed the entire split")
    return {
        "schema_version": SCHEMA_VERSION,
        "split": split,
        "source_query_count": len(raw),
        "excluded_query_indices": exclusions,
        "queries": len(rows),
        "id_counts": dict(adduct_counts),
        "collision_energy_counts": dict(ce_counts),
        "prepared_collision_energy_counts": dict(prepared_ce_counts),
        "collision_energy_prepared_loss_count": ce_loss_count,
        "collision_energy_prepared_comparison": {
            "raw_source": "original_tsv_collision_energy_text_parsed_float64",
            "prepared_source": "prepared_split_pickle_spectrum_metadata_collision_energy_float64",
            "comparison_policy": "allow_float64_difference_only_when_float32_equal",
            "value_difference_count": prepared_ce_value_difference_count,
            "float32_equivalent_count": prepared_ce_float32_equivalent_count,
            "float32_difference_count": prepared_ce_float32_difference_count,
        },
        "unknown_adduct_values": dict(unknown_adduct),
        "unknown_collision_energy_values": dict(unknown_ce),
        "rows": rows,
    }


def metadata_source(data_path, expected_counts, exclusions, tokenizer_config, settings):
    validate_spectrum_conditioning(settings)
    data_path = Path(data_path)
    tsv_source = _manifest_ce_source(data_path)
    require(tsv_source is not None,
            "Original MassSpecGym TSV source is unavailable; refusing a condition cache without raw CE provenance")
    return {
        "schema_version": SCHEMA_VERSION,
        "expected_counts": expected_counts,
        "exclude_val_query_indices": exclusions,
        "tokenizer_config": tokenizer_config,
        "settings": settings,
        "dataset_manifest_sha256": sha256_file(data_path / "dataset_manifest.json"),
        "split_sha256": {split: sha256_file(data_path / f"{split}.pkl") for split in ("train", "val")},
        "collision_energy_source": tsv_source,
        "construction_sha256": {
            name: sha256_file(Path(__file__).parents[1] / name) for name in (
                "utils/spectrum_condition_metadata.py",
                "models_spectrum_conditioning.py",
                "utils/adduct_metadata.py",
                "data/tokenizer.py",
                "data/const.py",
            )
        },
        "versions": {name: version(name) for name in ("numpy", "matchms")},
    }


def _fresh_splits(data_path, source):
    for split in ("train", "val"):
        with (Path(data_path) / f"{split}.pkl").open("rb") as handle:
            raw = pickle.load(handle)
        require(len(raw) == source["expected_counts"][split], "Condition metadata raw split count changed")
        yield split, _condition_rows(
            raw, split, source["exclude_val_query_indices"] if split == "val" else [],
            source["tokenizer_config"], source["settings"], data_path=data_path)


def prepare_spectrum_condition_cache(data_path, root, expected_counts, exclusions, tokenizer_config, settings):
    verify_dataset(data_path, expected_counts, exclusions)
    source = metadata_source(data_path, expected_counts, exclusions, tokenizer_config, settings)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    files = {}
    for split, payload in _fresh_splits(data_path, source):
        path = root / f"{split}.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
        files[path.name] = sha256_file(path)
    require(source == metadata_source(data_path, expected_counts, exclusions, tokenizer_config, settings),
            "Condition metadata source changed during preparation")
    manifest = {"state": "prepared", "source": source, "files_sha256": files}
    with (root / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")


def audit_spectrum_condition_cache(data_path, root, expected_counts, exclusions, tokenizer_config, settings):
    root = Path(root)
    require(not (root / "audit.json").exists(), "Spectrum condition cache audit already exists")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_path)
    source = metadata_source(data_path, expected_counts, exclusions, tokenizer_config, settings)
    require(manifest.get("state") == "prepared" and manifest.get("source") == source,
            "Spectrum condition source/configuration changed")
    require(set(manifest.get("files_sha256", {})) == {"train.json", "val.json"},
            "Incomplete spectrum condition file inventory")
    summaries = {}
    for split, expected in _fresh_splits(data_path, source):
        path = root / f"{split}.json"
        require(sha256_file(path) == manifest["files_sha256"][path.name]
                and json.loads(path.read_text(encoding="utf-8")) == expected,
                "Spectrum condition payload differs from fresh original queries")
        summaries[split] = {key: value for key, value in expected.items() if key != "rows"}
    with (root / "audit.json").open("x", encoding="utf-8") as handle:
        json.dump({"state": "complete", "manifest_sha256": manifest_sha,
                   "files_sha256": manifest["files_sha256"], "splits": summaries},
                  handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")


class SpectrumConditionMetadata:
    """Validated condition rows bound to complete tokenized query order."""

    def __init__(self, payload, provenance):
        self.payload = copy.deepcopy(payload)
        self.provenance = copy.deepcopy(provenance)
        self.rows = self.payload["rows"]
        self.raw_query_indices = np.asarray([r["raw_query_index"] for r in self.rows], dtype=np.int64)
        self.adduct_ids = np.asarray([r["adduct_id"] for r in self.rows], dtype=np.int64)
        self.collision_energy = np.asarray(
            [r["collision_energy_input_float32"] if r["collision_energy_input_float32"] is not None else np.nan
             for r in self.rows], dtype=np.float32)
        self.collision_energy_known = np.asarray(
            [r["collision_energy_known"] for r in self.rows], dtype=np.bool_)
        for value in (self.raw_query_indices, self.adduct_ids, self.collision_energy, self.collision_energy_known):
            value.setflags(write=False)

    def bind_dataset(self, dataset):
        require(dataset.full_spectra and len(dataset) == len(self.rows),
                "Spectrum conditions require the complete spectrum dataset")
        grouped = defaultdict(list)
        for row in self.rows:
            grouped[row["identity_2d"]].append(row)
        require(set(grouped) == set(dataset._data), "Spectrum condition identities differ from tokenized queries")
        mapping, adducts, ces, known = [], [], [], []
        for identity, offset in dataset._spectrum_indices:
            require(offset < len(grouped[identity]), "Spectrum condition identity group lost a query")
            row, sequence = grouped[identity][offset], dataset._data[identity][offset]
            require(row["smiles"] == sequence["smiles"] and row["sequence_sha256"] == sequence_sha256(sequence),
                    "Spectrum condition query/token binding mismatch")
            mapping.append(row["raw_query_index"])
            adducts.append(row["adduct_id"])
            ces.append(row["collision_energy_input_float32"])
            known.append(row["collision_energy_known"])
        require(sorted(mapping) == self.raw_query_indices.tolist(),
                "Spectrum condition dataset has duplicate or missing queries")
        return (np.asarray(mapping, dtype=np.int64), np.asarray(adducts, dtype=np.int64),
                np.asarray(ces, dtype=np.float32), np.asarray(known, dtype=np.bool_))

    def bind_index(self, index):
        source = self.provenance["source"]
        require(self.payload["split"] == "val"
                and index["raw_query_indices"] == self.raw_query_indices.tolist()
                and index["dataset_manifest_sha256"] == source["dataset_manifest_sha256"]
                and index["tokenizer_config"] == source["tokenizer_config"],
                "Spectrum condition validation source/order mismatch")
        require(len(index["sequences"]) == len(self.rows), "Incomplete spectrum condition validation queries")
        for row, sequence in zip(self.rows, index["sequences"], strict=True):
            require(sequence["smiles"] == row["smiles"] and sequence_sha256(sequence) == row["sequence_sha256"],
                    "Spectrum condition validation token binding mismatch")
        return (self.adduct_ids.copy(), self.collision_energy.copy(), self.collision_energy_known.copy())


def _validate_payload(payload, expected_split, expected_counts, exclusions, settings):
    validate_spectrum_conditioning(settings)
    require(payload.get("schema_version") == SCHEMA_VERSION and payload.get("split") == expected_split,
            "Spectrum condition payload schema/split mismatch")
    expected_indices = [i for i in range(expected_counts[expected_split])
                        if expected_split != "val" or i not in set(exclusions)]
    require(payload.get("source_query_count") == expected_counts[expected_split]
            and [row["raw_query_index"] for row in payload["rows"]] == expected_indices,
            "Spectrum condition cache does not cover every eligible query")
    comparison = payload.get("collision_energy_prepared_comparison")
    require(isinstance(comparison, dict)
            and comparison.get("raw_source") == "original_tsv_collision_energy_text_parsed_float64"
            and comparison.get("prepared_source") == "prepared_split_pickle_spectrum_metadata_collision_energy_float64"
            and comparison.get("comparison_policy") == "allow_float64_difference_only_when_float32_equal"
            and all(type(comparison.get(key)) is int and comparison[key] >= 0 for key in (
                "value_difference_count", "float32_equivalent_count", "float32_difference_count"))
            and comparison["value_difference_count"] == (
                comparison["float32_equivalent_count"] + comparison["float32_difference_count"]),
            "Spectrum condition prepared/raw CE comparison receipt is invalid")
    for row in payload["rows"]:
        require(type(row.get("adduct_id")) is int and row["adduct_id"] in (0, 1, 2),
                "Spectrum condition cache contains an invalid adduct ID")
        require(type(row.get("collision_energy_known")) is bool
                and row["collision_energy_source"] == ("raw_reported" if row["collision_energy_known"] else "missing_unknown"),
                "Spectrum condition cache contains an invalid CE mask/source")
        raw, value, known = _raw_ce(row.get("collision_energy_raw_text", ""))
        require(known == row["collision_energy_known"] and raw == row["collision_energy_raw_text"]
                and value == row["collision_energy_raw"],
                "Spectrum condition raw CE changed or was imputed")
        expected_float = float(np.float32(value)) if known else None
        observed_float = row["collision_energy_input_float32"]
        require((known and observed_float == expected_float) or (not known and observed_float is None),
                "Spectrum condition float32 input/mask mismatch")


def load_spectrum_condition_cache(data_path, root, split, expected_counts, exclusions, tokenizer_config, settings,
                                  *, index=None):
    require(split in ("train", "val"), "Spectrum condition cache supports train/val only")
    root = Path(root).resolve()
    manifest_path, audit_path = root / "manifest.json", root / "audit.json"
    manifest_sha, audit_sha = sha256_file(manifest_path), sha256_file(audit_path)
    manifest, audit = json.loads(manifest_path.read_text()), json.loads(audit_path.read_text())
    source = metadata_source(data_path, expected_counts, exclusions, tokenizer_config, settings)
    require(manifest.get("state") == "prepared" and manifest.get("source") == source
            and audit.get("state") == "complete" and audit.get("manifest_sha256") == manifest_sha
            and audit.get("files_sha256") == manifest.get("files_sha256")
            and set(manifest.get("files_sha256", {})) == {"train.json", "val.json"},
            "Spectrum condition cache provenance mismatch")
    for name, digest in manifest["files_sha256"].items():
        require(sha256_file(root / name) == digest, "Spectrum condition cache payload changed")
    payload = json.loads((root / f"{split}.json").read_text())
    _validate_payload(payload, split, expected_counts, exclusions, settings)
    require({key: value for key, value in payload.items() if key != "rows"} == audit["splits"][split],
            "Spectrum condition cache summary differs from audit")
    if index is not None:
        SpectrumConditionMetadata(payload, {"source": source}).bind_index(index)
    require(source == metadata_source(data_path, expected_counts, exclusions, tokenizer_config, settings)
            and sha256_file(manifest_path) == manifest_sha and sha256_file(audit_path) == audit_sha,
            "Spectrum condition source changed while loading")
    return SpectrumConditionMetadata(payload, {
        "directory": str(root), "split": split, "source": source,
        "manifest_sha256": manifest_sha, "audit_sha256": audit_sha,
        "payload_sha256": manifest["files_sha256"][f"{split}.json"],
    })


def condition_metadata_files(receipts, prefix=CONDITION_CACHE_PREFIX):
    require(isinstance(receipts, dict) and set(receipts) == {"train", "val"},
            "Missing complete spectrum condition split receipts")
    train, val = receipts["train"], receipts["val"]
    require(train["split"] == "train" and val["split"] == "val"
            and all(train[key] == val[key] for key in ("directory", "source", "manifest_sha256", "audit_sha256")),
            "Spectrum condition split receipts describe different caches")
    root = Path(train["directory"])
    require(root.is_absolute() and root.resolve() == root, "Spectrum condition cache must use an absolute directory")
    return {
        f"{prefix}_manifest.json": {"path": str(root / "manifest.json"), "sha256": train["manifest_sha256"]},
        f"{prefix}_audit.json": {"path": str(root / "audit.json"), "sha256": train["audit_sha256"]},
        f"{prefix}_train.json": {"path": str(root / "train.json"), "sha256": train["payload_sha256"]},
        f"{prefix}_val.json": {"path": str(root / "val.json"), "sha256": val["payload_sha256"]},
    }


def condition_model_settings(model_config):
    settings = model_config.get("spectrum_conditioning")
    if settings is None:
        return None
    validate_spectrum_conditioning(settings)
    return copy.deepcopy(settings)


def validate_selection_spectrum_conditions(selection, *, dataset_manifest_sha256, tokenizer_config,
                                           expected_counts, exclusions):
    settings = condition_model_settings(selection["model_config"])
    receipts = selection.get("spectrum_condition_metadata")
    if settings is None:
        require(receipts is None, "Unexpected spectrum condition metadata in an unconditioned checkpoint")
        return None
    condition_metadata_files(receipts)
    source = receipts["train"]["source"]
    require(source["settings"] == settings and source["dataset_manifest_sha256"] == dataset_manifest_sha256
            and source["tokenizer_config"] == tokenizer_config
            and source["exclude_val_query_indices"] == exclusions
            and {"train": source["expected_counts"]["train"],
                 "val": source["expected_counts"]["val"] - len(exclusions)} == expected_counts,
            "Checkpoint spectrum condition metadata changed the shared query/tokenizer protocol")
    observed = load_spectrum_condition_cache(
        selection["data_path"], receipts["train"]["directory"], "train", source["expected_counts"], exclusions,
        tokenizer_config, settings)
    val = load_spectrum_condition_cache(
        selection["data_path"], receipts["train"]["directory"], "val", source["expected_counts"], exclusions,
        tokenizer_config, settings)
    observed_receipts = {"train": observed.provenance, "val": val.provenance}
    require(observed_receipts == receipts, "Checkpoint spectrum condition inputs differ from source binding")
    return copy.deepcopy(receipts)


def audit_model_spectrum_conditions(manifest, selection, data_path, index):
    """Verify the actual A26 cache against preflight, selection and fresh val tokens."""
    runtime = manifest["runtime_config"]
    settings = condition_model_settings(runtime["model"])
    require(selection["model_config"] == runtime["model"],
            "Spectrum condition model configuration differs from preflight")
    if settings is None:
        require(manifest.get("spectrum_condition_metadata") is None
                and selection.get("spectrum_condition_metadata") is None,
                "Unexpected spectrum condition inputs in an inactive run")
        return None, None, {}
    receipts = manifest.get("spectrum_condition_metadata")
    files = condition_metadata_files(receipts)
    require(selection.get("spectrum_condition_metadata") == receipts
            and all(manifest["inputs"].get(name) == item for name, item in files.items()),
            "Spectrum condition inputs differ from preflight/selection")
    fulltrain = runtime["fulltrain"]
    metadata = {}
    for split in ("train", "val"):
        metadata[split] = load_spectrum_condition_cache(
            data_path, receipts[split]["directory"], split, expected_counts=fulltrain["expected_counts"],
            exclusions=fulltrain["exclude_val_query_indices"], tokenizer_config=runtime["data"]["tokenizer"],
            settings=settings, index=index if split == "val" else None)
    observed = {split: value.provenance for split, value in metadata.items()}
    require(observed == receipts, "Spectrum condition source changed after preflight")
    hashes = {item["path"]: item["sha256"] for item in files.values()}
    require(all(sha256_file(path) == digest for path, digest in hashes.items()),
            "Spectrum condition source changed during audit")
    return metadata, receipts, hashes
