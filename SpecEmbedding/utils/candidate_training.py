"""Pinned inputs and complete observed-sampling audits for candidate alignment."""

import copy
import hashlib
import json
import logging
import math
from numbers import Real
from pathlib import Path

import numpy as np

from SpecEmbedding.utils.candidate_partition import (
    PARTITION_CORRECTION,
    PARTITION_LOSS_NAME,
    population_binding,
    uniform_negative_population,
)
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.training_candidates import _integer, load_training_candidates

LOSS_NAME = "baseline_bidirectional_inbatch_plus_per_query_candidate_ce"
GRAPH_AUGMENTATION = "Same probability/node/edge settings as training positive graphs"


def validate_candidate_settings(settings):
    required = {"enabled", "negative_count", "loss_weight", "pool_cache_size", "graph_cache_size"}
    if (not isinstance(settings, dict)
            or set(settings) not in (required, required | {"sampling"}, required | {"partition_correction"})
            or not isinstance(settings["enabled"], bool)):
        raise ValueError("Incomplete candidate-supervision configuration")
    if _integer(settings["negative_count"], "negative_count", 1) > 255:
        raise ValueError("Natural top-256 supervision supports at most 255 distinct negative identities")
    _integer(settings["pool_cache_size"], "pool_cache_size", 1)
    _integer(settings["graph_cache_size"], "graph_cache_size")
    weight = settings["loss_weight"]
    if not isinstance(weight, Real) or isinstance(weight, bool) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("Candidate loss weight must be finite and positive")
    if 'sampling' in settings:
        from SpecEmbedding.utils.structural_sampling import validate_structural_sampling
        if not settings['enabled']:
            raise ValueError('Structural sampling requires explicitly enabled candidate supervision')
        validate_structural_sampling(settings['sampling'], settings['negative_count'])
    if 'partition_correction' in settings:
        if not settings['enabled'] or settings['partition_correction'] != PARTITION_CORRECTION:
            raise ValueError('Partition correction requires explicitly enabled uniform candidate supervision')


def validate_candidate_sampling_binding(index, settings, receipt):
    from SpecEmbedding.utils.structural_sampling import StructuralTrainingCandidateIndex
    structural = 'sampling' in settings
    if structural != isinstance(index, StructuralTrainingCandidateIndex):
        raise ValueError('Candidate sampling strategy differs from the explicitly configured index')
    if structural and (index.sampling_settings != settings['sampling'] or receipt['settings'] != settings
                       or receipt['provenance'] != index.provenance):
        raise ValueError('Structural sampling settings/provenance do not match the pinned receipt')
    if 'partition_correction' in settings:
        expected = population_binding(uniform_negative_population(index))
        if receipt.get('partition_correction') != expected or receipt['settings'] != settings:
            raise ValueError('Partition correction population differs from the pinned complete input')
    elif 'partition_correction' in receipt:
        raise ValueError('Unexpected partition correction in an uncorrected candidate input')


def grouped_query_order(index):
    metadata = index.metadata
    keys = np.asarray([metadata["target_identity_2d"][row] for row in metadata["query_target_rows"]])
    return np.argsort(keys, kind="stable").astype(np.int64)


def build_candidate_training_input(metadata_path, data_path, settings, expected_counts, exclusions):
    validate_candidate_settings(settings)
    if not settings["enabled"]:
        raise ValueError("Candidate input preparation requires explicit activation")
    index = load_training_candidates(metadata_path, data_path, expected_counts, exclusions,
                                     pool_cache_size=settings["pool_cache_size"])
    if 'sampling' in settings:
        from SpecEmbedding.utils.structural_sampling import load_structural_training_candidates
        index = load_structural_training_candidates(index, settings['sampling'])
    order = grouped_query_order(index)
    receipt = {"schema_version": 2 if 'sampling' in settings else 1, "state": "verified_training_candidates",
               "settings": copy.deepcopy(settings),
               "provenance": index.provenance,
               "dataset_to_raw_query_sha256": hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()}
    if 'partition_correction' in settings:
        receipt['schema_version'] = 3
        receipt['partition_correction'] = population_binding(uniform_negative_population(index))
    return index, receipt


def candidate_source_inputs(receipt):
    provenance = receipt["provenance"]
    path = Path(provenance["path"])
    result = {
        "training_candidates": {"path": str(path), "sha256": provenance["sha256"]},
        "training_candidate_preparation": {"path": str(path.parent / "receipt.json"), "sha256": provenance["receipt_sha256"]},
        "training_candidate_verification": {"path": str(path.parent / "verification.json"), "sha256": provenance["verification_sha256"]},
    }
    if 'structural_sampling' in provenance:
        from SpecEmbedding.utils.training_similarity import similarity_source_inputs
        result.update(similarity_source_inputs(provenance['structural_sampling']['cache']))
    return result


def read_candidate_training_input(path, data_path, settings, expected_counts, exclusions):
    path = Path(path)
    before = sha256_file(path)
    receipt = json.loads(path.read_text())
    if receipt["settings"] != settings:
        raise ValueError("Candidate input configuration differs from the pinned training settings")
    index, observed = build_candidate_training_input(receipt["provenance"]["path"], data_path, settings, expected_counts, exclusions)
    if observed != receipt or sha256_file(path) != before:
        raise ValueError("Candidate input provenance changed or differs from full source verification")
    return index, receipt, {"path": str(path.resolve()), "sha256": before}


def _candidate_graph_cache_declared(directory, stage, selection, manifest):
    record = stage.get("candidate_training") if isinstance(stage, dict) else None
    data = record.get("data") if isinstance(record, dict) else None
    selection = selection if isinstance(selection, dict) else {}
    manifest = manifest if isinstance(manifest, dict) else {}
    receipt_path = Path(directory) / "candidate_negative_graph_cache_receipt.json"
    declared = (
        "candidate_graph_cache" in manifest
        or "candidate_negative_graph_cache" in selection
        or (isinstance(data, dict) and "negative_graph_cache" in data)
        or receipt_path.exists()
        or receipt_path.is_symlink()
    )
    return declared, receipt_path


def _verify_candidate_graph_cache_audit(directory, index, settings, stage, selection, manifest):
    """Bind all training records to a fresh full cache load and post-training receipt."""
    declared, receipt_path = _candidate_graph_cache_declared(directory, stage, selection, manifest)
    if not declared:
        return None, {}, None
    if (not isinstance(selection, dict) or not isinstance(manifest, dict)
            or not isinstance(settings, dict) or not isinstance(stage, dict)):
        raise ValueError("Candidate graph-cache audit is missing a complete runner/selection binding")
    if (not isinstance(manifest.get("candidate_graph_cache"), dict)
            or not isinstance(selection.get("candidate_negative_graph_cache"), dict)
            or not isinstance(stage.get("candidate_training"), dict)
            or not isinstance(stage["candidate_training"].get("data"), dict)
            or not isinstance(stage["candidate_training"]["data"].get("negative_graph_cache"), dict)):
        raise ValueError("Candidate graph-cache binding is missing from manifest, selection, or training data")

    runtime = manifest.get("runtime_config")
    runtime = runtime if isinstance(runtime, dict) else {}
    model_config = runtime.get("model")
    align_config = runtime.get("train", {}).get("align", {})
    if (not isinstance(model_config, dict) or model_config.get("type") != "graphormer"
            or selection.get("model_config") != model_config
            or not isinstance(align_config, dict) or align_config.get("num_workers") != 0
            or align_config.get("candidate_supervision") != settings
            or settings.get("enabled") is not True or settings.get("negative_count") != 16
            or "sampling" in settings or "partition_correction" in settings):
        raise ValueError("Candidate graph cache is restricted to the natural 16-negative Graphormer worker0 scope")

    binding = manifest["candidate_graph_cache"]
    recorded_bindings = (
        selection["candidate_negative_graph_cache"],
        stage["candidate_training"]["data"]["negative_graph_cache"],
    )
    if any(value != binding for value in recorded_bindings):
        raise ValueError("Candidate graph-cache bindings differ across manifest, selection, and training data")

    runtime_stages = manifest.get("stages")
    if not isinstance(runtime_stages, list):
        raise ValueError("Candidate graph-cache audit requires the runner stage command bindings")
    alignment_stages = [item for item in runtime_stages
                        if isinstance(item, dict) and item.get("name") == "alignment42"]
    if len(alignment_stages) != 1:
        raise ValueError("Candidate graph-cache manifest must have exactly one alignment42 command")
    alignment_command = alignment_stages[0].get("command")
    cache_flag_positions = ([i for i, value in enumerate(alignment_command) if value == "--candidate-graph-cache"]
                            if isinstance(alignment_command, list) else [])
    other_cache_commands = [item for item in runtime_stages
                            if item is not alignment_stages[0] and isinstance(item, dict)
                            and isinstance(item.get("command"), list)
                            and "--candidate-graph-cache" in item["command"]]
    if (len(cache_flag_positions) != 1 or other_cache_commands
            or cache_flag_positions[0] + 1 >= len(alignment_command)
            or alignment_command[cache_flag_positions[0] + 1] != binding.get("directory")):
        raise ValueError("Candidate graph-cache command is missing or bound to a different cache directory")

    from SpecEmbedding.utils.candidate_graph_cache import (
        load_candidate_graph_cache,
        verify_candidate_graph_cache_stable,
    )

    store, verified_binding = load_candidate_graph_cache(index, binding.get("directory", ""))
    del store
    expected_files = {"x", "edge_index", "edge_attr", "graph_size_features", "node_ptr", "edge_ptr"}
    if (verified_binding != binding or binding.get("enabled") is not True
            or set(binding.get("files", {})) != expected_files
            or set(binding.get("payload_stats", {})) != expected_files):
        raise ValueError("Candidate graph cache differs from the fully validated training binding")

    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Candidate graph-cache manifest inputs are missing")
    root = Path(binding["directory"])
    expected_inputs = {
        "candidate_graph_cache_manifest": binding["manifest"],
        "candidate_graph_cache_audit": binding["audit"],
    }
    for name, entry in binding["files"].items():
        if (not isinstance(entry, dict)
                or set(entry) != {"filename", "dtype", "shape", "bytes", "sha256"}
                or Path(entry["filename"]).name != entry["filename"]):
            raise ValueError("Candidate graph-cache payload binding has an invalid file record")
        expected_inputs[f"candidate_graph_cache_payload_{name}"] = {
            "path": str(root / entry["filename"]),
            "bytes": entry["bytes"],
            "sha256": entry["sha256"],
        }
    observed_inputs = {name: value for name, value in inputs.items()
                       if name.startswith("candidate_graph_cache_")}
    if observed_inputs != expected_inputs:
        raise ValueError("Candidate graph-cache manifest input receipts are incomplete or inconsistent")

    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("Candidate graph-cache completion receipt is missing or unsafe")
    receipt_sha256 = sha256_file(receipt_path)
    try:
        completion = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Cannot read candidate graph-cache completion receipt") from error
    after = verify_candidate_graph_cache_stable(verified_binding)
    if (not isinstance(completion, dict)
            or set(completion) != {"state", "binding", "after"}
            or completion.get("state") != "candidate_negative_graph_cache_stable_after_training"
            or completion.get("binding") != binding
            or completion.get("after") != after
            or sha256_file(receipt_path) != receipt_sha256):
        raise ValueError("Candidate graph-cache completion receipt does not prove stable post-training inputs")

    hashes = {
        binding["manifest"]["path"]: binding["manifest"]["sha256"],
        binding["audit"]["path"]: binding["audit"]["sha256"],
        str(receipt_path.resolve()): receipt_sha256,
    }
    for name, entry in binding["files"].items():
        hashes[str((root / entry["filename"]).resolve())] = entry["sha256"]
    cache_state = {"binding": verified_binding, "receipt_path": receipt_path.resolve(),
                   "receipt_sha256": receipt_sha256, "after": after}
    return verified_binding, hashes, cache_state


def audit_candidate_training(directory, stage, input_path, settings, seed, batch_size, data_path, counts, exclusions,
                             *, fingerprint_cache=None, graph_fingerprint=False, spectrum_metadata=None,
                             spectrum_condition_metadata=None,
                             score_pool_settings=None, score_pool_input_path=None, selection=None,
                             manifest=None, status=None, runtime_config_path=None,
                             runtime_config_sha256=None, tokenizer_config=None):
    """Replay every observed query's negative sample; never run a model or use test labels."""
    cache_declared, _ = _candidate_graph_cache_declared(directory, stage, selection, manifest)
    if isinstance(score_pool_settings, dict) and score_pool_settings.get("enabled"):
        if cache_declared:
            raise ValueError("Candidate graph cache is unsupported by the score-pool candidate audit path")
        if spectrum_condition_metadata is not None:
            raise ValueError("Global spectrum conditioning is not supported by the score-pool audit path")
        if input_path is None or score_pool_input_path is None:
            raise ValueError("Opt-in score-pool audit requires both candidate and score-pool receipts")
        from SpecEmbedding.utils.score_pool_audit import audit_score_pool_training
        return audit_score_pool_training(
            directory, stage, input_path, settings, seed, batch_size, data_path, counts, exclusions,
            score_pool_input_path=score_pool_input_path,
            score_pool_settings=score_pool_settings,
            selection=selection,
            manifest=manifest,
            status=status,
            runtime_config_path=runtime_config_path,
            runtime_config_sha256=runtime_config_sha256,
            fingerprint_cache=fingerprint_cache,
            graph_fingerprint=graph_fingerprint,
            spectrum_metadata=spectrum_metadata,
            tokenizer_config=tokenizer_config,
        )
    record = stage.get("candidate_training")
    if settings is not None:
        validate_candidate_settings(settings)
    if settings is None or not settings["enabled"]:
        if (cache_declared or record is not None or input_path is not None or spectrum_metadata is not None
                or spectrum_condition_metadata is not None
                or (Path(directory) / "candidate_training").exists()):
            raise ValueError("Unexpected candidate supervision in an inactive/legacy run")
        return {"state": "disabled"}, {}
    if record is None or input_path is None:
        raise ValueError("Missing candidate training completion evidence")
    if graph_fingerprint and fingerprint_cache is None:
        raise ValueError('Graph fingerprint candidate audit requires both input representations')
    index, input_receipt, input_fingerprint = read_candidate_training_input(input_path, data_path, settings, counts, exclusions)
    validate_candidate_sampling_binding(index, settings, input_receipt)
    if 'sampling' in settings:
        from SpecEmbedding.utils.structural_sampling import reference_structural_sample
    candidate_graph_cache_binding, candidate_graph_cache_hashes, candidate_graph_cache_state = (
        _verify_candidate_graph_cache_audit(directory, index, settings, stage, selection, manifest)
    )
    expected_provenance = {**index.provenance, "negative_count": settings["negative_count"], "seed": seed,
                           "graph_cache_size": settings["graph_cache_size"],
                           "dataset_to_raw_query_sha256": input_receipt["dataset_to_raw_query_sha256"],
                           "negative_graph_augmentation": GRAPH_AUGMENTATION}
    if candidate_graph_cache_binding is not None:
        expected_provenance["negative_graph_cache"] = candidate_graph_cache_binding
    if fingerprint_cache is not None:
        from SpecEmbedding.utils.fingerprint_alignment_inputs import fingerprint_training_provenance
        from SpecEmbedding.utils.fingerprint_cache import fingerprint_provenance, load_fingerprint_cache
        source = fingerprint_cache['provenance']
        expected_source = fingerprint_provenance(index.metadata['mol_smiles'], index_sha256=index.provenance['sha256'],
                                                 dataset_manifest_sha256=index.provenance['dataset_manifest_sha256'],
                                                 radius=source['options']['radius'], bits=source['options']['bits'])
        _, verified = load_fingerprint_cache(index.metadata['mol_smiles'], fingerprint_cache['directory'], expected_source)
        if verified != fingerprint_cache:
            raise ValueError('Candidate fingerprint source differs from the declared model inputs')
        expected_provenance = fingerprint_training_provenance(expected_provenance, verified,
                                                              graph_fingerprint=graph_fingerprint)
    if spectrum_metadata is not None:
        from SpecEmbedding.utils.adduct_metadata import SpectrumMetadata
        if (not isinstance(spectrum_metadata, SpectrumMetadata) or spectrum_metadata.payload['split'] != 'train'
                or spectrum_metadata.provenance['source']['dataset_manifest_sha256'] != index.provenance['dataset_manifest_sha256']
                or not np.array_equal(spectrum_metadata.raw_query_indices, np.arange(len(index)))):
            raise ValueError('Candidate audit requires the complete bound training adduct input')
        expected_provenance['spectrum_metadata'] = spectrum_metadata.provenance
    if spectrum_condition_metadata is not None:
        from SpecEmbedding.utils.spectrum_condition_metadata import SpectrumConditionMetadata
        if (not isinstance(spectrum_condition_metadata, SpectrumConditionMetadata)
                or spectrum_condition_metadata.payload['split'] != 'train'
                or spectrum_condition_metadata.provenance['source']['dataset_manifest_sha256']
                != index.provenance['dataset_manifest_sha256']
                or not np.array_equal(spectrum_condition_metadata.raw_query_indices, np.arange(len(index)))):
            raise ValueError('Candidate audit requires the complete bound training spectrum condition input')
        expected_provenance['spectrum_condition_metadata'] = spectrum_condition_metadata.provenance
    corrected = 'partition_correction' in settings
    populations = uniform_negative_population(index) if corrected else None
    expected_loss = PARTITION_LOSS_NAME if corrected else LOSS_NAME
    if record.get('partition_correction') != input_receipt.get('partition_correction'):
        raise ValueError('Candidate partition correction differs from its input binding')
    if not corrected and 'partition_correction' in record:
        raise ValueError('Unexpected candidate partition correction in an uncorrected run')
    if (record["loss"] != expected_loss or record["candidate_loss_weight"] != settings["loss_weight"]
            or record["data"] != expected_provenance or len(record["epochs"]) != stage["stop_epoch"]):
        raise ValueError("Candidate loss, input or trajectory differs from the pinned experiment")
    hashes = {input_fingerprint["path"]: input_fingerprint["sha256"]}
    inputs = candidate_source_inputs(input_receipt)
    hashes.update({item["path"]: item["sha256"] for item in inputs.values()})
    hashes.update(candidate_graph_cache_hashes)
    cache_payload_paths = set(candidate_graph_cache_hashes) - {
        candidate_graph_cache_state["binding"]["manifest"]["path"],
        candidate_graph_cache_state["binding"]["audit"]["path"],
        str(candidate_graph_cache_state["receipt_path"]),
    } if candidate_graph_cache_state is not None else set()
    for epoch, saved in enumerate(record["epochs"], 1):
        stem = f"stage2_epoch{epoch:03d}"
        path = Path(directory) / "candidate_training" / f"{stem}.json"
        if json.loads(path.read_text()) != saved:
            raise ValueError("Candidate epoch file differs from checkpoint selection metadata")
        hashes[str(path)] = sha256_file(path)
        order_path = path.with_suffix(".npy")
        order = np.load(order_path, allow_pickle=False)
        order_sha = sha256_file(order_path)
        if (saved["query_order_file"] != order_path.name or saved["query_order_sha256"] != order_sha
                or order.dtype != np.int64 or order.shape != (len(index),)
                or not np.array_equal(np.sort(order), np.arange(len(index)))):
            raise ValueError("Candidate observed order lost, duplicated or changed a raw query")
        hashes[str(order_path)] = order_sha
        if corrected:
            pairs = np.column_stack((order, populations[order])).astype('<i8')
            if saved.get('observed_partition_population_sha256') != hashlib.sha256(pairs.tobytes()).hexdigest():
                raise ValueError('Observed candidate population differs from complete raw-query binding')
        elif 'observed_partition_population_sha256' in saved:
            raise ValueError('Unexpected population trace in an uncorrected candidate epoch')
        if spectrum_condition_metadata is not None:
            if 'observed_spectrum_condition_order_sha256' not in saved:
                raise ValueError('Missing spectrum condition order trace in a conditioned candidate run')
            saved_batch_sizes = saved.get('batch_sizes')
            if (not isinstance(saved_batch_sizes, list)
                    or any(type(size) is not int or size <= 0 for size in saved_batch_sizes)
                    or sum(saved_batch_sizes) != len(order)):
                raise ValueError('Candidate condition order trace has invalid observed batch sizes')
            digest = hashlib.sha256()
            offset = 0
            for observed_batch_size in saved_batch_sizes:
                queries = order[offset:offset + observed_batch_size]
                pairs = np.column_stack((queries, spectrum_condition_metadata.adduct_ids[queries],
                                         spectrum_condition_metadata.collision_energy_known[queries].astype(np.int64))).astype('<i8')
                digest.update(pairs.tobytes())
                digest.update(spectrum_condition_metadata.collision_energy[queries].astype('<f4').tobytes())
                offset += observed_batch_size
            if saved['observed_spectrum_condition_order_sha256'] != digest.hexdigest():
                raise ValueError('Observed spectrum condition order differs from the complete raw-query binding')
            if 'observed_adduct_order_sha256' in saved:
                raise ValueError('Unexpected peak-level adduct order in a global spectrum condition run')
        elif spectrum_metadata is None:
            if 'observed_adduct_order_sha256' in saved:
                raise ValueError('Unexpected adduct order in an unconditioned candidate run')
        else:
            # Independently reconstruct from original query IDs, not the training Dataset mapping.
            pairs = np.column_stack((order, spectrum_metadata.adduct_ids[order])).astype('<i8')
            if saved.get('observed_adduct_order_sha256') != hashlib.sha256(pairs.tobytes()).hexdigest():
                raise ValueError('Observed adduct order differs from the complete raw-query binding')
        observed_hash = hashlib.sha256()
        negative_counts = np.zeros(len(index), dtype=np.int64)
        batch_sizes = []
        for start in range(0, len(order), batch_size):
            queries = order[start:start + batch_size]
            batch_sizes.append(len(queries))
            molecules, positions, ptr = [], [], [0]
            for query in queries:
                if 'sampling' in settings:
                    sample = reference_structural_sample(index, int(query), negative_count=settings["negative_count"],
                                                         seed=seed, epoch=epoch)
                else:
                    sample = index.sample(int(query), negative_count=settings["negative_count"], seed=seed, epoch=epoch)
                negative_counts[query] = len(sample.molecule_indices)
                molecules.extend(sample.molecule_indices)
                positions.extend(sample.source_positions)
                ptr.append(len(molecules))
            for values in (queries, ptr, molecules, positions):
                observed_hash.update(len(values).to_bytes(8, "little"))
                observed_hash.update(np.asarray(values, dtype="<i8").tobytes())
        expected = {"stage": "stage2", "epoch": epoch, "seed": seed, "queries": len(index),
                    "unique_queries": len(index), "negative_samples": int(negative_counts.sum()),
                    "minimum_negatives": int(negative_counts.min()), "maximum_negatives": int(negative_counts.max()),
                    "queries_without_negatives": int((negative_counts == 0).sum()), "batch_sizes": batch_sizes,
                    "observed_query_sample_order_sha256": observed_hash.hexdigest()}
        if (any(saved[key] != value for key, value in expected.items())
                or not math.isfinite(saved["candidate_loss_query_mean"]) or saved["candidate_loss_query_mean"] < 0):
            raise ValueError("Candidate source sampling, coverage or statistics failed complete replay")
        logging.info("Replayed all %s training candidate queries for epoch %s", len(index), epoch)
    if any(sha256_file(path) != digest for path, digest in hashes.items() if path not in cache_payload_paths):
        raise ValueError("Candidate training input/artifact changed during replay")
    if candidate_graph_cache_state is not None:
        from SpecEmbedding.utils.candidate_graph_cache import verify_candidate_graph_cache_stable

        cache_after = verify_candidate_graph_cache_stable(candidate_graph_cache_state["binding"])
        if (cache_after != candidate_graph_cache_state["after"]
                or sha256_file(candidate_graph_cache_state["receipt_path"])
                != candidate_graph_cache_state["receipt_sha256"]):
            raise ValueError("Candidate graph-cache or post-training receipt changed during replay")
    return {"state": "verified_full_candidate_replay", "epochs": stage["stop_epoch"], "queries_per_epoch": len(index),
            "input_provenance": expected_provenance, "negative_sampling_replayed": True}, hashes
