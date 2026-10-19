"""Shared configuration guards for Graphormer training and relation caches."""

from SpecEmbedding.utils.graphormer_relations import GraphormerRelationCache, GraphormerRelationSettings

_GRAPHORMER_RELATION_RUNTIME_FIELDS = {
    "backend", "source_fingerprint", "schema_version", "cache_max_bytes",
}


def graphormer_relation_runtime_from_configured(configured, model_settings, location):
    """Build one explicitly bound relation cache from a train/eval config block."""
    if configured is None:
        raise ValueError(
            f"Graphormer requires {location} with explicit "
            "backend, source_fingerprint, schema_version and cache_max_bytes"
        )
    raw = configured.to_dict() if hasattr(configured, "to_dict") else configured
    if not isinstance(raw, dict) or set(raw) != _GRAPHORMER_RELATION_RUNTIME_FIELDS:
        raise ValueError(
            f"{location} must contain exactly backend, "
            "source_fingerprint, schema_version and cache_max_bytes"
        )
    source_fingerprint = raw["source_fingerprint"]
    if (not isinstance(source_fingerprint, str) or len(source_fingerprint) != 64
            or set(source_fingerprint) - set("0123456789abcdef")):
        raise ValueError("Graphormer relation source_fingerprint must be a lowercase SHA-256 digest")
    if type(raw["cache_max_bytes"]) is not int or raw["cache_max_bytes"] <= 0:
        raise ValueError("Graphormer relation cache_max_bytes must be a positive integer")
    relation_settings = GraphormerRelationSettings(
        max_distance=model_settings["max_distance"], max_degree=model_settings["max_degree"],
        max_hops=model_settings["max_hops"], backend=raw["backend"],
        source_fingerprint=source_fingerprint, schema_version=raw["schema_version"])
    cache = GraphormerRelationCache(relation_settings, max_bytes=raw["cache_max_bytes"])
    if cache.implementation_fingerprint != source_fingerprint:
        raise ValueError("Graphormer relation source_fingerprint differs from the loaded implementation")
    return relation_settings, cache


def validate_graphormer_recipe(*, batch_size, align_settings, candidate_settings,
                               augmentation_settings, score_pool_enabled):
    """Require the registered A33 training recipe for the new graph encoder."""
    if (
        batch_size != 128
        or align_settings.get("batching") != "mass_blocks"
        or align_settings.get("mass_block_size") != 32
        or align_settings.get("batch_size") != 128
        or candidate_settings.get("enabled") is not True
        or candidate_settings.get("negative_count") != 16
        or float(candidate_settings.get("loss_weight", float("nan"))) != 2.0
        or score_pool_enabled
        or "sampling" in candidate_settings
        or "partition_correction" in candidate_settings
        or augmentation_settings.get("edge_mask_mode") != "independent_rows"
        or float(augmentation_settings.get("node_drop_rate", float("nan"))) != 0.1
        or float(augmentation_settings.get("edge_mask_rate", float("nan"))) != 0.1
    ):
        raise ValueError(
            "Graphormer requires the registered A33 recipe: batch128, mass_blocks/32, "
            "natural 16 candidates with loss weight 2, and independent_rows 0.1/0.1 graph augmentation"
        )
