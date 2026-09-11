"""Raw-query population binding for uniform-identity candidate partition correction."""

import hashlib

import numpy as np

from SpecEmbedding.utils.training_candidates import TrainingCandidateIndex

PARTITION_CORRECTION = 'uniform_identity_population_v1'
PARTITION_LOSS_NAME = 'baseline_bidirectional_inbatch_plus_uniform_identity_partition_ce'


def uniform_negative_population(index):
    """Count identities directly from full metadata without changing sampler caches/RNG."""
    if type(index) is not TrainingCandidateIndex:
        raise ValueError('Partition correction requires the original uniform identity sampler')
    metadata = index.metadata
    by_target = []
    for row, target in enumerate(metadata['target_identity_2d']):
        identities = {metadata['mol_identity_2d'][int(molecule)]
                      for molecule in metadata['candidate_indices'][row] if molecule >= 0}
        identities.discard(target)
        by_target.append(len(identities))
    populations = np.asarray(by_target, dtype=np.int64)[metadata['query_target_rows']]
    if populations.shape != (len(index),) or (populations < 0).any() or (populations > 255).any():
        raise ValueError('Invalid complete top-256 negative identity populations')
    populations.setflags(write=False)
    return populations


def population_binding(populations):
    if (not isinstance(populations, np.ndarray) or populations.dtype != np.int64
            or populations.ndim != 1 or len(populations) == 0
            or (populations < 0).any() or (populations > 255).any()):
        raise ValueError('Population binding requires a complete nonempty int64 query array')
    return {'type': PARTITION_CORRECTION, 'queries': len(populations),
            'raw_query_population_sha256': hashlib.sha256(populations.astype('<i8').tobytes()).hexdigest(),
            'minimum_negative_identities': int(populations.min()),
            'maximum_negative_identities': int(populations.max()),
            'sum_negative_identities': int(populations.sum())}
