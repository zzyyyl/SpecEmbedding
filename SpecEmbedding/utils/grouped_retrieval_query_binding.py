"""Bind condition-only grouped manifests to the audited test input index."""


def validate_test_query_binding(index, manifest):
    """Return canonical target SMILES after checking the existing index binding.

    The grouped manifest carries official query conditions and order.  Canonical
    molecule strings and audited 2D identities remain in the prepared index; this
    helper only compares those stored fields and never derives a new identity.
    """
    queries = manifest.get('queries') if isinstance(manifest, dict) else None
    sequences = index.get('sequences') if isinstance(index, dict) else None
    metadata = index.get('query_metadata') if isinstance(index, dict) else None
    if (not isinstance(queries, list) or not isinstance(sequences, list)
            or not isinstance(metadata, list)
            or len(queries) != len(sequences) or len(queries) != len(metadata)):
        raise ValueError('Grouped test query binding requires complete manifest, sequence, and metadata rows')

    targets = []
    for position, (query, sequence, row) in enumerate(zip(queries, sequences, metadata, strict=True)):
        query_id = query.get('query_id') if isinstance(query, dict) else None
        indexed_query_id = row.get('query_id') if isinstance(row, dict) else None
        if (not isinstance(query_id, str) or not query_id
                or indexed_query_id != query_id):
            raise ValueError(f'Grouped test query identity/order differs at position {position}')
        sequence_smiles = sequence.get('smiles') if isinstance(sequence, dict) else None
        target_smiles = row.get('target_smiles') if isinstance(row, dict) else None
        target_identity = row.get('target_identity_2d') if isinstance(row, dict) else None
        if (not isinstance(sequence_smiles, str) or not sequence_smiles
                or not isinstance(target_smiles, str) or not target_smiles
                or not isinstance(target_identity, str) or not target_identity):
            raise ValueError(f'Grouped test canonical target fields are incomplete at query {query_id!r}')
        if sequence_smiles != target_smiles:
            raise ValueError(f'Grouped test canonical target SMILES differ at query {query_id!r}')
        targets.append(target_smiles)
    return targets
