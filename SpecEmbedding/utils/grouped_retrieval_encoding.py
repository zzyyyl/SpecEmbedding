"""Fresh dual-tower encoding with explicit partial execution records for every test query."""

import logging
import time

import torch
from torch.utils.data import DataLoader

from SpecEmbedding.data.datasets_eval import SpecSequenceDataset, mol_collate_fn
from SpecEmbedding.models_spectrum_conditioning import spectrum_conditioning_kind
from SpecEmbedding.utils.adduct_metadata import observed_adduct
from SpecEmbedding.utils.fingerprint_validation import ValidationFingerprints
from SpecEmbedding.utils.graph_fingerprint_validation import GraphFingerprintValidationMolecules
from SpecEmbedding.utils.grouped_retrieval import original_collision_energy
from SpecEmbedding.utils.grouped_retrieval_query_binding import validate_test_query_binding
from SpecEmbedding.utils.retrieval_validation import StrictValidationMolecules


def test_molecules(index, kind, *, graph_cache=None, fingerprint_cache=None,
                   graphormer_settings=None, graphormer_cache=None):
    if kind not in ('gine', 'fingerprint', 'gine_fingerprint', 'graphormer'):
        raise ValueError(f'Unknown formal molecular model type: {kind!r}')
    if (kind in ('fingerprint', 'gine_fingerprint')) != (fingerprint_cache is not None):
        raise ValueError('Molecular model and fixed fingerprint input disagree')
    if (kind in ('gine', 'gine_fingerprint', 'graphormer')) != (graph_cache is not None):
        raise ValueError('Molecular model and audited graph input disagree')
    if kind != 'graphormer' and (graphormer_settings is not None or graphormer_cache is not None):
        raise ValueError('Graphormer relation settings are only valid for a graphormer model')
    if kind == 'graphormer' and graphormer_settings is None:
        raise ValueError('Graphormer formal prediction requires explicit relation settings')
    if kind == 'fingerprint':
        return ValidationFingerprints(fingerprint_cache)
    if kind == 'gine_fingerprint':
        return GraphFingerprintValidationMolecules(index['mol_smiles'], fingerprint_cache, graph_cache)
    if kind == 'graphormer':
        return StrictValidationMolecules(
            index['mol_smiles'], graph_cache,
            graphormer_settings=graphormer_settings, graphormer_cache=graphormer_cache)
    return StrictValidationMolecules(index['mol_smiles'], graph_cache)


@torch.inference_mode()
def encode_test_scores(model, device, index, settings, *, molecules, model_kind, final_dim,
                       manifest, adduct_settings=None, spectrum_conditioning=None):
    """An execution exception ends GPU work; preserve prior usable scores and all failed rows.

    CPU is supported for synthetic unit tests; the formal entry must enforce explicit CUDA.
    No smaller-batch, CPU, or automatic retry fallback is performed after an exception.
    """
    expected_targets = validate_test_query_binding(index, manifest)
    model.eval()
    started = time.monotonic()
    n, width = index['candidate_indices'].shape
    scores = torch.full((n, width), float('nan'), dtype=torch.float32)
    predicted = torch.zeros((n, width), dtype=torch.bool)
    query_encoded = torch.zeros(n, dtype=torch.bool)
    failures = [None] * n
    count_molecules = len(index['mol_smiles'])
    embeddings = torch.zeros((count_molecules, final_dim), dtype=torch.float32)
    seen = torch.zeros(count_molecules, dtype=torch.bool)
    molecule_finite = torch.zeros(count_molecules, dtype=torch.bool)
    generator = torch.Generator().manual_seed(0)
    stage, offset, error = 'molecule_encoding', 0, None
    try:
        loader = DataLoader(molecules, batch_size=settings['mol_batch_size'],
                            num_workers=settings['num_workers'], shuffle=False, generator=generator,
                            **({} if model_kind == 'fingerprint' else {'collate_fn': mol_collate_fn}),
                            **({'multiprocessing_context': 'spawn'} if settings['num_workers'] else {}))
        molecule_offset = 0
        for batch_number, batch in enumerate(loader, 1):
            if batch is None:
                raise ValueError('An audited molecular input batch unexpectedly became empty')
            ids = torch.as_tensor(batch['indices'], dtype=torch.long, device='cpu')
            expected = torch.arange(molecule_offset, molecule_offset + len(ids), dtype=torch.long)
            if (ids.numel() == 0 or ids.min() < 0 or ids.max() >= count_molecules
                    or ids.unique().numel() != ids.numel() or not torch.equal(ids, expected)
                    or seen[ids].any()):
                raise ValueError('Molecule loader lost its complete unique input order')
            values = model.encode_mol(batch['mol_graph'].to(device), normalize=True).float().cpu()
            if values.shape != (len(ids), final_dim):
                raise ValueError('Molecular embedding dimension differs from selected construction')
            seen[ids] = True
            molecule_finite[ids] = torch.isfinite(values).all(dim=1)
            embeddings[ids] = torch.nan_to_num(values)
            molecule_offset += len(ids)
            if batch_number % 128 == 0:
                logging.info('Fresh test molecule encoding: %s/%s batches', batch_number, len(loader))
        if not seen.all():
            raise ValueError('Molecule loader did not visit every eligible test candidate')
        stage = 'spectrum_encoding_and_scoring'
        spectra = SpecSequenceDataset(index['sequences'])
        spec_loader = DataLoader(spectra, batch_size=settings['spec_batch_size'], num_workers=0,
                                 shuffle=False, generator=generator)
        for batch in spec_loader:
            size = len(batch['spec_mz'])
            expected_smiles = expected_targets[offset:offset + size]
            if list(batch.get('smiles', ())) != expected_smiles:
                raise ValueError('Spectrum loader lost the fixed official test query order')
            kwargs = {}
            if adduct_settings is not None:
                values = [observed_adduct(q['adduct'], adduct_settings)[1]
                          for q in manifest['queries'][offset:offset + size]]
                kwargs['adduct_ids'] = torch.tensor(values, dtype=torch.long, device=device)
            if spectrum_conditioning is not None:
                if adduct_settings is not None:
                    raise ValueError('Global spectrum conditioning cannot combine with peak-level adduct input')
                condition_kind = spectrum_conditioning_kind(spectrum_conditioning)
                ce_values, ce_known = [], []
                for query in manifest['queries'][offset:offset + size]:
                    ce = original_collision_energy(query['collision_energy_raw_text'])
                    ce_values.append(float(ce) if ce is not None else float('nan'))
                    ce_known.append(ce is not None)
                if condition_kind != 'ce_only':
                    kwargs['adduct_ids'] = torch.tensor(
                        [0 if q['adduct'] == spectrum_conditioning['adducts'][0]
                         else 1 if q['adduct'] == spectrum_conditioning['adducts'][1]
                         else spectrum_conditioning['adduct_unknown_id']
                         for q in manifest['queries'][offset:offset + size]], dtype=torch.long, device=device)
                kwargs['collision_energy'] = torch.tensor(ce_values, dtype=torch.float32, device=device)
                kwargs['collision_energy_known'] = torch.tensor(ce_known, dtype=torch.bool, device=device)
            spec = model.encode_spec(batch['spec_mz'].to(device), batch['spec_intensity'].to(device),
                                     batch['spec_mask'].to(device), normalize=True, **kwargs).float()
            if spec.shape != (size, final_dim):
                raise ValueError('Spectrum embedding dimension differs from selected construction')
            finite_query = torch.isfinite(spec).all(dim=1).cpu()
            ids = index['candidate_indices'][offset:offset + size]
            candidates = embeddings[ids.clamp_min(0)].to(device)
            values = torch.einsum('bd,bkd->bk', spec, candidates).cpu()
            available = (ids >= 0) & molecule_finite[ids.clamp_min(0)] & finite_query[:, None] & torch.isfinite(values)
            scores[offset:offset + size] = values.masked_fill(~available, float('nan'))
            predicted[offset:offset + size] = available
            query_encoded[offset:offset + size] = finite_query
            for local in range(size):
                if not finite_query[local]:
                    failures[offset + local] = 'nonfinite_query_embedding'
                elif ((ids[local] >= 0) & ~molecule_finite[ids[local].clamp_min(0)]).any():
                    failures[offset + local] = 'nonfinite_molecule_embedding'
                elif ((ids[local] >= 0) & ~torch.isfinite(values[local])).any():
                    failures[offset + local] = 'nonfinite_similarity_score'
            offset += size
        if offset != n:
            raise ValueError('Spectrum loader did not visit every official test query')
    except Exception as exc:
        # A global execution failure is not a dataset exclusion and never triggers another forward.
        error = {'stage': stage, 'type': type(exc).__name__, 'message': str(exc)}
        logging.exception('Test prediction failed; retaining the full query denominator')
        for i in range(offset, n):
            failures[i] = f'{stage}_aborted:{type(exc).__name__}'
    return {'scores': scores, 'candidate_predicted': predicted, 'query_encoded': query_encoded,
            'failure_reasons': failures, 'molecule_visited': seen, 'molecule_finite': molecule_finite,
            'execution_error': error, 'seconds': time.monotonic() - started}
