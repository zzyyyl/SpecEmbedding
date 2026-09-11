"""Complete-query original-spectrum pretraining, without validation selection."""

import logging
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from SpecEmbedding.data.datasets_pretrain_full import FullSpectrumPairDataset, SpectrumPairBatch, spectrum_pair_collate
from SpecEmbedding.loss import SupConLoss
from SpecEmbedding.models import SiameseModel
from SpecEmbedding.utils.fulltrain import sha256_file
from SpecEmbedding.utils.spectrum_pretraining import (
    expanded_spectrum_config,
    learning_rate_multiplier,
    pretraining_source_files,
    pretraining_versions,
    require,
    tensor_state_digest,
    validate_pretraining_settings,
    write_json,
)


def seed_pretraining_worker(_):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def train_spectrum_pretraining(dataset, *, settings, spectrum_config, inputs, output, device, formal=False):
    """Formal calls require strict CUDA; small direct CPU calls are synthetic only."""
    validate_pretraining_settings(settings)
    device, output = torch.device(device), Path(output).resolve()
    require(isinstance(dataset, FullSpectrumPairDataset) and len(dataset) == inputs['train_queries']
            and dataset.seed == inputs['seed'] == settings['seed'], 'Pretraining dataset/count/seed mismatch')
    require(dataset.augment_config == inputs['augmentation'], 'Pretraining augmentation differs from its bound input')
    require(not output.exists(), 'Pretraining requires a new output directory')
    if formal:
        require(device.type == 'cuda' and device.index is not None
                and os.environ.get('SPECEMBEDDING_REQUIRE_CUDA') == '1', 'Formal pretraining requires strict explicit CUDA')
        require(inputs['split_counts'] == {'train': 194119, 'val': 19429, 'test': 17556}
                and len(dataset) == 194119, 'Formal pretraining requires all v1.5 training queries')
    else:
        require(device.type == 'cpu', 'Synthetic pretraining is restricted to CPU')
    specification = expanded_spectrum_config(spectrum_config)
    sources = pretraining_source_files()
    output.mkdir(parents=True)
    (output / 'resources').mkdir()
    (output / 'pairing').mkdir()
    write_json(output / 'inputs.json', inputs)
    with (output / 'train.log').open('x') as handle:
        handle.write('Original-spectrum full-query pretraining; fixed last epoch selection.\n')
    try:
        torch.manual_seed(settings['seed'])
        np.random.seed(settings['seed'])
        random.seed(settings['seed'])
        model = SiameseModel(**specification).to(device)
        initial_digest = tensor_state_digest(model.state_dict())
        generator = torch.Generator().manual_seed(settings['seed'])
        loader = DataLoader(dataset, batch_size=settings['batch_size'], shuffle=True, drop_last=False,
                            num_workers=settings['num_workers'], persistent_workers=False,
                            collate_fn=spectrum_pair_collate, worker_init_fn=seed_pretraining_worker,
                            generator=generator)
        total_steps = len(loader) * settings['epochs']
        warmup_steps = int(total_steps * settings['warmup_fraction'])
        criterion = SupConLoss(device, **settings['loss'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            lambda step: learning_rate_multiplier(step, total_steps, warmup_steps))
        labels_by_identity = {key: i for i, key in enumerate(dataset._keys)}
        expected_labels = torch.tensor([labels_by_identity[key] for key in dataset.identities])
        records, step = [], 0
        for epoch in range(1, settings['epochs'] + 1):
            dataset.set_epoch(epoch)
            model.train()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = time.monotonic()
            seen = torch.zeros(len(dataset), dtype=torch.long)
            order, sizes, learning_rates, loss_sum = [], [], [], 0.
            for batch in loader:
                require(isinstance(batch, SpectrumPairBatch), 'Pretraining loader returned an unbound batch')
                raw, partner, augmented = batch.raw_queries, batch.partner_queries, batch.augmented
                n = len(raw)
                require(raw.dtype == partner.dtype == batch.labels.dtype == torch.long
                        and raw.shape == partner.shape == batch.labels.shape == augmented.shape == (n,)
                        and augmented.dtype == torch.bool and n > 0
                        and raw.device.type == partner.device.type == 'cpu'
                        and raw.min() >= 0 and raw.max() < len(dataset)
                        and partner.min() >= 0 and partner.max() < len(dataset), 'Invalid pretraining batch identities')
                require(torch.equal(expected_labels[raw], batch.labels)
                        and torch.equal(expected_labels[raw], expected_labels[partner]), 'Pretraining positives crossed identities')
                require(batch.mz.shape == batch.intensity.shape == batch.mask.shape == (n, 2, inputs['tokenizer_config']['max_len'])
                        and torch.isfinite(batch.mz).all() and torch.isfinite(batch.intensity).all()
                        and batch.mask.dtype == torch.bool, 'Invalid or non-finite pretraining views')
                seen.index_add_(0, raw, torch.ones_like(raw))
                require(bool((seen[raw] <= 1).all()), 'Pretraining loader repeated an anchor')
                order.append(torch.stack((raw, partner, augmented.long()), dim=1).numpy())
                sizes.append(n)
                learning_rates.append(optimizer.param_groups[0]['lr'])
                optimizer.zero_grad(set_to_none=True)
                mz, intensity, mask = (value.to(device) for value in (batch.mz, batch.intensity, batch.mask))
                features = torch.stack([model(mz[:, view], intensity[:, view], mask[:, view]) for view in range(2)], dim=1)
                loss = criterion(features, batch.labels.to(device))
                require(bool(torch.isfinite(loss)), 'Non-finite pretraining loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip_norm'], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                loss_sum += float(loss.detach()) * n
                step += 1
            require(bool((seen == 1).all()) and len(sizes) == len(loader), 'Incomplete full-query pretraining epoch')
            require(all(torch.isfinite(value).all() for value in model.state_dict().values()), 'Non-finite pretraining model')
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            seconds = time.monotonic() - started
            order_path = output / 'pairing' / f'epoch{epoch:03d}.npy'
            with order_path.open('xb') as handle:
                np.save(handle, np.concatenate(order), allow_pickle=False)
            record = {'epoch': epoch, 'train_queries': int(seen.sum()), 'unique_queries': int((seen == 1).sum()),
                'views': int(seen.sum()) * 2, 'steps_completed': step, 'batch_sizes': sizes,
                'learning_rates': learning_rates, 'train_loss_query_mean': loss_sum / len(dataset),
                'device': str(device), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'formal_training': formal, 'parameter_count': sum(p.numel() for p in model.parameters()),
                'train_seconds': seconds, 'queries_per_second': len(dataset) / seconds,
                'cpu_main_process_lifetime_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
                'pairing_file': order_path.name, 'pairing_sha256': sha256_file(order_path)}
            write_json(output / 'resources' / f'epoch{epoch:03d}.json', record)
            records.append(record)
            with (output / 'train.log').open('a') as handle:
                handle.write(f"epoch={epoch} train_queries={len(dataset)} loss={record['train_loss_query_mean']} seconds={seconds}\n")
            logging.info('Spectrum pretraining epoch %s complete: queries=%s loss=%s seconds=%.2f',
                         epoch, len(dataset), record['train_loss_query_mean'], seconds)
        require(step == total_steps and scheduler.last_epoch == total_steps, 'Pretraining optimizer budget incomplete')
        require(all(sha256_file(path) == digest for path, digest in sources.items()), 'Pretraining source changed during training')
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        require(tensor_state_digest(state) != initial_digest, 'Pretraining weights did not change')
        with (output / 'model.pth').open('xb') as handle:
            torch.save(state, handle)
        result = {'state': 'training_complete_pending_audit', 'formal_training': formal, 'device': str(device),
                  'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'settings': settings, 'spectrum_config': specification, 'inputs': inputs,
                  'runtime_versions': pretraining_versions(),
                  'source_sha256': sources, 'initial_tensor_state_sha256': initial_digest,
                  'checkpoint_sha256': sha256_file(output / 'model.pth'), 'selected_epoch': settings['epochs'],
                  'total_steps': total_steps, 'warmup_steps': warmup_steps,
                  'resources': [f'resources/epoch{record["epoch"]:03d}.json' for record in records]}
        write_json(output / 'training_complete.json', result)
        return result
    except BaseException as error:
        write_json(output / 'failure.json', {'state': 'failed', 'exception': type(error).__name__, 'message': str(error)})
        raise
