"""Time-bounded original-architecture HoneyVault generation experiment.

Research output uses the released synthetic dataset. This is not a security
evaluation, a real-password corpus, or a reproduction of paper-level results.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import copy
import csv
from dataclasses import asdict, dataclass
import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor' / 'honeyvault'))
import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from core.transformer_pii_v2.model import TransformerPIIModel
from core.transformer_pii_v2.train_config import hparams
from util.transformer import gen_causal_mask


@dataclass
class Config:
    seed: int = 114514
    train_samples: int = 32768
    val_samples: int = 1024
    test_samples: int = 1024
    epochs: int = 3
    effective_batch: int = 32
    learning_rate: float = 1e-4
    warmup_ratio: float = .05
    validation_interval: int = 200
    generated_vaults: int = 1000
    temperature: float = 1.0
    device: str = 'cuda'
    smoke: bool = False


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_snapshot():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(snapshot):
    random.setstate(snapshot[0]); np.random.set_state(snapshot[1]); torch.set_rng_state(snapshot[2])
    if snapshot[3]: torch.cuda.set_rng_state_all(snapshot[3])


def canonical(vault):
    return tuple(sorted(vault))


def prepare_data(run, cfg):
    source = ROOT / 'data' / 'source' / 'synthetic_triples.txt'
    source_hash = digest(source)
    path = run / 'data_split.json'
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if saved['source_sha256'] != source_hash or saved['seed'] != cfg.seed:
            raise ValueError('Dataset or seed changed: create a new run.')
        splits = saved['splits']
    else:
        seen, vaults = set(), []
        rejected = Counter()
        total = 0
        with source.open(encoding='utf-8') as f:
            for line in f:
                total += 1
                fields = line.rstrip('\n').split('\t')
                if len(fields) % 3:
                    rejected['triple_format'] += 1
                    continue
                pw = fields[1::3]
                if not 2 <= len(pw) <= 10:
                    rejected['vault_size'] += 1
                    continue
                if any(not 1 <= len(s) <= 25 or any(not 32 <= ord(c) <= 126 for c in s) for s in pw):
                    rejected['password_format'] += 1
                    continue
                if 2 + sum(map(len, pw)) + len(pw) - 1 > 512:
                    rejected['sequence_length'] += 1
                    continue
                key = canonical(pw)
                if key in seen:
                    rejected['duplicate_vault'] += 1
                    continue
                seen.add(key)
                vaults.append(pw)
        random.Random(cfg.seed).shuffle(vaults)
        ntrain, nval = int(len(vaults) * .8), int(len(vaults) * .1)
        splits = {'train': vaults[:ntrain], 'validation': vaults[ntrain:ntrain + nval],
                  'test': vaults[ntrain + nval:]}
        saved = {'source_sha256': source_hash, 'seed': cfg.seed, 'source_rows': total,
                 'valid_unique_vaults': len(vaults), 'rejected': dict(rejected), 'splits': splits}
        write_json(path, saved)
    selected = {}
    for name, limit in [('train', cfg.train_samples), ('validation', cfg.val_samples), ('test', cfg.test_samples)]:
        if len(splits[name]) < limit:
            raise ValueError(f'Only {len(splits[name])} {name} samples, requested {limit}')
        selected[name] = splits[name][:limit]
    sets = {k: {canonical(v) for v in values} for k, values in splits.items()}
    assert not sets['train'] & sets['validation'] and not sets['train'] & sets['test']
    assert not sets['validation'] & sets['test']
    summary = {k: v for k, v in saved.items() if k != 'splits'}
    summary['partition_counts'] = {k: len(v) for k, v in splits.items()}
    summary['selected_counts'] = {k: len(v) for k, v in selected.items()}
    summary['identical_vault_overlap'] = 0
    summary['note'] = 'Individual passwords may overlap; synthetic data only.'
    write_json(run / 'data_report.json', summary)
    print('Data: ' + str(summary['selected_counts']), flush=True)
    return selected, saved['source_sha256']


def encode(vault, seed=None):
    passwords = list(vault)
    if seed is not None:
        random.Random(seed).shuffle(passwords)
    values = [96]
    for i, pw in enumerate(passwords):
        if i:
            values.append(96)
        values.extend(ord(c) - 31 for c in pw)
    values.append(96)
    return values


def make_batch(vaults, device, seeds=None):
    values = [encode(v, None if seeds is None else seeds[i]) for i, v in enumerate(vaults)]
    length = max(map(len, values))
    data = torch.zeros((len(values), length), dtype=torch.long, device=device)
    for i, row in enumerate(values):
        data[i, :len(row)] = torch.tensor(row, device=device)
    return data


class LocalModel(TransformerPIIModel):
    """Author model with an optional activation-recomputation forward path."""
    gradient_checkpointing = False

    def get_logits(self, tokens):
        if not self.gradient_checkpointing or not self.training:
            return super().get_logits(tokens)
        mask = gen_causal_mask(tokens.size(1), tokens.device)
        x = self.pos_encoder(self.embedding(tokens) * math.sqrt(self.d_model))
        for layer in self.transformer_encoder.layers:
            x = checkpoint(layer, x, src_mask=mask, is_causal=True, use_reentrant=False)
        if self.transformer_encoder.norm is not None:
            x = self.transformer_encoder.norm(x)
        return self.mlp(x)

    def cached_logits(self, tokens, cache, position):
        x = self.pos_encoder(self.embedding(tokens) * math.sqrt(self.d_model), position)
        mask = gen_causal_mask(position + tokens.size(1), tokens.device)[position:] if tokens.size(1) > 1 else None
        x = self.transformer_encoder.forward_last_v2(x, mask, cache, position)
        return self.mlp(x)


def new_model(device):
    model = LocalModel(copy.deepcopy(hparams), mode='normal').to(device)
    assert sum(p.numel() for p in model.parameters()) == 85205090
    return model


def precision_for(device):
    if device.type == 'cpu':
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(device, dtype):
    return torch.autocast('cuda', dtype=dtype) if device.type == 'cuda' else nullcontext()


def loss_sum(model, batch):
    logits = model.get_logits(batch[:, :-1])
    target = batch[:, 1:]
    return F.cross_entropy(logits.reshape(-1, model.ntoken), target.reshape(-1),
                           ignore_index=0, reduction='sum'), int((target != 0).sum().item())


@torch.no_grad()
def evaluate_loss(model, vaults, microbatch, device, dtype, deadline=float('inf')):
    model.eval()
    total, tokens = 0., 0
    for start in range(0, len(vaults), microbatch):
        if time.monotonic() >= deadline:
            return None
        batch = make_batch(vaults[start:start + microbatch], device)
        with autocast(device, dtype):
            loss, n = loss_sum(model, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite validation loss')
        total += loss.item()
        tokens += n
    return total / tokens


def lr_at(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup - 1)
    return .5 * (1 + math.cos(math.pi * min(1., progress)))


def make_optimizer(model, lr):
    # Non-fused AdamW is portable; AMP controls activations, weights stay fp32.
    return torch.optim.AdamW(model.parameters(), lr=lr, amsgrad=True, fused=False)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def resources(device):
    data = {'process_ram_mib': psutil.Process().memory_info().rss / 2**20,
            'available_ram_mib': psutil.virtual_memory().available / 2**20}
    if device.type == 'cuda':
        data.update({'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20,
                     'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20})
    return data


def benchmark(run, cfg, data, device, dtype, deadline):
    attempts = []
    longest = max(data['train'], key=lambda v: len(encode(v)))
    iterations = 4 if cfg.smoke else 50
    warmup = 1 if cfg.smoke else 10
    chosen = None
    for recompute in [False, True]:
        for micro in ([4, 2, 1] if not recompute else [1]):
            if time.monotonic() >= deadline:
                break
            model, optimizer = None, None
            try:
                seed_all(cfg.seed)
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                model = new_model(device)
                model.gradient_checkpointing = recompute
                model.train()
                optimizer = make_optimizer(model, cfg.learning_rate)
                scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
                # Stress the longest selected real sequence before timing ordinary samples.
                starts = [longest] * micro
                elapsed = 0.
                for i in range(warmup + iterations + 1):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Benchmark phase time limit reached')
                    rows = starts if i == 0 else [data['train'][(i * micro + j) % len(data['train'])] for j in range(micro)]
                    batch = make_batch(rows, device)
                    optimizer.zero_grad(set_to_none=True)
                    sync(device)
                    began = time.perf_counter()
                    with autocast(device, dtype):
                        loss, count = loss_sum(model, batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite benchmark loss')
                    scaler.scale(loss / count).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    sync(device)
                    if i > warmup:
                        elapsed += time.perf_counter() - began
                stats = resources(device)
                safe = device.type == 'cpu' or stats['peak_reserved_mib'] <= 6656
                per_sample = elapsed / (iterations * micro)
                row = {'microbatch': micro, 'activation_checkpointing': recompute,
                       'seconds_per_sample': per_sample, 'estimated_epoch_minutes':
                       per_sample * len(data['train']) / 60 * 1.25,
                       'memory_safe': safe, **stats}
                attempts.append(row)
                print('Benchmark: ' + json.dumps(row), flush=True)
                if safe:
                    chosen = row
                    break
            except torch.cuda.OutOfMemoryError:
                attempts.append({'microbatch': micro, 'activation_checkpointing': recompute, 'error': 'CUDA out of memory'})
            except TimeoutError as exc:
                attempts.append({'microbatch': micro, 'error': str(exc)})
                break
            finally:
                # Clear local references to tensors as well as the optimizer after OOM.
                model, optimizer = None, None
                for name in ['batch', 'loss', 'scaler']:
                    if name in locals():
                        if name == 'batch': batch = None
                        elif name == 'loss': loss = None
                        else: scaler = None
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
        if chosen:
            break
    result = {'attempts': attempts, 'selected': chosen,
              'proceed': bool(chosen and chosen['estimated_epoch_minutes'] <= 90),
              'recommendation': 'continue_local' if chosen and chosen['estimated_epoch_minutes'] <= 90 else 'use_cloud_or_extend_budget'}
    write_json(run / 'benchmark.json', result)
    return result


def save_checkpoint(path, model, optimizer, scaler, state, cfg, dataset_hash):
    payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
               'scaler': scaler.state_dict(), 'state': state, 'config': asdict(cfg),
               'dataset_sha256': dataset_hash, 'random_state': random.getstate(),
               'numpy_state': np.random.get_state(), 'torch_state': torch.get_rng_state(),
               'cuda_states': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    tmp = Path(str(path) + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_weights(model, path, device):
    saved = torch.load(path, map_location='cpu')
    model.load_state_dict(saved['model'], strict=True)
    del saved
    model.to(device).eval()


def train(run, cfg, data, dataset_hash, choice, device, dtype, deadline, resume=None, max_updates=None):
    seed_all(cfg.seed)
    model = new_model(device)
    model.gradient_checkpointing = choice['activation_checkpointing']
    optimizer = make_optimizer(model, cfg.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
    per_epoch = math.ceil(len(data['train']) / cfg.effective_batch)
    total_steps = per_epoch * cfg.epochs
    warmup = max(1, math.ceil(total_steps * cfg.warmup_ratio))
    state = {'epoch': 0, 'batch_position': 0, 'global_step': 0, 'best_val_loss': None,
             'no_improvement': 0, 'total_steps': total_steps, 'warmup_steps': warmup,
             'status': 'running', 'validation_before': None}
    if resume:
        loaded = torch.load(resume, map_location='cpu')
        if loaded['config'] != asdict(cfg) or loaded['dataset_sha256'] != dataset_hash:
            raise ValueError('Resume config/data differs from the saved run. Use its original config.')
        model.load_state_dict(loaded['model'], strict=True)
        optimizer.load_state_dict(loaded['optimizer'])
        for values in optimizer.state.values():
            for key, value in values.items():
                if isinstance(value, torch.Tensor) and key != 'step':
                    values[key] = value.to(device)
        scaler.load_state_dict(loaded['scaler'])
        state = loaded['state']
        random.setstate(loaded['random_state'])
        np.random.set_state(loaded['numpy_state'])
        torch.set_rng_state(loaded['torch_state'])
        if device.type == 'cuda' and loaded['cuda_states']:
            torch.cuda.set_rng_state_all(loaded['cuda_states'])
        del loaded
        print('Resumed at update ' + str(state['global_step']), flush=True)
    micro = choice['microbatch']
    if state['validation_before'] is None:
        before = evaluate_loss(model, data['validation'], micro, device, dtype, deadline)
        if before is None:
            raise TimeoutError('Not enough time for initial validation')
        state['validation_before'] = before
        state['best_val_loss'] = before
        torch.save({'model': model.state_dict(), 'config': asdict(cfg), 'global_step': state['global_step']}, run / 'best_model.pt')
        print(f'Validation before: {before:.6f}', flush=True)
    last_save = time.monotonic()
    stop = False
    history_path = run / 'training.csv'
    header = ['step', 'epoch', 'train_nll', 'validation_nll', 'learning_rate', 'elapsed_seconds', 'peak_allocated_mib', 'available_ram_mib']
    session_start = time.monotonic()
    pending_update_rng = None
    stop_requested = False
    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True
        print('Stop requested; finishing current update and saving...', flush=True)
    previous_signal = signal.signal(signal.SIGINT, request_stop)
    allow_final_save = True
    try:
        with history_path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            if stream.tell() == 0:
                writer.writeheader()
            while state['epoch'] < cfg.epochs and not stop:
                epoch = state['epoch']
                order = list(range(len(data['train'])))
                random.Random(cfg.seed + epoch).shuffle(order)
                while state['batch_position'] < len(order):
                    if time.monotonic() >= deadline or stop_requested:
                        state['status'] = 'interrupted' if stop_requested else 'time_limit'
                        stop = True
                        break
                    ids = order[state['batch_position']:state['batch_position'] + cfg.effective_batch]
                    pending_update_rng = rng_snapshot()
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    learning_rate = cfg.learning_rate * lr_at(state['global_step'], total_steps, warmup)
                    for group in optimizer.param_groups:
                        group['lr'] = learning_rate
                    token_count = sum(len(encode(data['train'][i])) - 1 for i in ids)
                    summed = 0.
                    # Checkpoint state advances only after a complete accumulated update.
                    for start in range(0, len(ids), micro):
                        group_ids = ids[start:start + micro]
                        batch = make_batch([data['train'][i] for i in group_ids], device,
                                           [cfg.seed + epoch * 1000003 + i for i in group_ids])
                        with autocast(device, dtype):
                            loss, _ = loss_sum(model, batch)
                        if not torch.isfinite(loss):
                            raise FloatingPointError('Non-finite training loss')
                        summed += loss.item()
                        scaler.scale(loss / token_count).backward()
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
                    if not torch.isfinite(norm):
                        raise FloatingPointError('Non-finite training gradient')
                    scaler.step(optimizer)
                    scaler.update()
                    state['global_step'] += 1
                    state['batch_position'] += len(ids)
                    pending_update_rng = None
                    val = None
                    if state['global_step'] % cfg.validation_interval == 0 or state['batch_position'] >= len(order):
                        val = evaluate_loss(model, data['validation'], micro, device, dtype, deadline)
                        if val is not None:
                            if val < state['best_val_loss']:
                                state['best_val_loss'] = val
                                state['no_improvement'] = 0
                                torch.save({'model': model.state_dict(), 'config': asdict(cfg),
                                            'global_step': state['global_step']}, run / 'best_model.pt')
                            else:
                                state['no_improvement'] += 1
                            last_save = 0
                    stats = resources(device)
                    writer.writerow({'step': state['global_step'], 'epoch': epoch + 1,
                                     'train_nll': summed / token_count, 'validation_nll': val,
                                     'learning_rate': learning_rate, 'elapsed_seconds': time.monotonic() - session_start,
                                     'peak_allocated_mib': stats.get('peak_allocated_mib', 0),
                                     'available_ram_mib': stats['available_ram_mib']})
                    stream.flush()
                    if state['global_step'] % 10 == 0 or val is not None or cfg.smoke:
                        print(f"Update {state['global_step']}/{total_steps} epoch={epoch + 1} loss={summed/token_count:.4f} val={val} lr={learning_rate:.3g}", flush=True)
                    if time.monotonic() - last_save >= 300:
                        save_checkpoint(run / 'latest_checkpoint.pt', model, optimizer, scaler, state, cfg, dataset_hash)
                        last_save = time.monotonic()
                    if state['no_improvement'] >= 3:
                        state['status'], stop = 'early_stopping', True
                        break
                    if max_updates is not None and state['global_step'] >= max_updates:
                        state['status'], stop = 'update_limit', True
                        break
                    if stop_requested:
                        state['status'], stop = 'interrupted', True
                        break
                if state['batch_position'] >= len(order):
                    state['epoch'] += 1
                    state['batch_position'] = 0
            if not stop:
                state['status'] = 'completed'
    except KeyboardInterrupt:
        state['status'] = 'interrupted'
        if pending_update_rng is not None:
            restore_rng(pending_update_rng)
        print('Interrupted: saving last completed update...', flush=True)
    except Exception:
        state['status'] = 'failed'
        # An optimizer failure may leave a partially applied update. Preserve
        # the previous known-good checkpoint rather than overwriting it.
        allow_final_save = False
        raise
    finally:
        # A second interrupt during saving should not corrupt the previous checkpoint.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if allow_final_save:
                save_checkpoint(run / 'latest_checkpoint.pt', model, optimizer, scaler, state, cfg, dataset_hash)
            write_json(run / 'training_state.json', state)
        finally:
            signal.signal(signal.SIGINT, previous_signal)
    print('Training state: ' + json.dumps(state), flush=True)
    del optimizer, scaler, model
    if device.type == 'cuda': torch.cuda.empty_cache()
    return state


@torch.no_grad()
def cache_parity(model, device):
    # The vendor DDP utility selects 'high' precision globally. Disable TF32
    # for parity and sampling so fused/full and incremental paths can be
    # compared at the stated fp32 tolerance.
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    tokens = torch.tensor([[96, 70, 77, 80, 88, 70, 83, 96]], device=device)
    expected = model.get_logits(tokens)
    cache = model.transformer_encoder.create_kv_cache(1, 32, torch.float32, device)
    actual = torch.cat([model.cached_logits(tokens[:, i:i+1], cache, i) for i in range(tokens.size(1))], dim=1)
    delta = (expected - actual).abs().max().item()
    return {'max_absolute_difference': delta,
            'passed': bool(torch.allclose(expected, actual, atol=1e-4, rtol=1e-4))}


@torch.no_grad()
def generate(run, cfg, data, device, deadline):
    seed_all(cfg.seed + 1)
    model = new_model(device)
    load_weights(model, run / 'best_model.pt', device)
    parity = cache_parity(model, device)
    print('KV cache parity: ' + json.dumps(parity), flush=True)
    use_cache = parity['passed']
    shape_rng = random.Random(cfg.seed + 2)
    rows, forced = [], 0
    began = time.monotonic()
    # Float32 generation makes parity checking straightforward and KV buffers small.
    for index in range(cfg.generated_vaults):
        if time.monotonic() >= deadline:
            break
        target_size = len(shape_rng.choice(data['test']))
        cache = model.transformer_encoder.create_kv_cache(1, 512, torch.float32, device) if use_cache else None
        tokens = torch.tensor([[96]], device=device)
        passwords, chars = [], []
        position = 0
        while len(passwords) < target_size:
            if time.monotonic() >= deadline:
                break
            if use_cache:
                logits = model.cached_logits(tokens[:, -1:], cache, position)[:, -1, :].float()
            else:
                logits = model.get_logits(tokens)[:, -1, :].float()
            logits[:, 0] = -math.inf
            logits[:, 97] = -math.inf
            if not chars:
                logits[:, 96] = -math.inf
            if len(chars) >= 25:
                value = 96
                forced += 1
            else:
                value = int(torch.multinomial((logits / cfg.temperature).softmax(-1), 1).item())
            if value == 96:
                passwords.append(''.join(chars))
                chars = []
            else:
                chars.append(chr(value + 31))
            tokens = torch.cat([tokens, torch.tensor([[value]], device=device)], dim=1)
            position += 1
        if len(passwords) != target_size:
            break
        rows.append({'vault_id': index + 1, 'passwords': passwords, 'checkpoint': 'best_model.pt'})
        if (index + 1) % 50 == 0 or cfg.smoke:
            print(f'Generated {index + 1}/{cfg.generated_vaults} vaults', flush=True)
    with (run / 'generated_vaults.jsonl').open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    with (run / 'generated_vaults.txt').open('w', encoding='utf-8') as f:
        for row in rows:
            f.write('\t'.join(row['passwords']) + '\n')
    info = {'requested': cfg.generated_vaults, 'completed': len(rows),
            'status': 'completed' if len(rows) == cfg.generated_vaults else 'time_limit',
            'forced_length_endings': forced, 'forced_ending_fraction': forced / max(1, sum(len(r['passwords']) for r in rows)),
            'temperature': cfg.temperature, 'cache': parity, 'used_cache': use_cache,
            'duration_seconds': time.monotonic() - began}
    write_json(run / 'generation_report.json', info)
    del model
    if device.type == 'cuda': torch.cuda.empty_cache()
    return rows, info


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1]


def distribution(vaults):
    import re
    passwords = [pw for v in vaults for pw in v]
    lengths, types = Counter(map(len, passwords)), Counter()
    for pw in passwords:
        types['digits' if pw.isdigit() else 'letters' if pw.isalpha() else 'letters_digits' if pw.isalnum() else 'with_symbols'] += 1
    pairs = similar = 0
    for vault in vaults:
        unique = sorted(set(vault))
        for i, a in enumerate(unique):
            for b in unique[i+1:]:
                pairs += 1
                similar += edit_distance(a, b) / max(len(a), len(b)) <= .3
    n = max(1, len(passwords))
    return {'vault_count': len(vaults), 'password_count': len(passwords),
            'length_distribution': {str(k): v / n for k, v in sorted(lengths.items())},
            'character_type_distribution': {k: v / n for k, v in types.items()},
            'mean_password_length': sum(map(len, passwords)) / n,
            'mean_within_vault_reuse': sum(1 - len(set(v)) / len(v) for v in vaults) / max(1, len(vaults)),
            'near_variant_fraction_of_distinct_pairs': similar / max(1, pairs),
            'digit_suffix_fraction': sum(bool(re.search(r'\d+$', p)) for p in passwords) / n,
            'letter_run_3_fraction': sum(bool(re.search(r'[A-Za-z]{3,}', p)) for p in passwords) / n}


def tv(a, b):
    return .5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys())


def unigram_nll(train_data, test_data):
    counts = Counter(x for v in train_data for x in encode(v)[1:])
    # Same 98-token alphabet and fixed additive smoothing, no test fitting.
    den = sum(counts.values()) + .1 * 98
    total = n = 0
    for v in test_data:
        for token in encode(v)[1:]:
            total -= math.log((counts[token] + .1) / den)
            n += 1
    return total / n


def assess(run, cfg, data, rows, info, device, dtype, microbatch, deadline):
    reference = distribution(data['test'])
    generated = [r['passwords'] for r in rows]
    stats = distribution(generated)
    train_pw = {p for v in data['train'] for p in v}
    train_vault = {canonical(v) for v in data['train']}
    flat = [p for v in generated for p in v]
    structure_ok = sum(2 <= len(v) <= 10 and all(1 <= len(p) <= 25 and all(32 <= ord(c) <= 126 for c in p) for p in v) for v in generated)
    scores = {'unigram_test_nll': unigram_nll(data['train'], data['test']),
              'initial_test_nll': None, 'trained_test_nll': None}
    model = None
    if time.monotonic() < deadline:
        seed_all(cfg.seed)
        model = new_model(device)
        scores['initial_test_nll'] = evaluate_loss(model, data['test'], microbatch, device, dtype, deadline)
        load_weights(model, run / 'best_model.pt', device)
        scores['trained_test_nll'] = evaluate_loss(model, data['test'], microbatch, device, dtype, deadline)
        del model
    result = {'scope': 'released synthetic-data generation experiment only', 'paper_results_reproduced': False,
              'reference': reference, 'generated': stats, 'token_prediction': scores,
              'structure_valid_fraction': structure_ok / max(1, len(rows)),
              'seen_train_password_fraction': sum(p in train_pw for p in flat) / max(1, len(flat)),
              'seen_train_vault_fraction': sum(canonical(v) in train_vault for v in generated) / max(1, len(generated)),
              'length_total_variation': tv(reference['length_distribution'], stats['length_distribution']),
              'character_type_total_variation': tv(reference['character_type_distribution'], stats['character_type_distribution']),
              'generation': info}
    trained = scores['trained_test_nll']
    result['learning_checks'] = {'beats_initial': None if trained is None or scores['initial_test_nll'] is None else trained < scores['initial_test_nll'],
                                 'beats_character_unigram': None if trained is None else trained < scores['unigram_test_nll']}
    write_json(run / 'evaluation.json', result)
    return result


def plot_report(run, result=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = run / 'training.csv'
    if path.exists():
        with path.open(encoding='utf-8') as f: records = list(csv.DictReader(f))
        if records:
            steps = [int(r['step']) for r in records]
            fig, axes = plt.subplots(2, 1, figsize=(9, 7))
            axes[0].plot(steps, [float(r['train_nll']) for r in records], alpha=.65, label='Training')
            vals = [r for r in records if r['validation_nll']]
            if vals: axes[0].plot([int(r['step']) for r in vals], [float(r['validation_nll']) for r in vals], 'o-', label='Validation')
            axes[0].set(ylabel='NLL per token', title='Original Transformer / synthetic data')
            axes[0].legend()
            axes[1].plot(steps, [float(r['learning_rate']) for r in records])
            axes[1].set(xlabel='Optimizer update', ylabel='Learning rate')
            fig.tight_layout(); fig.savefig(run / 'training_curves.png', dpi=150); plt.close(fig)
    if result and result['generated']['password_count']:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        keys = list(range(1, 26))
        for name, label in [('reference', 'Held-out synthetic data'), ('generated', 'Generated')]:
            axes[0].plot(keys, [result[name]['length_distribution'].get(str(k), 0) for k in keys], label=label)
        axes[0].set(xlabel='Password length', ylabel='Fraction'); axes[0].legend()
        metrics = ['mean_within_vault_reuse', 'near_variant_fraction_of_distinct_pairs', 'digit_suffix_fraction']
        x = np.arange(3)
        axes[1].bar(x - .18, [result['reference'][k] for k in metrics], .36, label='Held-out')
        axes[1].bar(x + .18, [result['generated'][k] for k in metrics], .36, label='Generated')
        axes[1].set_xticks(x, ['Reuse', 'Near variants', 'Digit suffix']); axes[1].legend()
        fig.tight_layout(); fig.savefig(run / 'distribution_comparison.png', dpi=150); plt.close(fig)


def chinese_report(run, metadata, result=None, error=None):
    cfg = metadata['config']
    state = json.loads((run / 'training_state.json').read_text(encoding='utf-8')) if (run / 'training_state.json').exists() else {}
    bench = json.loads((run / 'benchmark.json').read_text(encoding='utf-8')) if (run / 'benchmark.json').exists() else {}
    lines = ['# 本地口令库生成实验报告', '', '**仅使用作者附带合成数据；未复现论文的安全指标。**', '',
             f"运行状态：{metadata['status']}；模式：{'短流程验证' if cfg['smoke'] else '正式本地实验'}。",
             f"设备：{metadata['hardware']['device']}；模型：12层、768维、12个注意力头，85,205,090参数。", '',
             '## 数据与训练', '', f"实际计划使用训练／验证／测试口令库：{cfg['train_samples']}／{cfg['val_samples']}／{cfg['test_samples']}。",
             '按完整口令库去重再划分，单条口令可以跨组重复。没有使用测试集拟合模型或选择最佳权重。',
             f"已完成更新：{state.get('global_step', 0)}；训练状态：{state.get('status', '未开始')}。",
             f"初始验证NLL：{state.get('validation_before')}；最佳验证NLL：{state.get('best_val_loss')}。", '',
             '## 本机资源判断', '', '```json', json.dumps(bench.get('selected'), ensure_ascii=False, indent=2), '```',
             '显存不足或速度超预算才是租用更强服务器的直接证据；生成质量差还可能来自数据和训练设置。']
    if result:
        lines += ['', '## 生成与效果', '', f"生成完整口令库：{result['generation']['completed']}／{result['generation']['requested']}。",
                  f"格式合法比例：{result['structure_valid_fraction']:.2%}；达到25字符而强制结束的比例：{result['generation']['forced_ending_fraction']:.2%}。",
                  '格式约束由程序实施，不能视为模型已学会人类口令规律。',
                  f"口令长度分布总变差距离：{result['length_total_variation']:.4f}（越小越接近本次合成参照集）。",
                  f"生成口令在训练组中出现过的比例：{result['seen_train_password_fraction']:.2%}；完整库重合比例：{result['seen_train_vault_fraction']:.2%}。",
                  '', '字符预测对比（数值越低越好；空值表示时间不足未完成）：', '', '```json',
                  json.dumps(result['token_prediction'], ensure_ascii=False, indent=2), '```',
                  '近似变体定义为：不同口令对的编辑距离／较长口令长度 ≤ 0.3。复用率为每库 1−不同口令数／口令数，再按库平均。',
                  '', '## 未挑选的前20个生成样本', '', '```text']
        text_path = run / 'generated_vaults.txt'
        if text_path.exists(): lines += text_path.read_text(encoding='utf-8').splitlines()[:20]
        lines += ['```']
        checks = result['learning_checks']
        conclusion = '留出集预测优于随机初始化和字符频率基线，可继续研究生成分布；这不等于达到论文安全性。' if all(v is True for v in checks.values()) else '目前尚未同时确认优于随机模型和字符频率基线，需要检查训练进展、数据及生成分布。'
        lines += ['', '## 下一步判断', '', conclusion]
    if error: lines += ['', '## 异常', '', '```text', str(error), '```']
    lines += ['', '## 文件', '', '`generated_vaults.txt` 可直接查看；JSONL保存结构化样本；`evaluation.json`保存完整统计。',
              '`latest_checkpoint.pt`保存完整续训状态，`best_model.pt`用于生成。',
              '这是生成实验，未执行蜜加密正确性验证、DeBERTa区分攻击、在线猜测或蜜账号评估。',
              '生成内容仅供研究，不用作个人账号密码。']
    (run / '实验报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['all', 'benchmark', 'train', 'generate', 'evaluate'], default='all')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--resume')
    parser.add_argument('--budget-minutes', type=float, default=120)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--smoke', action='store_true', help='Short end-to-end verification, original architecture retained')
    parser.add_argument('--max-updates', type=int, help='Stop at this absolute update count; useful for validating resume')
    args = parser.parse_args()
    if not 0 < args.budget_minutes <= 120:
        parser.error('--budget-minutes must be in (0,120]')
    if args.device == 'cpu' and not args.smoke:
        parser.error('CPU is allowed only with --smoke; formal training requires CUDA')
    run = Path(args.run_dir).resolve(); run.mkdir(parents=True, exist_ok=True)
    cfg = Config(device=args.device, smoke=args.smoke)
    if args.smoke:
        cfg.train_samples, cfg.val_samples, cfg.test_samples = 64, 8, 8
        cfg.epochs, cfg.validation_interval, cfg.generated_vaults = 2, 1, 8
    config_path = run / 'config.json'
    if config_path.exists():
        stored = Config(**json.loads(config_path.read_text(encoding='utf-8')))
        if stored != cfg: raise ValueError('Run configuration differs. Reuse its --smoke and --device options.')
    else:
        write_json(config_path, asdict(cfg))
    if args.stage == 'all' and (run / 'training_state.json').exists() and not args.resume:
        raise ValueError('Existing training run: supply --resume or create a new run.')
    if args.stage == 'train' and (run / 'training_state.json').exists() and not args.resume:
        raise ValueError('Training already exists: supply --resume to continue.')
    device = torch.device(cfg.device)
    torch.set_num_threads(4)
    seed_all(cfg.seed)
    started = time.monotonic()
    total_budget = min(args.budget_minutes * 60, 300) if cfg.smoke else args.budget_minutes * 60
    deadline = started + total_budget
    metadata = {'status': 'running', 'paper_results_reproduced': False, 'config': asdict(cfg),
                'hardware': {'device': cfg.device, 'ram_bytes': psutil.virtual_memory().total},
                'python': platform.python_version(), 'torch': torch.__version__,
                'cuda_runtime': torch.version.cuda,
                'dependencies': {name: importlib.metadata.version(name) for name in ['numpy', 'pytorch-lightning', 'psutil']},
                'started_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                'command': sys.argv, 'budget_seconds': total_budget,
                'budget_note': 'Includes preparation, benchmark, training and evaluation; downloads excluded. Safe checkpoint writes may overrun slightly.'}
    result = None
    try:
        if cfg.device == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable. Run setup_local.ps1; CPU fallback is disabled.')
            metadata['hardware'].update({'device': torch.cuda.get_device_name(0),
                                         'vram_bytes': torch.cuda.get_device_properties(0).total_memory})
        dtype = precision_for(device)
        metadata['precision'] = str(dtype or torch.float32)
        source_manifest = json.loads((ROOT / 'vendor' / 'source_manifest.json').read_text(encoding='utf-8'))
        for relative, expected in source_manifest['files'].items():
            if digest(ROOT / 'vendor' / 'honeyvault' / relative) != expected:
                raise RuntimeError('Vendored author source changed: ' + relative)
        metadata['source_integrity_passed'] = True
        write_json(run / 'run.json', metadata)
        data, dataset_hash = prepare_data(run, cfg)
        if psutil.virtual_memory().available < 2 * 2**30:
            print('Notice: less than 2 GiB system RAM is currently available. Close unused applications before a long run.', flush=True)
        if psutil.disk_usage(str(ROOT)).free < 5 * 2**30:
            raise RuntimeError('Less than 5 GiB free disk space; checkpoint saving may fail.')
        bench_path = run / 'benchmark.json'
        if args.stage in ['all', 'benchmark'] and not args.resume:
            bench = benchmark(run, cfg, data, device, dtype, min(deadline, started + (60 if cfg.smoke else 600)))
        elif bench_path.exists():
            bench = json.loads(bench_path.read_text(encoding='utf-8'))
        else:
            raise ValueError('Run the benchmark stage first.')
        if args.stage == 'benchmark':
            metadata['status'] = 'benchmark_completed'
            return 0
        if not bench['proceed']:
            metadata['status'] = 'needs_resources_or_more_time'
            print('Resource test says not to start a long local run. See benchmark.json.', flush=True)
            return 0
        choice = bench['selected']
        if args.stage in ['all', 'train']:
            remaining = max(0., deadline - time.monotonic())
            reserve = min(1200., remaining / 6) if not cfg.smoke else min(60., remaining / 3)
            train_deadline = min(deadline - reserve, time.monotonic() + (90 * 60 if not cfg.smoke else 180))
            state = train(run, cfg, data, dataset_hash, choice, device, dtype, train_deadline, args.resume, args.max_updates)
            if state['status'] == 'interrupted':
                metadata['status'] = 'interrupted_checkpoint_saved'
                return 0
            if args.stage == 'train':
                metadata['status'] = state['status']
                return 0
        if args.stage in ['all', 'generate']:
            # Leave at least part of the remaining phase for held-out evaluation.
            remaining = max(0., deadline - time.monotonic())
            phase_deadline = min(deadline, time.monotonic() + 1200.)
            generation_deadline = phase_deadline - min(300., max(0., phase_deadline - time.monotonic()) * .3)
            rows, info = generate(run, cfg, data, device, generation_deadline)
        else:
            rows = [json.loads(line) for line in (run / 'generated_vaults.jsonl').read_text(encoding='utf-8').splitlines()]
            info = json.loads((run / 'generation_report.json').read_text(encoding='utf-8'))
        if args.stage in ['all', 'evaluate']:
            result = assess(run, cfg, data, rows, info, device, dtype, choice['microbatch'], deadline)
        metadata['status'] = 'completed' if info['status'] == 'completed' else 'partial_generation'
        return 0
    except KeyboardInterrupt:
        metadata['status'] = 'interrupted_checkpoint_saved' if (run / 'latest_checkpoint.pt').exists() else 'interrupted_before_checkpoint_available'
        return 130
    except Exception as exc:
        metadata['status'], metadata['error'] = 'failed', str(exc)
        (run / 'error.log').write_text(traceback.format_exc(), encoding='utf-8')
        traceback.print_exc()
        return 1
    finally:
        metadata['duration_seconds'] = time.monotonic() - started
        metadata['resources'] = resources(device) if cfg.device != 'cuda' or torch.cuda.is_available() else {}
        write_json(run / 'run.json', metadata)
        plot_report(run, result)
        chinese_report(run, metadata, result, metadata.get('error'))
        print('Finished: ' + metadata['status'], flush=True)
        print('Report: ' + str(run / '实验报告.md'), flush=True)


if __name__ == '__main__':
    sys.exit(main())
