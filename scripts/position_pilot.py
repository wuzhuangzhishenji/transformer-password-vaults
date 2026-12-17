"""Frozen-backbone ablation for the existing, synthetic-only local experiment."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
import pipeline as p
from vault_dte import MAX_CHARS, MAX_COUNT, SEP

BASE = p.ROOT / 'runs' / '20261128_164307_c1a19d'
OUTPUT = p.ROOT / 'results' / 'position_pilot_20261217'
SEED = 114514
TRAIN = 32768
VAL = 1024
BATCH = 32
RATE = 0.01
EPOCHS = 3


def read_data():
    info = json.loads((p.ROOT / 'results/dte_128_20261216/summary.json').read_text('utf8'))
    for name, key in [('best_model.pt', 'checkpoint'), ('data_split.json', 'split')]:
        if p.digest(BASE / name) != info['environment'][key]:
            raise ValueError('Original synthetic experiment changed: ' + name)
    data = json.loads((BASE / 'data_split.json').read_text('utf8'))['splits']
    return data, info['environment']


def positions(tokens):
    # Index of the entry being predicted and the number of characters seen.
    sep = tokens.eq(SEP)
    ix = torch.arange(tokens.size(1), device=tokens.device).expand_as(tokens)
    entry = sep.long().cumsum(1) - 1
    offset = ix - torch.where(sep, ix, 0).cummax(1).values
    return entry.clamp(0, MAX_COUNT - 1), offset.clamp_max(MAX_CHARS)


class Stream:
    def __init__(self, encoder):
        self.encoder = encoder

    def create_kv_cache(self, n, length, dtype, device):
        return [self.encoder.create_kv_cache(n, length, dtype, device),
                torch.full((n, 1), -1, dtype=torch.long, device=device),
                torch.zeros((n, 1), dtype=torch.long, device=device), 0]


class Structure(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.ntoken = base.ntoken
        dim = base.d_model
        self.extra = nn.ModuleDict(dict(entry=nn.Embedding(MAX_COUNT, dim),
                                        offset=nn.Embedding(MAX_CHARS + 1, dim)))
        for param in self.extra.parameters():
            nn.init.zeros_(param)
        self.transformer_encoder = Stream(base.transformer_encoder)

    def embed(self, tokens, idx, local, start):
        x = self.base.embedding(tokens) * math.sqrt(self.base.d_model)
        delta = self.extra.entry(idx) + self.extra.offset(local)
        return self.base.pos_encoder(x + delta * tokens.ne(0).unsqueeze(-1), start)

    def get_logits(self, tokens):
        x = self.embed(tokens, *positions(tokens), 0)
        mask = p.gen_causal_mask(tokens.size(1), tokens.device)
        x = self.base.transformer_encoder(x, mask, is_causal=True)
        return self.base.mlp(x)

    def cached_logits(self, tokens, cache, position):
        if position != cache[3] or tokens.size(1) != 1:
            raise ValueError('Expected contiguous one-token inference')
        sep = tokens.eq(SEP)
        cache[1] = (cache[1] + sep.long()).clamp(0, MAX_COUNT - 1)
        cache[2] = torch.where(sep, 0, cache[2] + 1).clamp_max(MAX_CHARS)
        cache[3] += 1
        x = self.embed(tokens, cache[1], cache[2], position)
        x = self.base.transformer_encoder.forward_last_v2(x, None, cache[0], position)
        return self.base.mlp(x)


def build(device):
    base = p.new_model(device)
    p.load_weights(base, BASE / 'best_model.pt', device)
    return Structure(base).to(device).eval()


def train(out):
    device = torch.device('cuda')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This pilot requires the original BF16 GPU setup')
    data, env = read_data()
    p.seed_all(SEED)
    model = build(device)
    if not p.cache_parity(model, device)['passed']:
        raise RuntimeError('Initial incremental check failed')
    trainset = data['train'][:TRAIN]
    val = sorted(data['validation'][:VAL], key=lambda v: len(p.encode(v)))
    if len(trainset) != TRAIN or len(val) != VAL:
        raise ValueError('Incomplete split')
    probe = p.make_batch(val[:8], device)
    with torch.no_grad():
        torch.testing.assert_close(model.get_logits(probe), model.base.get_logits(probe), atol=0, rtol=0)
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(base=BASE.name, checkpoint_sha256=env['checkpoint'], split_sha256=env['split'],
               seed=SEED, train=TRAIN, validation=VAL, epochs=EPOCHS, batch=BATCH,
               peak_lr=RATE, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
               parameter_count=sum(w.numel() for w in model.extra.parameters()), frozen_base=True,
               selection='lowest FP32 validation NLL among epochs 1..3; compare with untouched base')
    p.write_json(out / 'config.json', cfg)
    opt = torch.optim.AdamW(model.extra.parameters(), lr=RATE)
    total = EPOCHS * (TRAIN // BATCH)
    start = time.monotonic()
    ref = p.evaluate_loss(model.base, val, 16, device, None)
    print('Frozen model validation NLL', ref, flush=True)
    best, best_epoch, step = math.inf, 0, 0
    with (out / 'learning.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'step', 'train_nll', 'validation_nll', 'elapsed_s'])
        writer.writerow([0, 0, '', ref, time.monotonic() - start])
        for epoch in range(EPOCHS):
            # Same examples and within-vault permutations as the original run.
            order = list(range(TRAIN))
            rng = random.Random(SEED + epoch)
            rng.shuffle(order)
            order.sort(key=lambda i: len(p.encode(trainset[i])))
            batches = [order[i:i+BATCH] for i in range(0, TRAIN, BATCH)]
            rng.shuffle(batches)
            model.train()
            epoch_loss = epoch_tokens = 0
            for ids in batches:
                opt.param_groups[0]['lr'] = RATE * p.lr_at(step, total, round(.05 * total))
                tokens = p.make_batch([trainset[i] for i in ids], device,
                                      [SEED + epoch * 1000003 + i for i in ids])
                opt.zero_grad(set_to_none=True)
                with p.autocast(device, torch.bfloat16):
                    loss, n = p.loss_sum(model, tokens)
                (loss / n).backward()
                nn.utils.clip_grad_norm_(model.extra.parameters(), .5, error_if_nonfinite=True)
                opt.step()
                epoch_loss += loss.item()
                epoch_tokens += n
                step += 1
                if step % 128 == 0:
                    print(f'{step}/{total}, {time.monotonic()-start:.1f}s, '
                          f'peak {torch.cuda.max_memory_reserved()/2**20:.0f} MiB', flush=True)
            score = p.evaluate_loss(model, val, 16, device, None)
            writer.writerow([epoch+1, step, epoch_loss / epoch_tokens, score, time.monotonic() - start])
            f.flush()
            if score < best:
                best, best_epoch = score, epoch + 1
                torch.save(model.extra.state_dict(), out / 'position_only.pt')
            print(f'Epoch {epoch+1} validation NLL {score:.6f}', flush=True)
    p.write_json(out / 'training.json', dict(baseline=ref, best=best, selected_epoch=best_epoch,
                 seconds=time.monotonic()-start, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    train(parser.parse_args().out)
