"""Matched auxiliary-loss trial on the fixed synthetic dataset only."""
import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from position_pilot import BASE, TRAIN, VAL, BATCH, SEED, EPOCHS, SEP, p, read_data

OUT = p.ROOT / 'results' / 'relation_pilot_20261217'
WEIGHTS = {'control': 0., 'aux05': .05, 'aux10': .1, 'aux20': .2}
TOP = 2
LR = 1e-5
HEAD_LR = 5e-4
LABELS = ['reuse', 'variant', 'other']


def relations(vault):
    # A label refers to the next full entry. No label is supplied as input.
    prev, labels = set(), []
    for text in vault:
        if prev:
            if text in prev:
                labels.append(0)
            elif any(10 * abs(len(text)-len(q)) <= 3*max(len(text),len(q)) and
                     10 * p.edit_distance(text, q) <= 3*max(len(text),len(q)) for q in prev):
                labels.append(1)
            else:
                labels.append(2)
        prev.add(text)
    return labels


def batch(vaults, device):
    tokens = p.make_batch(vaults, device)
    rows, cols, labels = [], [], []
    for i, v in enumerate(vaults):
        pos = 0
        for prev, label in zip(v, relations(v)):
            pos += 1 + len(prev)
            rows.append(i)
            cols.append(pos)
            labels.append(label)
    return tokens, torch.tensor([rows, cols, labels], dtype=torch.long, device=device)


def base_model(device):
    model = p.new_model(device)
    p.load_weights(model, BASE / 'best_model.pt', device)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def frozen_prefix(base, tokens):
    x = base.pos_encoder(base.embedding(tokens) * math.sqrt(base.d_model))
    mask = p.gen_causal_mask(tokens.size(1), tokens.device)
    for layer in base.transformer_encoder.layers[:-TOP]:
        x = layer(x, src_mask=mask, is_causal=True)
    return x, mask


class Branch(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.layers = copy.deepcopy(base.transformer_encoder.layers[-TOP:])
        self.mlp = copy.deepcopy(base.mlp)
        self.head = nn.Linear(base.d_model, 3)
        self.requires_grad_(True)

    def forward(self, x, mask, coords):
        for layer in self.layers:
            x = layer(x, src_mask=mask, is_causal=True)
        return self.mlp(x), self.head(x[coords[0], coords[1]])

    def install(self, base):
        for dest, src in zip(base.transformer_encoder.layers[-TOP:], self.layers):
            dest.load_state_dict(src.state_dict())
        base.mlp.load_state_dict(self.mlp.state_dict())


@torch.no_grad()
def validation(base, arms, vaults, device, weights=WEIGHTS):
    sums = {name: [0., 0.] for name in arms}
    n = m = 0
    for arm in arms.values():
        arm.eval()
    for i in range(0, len(vaults), 16):
        tokens, coords = batch(vaults[i:i+16], device)
        x, mask = frozen_prefix(base, tokens[:, :-1])
        target = tokens[:, 1:]
        n += target.ne(0).sum().item()
        m += coords.size(1)
        for name, arm in arms.items():
            logits, predictions = arm(x, mask, coords)
            sums[name][0] += F.cross_entropy(logits.transpose(1, 2), target, ignore_index=0,
                                              reduction='sum').item()
            sums[name][1] += F.cross_entropy(predictions, coords[2], reduction='sum').item()
    return {k: (v[0]/n, v[1]/m if weights[k] else None) for k, v in sums.items()}


def train(out, trial=None):
    device = torch.device('cuda' if trial is None else 'cpu')
    ntrain, nval = (TRAIN, VAL) if trial is None else (trial.ntrain, trial.nval)
    weights = WEIGHTS if trial is None else trial.weights
    if trial is None and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires original local BF16 environment')
    data, env = read_data()
    trainset = data['train'][:ntrain]
    val = sorted(data['validation'][:nval], key=lambda v: len(p.encode(v)))
    if len(trainset) != ntrain or len(val) != nval:
        raise ValueError('Incomplete split')
    if trial is None:
        p.seed_all(SEED)
    else:
        torch.random.default_generator.manual_seed(SEED)
    base = base_model(device)
    if base.transformer_encoder.norm is not None or not p.cache_parity(base, device)['passed']:
        raise RuntimeError('Unexpected backbone or incremental mismatch')
    prototype = Branch(base).to(device).eval()
    with torch.no_grad():
        tokens, coords = batch(val[:8], device)
        x, mask = frozen_prefix(base, tokens[:, :-1])
        logits, _ = prototype(x, mask, coords)
        torch.testing.assert_close(logits, base.get_logits(tokens[:, :-1]), atol=1e-4, rtol=1e-4)
    arms = {k: copy.deepcopy(prototype) for k in weights}
    del prototype
    opts = {k: torch.optim.AdamW([{'params': list(a.layers.parameters())+list(a.mlp.parameters()),
                                  'lr': LR}, {'params': a.head.parameters(), 'lr': HEAD_LR}])
            for k, a in arms.items()}
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(base=BASE.name, checkpoint_sha256=env['checkpoint'], split_sha256=env['split'],
               torch=str(torch.__version__), device=torch.cuda.get_device_name() if trial is None else 'cpu', seed=SEED,
               epochs=EPOCHS, train=ntrain, validation=nval, batch=BATCH, top_layers=TOP,
               lr=LR, aux_head_lr=HEAD_LR, weights=weights, labels=LABELS,
               selection='fixed three epochs for all arms, minimum final validation character NLL among aux arms',
               holdout='test[2048:3072]', generation_seeds=[2701,2702,2703])
    if trial is not None:
        cfg.update(trial.config)
    p.write_json(out / 'config.json', cfg)
    start = time.monotonic()
    ref = p.evaluate_loss(base, val, 16, device, None)
    print('Original validation NLL', ref, flush=True)
    total = EPOCHS * (ntrain // BATCH)
    step = 0
    with (out/'learning.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','step','arm','lambda','val_nll','val_relation_ce','elapsed_s'])
        writer.writerow([0,0,'original',0,ref,'',time.monotonic()-start])
        for epoch in range(EPOCHS):
            rng = random.Random(SEED+epoch)
            order = list(range(ntrain))
            rng.shuffle(order)
            order.sort(key=lambda i: len(p.encode(trainset[i])))
            chunks = [order[i:i+BATCH] for i in range(0, ntrain, BATCH)]
            rng.shuffle(chunks)
            for arm in arms.values():
                arm.train()
            counts = torch.zeros(3, device=device, dtype=torch.long)
            for ids in chunks:
                views = []
                for i in ids:
                    v = list(trainset[i])
                    random.Random(SEED + epoch*1000003 + i).shuffle(v)
                    views.append(v)
                tokens, coords = batch(views, device)
                counts += F.one_hot(coords[2], 3).sum(0)
                with p.autocast(device, torch.bfloat16):
                    features, mask = frozen_prefix(base, tokens[:, :-1])
                scale = p.lr_at(step, total, round(total*.05))
                for k, arm in arms.items():
                    opt = opts[k]
                    opt.param_groups[0]['lr'] = scale*LR
                    opt.param_groups[1]['lr'] = scale*HEAD_LR
                    opt.zero_grad(set_to_none=True)
                    # Matched dropout masks across all arms for each update.
                    if trial is None:
                        torch.cuda.manual_seed(SEED + step)
                    else:
                        torch.random.default_generator.manual_seed(SEED + step)
                    with p.autocast(device, torch.bfloat16):
                        logits, pred = arm(features, mask, coords)
                        loss = F.cross_entropy(logits.transpose(1,2), tokens[:, 1:], ignore_index=0)
                        if weights[k]:
                            aux = (F.cross_entropy(pred, coords[2]) if trial is None
                                   else trial.loss(k, pred, coords[2]))
                            loss = loss + weights[k]*aux
                    loss.backward()
                    nn.utils.clip_grad_norm_(arm.parameters(), .5, error_if_nonfinite=True)
                    opt.step()
                step += 1
                if step % (128 if trial is None else 8) == 0:
                    print(f'Step {step}/{total} {time.monotonic()-start:.1f}s', flush=True)
            scores = validation(base, arms, val, device, weights)
            for name, (nll, ce) in scores.items():
                writer.writerow([epoch+1,step,name,weights[name],nll,ce,time.monotonic()-start])
            f.flush()
            print('Epoch',epoch+1,'validation',scores,'counts',counts.tolist(),flush=True)
    winner = min((k for k in arms if weights[k]), key=lambda k: scores[k][0])
    for name in (['control', winner] if trial is None else list(arms)):
        torch.save(arms[name].state_dict(), out/(name+'.pt'))
    p.write_json(out/'training.json',dict(original_val=ref, final_validation=scores, selected=winner,
                 seconds=time.monotonic()-start, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if trial is None else None,
                 final_epoch_counts=counts.tolist(), updates=step, shared_trainable=sum(
                     x.numel() for x in list(arms[winner].layers.parameters())+list(arms[winner].mlp.parameters())),
                 auxiliary_parameters=sum(x.numel() for x in arms[winner].head.parameters())))
    print('Lowest auxiliary-arm validation NLL:',winner, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    train(parser.parse_args().out)
