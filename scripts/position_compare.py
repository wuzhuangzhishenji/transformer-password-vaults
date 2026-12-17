"""Paired evaluation. Only aggregate statistics leave the synthetic benchmark."""
import argparse
from pathlib import Path
import csv
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from position_pilot import build, read_data, OUTPUT, p, SEP, MAX_CHARS, VAL
from vault_dte import VaultDTE, validate, BLOCK

REPS = [1901, 1902, 1903]
GROUPS = {'all': (2, 10), '2': (2, 2), '3-4': (3, 4), '5-10': (5, 10)}


@torch.no_grad()
def sample(model, sizes, uniforms, device):
    # Common variates indexed by entry and local position, independent of when
    # each model ends the previous entry. Do not persist generated strings.
    n, bound = len(sizes), max(sizes) * (MAX_CHARS + 1)
    cache = model.transformer_encoder.create_kv_cache(n, bound, torch.float32, device)
    ids = torch.arange(n, device=device)
    targets = torch.tensor(sizes, device=device)
    token = torch.full((n, 1), SEP, dtype=torch.long, device=device)
    slot = torch.zeros_like(ids)
    char = torch.zeros_like(ids)
    history = []
    for pos in range(bound):
        logit = model.cached_logits(token, cache, pos)[:, -1, 1:SEP+1].float()
        logit[:, -1].masked_fill_(char.eq(0), -torch.inf)
        cdf = logit.softmax(1).cumsum(1)
        cdf[:, -1] = 1.
        u = uniforms[ids, slot.clamp_max(uniforms.size(1)-1), char]
        value = 1 + (cdf <= u[:, None]).sum(1)
        value = torch.where((char == MAX_CHARS) | (slot >= targets), SEP, value)
        token = value[:, None]
        history.append(value)
        slot = slot + value.eq(SEP)
        char = torch.where(value == SEP, 0, char+1)
        if pos % 8 == 7 and bool((slot >= targets).all()):
            break
    output = []
    for count, row in zip(sizes, torch.stack(history, 1).tolist()):
        strings, acc = [], []
        for t in row:
            if t == SEP:
                strings.append(''.join(acc))
                acc = []
                if len(strings) == count:
                    break
            else:
                acc.append(chr(t+31))
        validate(strings)
        if len(strings) != count:
            raise ValueError('Missing entry')
        output.append(strings)
    return output


def stats(v):
    unique = sorted(set(v))
    pairs = len(unique) * (len(unique)-1) // 2
    near = sum(10*p.edit_distance(a, b) <= 3*max(len(a), len(b))
               for i, a in enumerate(unique) for b in unique[:i])
    return [near, pairs, 1-len(unique)/len(v), sum(map(len, v)), len(v)]


def summarize(x):
    near, pairs, reuse, chars, count = x.reshape(-1, 5).sum(0)
    return dict(near_pct=100*near/pairs, reuse_pct=100*reuse/np.prod(x.shape[:-1]),
                mean_length=chars/count, near_pairs=int(near), distinct_pairs=int(pairs))


def compare(matrix, sizes):
    results = {}
    for group, (a, b) in GROUPS.items():
        mask = (sizes >= a) & (sizes <= b)
        sub = {k: v[:, mask] for k, v in matrix.items()}
        agg = {k: summarize(v) for k, v in sub.items()}
        # Resample matched vault indices as units, keeping the three draws together.
        rng = np.random.default_rng(703)
        idx = rng.integers(0, mask.sum(), (2000, mask.sum()))
        delta = (sub['B'] - sub['A']).mean(0)
        avg = {k: v.mean(0) for k, v in sub.items()}
        def fraction(key):
            sums = avg[key][idx, :2].sum(1)
            return 100*sums[:, 0]/sums[:, 1]
        diff = fraction('B') - fraction('A')
        results[group] = dict(n_reference=int(mask.sum()), **agg,
            near_B_minus_A_pp=agg['B']['near_pct']-agg['A']['near_pct'],
            near_B_minus_A_95pct_bootstrap_pp=np.quantile(diff,[.025,.975]).tolist(),
            reuse_B_minus_A_pp=float(delta[:, 2].mean()*100))
    return results


@torch.no_grad()
def nll_pair(models, vaults, device):
    records = []
    for i in range(0, len(vaults), 16):
        x = p.make_batch(vaults[i:i+16], device)
        target = x[:, 1:]
        counts = target.ne(0).sum(1)
        sums = []
        for model in models:
            logits = model.get_logits(x[:, :-1])
            sums.append(F.cross_entropy(logits.transpose(1,2), target, ignore_index=0,
                                        reduction='none').sum(1))
        records.extend(torch.stack([counts, *sums], 1).tolist())
    rows = np.array(records)
    tokens, a, b = rows.sum(0)
    idx = np.random.default_rng(606).integers(0, len(rows), (2000, len(rows)))
    c, aa, bb = rows[idx].sum(1).T
    return dict(tokens=int(tokens), A=a/tokens, B=b/tokens, B_minus_A=(b-a)/tokens,
                paired_95pct_bootstrap=np.quantile((bb-aa)/c,[.025,.975]).tolist())


def run(out):
    started = time.monotonic()
    device = torch.device('cuda')
    data, env = read_data()
    cfg = json.loads((out / 'config.json').read_text('utf8'))
    training = json.loads((out / 'training.json').read_text('utf8'))
    if cfg['checkpoint_sha256'] != env['checkpoint'] or cfg['split_sha256'] != env['split']:
        raise ValueError('Checkpoint or split mismatch')
    test = sorted(data['test'][1024:2048], key=len)
    if len(test) != VAL:
        raise ValueError('Missing independent holdout')
    model = build(device)
    model.extra.load_state_dict(torch.load(out/'position_only.pt', map_location=device, weights_only=True))
    models = {'A': model.base, 'B': model}
    for name, net in models.items():
        if not p.cache_parity(net, device)['passed']:
            raise RuntimeError('KV mismatch for ' + name)
    nll = nll_pair(models.values(), test, device)
    print('Fresh holdout NLL:', nll, flush=True)
    sizes = np.array(list(map(len, test)))
    matrix = {'reference': np.array([[stats(v) for v in test]])}
    runs = []
    for seed in REPS:
        samples = {k: [] for k in models}
        rng = torch.Generator(device=device).manual_seed(seed)
        for first in range(0, len(test), 128):
            shape = sizes[first:first+128].tolist()
            u = torch.rand((len(shape), max(shape), MAX_CHARS+1), generator=rng, device=device)
            for k, net in models.items():
                generated = sample(net, shape, u, device)
                samples[k].extend(stats(v) for v in generated)
        for k, values in samples.items():
            matrix.setdefault(k, []).append(values)
            runs.append(dict(seed=seed, model=k, **summarize(np.array(values))))
        print('Draw', seed, runs[-2:], flush=True)
    matrix = {k: np.array(v) for k, v in matrix.items()}
    comparisons = compare(matrix, sizes)
    with (out/'draws.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]))
        writer.writeheader()
        writer.writerows(runs)
    codec = VaultDTE(model)
    probes = [next(v for v in test if len(v)==size) for size in range(2,11)]
    probes += [['A'], ['X'*25, ' ', 'X'*25], ['Demo-A','Demo-B','Demo-A']]
    for vault in probes:
        seed = codec.encode(vault)
        if len(seed) != BLOCK*len(vault) or codec.decode(seed) != vault:
            raise ValueError('DTE round trip failed')
    result = dict(scope='synthetic data only; functional evaluation, no security conclusions',
        A='original trained model', B='frozen A + entry and local embeddings', selection=training,
        split='test[1024:2048] (zero-based, half-open)', pairing='same sizes and uniforms',
        sampling='FP32 softmax, temperature 1, printable ASCII, nonempty, forced end at 25',
        seeds=REPS, nll=nll, groups=comparisons, dte_B_passed=len(probes),
        dte_B_cases='one per size 2..10 + three edge cases', elapsed_s=time.monotonic()-started,
        position_sha256=p.digest(out/'position_only.pt'))
    p.write_json(out/'comparison.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    run(parser.parse_args().out)
