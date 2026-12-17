"""Two-process functional experiment on the frozen synthetic test split."""
import argparse
import csv
import json
from pathlib import Path
import platform
import random
import secrets
import statistics
import subprocess
import sys
from time import perf_counter

import torch
import pipeline as p
from vault_dte import BLOCK, VaultDTE, validate

RUN = p.ROOT / 'runs' / '20261128_164307_c1a19d'
DEMO = ['Demo-A', 'Demo-B', 'Demo-A']


def fingerprint(run, device):
    return dict(checkpoint=p.digest(run / 'best_model.pt'),
                split=p.digest(run / 'data_split.json'),
                codec=p.digest(Path(__file__).with_name('vault_dte.py')),
                torch=str(torch.__version__), python=platform.python_version(),
                device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu')


def load(run, device):
    if device.type == 'cpu':
        torch.set_num_threads(2)
    model = p.new_model(device)
    p.load_weights(model, run / 'best_model.pt', device)
    if not p.cache_parity(model, device)['passed']:
        raise RuntimeError('KV cache check failed')
    return VaultDTE(model)


def timed(fn, arg):
    start = perf_counter()
    value = fn(arg)
    return value, round(1000 * (perf_counter() - start), 3)


def encode(run, out, data, indices, env, device):
    out.mkdir(parents=True, exist_ok=False)
    codec = load(run, device)
    rows = []
    with (out / 'encoded.bin').open('xb') as encoded, (out / 'random.bin').open('xb') as noise:
        for i, idx in enumerate(indices, 1):
            vault = data[idx]
            seed, ms = timed(codec.encode, vault)
            if len(seed) != BLOCK * len(vault):
                raise RuntimeError('Invalid block size')
            rows.append(dict(index=idx, entries=len(vault), offset=encoded.tell(),
                             size=len(seed), encode_ms=ms))
            encoded.write(seed)
            noise.write(secrets.token_bytes(len(seed)))
            if i % 16 == 0 or i == len(indices):
                print(f'Encoded {i}/{len(indices)}', flush=True)
    for name in ['demo1.bin', 'demo2.bin']:
        (out / name).write_bytes(codec.encode(DEMO))
    p.write_json(out / 'manifest.json', dict(environment=env, run=run.name,
                 files={f.name: p.digest(f) for f in out.glob('*.bin')}, rows=rows))


def verify(run, out, data, env, device):
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    if env != manifest['environment']:
        raise RuntimeError('Model, dataset, codec or inference environment changed')
    for name in ('encoded.bin', 'random.bin', 'demo1.bin', 'demo2.bin'):
        if p.digest(out / name) != manifest['files'][name]:
            raise ValueError('File changed: ' + name)
    codec = load(run, device)
    a, b = [(out / name).read_bytes() for name in ('demo1.bin', 'demo2.bin')]
    restored = codec.decode(a)
    if a == b or restored != DEMO or codec.decode(b) != DEMO:
        raise RuntimeError('Demo failed')
    print('Two distinct saved seeds restored:', restored, flush=True)
    rows = manifest['rows']
    with (out / 'encoded.bin').open('rb') as encoded, (out / 'random.bin').open('rb') as noise:
        for i, row in enumerate(rows, 1):
            size = row['size']
            if encoded.tell() != row['offset'] or size != row['entries'] * BLOCK:
                raise ValueError('Invalid manifest')
            result, row['decode_ms'] = timed(codec.decode, encoded.read(size))
            row['exact'] = result == data[row['index']]
            seed = noise.read(size)
            other, row['random_ms'] = timed(codec.decode, seed)
            validate(other)
            row['valid'] = len(other) == row['entries']
            if i == 1 and codec.decode(seed) != other:
                raise RuntimeError('Inconsistent decoding')
            if i % 16 == 0 or i == len(rows):
                print(f'Checked {i}/{len(rows)}', flush=True)
        if encoded.read(1) or noise.read(1):
            raise ValueError('Unconsumed bytes')
    with (out / 'checks.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(scope='Synthetic DTE only. No encryption or security evaluation.',
                   environment=env, sample_count=len(rows), distinct_indices=len(set(r['index'] for r in rows)),
                   entries=sum(r['entries'] for r in rows), bytes=sum(r['size'] for r in rows),
                   exact=sum(r['exact'] for r in rows), valid_random=sum(r['valid'] for r in rows),
                   two_distinct_demo_seeds=True, first_random_repeatable=True,
                   mean_ms_per_vault={k:round(statistics.mean(r[k] for r in rows), 2)
                                      for k in ['encode_ms', 'decode_ms', 'random_ms']})
    p.write_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    if any(summary[k] != len(rows) for k in ('exact', 'valid_random', 'distinct_indices')):
        raise RuntimeError('See checks.csv for failed rows')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'encode', 'verify'])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--run-dir', default=RUN, type=Path)
    parser.add_argument('--samples', type=int, default=128)
    args = parser.parse_args()
    run, out = args.run_dir, args.out
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    env = fingerprint(run, device)
    count = json.loads((run / 'config.json').read_text(encoding='utf-8'))['test_samples']
    data = json.loads((run / 'data_split.json').read_text(encoding='utf-8'))['splits']['test'][:count]
    if args.action == 'verify':
        verify(run, out, data, env, device)
        return
    if not 1 <= args.samples <= len(data):
        parser.error('Invalid sample count')
    indices = sorted(random.Random(20261216).sample(range(len(data)), args.samples))
    encode(run, out, data, indices, env, device)
    if args.action == 'run':
        subprocess.run([sys.executable, '-X', 'utf8', __file__, 'verify',
                        '--out', str(out), '--run-dir', str(run)], check=True)


if __name__ == '__main__':
    main()
