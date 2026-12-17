"""Demonstrate the DTE using only local synthetic examples and a frozen model."""
import argparse
import json
from pathlib import Path
import secrets

import torch

import pipeline as p
from vault_dte import BLOCK, VaultDTE, validate


def check(condition, label):
    if not condition:
        raise RuntimeError(label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    run = args.run_dir or Path((p.ROOT / 'runs/latest_run.txt').read_text(encoding='utf-8').strip())
    test = json.loads((run / 'data_split.json').read_text(encoding='utf-8'))['splits']['test']
    if not 1 <= args.samples <= len(test):
        parser.error('Sample count outside test split')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        torch.set_num_threads(2)
    weights = run / 'best_model.pt'
    model = p.new_model(device)
    p.load_weights(model, weights, device)
    parity = p.cache_parity(model, device)
    check(parity['passed'], 'Incremental logits differ from full model')
    codec = VaultDTE(model)
    example = ['Demo-A', 'Demo-B', 'Demo-A']
    a, b = codec.encode(example), codec.encode(example)
    restored = codec.decode(a)
    check(a != b and restored == example == codec.decode(b), 'Randomized round trip failed')
    print('Input:', example, 'Seed bytes:', len(a), 'Restored:', restored, flush=True)
    print('Different seeds, same original: OK', flush=True)
    edges = [[' '], ['~' * 25, 'A'], ['X'] * 10]
    for v in edges:
        check(codec.decode(codec.encode(v)) == v, 'Boundary round trip failed')
    for i, vault in enumerate(test[:args.samples], 1):
        seed = codec.encode(vault)
        check(codec.decode(seed) == vault, f'Round trip failed at sample {i}')
        random_seed = secrets.token_bytes(BLOCK * len(vault))
        other = codec.decode(random_seed)
        validate(other)
        check(len(other) == len(vault), 'Count mismatch')
        if i == 1:
            check(codec.decode(random_seed) == other, 'Repeat decode failed')
            print('Random seed decoded. Entry lengths:', list(map(len, other)), flush=True)
        if i % 8 == 0 or i == args.samples:
            print(f'{i}/{args.samples} synthetic round trips and random decodes passed', flush=True)
    if args.report:
        p.write_json(args.report, {
            'scope': 'Synthetic data only. Functional checks, no encryption or security evaluation.',
            'run': run.name, 'checkpoint_sha256': p.digest(weights),
            'device': torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
            'torch': str(torch.__version__), 'cache_parity': parity, 'bytes_per_entry': BLOCK,
            'split': 'first N synthetic test vaults', 'N': args.samples,
            'exact_round_trips': args.samples, 'valid_random_decodes': args.samples,
            'random_decode_checks': 'entry count, length, printable ASCII',
            'boundary_round_trips': len(edges), 'two_distinct_seeds_restore_demo': True,
            'same_random_seed_decoded_twice': True
        })


if __name__ == '__main__':
    main()
