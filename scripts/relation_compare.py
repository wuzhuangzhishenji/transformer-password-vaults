"""Independent aggregate evaluation of the synthetic multi-task pilot."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from position_compare import compare, sample, stats, summarize, nll_pair, MAX_CHARS
from relation_pilot import (p, OUT, VAL, LABELS, WEIGHTS, base_model, batch, Branch,
                            read_data, frozen_prefix, relations)
from vault_dte import BLOCK, VaultDTE


def classification(cm):
    cm = np.array(cm, dtype=np.int64)
    actual, predicted = cm.sum(1), cm.sum(0)
    tp = cm.diagonal()
    f1 = 2*tp/np.maximum(actual+predicted, 1)
    return dict(labels=LABELS, counts_actual=actual.tolist(), counts_predicted=predicted.tolist(),
                confusion_actual_by_predicted=cm.tolist(), accuracy=float(tp.sum()/cm.sum()),
                majority_accuracy=float(actual.max()/cm.sum()), macro_f1=float(f1.mean()),
                f1=f1.tolist(), recall=(tp/np.maximum(actual, 1)).tolist(),
                precision=(tp/np.maximum(predicted, 1)).tolist())


@torch.no_grad()
def check_head(base, arm, test, device):
    cm = torch.zeros((3, 3), dtype=torch.long, device=device)
    prob_sum = torch.zeros((3, 3), dtype=torch.float64, device=device)
    arm.eval()
    for i in range(0, len(test), 16):
        tokens, coords = batch(test[i:i+16], device)
        feats, mask = frozen_prefix(base, tokens[:, :-1])
        _, pred = arm(feats, mask, coords)
        truth = coords[2]
        prob_sum += torch.nn.functional.one_hot(truth, 3).double().T @ pred.double().softmax(1)
        cm += torch.bincount(truth*3+pred.argmax(-1), minlength=9).view(3, 3)
    result = classification(cm.tolist())
    result['mean_probability'] = (prob_sum.sum(0)/cm.sum()).tolist()
    result['mean_probability_by_true_class'] = (prob_sum/cm.sum(1,keepdim=True).clamp_min(1)).tolist()
    return result


def load_arm(out, key, device):
    net = base_model(device)
    arm = Branch(net).to(device).eval()
    arm.load_state_dict(torch.load(out/(key+'.pt'), map_location=device, weights_only=True))
    arm.install(net)
    return net.eval(), arm


def group_results(matrices, sizes, other):
    raw = compare({'reference':matrices['reference'], 'A':matrices[other],
                   'B':matrices['auxiliary']}, sizes)
    clean = {}
    for key, g in raw.items():
        clean[key] = dict(n_reference=g['n_reference'], reference=g['reference'],
                          **{other:g['A']}, auxiliary=g['B'],
                          near_diff_pp=g['near_B_minus_A_pp'],
                          near_diff_ci95_pp=g['near_B_minus_A_95pct_bootstrap_pp'],
                          reuse_diff_pp=g['reuse_B_minus_A_pp'])
    return clean


def next_counts(vaults):
    return np.bincount([y for v in vaults for y in relations(v)], minlength=3)


def check_dte(model, test):
    cases = [next(v for v in test if len(v) == i) for i in range(2, 11)]
    cases.extend([['A'], ['X'*25, ' ', 'X'*25], ['Demo-A','Demo-B','Demo-A']])
    codec = VaultDTE(model)
    for v in cases:
        encoded = codec.encode(v)
        if len(encoded) != BLOCK * len(v) or codec.decode(encoded) != v:
            raise RuntimeError('DTE round trip failure')
    return len(cases)


def evaluate(out):
    start = time.monotonic()
    device = torch.device('cuda')
    cfg = json.loads((out/'config.json').read_text(encoding='utf8'))
    training = json.loads((out/'training.json').read_text(encoding='utf8'))
    data, env = read_data()
    if cfg['checkpoint_sha256'] != env['checkpoint'] or cfg['split_sha256'] != env['split']:
        raise ValueError('Unexpected checkpoint or dataset split')
    test = sorted(data['test'][2048:3072], key=len)
    if len(test) != VAL or cfg['holdout'] != 'test[2048:3072]':
        raise ValueError('Wrong holdout')
    selected = training['selected']
    if not WEIGHTS[selected]:
        raise ValueError('Missing selected auxiliary arm')
    original = base_model(device)
    control = load_arm(out, 'control', device)[0]
    aux, arm = load_arm(out, selected, device)
    models = {'original':original, 'control':control, 'auxiliary':aux}
    for name, net in models.items():
        if not p.cache_parity(net, device)['passed']:
            raise ValueError('Cache mismatch: '+name)
    head = check_head(original, arm, test, device)
    del arm
    nll = {}
    for name in ['control','original']:
        pair = nll_pair([models[name],aux], test, device)
        nll[name] = dict(comparator=pair['A'], auxiliary=pair['B'], tokens=pair['tokens'],
                         auxiliary_minus_comparator=pair['B_minus_A'], ci95=pair['paired_95pct_bootstrap'])
    print('NLL',nll,'Head',head,flush=True)
    sizes = np.array(list(map(len, test)))
    matrix = {'reference': np.array([[stats(v) for v in test]])}
    rel = {'reference':next_counts(test)}
    runs = []
    for seed in cfg['generation_seeds']:
        samples = {k:[] for k in models}
        rng = torch.Generator(device=device).manual_seed(seed)
        for first in range(0,len(test),128):
            shape = sizes[first:first+128].tolist()
            u = torch.rand((len(shape),max(shape),MAX_CHARS+1), generator=rng, device=device)
            for key, net in models.items():
                generated = sample(net, shape, u, device)
                samples[key].extend(stats(v) for v in generated)
                rel[key] = rel.get(key, 0) + next_counts(generated)
        for key, values in samples.items():
            matrix.setdefault(key, []).append(values)
            runs.append(dict(seed=seed, arm=key, **summarize(np.asarray(values))))
        print('Draw',seed,'near %',[(r['arm'], round(r['near_pct'],3)) for r in runs[-3:]],flush=True)
    with (out/'draws.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)
    matrix = {k:np.asarray(v) for k,v in matrix.items()}
    groups = {key:group_results(matrix,sizes,key) for key in ['control','original']}
    rates = {k:dict(zip(LABELS,(100*v/v.sum()).tolist())) for k,v in rel.items()}
    dte = check_dte(aux,test)
    results = dict(scope='Synthetic functional experiment only. No security claims.',
                   selected=selected, weight=WEIGHTS[selected], holdout=cfg['holdout'],
                   sampling_seeds=cfg['generation_seeds'], pairing='same entry counts and uniforms',
                   nll=nll, groups=groups, auxiliary_head=head, next_entry_percent=rates,
                   dte_passed=dte, dte_total=12, elapsed_s=time.monotonic()-start,
                   hashes={name:p.digest(out/(name+'.pt')) for name in [selected,'control']})
    p.write_json(out/'comparison.json', results)
    print('Overall:',groups['control']['all'],'large:',groups['control']['5-10'],
          'DTE:',dte,'next entries:',rates,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    evaluate(parser.parse_args().out)
