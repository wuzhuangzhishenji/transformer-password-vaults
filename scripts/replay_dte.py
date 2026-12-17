"""Replay the saved synthetic demo, without retraining or changing any results."""
import json
import sys
import warnings
import torch
import pipeline as p
from dte_experiment import RUN, DEMO, fingerprint, load
from vault_dte import BLOCK, validate


def main():
    out = p.ROOT / 'results' / 'dte_128_20261216'
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('[3/4] 正在校验模型、数据和种子文件...', flush=True)
    current = fingerprint(RUN, device)
    changed = [k for k, v in current.items() if manifest['environment'].get(k) != v]
    if changed:
        raise RuntimeError('与实验记录不一致的项目为 ' + ', '.join(changed) + '，已停止重放。')
    names = ['demo1.bin', 'demo2.bin', 'random.bin']
    for name in names:
        if p.digest(out / name) != manifest['files'][name]:
            raise RuntimeError(f'{name} 已变化，已停止重放。')
    print('[4/4] 正在加载模型并运行编码解码演示。设备为', current['device'], flush=True)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=r'.*Torch was not compiled with flash attention\.', category=UserWarning)
        codec = load(RUN, device)
    print('原始合成口令库', DEMO)
    seeds = [(out / name).read_bytes() for name in names[:2]]
    if seeds[0] == seeds[1]:
        raise RuntimeError('两次编码相同')
    for i, seed in enumerate(seeds, 1):
        decoded = codec.decode(seed)
        print(f'已保存种子 {i}（{len(seed)} 字节，前 12 字节 {seed[:12].hex()}）')
        print('解码结果', decoded)
        if decoded != DEMO:
            raise RuntimeError('还原不一致')
    fresh = codec.encode(DEMO)
    if codec.decode(fresh) != DEMO:
        raise RuntimeError('现场编码解码失败')
    print('现场重新编码并解码通过，条目、顺序与重复项一致。')
    row = manifest['rows'][0]
    sample = (out / 'random.bin').read_bytes()[:row['size']]
    result = codec.decode(sample)
    validate(result)
    if len(result) != len(sample) // BLOCK:
        raise RuntimeError('随机种子解码条数不符')
    print('独立随机种子解码示例（合成数据）', result)
    print('功能演示通过。仅检查编码解码，不涉及加密或安全评估。')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
