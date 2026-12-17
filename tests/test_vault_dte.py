"""Functional tests. No trained checkpoint needed."""
from bisect import bisect_right
import copy
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import pipeline as p
from vault_dte import BLOCK, SPACE, VaultDTE, boundaries, validate


class VaultCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cfg = copy.deepcopy(p.hparams)
        cfg.d_model, cfg.d_hid, cfg.nhead, cfg.nlayer = 32, 64, 4, 2
        cls.codec = VaultDTE(p.LocalModel(cfg))

    def test_partition_including_underflow(self):
        scores = [-1000.] * 98
        scores[10] = 1000.
        for length, n in [(0, 95), (1, 96)]:
            e = boundaries(scores, length)
            self.assertEqual((e[0], e[-1], len(e)), (0, SPACE, n + 1))
            for token, (lo, hi) in enumerate(zip(e, e[1:]), 1):
                self.assertLess(lo, hi)
                self.assertEqual(bisect_right(e, lo), token)
                self.assertEqual(bisect_right(e, hi - 1), token)

    def test_ends_of_space(self):
        self.assertEqual(self.codec.decode(bytes(BLOCK)), [' ' * 25])
        self.assertEqual(self.codec.decode(b'\xff' * BLOCK), ['~'])

    def test_round_trip(self):
        for vault in [['a'], ['~', ' ', '~'], [' x ', 'x'], ['Y' * 25] * 10]:
            seed = self.codec.encode(vault)
            self.assertEqual(len(seed), BLOCK * len(vault))
            self.assertEqual(self.codec.decode(seed), vault)
            validate(self.codec.decode(seed))

    def test_no_read_after_separator(self):
        seed = self.codec.encode(['#', 'demo'])
        changed = seed[:8] + bytes(BLOCK - 8) + seed[BLOCK:]
        self.assertEqual(self.codec.decode(changed), ['#', 'demo'])

    def test_invalid(self):
        for vault in [[], 'abc', [''], ['\t'], ['文字'], ['a' * 26], ['a'] * 11]:
            with self.assertRaises(ValueError):
                self.codec.encode(vault)
        for seed in [b'', b'a', bytes(BLOCK + 1), bytes(BLOCK * 11)]:
            with self.assertRaises(ValueError):
                self.codec.decode(seed)
        with self.assertRaises(ValueError):
            boundaries([float('nan')] * 98, 0)
