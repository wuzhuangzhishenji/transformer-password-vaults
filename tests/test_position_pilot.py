"""Structural ablation checks using an untrained tiny CPU model."""
import copy
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from position_pilot import Structure, positions, p
from position_compare import stats, summarize, sample
from vault_dte import VaultDTE
import numpy as np


class PositionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        cfg = copy.deepcopy(p.hparams)
        cfg.d_model, cfg.d_hid, cfg.nhead, cfg.nlayer = 32, 64, 4, 2
        self.net = Structure(p.LocalModel(cfg)).eval()

    def test_prefix_positions(self):
        x = torch.tensor([[96, 66, 67, 96, 66, 96]])
        idx, offset = positions(x)
        self.assertEqual(idx.tolist()[0], [0, 0, 0, 1, 1, 2])
        self.assertEqual(offset.tolist()[0], [0, 1, 2, 0, 1, 0])
        for i in range(1, x.size(1)):
            left, right = positions(x[:, :i])
            self.assertTrue(torch.equal(idx[:, :i], left))
            self.assertTrue(torch.equal(offset[:, :i], right))

    def test_zero_start_and_gradients(self):
        x = torch.tensor([[96, 1, 2, 96, 67, 68]])
        with torch.no_grad():
            torch.testing.assert_close(self.net.get_logits(x), self.net.base.get_logits(x), atol=0, rtol=0)
        self.net.train()
        self.net.get_logits(x).square().mean().backward()
        self.assertTrue(all(w.grad is None for w in self.net.base.parameters()))
        self.assertTrue(all(w.grad.abs().sum() > 0 for w in self.net.extra.parameters()))

    @torch.no_grad()
    def test_batched_cache_and_dte(self):
        for w in self.net.extra.parameters():
            w.normal_(0, .2)
        tokens = torch.tensor([[96, 1, 96, 4, 4, 96], [96, 1, 2, 3, 96, 1]])
        cache = self.net.transformer_encoder.create_kv_cache(2, 6, torch.float32, 'cpu')
        chunks = [self.net.cached_logits(tokens[:, i:i+1], cache, i) for i in range(6)]
        torch.testing.assert_close(torch.cat(chunks, 1), self.net.get_logits(tokens), atol=1e-4, rtol=1e-4)
        codec = VaultDTE(self.net)
        vault = ['a'*25, 'b', 'b']
        self.assertEqual(codec.decode(codec.encode(vault)), vault)
        draws = sample(self.net, [2, 3], torch.rand(2, 3, 26), torch.device('cpu'))
        self.assertEqual(list(map(len, draws)), [2, 3])

    def test_metrics_match_original(self):
        values = [['aaa','aaa','abcd'], ['demo', 'demo1', 'demo1'], ['a','a']]
        ours = summarize(np.array([stats(x) for x in values]))
        ref = p.distribution(values)
        self.assertAlmostEqual(ours['near_pct']/100, ref['near_variant_fraction_of_distinct_pairs'])
        self.assertAlmostEqual(ours['reuse_pct']/100, ref['mean_within_vault_reuse'])
        self.assertAlmostEqual(ours['mean_length'], ref['mean_password_length'])
