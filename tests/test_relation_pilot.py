"""Synthetic-only tests of alignment, causal masking, updates and restore."""
import copy
from pathlib import Path
import sys
import unittest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from relation_pilot import p, batch, Branch, frozen_prefix, relations
from relation_compare import classification, check_head, group_results
import numpy as np
from vault_dte import VaultDTE


class RelationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        cfg = copy.deepcopy(p.hparams)
        cfg.d_model, cfg.d_hid, cfg.nhead, cfg.nlayer = 32, 64, 4, 4
        cfg.dropout = 0.
        self.model = p.LocalModel(cfg).eval().requires_grad_(False)
        self.arm = Branch(self.model).eval()
        self.data = [['abcd', 'abce', 'abcd', 'xy'], ['pq', 'pq']]

    def test_labels_and_boundaries(self):
        self.assertEqual(relations(['abcd', 'abce', 'abcd', 'xy']), [1, 0, 2])
        self.assertEqual(relations(['a'*10, 'a'*7, 'b'*9, 'a'*6+'c'*4]), [1, 2, 2])
        self.assertEqual(relations(['a']), [])
        tokens, y = batch(self.data, 'cpu')
        self.assertEqual(y.tolist(), [[0,0,0,1], [5,10,15,3], [1,0,2,0]])
        self.assertTrue(tokens[y[0], y[1]].eq(96).all())

    def test_causal_head_and_original_equivalence(self):
        tokens, y = batch([['abcd', 'abcd'], ['abcd', 'xyzy']], 'cpu')
        x, mask = frozen_prefix(self.model, tokens[:, :-1])
        logits, prediction = self.arm(x, mask, y)
        with torch.no_grad():
            torch.testing.assert_close(logits, self.model.get_logits(tokens[:, :-1]))
        self.assertEqual(y[2].tolist(), [0, 2])
        torch.testing.assert_close(prediction[0], prediction[1])

    def test_auxiliary_gradient_reaches_shared_layers_only(self):
        tokens, y = batch(self.data, 'cpu')
        x, mask = frozen_prefix(self.model, tokens[:, :-1])
        _, prediction = self.arm(x, mask, y)
        F.cross_entropy(prediction, y[2]).backward()
        self.assertTrue(all(w.grad is None for w in self.model.parameters()))
        self.assertTrue(all(w.grad is None for w in self.arm.mlp.parameters()))
        self.assertGreater(self.arm.head.weight.grad.abs().sum(), 0)
        self.assertGreater(self.arm.layers[0].linear1.weight.grad.abs().sum(), 0)

    def test_install_and_round_trip(self):
        tokens, y = batch(self.data, 'cpu')
        x, mask = frozen_prefix(self.model, tokens[:, :-1])
        with torch.no_grad():
            self.arm.layers[0].linear2.bias.add_(.07)
            self.arm.mlp.bias[0].add_(1.)
            expected, _ = self.arm(x, mask, y)
            self.arm.install(self.model)
            torch.testing.assert_close(self.model.get_logits(tokens[:, :-1]), expected)
        codec = VaultDTE(self.model)
        self.assertEqual(codec.decode(codec.encode(self.data[0])), self.data[0])

    def test_confusion_empty_prediction(self):
        r = classification([[3, 0, 0], [1, 0, 1], [0, 0, 5]])
        self.assertEqual(r['accuracy'], .8)
        self.assertEqual(r['f1'][1], 0.)
        self.assertEqual(r['recall'][1], 0.)
        self.assertEqual(r['counts_actual'], [3, 2, 5])

    def test_head_probability_alignment(self):
        result = check_head(self.model, self.arm, self.data, 'cpu')
        self.assertEqual(result['counts_actual'], [2, 1, 1])
        self.assertAlmostEqual(sum(result['mean_probability']), 1.)
        for row in result['mean_probability_by_true_class']:
            self.assertAlmostEqual(sum(row), 1.)

    def test_comparator_direction(self):
        sizes = np.array([2, 4, 6])
        matrix = {name:np.array([[[near, 10, .1, 16, 2]]*3]) for name, near in
                  [('reference', 1), ('auxiliary', 2), ('control', 3), ('original', 4)]}
        for name, value in [('control', -10), ('original', -20)]:
            result = group_results(matrix, sizes, name)
            self.assertEqual(result['all']['near_diff_pp'], value)
            self.assertEqual(result['5-10']['near_diff_ci95_pp'], [value, value])
