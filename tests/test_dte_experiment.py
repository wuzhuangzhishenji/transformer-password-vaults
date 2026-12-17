"""Test persisted synthetic experiments using a tiny local model."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import dte_experiment as exp


class PersistenceTests(unittest.TestCase):
    def test_saved_seeds_and_failure_checks(self):
        torch.set_num_threads(2)
        cfg = copy.deepcopy(exp.p.hparams)
        cfg.d_model, cfg.d_hid, cfg.nhead, cfg.nlayer = 32, 64, 4, 2
        model = exp.p.LocalModel(cfg)
        codec = exp.VaultDTE(model)
        data = [['a', 'b', 'a'], ['z' * 25, '~']]
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, 'load', return_value=codec), \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            out = root / 'new'
            exp.encode(root, out, data, [0, 1], {}, 'cpu')
            with self.assertRaises(FileExistsError):
                exp.encode(root, out, data, [0, 1], {}, 'cpu')
            exp.verify(root, out, data, {}, 'cpu')
            summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['exact'], 2)
            self.assertEqual(summary['bytes'], 5 * exp.BLOCK)
            self.assertEqual(summary['valid_random'], 2)
            with self.assertRaisesRegex(RuntimeError, 'changed'):
                exp.verify(root, out, data, {'checkpoint': 'other'}, 'cpu')
            (out / 'encoded.bin').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'File changed'):
                exp.verify(root, out, data, {}, 'cpu')
