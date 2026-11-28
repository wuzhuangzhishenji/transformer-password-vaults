"""Check scientific invariants, not superficial command output."""
import copy
from pathlib import Path
import sys
import tempfile
import time
import signal
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import pipeline as p
import torch


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def tiny(self):
        config = copy.deepcopy(p.hparams)
        config.d_model, config.d_hid, config.nhead, config.nlayer = 32, 64, 4, 2
        config.dropout = 0.
        return p.LocalModel(config)

    def test_batch_padding_and_token_loss(self):
        model = self.tiny().eval()
        batch = p.make_batch([['ab', 'c'], ['abc', 'def']], torch.device('cpu'))
        summed, count = p.loss_sum(model, batch)
        self.assertEqual(count, len(p.encode(['ab', 'c'])) + len(p.encode(['abc', 'def'])) - 2)
        padded = torch.nn.functional.pad(batch, (0, 5))
        padded_loss, padded_count = p.loss_sum(model, padded)
        self.assertEqual(count, padded_count)
        torch.testing.assert_close(summed, padded_loss)

    def test_causal_prediction_does_not_see_future(self):
        model = self.tiny().eval()
        a = torch.tensor([[96, 10, 20, 30, 40]])
        b = torch.tensor([[96, 10, 20, 50, 60]])
        with torch.no_grad():
            torch.testing.assert_close(model.get_logits(a)[:, :3], model.get_logits(b)[:, :3])

    def test_cache_matches_full_prefix(self):
        result = p.cache_parity(self.tiny(), torch.device('cpu'))
        self.assertTrue(result['passed'], result)

    def test_activation_recomputation_preserves_forward_and_gradients(self):
        model = self.tiny().train()
        other = copy.deepcopy(model)
        other.gradient_checkpointing = True
        batch = p.make_batch([['abc', 'def']], torch.device('cpu'))
        loss, _ = p.loss_sum(model, batch)
        other_loss, _ = p.loss_sum(other, batch)
        torch.testing.assert_close(loss, other_loss)
        loss.backward(); other_loss.backward()
        for a, b in zip(model.parameters(), other.parameters()):
            torch.testing.assert_close(a.grad, b.grad)

    def test_data_split_is_disjoint_and_repeatable(self):
        cfg = p.Config(smoke=True, train_samples=64, val_samples=8, test_samples=8)
        with tempfile.TemporaryDirectory() as temp:
            first, hash1 = p.prepare_data(Path(temp), cfg)
            second, hash2 = p.prepare_data(Path(temp), cfg)
            self.assertEqual(first, second)
            self.assertEqual(hash1, hash2)
            self.assertEqual(len(first['train']), 64)
            changed = copy.deepcopy(cfg); changed.seed += 1
            with self.assertRaises(ValueError): p.prepare_data(Path(temp), changed)

    def test_warmup_is_scaled_to_real_training(self):
        total, warmup = 100, 5
        values = [p.lr_at(i, total, warmup) for i in range(total)]
        self.assertGreater(values[0], 0)
        self.assertEqual(values[4], 1.)
        self.assertAlmostEqual(values[-1], 0.)
        self.assertTrue(all(0 <= v <= 1 for v in values))

    def test_metric_denominators_and_duplicate_definition(self):
        self.assertEqual(p.canonical(['a', 'b']), p.canonical(['b', 'a']))
        self.assertNotEqual(p.canonical(['a', 'a']), p.canonical(['a']))
        result = p.distribution([['abc1', 'abc1', 'abc2']])
        self.assertAlmostEqual(result['mean_within_vault_reuse'], 1/3)
        self.assertEqual(result['near_variant_fraction_of_distinct_pairs'], 1.)
        self.assertEqual(p.tv({'1': 1.}, {'2': 1.}), 1.)

    def training_fixture(self):
        cfg = p.Config(train_samples=64, val_samples=8, test_samples=8, epochs=2,
                       validation_interval=1, smoke=True, device='cpu')
        rows = [[f'word{i}', f'word{i}!'] for i in range(80)]
        data = {'train': rows[:64], 'validation': rows[64:72], 'test': rows[72:]}
        choice = {'microbatch': 4, 'activation_checkpointing': False}
        return cfg, data, choice

    def test_resume_and_time_limit_preserve_completed_updates(self):
        cfg, data, choice = self.training_fixture()
        device = torch.device('cpu')
        with tempfile.TemporaryDirectory() as temp, patch.object(p, 'new_model', side_effect=lambda _: self.tiny()):
            first = Path(temp) / 'first'; first.mkdir()
            reference = Path(temp) / 'reference'; reference.mkdir()
            saved = first / 'latest_checkpoint.pt'
            state = p.train(first, cfg, data, 'fixture', choice, device, None,
                            time.monotonic() + 60, max_updates=1)
            self.assertEqual(state['global_step'], 1)
            state = p.train(first, cfg, data, 'fixture', choice, device, None,
                            time.monotonic() - 1, resume=saved)
            self.assertEqual(state['status'], 'time_limit')
            self.assertEqual(state['global_step'], 1)
            state = p.train(first, cfg, data, 'fixture', choice, device, None,
                            time.monotonic() + 60, resume=saved)
            self.assertEqual(state['global_step'], 4)
            p.train(reference, cfg, data, 'fixture', choice, device, None, time.monotonic() + 60)
            resumed = torch.load(saved, map_location='cpu')['model']
            direct = torch.load(reference / 'latest_checkpoint.pt', map_location='cpu')['model']
            for key in resumed:
                torch.testing.assert_close(resumed[key], direct[key], atol=0, rtol=0)

    def test_ctrl_c_requests_save_at_update_boundary(self):
        cfg, data, choice = self.training_fixture()
        original_optimizer = p.make_optimizer
        def interrupting_optimizer(model, lr):
            optimizer = original_optimizer(model, lr)
            original_step = optimizer.step
            def step(*a, **kw):
                result = original_step(*a, **kw)
                signal.raise_signal(signal.SIGINT)
                return result
            optimizer.step = step
            return optimizer
        with tempfile.TemporaryDirectory() as temp, patch.object(p, 'new_model', side_effect=lambda _: self.tiny()), patch.object(p, 'make_optimizer', side_effect=interrupting_optimizer):
            run = Path(temp)
            state = p.train(run, cfg, data, 'fixture', choice, torch.device('cpu'), None, time.monotonic() + 60)
            self.assertEqual(state['status'], 'interrupted')
            self.assertEqual(state['global_step'], 1)
            loaded = torch.load(run / 'latest_checkpoint.pt', map_location='cpu')
            self.assertEqual(loaded['state']['batch_position'], 32)


if __name__ == '__main__':
    unittest.main()
