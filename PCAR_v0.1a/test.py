import hashlib
import unittest
import numpy as np
import torch
from pcar import LM, Decoder, local_values
from train import EVIDENCE, fit, evaluate, training_windows


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(10529)

    def test_values(self):
        v = torch.randn(2, 3, 70, 64)
        w, history = local_values(v)
        torch.testing.assert_close(w[..., 2:, :], v[..., 1:-1, :] * (1 + v[..., :-2, :]))
        torch.testing.assert_close(history, v[..., -2:, :])
        left, past = local_values(v[..., :33, :])
        right, _ = local_values(v[..., 33:, :], past)
        torch.testing.assert_close(torch.cat([left, right], -2), w)

    @torch.no_grad()
    def test_causality_and_decode(self):
        model = LM().eval()
        ids = torch.randint(0, 256, (2, 100))
        y = model(ids)
        for n in (1, 31, 32, 33, 63, 64, 65, 98):
            dec = Decoder(model, ids[:, :n])
            torch.testing.assert_close(dec.logits, y[:, n-1:n], atol=3e-6, rtol=2e-5)
            for j in range(n, n+2):
                torch.testing.assert_close(dec.step(ids[:, j:j+1]), y[:, j:j+1], atol=3e-6, rtol=2e-5)

    @torch.no_grad()
    def test_completed_blocks(self):
        net = LM(64, 3, B=4).eval()
        ids = torch.randint(256, (2, 15))
        cache = []
        expected = net(ids, cache=cache)
        dec = Decoder(net, ids[:, :1])
        for j in range(1, ids.size(1)):
            torch.testing.assert_close(dec.step(ids[:, j:j+1]), expected[:, j:j+1], atol=3e-6, rtol=2e-5)
            if (j+1) % net.B:
                continue
            for i, (k, w, K, V, history) in enumerate(dec.state):
                self.assertEqual(k.untyped_storage().nbytes() + w.untyped_storage().nbytes(), 0)
                self.assertEqual(K.size(2), 2*(j+1)//net.B if i == 1 else 2)
                self.assertEqual(history.data_ptr(), V[:, :, -2:].data_ptr())
                torch.testing.assert_close(history, V[:, :, -2:], rtol=0, atol=0)
                torch.testing.assert_close(history, cache[i][1][:, :, j-1:j+1], atol=3e-6, rtol=2e-5)

    def test_training(self):
        data = torch.randint(256, (800,))
        cfg = EVIDENCE['suites']['short']['config']
        starts = np.random.default_rng(1).integers(0, len(data)-cfg['seq'], (cfg['steps'], cfg['batch']))
        trial = dict(seed=1, offsets_sha256=hashlib.sha256(starts.tobytes()).hexdigest())
        expected = data[torch.as_tensor(starts[:65])[:, :, None] + torch.arange(cfg['seq']+1)]
        windows = torch.stack(list(training_windows(data, cfg, trial, 65)))
        self.assertTrue(torch.equal(windows, expected))

        model = LM()
        old = model.emb.weight.detach().clone()
        self.assertTrue(np.isfinite(fit(model, data, cfg, trial, 2)))
        self.assertFalse(torch.equal(old, model.emb.weight))
        self.assertTrue(np.isfinite(evaluate(model, data, cfg)))

    def test_evidence(self):
        for key, expected in [('short', [1.880220, 1.803799]), ('long', [2.011921, 1.886849, 1.883684])]:
            suite = EVIDENCE['suites'][key]
            cfg = suite['config']
            self.assertEqual([r['seed'] for r in suite['trials']], cfg['seeds'])
            for stage, target in zip(list(map(str, cfg['record'])) + ['time'], expected):
                scores = np.array([[r['stages'][stage]['scores'][str(i)] for i in cfg['books']]
                                   for r in suite['trials']])
                self.assertEqual(scores.shape, (6, 3, 16))
                self.assertAlmostEqual(scores.mean(), target, places=6)


if __name__ == '__main__':
    unittest.main()
