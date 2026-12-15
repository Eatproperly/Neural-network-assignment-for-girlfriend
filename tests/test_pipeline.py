import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from data import augment, split_indices
from evaluate import class_metrics
from models import CifarResNet
from predict import load_net
from train import fit


class Pipeline(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(123)

    def test_split_is_stratified_and_disjoint(self):
        labels = torch.arange(10).repeat(5000)
        train, val = split_indices(labels)
        self.assertEqual(torch.cat((train, val)).unique().numel(), 50000)
        self.assertEqual(labels[val].bincount().tolist(), [500] * 10)
        self.assertEqual(labels[train].bincount().tolist(), [4500] * 10)

    def test_augmentation_layout(self):
        padded = torch.arange(40*40*3).reshape(1, 40, 40, 3).float()
        x = augment(padded)
        self.assertEqual(x.shape, (1, 3, 32, 32))
        self.assertEqual(abs(float(x[0, 0, 0, 1] - x[0, 0, 0, 0])), 3)
        self.assertTrue(((x[:, 1] - x[:, 0]) == 1).all())
        self.assertTrue(((x[:, :, 1] - x[:, :, 0]) == 120).all())

    def test_shapes(self):
        model = CifarResNet()
        x = torch.randn(4, 3, 32, 32)
        for layer, shape in zip(model.features, [(12,16,16), (32,16,16), (32,16,16),
                                                (64,8,8), (64,8,8), (128,4,4),
                                                (128,4,4), (128,1,1), (128,)]):
            x = layer(x)
            self.assertEqual(tuple(x.shape[1:]), shape)
        self.assertEqual(model.head(x).shape, (4,10))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 485322)

    def test_scores(self):
        scores = class_metrics(np.array([[4, 1, 0], [2, 3, 0], [0, 2, 0]]))
        np.testing.assert_allclose(scores, [[4/6, 4/5, 8/11], [3/6, 3/5, 6/11], [0,0,0]])

    def test_resume_reproduces_next_epoch(self):
        # 仅用小型随机张量验证中断恢复，避免访问实验数据或覆盖训练文件。
        batches = ((torch.randn(12, 40, 40, 3), torch.arange(12) % 10),
                   (torch.randn(5, 3, 32, 32), torch.arange(5)))
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            a, b = Path(tmp)/'full', Path(tmp)/'resume'
            fit(a, 2, 19, 4, False, datasets=batches)
            fit(b, 2, 19, 4, False, stop_after=1, datasets=batches)
            fit(b, 2, 19, 4, True, datasets=batches)
            for name in ('last', 'best'):
                s, t = [load_net(p/f'checkpoints/{name}.pt')[1] for p in (a,b)]
                self.assertEqual(s['epoch'], t['epoch'])
                self.assertEqual(s['scheduler'], t['scheduler'])
                self.assertTrue(torch.equal(s['rng'], t['rng']))
                for k in s['model']:
                    self.assertTrue(torch.equal(s['model'][k], t['model'][k]), k)
            with self.assertRaises(FileExistsError):
                fit(a, 2, 19, 4, False, datasets=batches)
