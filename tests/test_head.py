"""Numerical checks for the incremental head. No pretrained weights required."""

import math
import unittest

import torch
from torch.nn import functional as F

from ints2 import IntS2


class HeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.head = IntS2(input_dim=8, rff_dim=16)
        self.text = F.normalize(torch.randn(5, 8), dim=1)
        self.images = F.normalize(torch.randn(20, 8), dim=1)
        self.head.fit_task([(self.images[:8], torch.arange(8) % 2)], self.text[:2])

    def test_update_and_fusion(self):
        frozen = self.head.tasks[0][1]
        previous = frozen.image_proj.clone()
        self.head.fit_task([(self.images[8:], 2 + torch.arange(12) % 3)], self.text)

        self.assertEqual(self.head.shared.n, 20)
        self.assertEqual(frozen.n, 8)
        self.assertIsNone(frozen.xx)
        torch.testing.assert_close(frozen.image_proj, previous, atol=0, rtol=0)

        x = self.images[:6]
        shared = self.head.scores(x, "shared_only")
        specific = self.head.scores(x, "task_only")
        self.assertEqual(shared.shape, (6, 5))
        torch.testing.assert_close(self.head.scores(x, "no_pq"), shared + specific)
        # Compute Eq. (13) independently for two tasks of unequal sizes.
        means = torch.stack([part.exp().mean(1) for part in shared.split([2, 3], dim=1)], dim=1)
        weights = means / means.sum(1, keepdim=True)
        expected = shared + weights[:, [0, 0, 1, 1, 1]] * specific
        torch.testing.assert_close(self.head.scores(x), expected)

    def test_single_task(self):
        shared = self.head.scores(self.images, "shared_only")
        torch.testing.assert_close(self.head.scores(self.images), 2 * shared)
        self.assertTrue(math.isfinite(self.head.shared.rho.sum().item()))

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "labels"):
            self.head.fit_task([(self.images[:2], torch.tensor([0, 1]))], self.text)
        with self.assertRaises(ValueError):
            self.head.fit_task([], self.text[:3])
        with self.assertRaises(ValueError):
            self.head.scores(self.images, "unknown")
        with self.assertRaises(RuntimeError):
            IntS2(input_dim=8, rff_dim=16).scores(self.images)
