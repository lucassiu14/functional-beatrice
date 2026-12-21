"""CPU checks against exhaustive Gaussian likelihoods on small synthetic loci."""
from itertools import combinations
import os
import pickle
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import unittest

os.environ["BEATRICE_DEVICE"] = "cpu"
import numpy as np
import torch

from scripts import generate_credible_sets as sets
from scripts.joint_trainer import _abf, _abf_at
from scripts.trainer_annot import add_singletons, calculate_pip, reformat_memo
from scripts.generate_credible_sets import abf as sweep


def exact(ld, z, p, key, scale):
    # Independent dense covariance calculation on the original z scale.
    cov = ld + scale * ld[:, key] @ ld[key, :]
    density = np.exp(-0.5 * (z @ np.linalg.solve(cov, z))) / np.sqrt(np.linalg.det(cov))
    return density * np.prod([x if i in key else 1 - x for i, x in enumerate(p)])


class Weights(unittest.TestCase):
    def setUp(self):
        self.ld = torch.tensor([[1., .6, .1], [.6, 1., -.2], [.1, -.2, 1.]])
        self.z = torch.tensor([.6, -1., 2.3])
        self.s = torch.linalg.solve(self.ld, self.z[:, None])
        self.p = torch.tensor([.12, .04, .45])
        self.keys = [g for k in range(4) for g in combinations(range(3), k)]

    def test_exhaustive_and_visit_order(self):
        expected = np.array([exact(self.ld.double().numpy(), self.z.double().numpy(),
                                   self.p.numpy(), g, 4) for g in self.keys])
        expected /= expected.sum()
        target = expected @ np.array([[j in g for j in range(3)] for g in self.keys])
        for order in (self.keys, self.keys[::-1]):
            memo = {}
            for i, g in enumerate(order):
                cc = torch.tensor([float(j in g) for j in range(3)])
                _abf(self.s, self.z[:, None], self.ld, memo, 100, .04, cc,
                     torch.full((3,), .01 + i * .11), 3, .1)
            offset = reformat_memo(memo, self.p)
            np.testing.assert_allclose(calculate_pip(memo, 3), target, atol=1e-6)
            np.testing.assert_allclose([memo[g]/sum(memo.values()) for g in self.keys],
                                       expected, atol=1e-6)
            # Re-visiting a configuration in either post-training path must
            # give the identical weight relative to the saved null model.
            for g in self.keys[1:]:
                check = {}
                sweep(self.z, self.ld, check, offset, 100, .04, self.p, list(g), self.s)
                self.assertAlmostEqual(check[g], memo[g], places=5)
                value = _abf_at(self.s, self.z, self.ld, {}, 100, .04, self.p, g, offset)
                self.assertAlmostEqual(value, memo[g], places=5)

    def test_isolated_signal_even_without_a_singleton_draw(self):
        for lead in [0., 9.]:
            z = torch.tensor([0., lead, 0.])
            memo = {}
            add_singletons(memo, z, torch.eye(3), 100, .04)
            reformat_memo(memo, self.p)
            self.assertEqual(len(memo), 4)
            pip = calculate_pip(memo, 3)
            self.assertTrue(pip[1] > .99 if lead else max(pip) < .5)
            self.assertLessEqual(sum(pip), 1.000001)

    def test_search_does_not_redefine_marginals(self):
        # Intentionally asymmetric exploration of extra models with the lead.
        def conditional(m, *args):
            m[(0, 1)] = 100.
            return []

        with tempfile.TemporaryDirectory() as d:
            raw = {"memo": {(): 1., (0,): 1.}, "mean_memo": 0.}
            with open(Path(d)/"res", "wb") as f:
                pickle.dump(raw, f)
            options = dict(Z_t=self.z, S_t=self.s, LD_t=self.ld, p0_t=self.p, target=d,
                           names=["a", "b", "c"], sigma_sq=.04, key_thres=.2,
                           n_causal=2, n_sub=100, allow_duplicates=False,
                           coverage_ths=.95, selection_prob=.05)
            with patch.object(sets, "cond_stepwise_causal", conditional), \
                    patch.object(sets, "find_credible_set", return_value=([], [])):
                sets.main(options)
            result = pd.read_csv(Path(d)/"pip.csv")
            np.testing.assert_allclose(result.pip, [.5, 0., 0.])
            self.assertGreater(pd.read_csv(Path(d)/"search_pip.csv").search_pip[0], .9)

    def test_nonfinite_and_unstable_scores(self):
        with self.assertRaises(ValueError):
            reformat_memo({}, torch.tensor([float("nan")]))
        with self.assertRaises(ValueError):
            reformat_memo({(0,): float("inf")}, self.p)
        memo = {(0,): 1600., (1,): 1800.}
        reformat_memo(memo, self.p)
        self.assertGreater(calculate_pip(memo, 3)[1], .9999)


if __name__ == "__main__":
    unittest.main()
