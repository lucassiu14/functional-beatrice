"""Checks independent of the implementation's Woodbury and grid algebra."""
from itertools import combinations
import os
from pathlib import Path
import tempfile
import unittest
os.environ['BEATRICE_DEVICE'] = 'cpu'
import numpy as np
import pandas as pd
import torch
from scripts.genome_posterior import evidence, held_out_prior, RATES, run_manifest
from scripts.joint_trainer import _bernoulli_kl


def enumerate_small(z, r, x):
    # Original multivariate normal densities, with Bernoulli support explicitly
    # renormalised after truncation. No reuse of pair or evidence code.
    z = np.asarray(z) * np.sqrt(39 / (38 + np.square(z)))
    def pdf(c):
        return np.exp(-z @ np.linalg.inv(c) @ z / 2) / np.sqrt(np.linalg.det(c))
    joint = []
    sets = [s for k in range(3) for s in combinations(range(len(z)), k)]
    mask = np.array([[j in s for j in range(len(z))] for s in sets])
    bfs = np.array([pdf(r + 40*.0899*r[:, s] @ r[s, :]) / pdf(r) for s in sets])
    for factor in [1., 4., .25]:
        row = []
        for rate in RATES:
            odds = rate * factor**x
            p = odds/(1+odds)
            mass = np.where(mask, p, 1-p).prod(axis=1)
            row.append(mass/mass.sum()*bfs)
        joint.append(row)
    return np.array(joint), mask


class SparsePosterior(unittest.TestCase):
    def setUp(self):
        self.r = np.array([[1., .5, -.1], [.5, 1., .3], [-.1, .3, 1.]])
        self.x = np.array([1., 0., 1.])
        self.z = np.array([-2., 4., 1.])
        self.b = evidence(self.z, self.r, self.x[:, None], 40, 38)

    def test_prior_and_pips(self):
        other = evidence(-self.z*2, self.r, self.x[:, None], 40, 38)
        weights = held_out_prior({1: [self.b], 2: [other]})[1]
        history, _ = enumerate_small(-self.z*2, self.r, self.x)
        hyper = history.sum(2) * np.array([.5, .25, .25])[:, None]
        np.testing.assert_allclose(weights, hyper/hyper.sum(), rtol=1e-10)
        joint, mask = enumerate_small(self.z, self.r, self.x)
        w = (joint * hyper[:, :, None]).sum((0, 1))
        pip, empty = self.b.predict(weights)
        np.testing.assert_allclose(pip, (w @ mask)/w.sum(), rtol=1e-10)
        self.assertAlmostEqual(empty, w[0]/w.sum())

    def test_leave_entire_chromosome_out(self):
        z = np.array([24., 0., 0.])
        big = evidence(z, self.r, self.x[:, None], 40, 38)
        a = held_out_prior({1: [self.b, big], 2: [self.b]})
        b = held_out_prior({1: [self.b], 2: [self.b]})
        np.testing.assert_array_equal(a[1], b[1])
        self.assertFalse(np.allclose(a[2], b[2]))

    def test_sign_flip_permutation_and_identical_markers(self):
        flip = np.array([-1, 1, -1])
        other = evidence((self.z*flip)[::-1], (self.r*np.outer(flip, flip))[::-1, ::-1],
                         self.x[::-1, None], 40, 38)
        w = held_out_prior({1: [self.b], 2: [other]})[1]
        np.testing.assert_allclose(self.b.predict(w)[0], other.predict(w)[0][::-1])
        twins = evidence([100, 100], np.ones((2, 2)), [[0], [0]], 50000, 49998)
        p, _ = twins.predict(w)
        self.assertAlmostEqual(p[0], p[1])
        self.assertTrue(.49 <= p[0] < .6)

    def test_known_odds_null_and_strong_single(self):
        b = evidence([0., 15.], np.eye(2), [[0], [0]], 478, 439, relative_odds=[1., 2.])
        w = np.zeros_like(b.normalizer)
        w[0, 0] = 1
        np.testing.assert_array_equal(b.predict(w)[0], np.zeros(2))
        w[:] = 0
        w[0, -2] = 1
        p, _ = b.predict(w)
        self.assertLess(p[0], .001)
        self.assertGreater(p[1], .999)

    def test_bad_inputs(self):
        for r, df, a in [(self.r*2, 38, self.x), (self.r, 39, self.x),
                         (self.r, 38, self.x*2), (self.r.T, 0, self.x)]:
            with self.assertRaises(ValueError):
                evidence(self.z, r, a[:, None], 40, df)
        with self.assertRaises(ValueError):
            held_out_prior({1: [self.b]})
        with self.assertRaises(np.linalg.LinAlgError):
            evidence(self.z, np.eye(3)*1.9-.9, self.x[:, None], 40, 38)

    def test_kl_includes_unselected(self):
        p = torch.tensor([.3, .45], dtype=torch.double, requires_grad=True)
        q = torch.tensor([.8, .01], dtype=torch.double)
        loss = _bernoulli_kl(q, p, 1e-12)
        loss.backward()
        torch.testing.assert_close(p.grad, (p-q)/(p*(1-p)))
        self.assertGreater(loss.item(), _bernoulli_kl(q, p, 1e-12, [0]).item())

    def test_manifest_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = []
            for i in [1, 2]:
                z, a, ld = [d/(str(i)+ext) for ext in ['.z', '.a', '.npy']]
                z.write_text(f'a{i} -1\nb{i} 2\n')
                a.write_text(f'a{i} 1\nb{i} 0\n')
                np.save(ld, np.eye(2))
                rows.append([z, ld, a, d/str(i), 40, i, 38])
            m = d/'manifest'
            pd.DataFrame(rows, columns='z LD annot target N chrom df'.split()).to_csv(
                m, sep='\t', index=False)
            a.write_text('b2 0\na2 1\n')
            with self.assertRaises(ValueError):
                run_manifest(m, .0899)
            self.assertFalse((d/'1/pip.csv').exists())
            a.write_text('a2 1\nb2 0\n')
            run_manifest(m, .0899)
            self.assertEqual(list(pd.read_csv(d/'1/pip.csv').variant_names), ['a1', 'b1'])
            with self.assertRaises(ValueError):
                run_manifest(m, .0899)


if __name__ == '__main__':
    unittest.main()
