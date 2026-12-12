#!/usr/bin/env python3
"""LassoNetPrior.apply_hierarchy_constraint must match the per-feature loop.

    python tests/test_hierarchy_constraint.py   # device from BEATRICE_DEVICE

The constraint is applied to all features at once. This compares it with the
former loop over features (one torch.norm per column, a host-side compare,
and a column rescale) on fixed inputs: a column with norm 0, a feature with
theta 0, a column exactly at the threshold, columns above and below it, and
a NaN column. The default first-layer width must agree bit for bit; wider
layers must agree to float32 tolerance and rescale the same columns.
"""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scripts.trainer_annot import LassoNetPrior  # noqa: E402

DEVICE = "cuda" if (os.environ.get("BEATRICE_DEVICE", "cuda") == "cuda"
                    and torch.cuda.is_available()) else "cpu"


def loop_constraint(theta, W1, M):
    """The former implementation, one feature at a time."""
    W = W1.clone()
    for j in range(W.shape[1]):
        theta_j_norm = torch.norm(theta[j], p=2)
        W1_j = W[:, j]
        W1_j_norm = torch.norm(W1_j, p=2)
        max_allowed = M * theta_j_norm
        if W1_j_norm > max_allowed and W1_j_norm > 0:
            W[:, j] = W1_j * (max_allowed / W1_j_norm)
    return W


def fixed_head(m, hidden, seed):
    g = torch.Generator().manual_seed(seed)
    net = LassoNetPrior(m=m, hidden_dims=[hidden, 8], M=10.0)
    theta = torch.randn(1, m, generator=g) * 0.05
    W1 = torch.randn(hidden, m, generator=g)
    theta[0, 0] = 0.0                 # theta 0: the column is zeroed
    W1[:, 1] = 0.0                    # column with norm 0: left alone
    theta[0, 2] = 0.0
    W1[:, 2] = 0.0                    # both 0
    W1[:, 3] = 0.0                    # exactly at the threshold: 3-4-5
    W1[0, 3], W1[1, 3] = 3.0, 4.0     # ||W1_3|| = 5 = M * |0.5|
    theta[0, 3] = -0.5
    theta[0, 4] = 100.0               # far below the threshold
    W1[:, 5] = float("nan")           # NaN column: compare is False
    with torch.no_grad():
        net.skip.weight.copy_(theta)
        net.first_hidden.weight.copy_(W1)
    return net.to(DEVICE)


def same(a, b):
    return torch.equal(torch.nan_to_num(a, nan=7.0), torch.nan_to_num(b, nan=7.0)) \
        and torch.equal(torch.isnan(a), torch.isnan(b))


def check(m, hidden, seed, exact):
    net = fixed_head(m, hidden, seed)
    W0 = net.first_hidden.weight.detach().clone()
    ref = loop_constraint(net.skip.weight.detach().T, W0, net.M)
    net.apply_hierarchy_constraint()
    got = net.first_hidden.weight.detach()
    moved_ref = (ref != W0).any(0)
    moved_got = (got != W0).any(0)
    assert torch.equal(moved_ref, moved_got), (m, hidden, "different columns rescaled")
    assert torch.equal(got[:, 1], W0[:, 1]) and torch.equal(got[:, 2], W0[:, 2])
    assert torch.equal(got[:, 3], W0[:, 3]), "column at the threshold was rescaled"
    assert (got[:, 0] == 0).all(), "theta 0 must zero its column"
    assert torch.isnan(got[:, 5]).all()
    if exact:
        assert same(got, ref), (m, hidden, "not bit-identical")
    else:
        assert torch.allclose(got.nan_to_num(), ref.nan_to_num(), rtol=1e-6, atol=1e-7), (m, hidden)
    return int(moved_got.sum())


def main():
    n = 0
    for seed in range(20):
        # The default first-layer width (10) and widths up to 64 are exact.
        for m, hidden in [(50, 10), (50, 32), (50, 64), (7, 10), (12, 3)]:
            n += check(m, hidden, seed, exact=True)
        for m, hidden in [(50, 200), (50, 1000)]:
            n += check(m, hidden, seed, exact=False)
    print(f"ok: {DEVICE}, {n} columns rescaled across the fixed inputs")


if __name__ == "__main__":
    main()
