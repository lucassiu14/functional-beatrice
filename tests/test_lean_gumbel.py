#!/usr/bin/env python3
"""network.forward(lean=True) against the default path.

    BEATRICE_DEVICE=cuda python tests/test_lean_gumbel.py

The lean path skips the two discarded single draws, so the host RNG stream
advances less. On the small preset's region 1:
1. with the stream realigned by hand, the used draws are bit-identical;
2. unaligned, they differ but have the same distribution (per-variant KS at
   alpha = 1e-3, pooled mean and second moment).
"""
import math
import sys

import numpy as np
import torch

from _fixtures import load                                 # noqa: E402
from scripts.convert_to_gpu import gpu                     # noqa: E402
from scripts.convert_to_gpu_scalar import gpu_ts           # noqa: E402
from scripts.trainer_annot import network                  # noqa: E402

NN = [10, 200, 10]       # the joint trainer's default finemapping-net dims
T = 0.5                  # a mid-training temperature
SAMPLES = 4
KS_ALPHA_C = 1.949       # c(alpha) for alpha = 1e-3


def make_model(Z, LD):
    torch.manual_seed(123)
    model = gpu(network(len(Z), [1] + NN, 3, LD, Z))
    model.train()
    return model


def lean(model, n=SAMPLES):
    with torch.no_grad():
        c, c1, c2, imp = model(gpu_ts(T), n, lean=True)
    assert c1 is None and c2 is None
    return c, imp


def default(model, n=SAMPLES):
    with torch.no_grad():
        c, _, _, imp = model(gpu_ts(T), n)
    return c, imp


def check_aligned(model):
    ok = True
    torch.manual_seed(7)
    old = [default(model) for _ in range(5)]
    torch.manual_seed(7)
    new = []
    for _ in range(5):
        c, imp = lean(model)
        new.append((c, imp))
        shape = (imp.numel(), 2)
        torch.rand(shape)            # the default path's z_N1 uniforms
        torch.rand(shape)            # the default path's z_N2 uniforms
    for k, ((co, io), (cn, inew)) in enumerate(zip(old, new)):
        same = torch.equal(co, cn) and torch.equal(io, inew)
        print(f"   call {k}: draws {'bit-identical' if same else 'DIFFER'}")
        ok &= same
    return ok


def ks_stat(a, b):
    a, b = np.sort(a), np.sort(b)
    allv = np.concatenate([a, b])
    fa = np.searchsorted(a, allv, side="right") / len(a)
    fb = np.searchsorted(b, allv, side="right") / len(b)
    return np.abs(fa - fb).max()


def check_distribution(model, n_calls=400):
    ok = True
    torch.manual_seed(11)
    lean(model)
    second_new, _ = lean(model)
    torch.manual_seed(11)
    default(model)
    second_old, _ = default(model)
    changed = not torch.equal(second_new, second_old)
    print(f"   unaligned second call differs from the default path: {changed}")
    ok &= changed

    torch.manual_seed(1001)
    new = torch.cat([lean(model)[0] for _ in range(n_calls)]).cpu().double().numpy()
    torch.manual_seed(2002)
    old = torch.cat([default(model)[0] for _ in range(n_calls)]).cpu().double().numpy()
    n = new.shape[0]
    _, imp = lean(model)
    imp = imp.cpu().double().numpy()
    # variants spanning the range of inclusion probabilities
    order = np.argsort(imp)
    picks = np.unique(order[np.linspace(0, len(order) - 1, 8).astype(int)])
    crit = KS_ALPHA_C * math.sqrt(2.0 / n)
    worst = 0.0
    for j in picks:
        d = ks_stat(new[:, j], old[:, j])
        worst = max(worst, d / crit)
        if d > crit:
            print(f"   variant {j} (imp {imp[j]:.3g}): KS D {d:.4f} > {crit:.4f}")
            ok = False
    print(f"   KS over {len(picks)} variants x {n} draws: worst D / critical = {worst:.3f}")
    # pooled moments over every variant: the difference of means against its
    # standard error (independent streams)
    for name, f in (("mean", lambda x: x), ("second moment", lambda x: x * x)):
        fn, fo = f(new), f(old)
        diff = fn.mean() - fo.mean()
        # every element is an independent draw; pooling variants with
        # different means overstates the variance, so the bound is loose
        se = math.sqrt(fn.var() / fn.size + fo.var() / fo.size)
        z = abs(diff) / se
        print(f"   pooled {name}: new {fn.mean():.6f} old {fo.mean():.6f} (|diff|/se {z:.2f})")
        ok &= z < 6.0
    return ok


def main():
    print(f"device: {gpu(torch.zeros(1)).device}")
    Z, LD = load("small", 1)
    model = make_model(Z, LD)
    print("1. aligned stream: lean draws vs default draws")
    ok1 = check_aligned(model)
    print("2. unaligned stream: same distribution of the used draws")
    ok2 = check_distribution(model)
    ok = ok1 and ok2
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
