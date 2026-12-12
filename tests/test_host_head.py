#!/usr/bin/env python3
"""LassoNetPrior on a pinned host input (uploaded per row chunk) against the
same head on the device input.

    python tests/test_host_head.py            # needs CUDA; skips without it

Same p_0, logit and gradients to float32 tolerance for several chunk sizes,
bit-identical with one chunk covering the input and under no_grad, and
within tolerance after two Adam steps.
"""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import scripts.trainer_annot as ta      # noqa: E402

N, M, HIDDEN = 3001, 50, [10, 200, 10]
CHUNKS = (1, 997, 1024, N, 5000)
RTOL, ATOL = 1e-5, 1e-6


def close(a, b):
    # atol scales with the largest entry: a gradient summed over thousands of
    # rows in another order rounds relative to its size, not to 1.
    b = b.to(a.device)
    return torch.allclose(a, b, rtol=RTOL,
                          atol=ATOL * max(1.0, float(b.abs().max())))


def step(head, X, T, w, row_chunk, p0_only):
    head.zero_grad(set_to_none=True)
    _, _, _, p0 = head(X, T, 1, p0_only=p0_only, row_chunk=row_chunk)
    logit = head.last_logit
    loss = (p0 * w).sum() + 1e-2 * (logit * w.flip(0)).sum()
    loss.backward()
    return (p0.detach().clone(), logit.detach().clone(),
            {n: p.grad.clone() for n, p in head.named_parameters()})


def main():
    if not torch.cuda.is_available():
        print("  [SKIP] no CUDA device")
        return 0
    dev = torch.device('cuda')
    ok = True
    torch.manual_seed(0)
    head = ta.LassoNetPrior(M, HIDDEN).to(dev)
    head.train()
    Xd = torch.rand(N, M, device=dev)
    Xd[:, :30] = (Xd[:, :30] > 0.7).float()
    Xh = Xd.cpu().pin_memory()
    T = torch.tensor(0.5, device=dev)
    w = torch.randn(N, device=dev)

    for p0_only in (True, False):
        for ref_chunk in (0, 1024):
            ref = step(head, Xd, T, w, ref_chunk, p0_only)
            for c in CHUNKS:
                got = step(head, Xh, T, w, c, p0_only)
                good = (got[0].is_cuda and close(got[0], ref[0])
                        and close(got[1], ref[1]))
                bad = [n for n in ref[2] if not close(got[2][n], ref[2][n])]
                good &= not bad
                print(f"  p0_only={p0_only} ref_chunk={ref_chunk} host "
                      f"chunk={c}: {'ok' if good else 'MISMATCH ' + ','.join(bad)}")
                ok &= good

    # A host X without row_chunk takes HOST_CHUNK_ROWS; still the same.
    ref = step(head, Xd, T, w, 0, True)
    got = step(head, Xh, T, w, 0, True)
    good = close(got[0], ref[0]) and all(close(got[2][n], ref[2][n]) for n in ref[2])
    print(f"  host, row_chunk=0: {'ok' if good else 'MISMATCH'}")
    ok &= good

    # One chunk covering the input: bit-identical to the plain head.
    ref = step(head, Xd, T, w, 0, True)
    got = step(head, Xh, T, w, N, True)
    good = (torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
            and all(torch.equal(got[2][n], ref[2][n]) for n in ref[2]))
    print(f"  host, one chunk: {'bit-identical' if good else 'MISMATCH'}")
    ok &= good

    # no_grad, eval (the post phase): bit-identical to the device input.
    head.eval()
    for rows in (1, 777, N):
        with torch.no_grad():
            _, _, _, pd_ = head(Xd[:rows], T, 1)
            ld_ = head.last_logit.clone()
            fd = head.feature_importance.copy()
            _, _, _, ph = head(Xh[:rows], T, 1)
            lh = head.last_logit.clone()
            fh = head.feature_importance.copy()
        good = (torch.equal(pd_, ph) and torch.equal(ld_, lh)
                and (fd == fh).all())
        print(f"  no_grad eval rows={rows}: "
              f"{'bit-identical' if good else 'MISMATCH'}")
        ok &= good
    head.train()

    # Two optimiser steps, with the proximal and hierarchy steps: parameters
    # stay within float32 rounding of the device-input run.
    states = []
    for X, rc in ((Xd, 1024), (Xh, 1024)):
        torch.manual_seed(1)
        h = ta.LassoNetPrior(M, HIDDEN).to(dev)
        h.train()
        opt = torch.optim.Adam(h.parameters(), lr=0.002)
        for _ in range(2):
            opt.zero_grad()
            _, _, _, p0 = h(X, T, 1, p0_only=True, row_chunk=rc)
            ((p0 * w).sum() + 1e-2 * (h.last_logit * w.flip(0)).sum()).backward()
            opt.step()
            h.proximal_l1(0.01, 0.002)
            h.apply_hierarchy_constraint()
        states.append({n: p.detach().clone() for n, p in h.named_parameters()})
    bad = [n for n in states[0] if not close(states[1][n], states[0][n])]
    print(f"  two Adam steps: {'ok' if not bad else 'MISMATCH ' + ','.join(bad)}")
    ok &= not bad

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
