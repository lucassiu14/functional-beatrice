#!/usr/bin/env python3
"""Component test: the row-chunked LassoNet prior head against the plain one.

    python tests/test_chunked_head.py            # CPU, and CUDA when available

`LassoNetPrior.forward(..., row_chunk=c)` evaluates the hidden path over
chunks of c rows and recomputes each chunk in the backward (`_RowChunkedHead`).
It must give the plain head's p_0 and logit per row and the plain head's
gradient for every parameter, up to float32 rounding (a GEMM over fewer rows
may round differently, and the weight gradients are summed chunk by chunk).

Checked on a synthetic input of 1,003 rows, with chunk sizes that give one row
per chunk, several chunks with a ragged last one, one row short of the input,
exactly the input and more than the input (the last two take the plain path),
under p0_only=True (the joint trainer's call) and p0_only=False. The chunked
path treats the input as a constant; an input that requires grad takes the
plain path, so its input gradient is checked to equal the plain head's. Under
no_grad the plain path runs and the output is bit-identical. Also checks
joint_trainer.head_chunk_size's auto rule.
"""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import scripts.trainer_annot as ta      # noqa: E402
import scripts.joint_trainer as jt      # noqa: E402

N, M, HIDDEN = 1003, 50, [10, 200, 10]
CHUNKS = (1, 97, 256, N - 1, N, 5000)
RTOL, ATOL = 1e-5, 1e-6     # float32


def close(a, b):
    return torch.allclose(a, b, rtol=RTOL, atol=ATOL)


def step(head, X, T, w, row_chunk, p0_only):
    head.zero_grad(set_to_none=True)
    if X.grad is not None:
        X.grad = None
    _, _, _, p0 = head(X, T, 1, p0_only=p0_only, row_chunk=row_chunk)
    logit = head.last_logit
    loss = (p0 * w).sum() + 1e-2 * (logit * w.flip(0)).sum()
    loss.backward()
    return (p0.detach().clone(), logit.detach().clone(),
            {n: p.grad.clone() for n, p in head.named_parameters()},
            None if X.grad is None else X.grad.clone())


def check_device(dev):
    ok = True
    torch.manual_seed(0)
    head = ta.LassoNetPrior(M, HIDDEN).to(dev)
    head.train()
    X = torch.rand(N, M, device=dev)
    X[:, :30] = (X[:, :30] > 0.7).float()      # binary + continuous, as real
    T = torch.tensor(0.5, device=dev)
    w = torch.randn(N, device=dev)

    for p0_only in (True, False):
        ref = step(head, X, T, w, 0, p0_only)
        for c in CHUNKS:
            got = step(head, X, T, w, c, p0_only)
            good = close(got[0], ref[0]) and close(got[1], ref[1])
            bad = [n for n in ref[2] if not close(got[2][n], ref[2][n])]
            good &= not bad
            print(f"  {dev} p0_only={p0_only} chunk={c}: "
                  f"{'ok' if good else 'MISMATCH ' + ','.join(bad)}")
            ok &= good

    # An input that requires grad takes the plain path: same input gradient.
    Xg = X.clone().requires_grad_()
    ref = step(head, Xg, T, w, 0, True)
    got = step(head, Xg, T, w, 97, True)
    good = (ref[3] is not None and got[3] is not None
            and torch.equal(got[3], ref[3]) and torch.equal(got[0], ref[0])
            and all(torch.equal(got[2][n], ref[2][n]) for n in ref[2]))
    print(f"  {dev} input requiring grad (plain path, input gradient): "
          f"{'ok' if good else 'MISMATCH'}")
    ok &= good

    # Under no_grad the plain path runs: bit-identical.
    with torch.no_grad():
        a = head(X, T, 1, p0_only=True)[3]
        b = head(X, T, 1, p0_only=True, row_chunk=97)[3]
    good = torch.equal(a, b)
    print(f"  {dev} no_grad: {'ok' if good else 'MISMATCH'}")
    ok &= good
    return ok


def main():
    ok = True
    assert jt.head_chunk_size({'head_chunk': 0}, 'cpu') == 0
    assert jt.head_chunk_size({'head_chunk': 0}, 'cuda') == jt.HEAD_CHUNK_ROWS
    assert jt.head_chunk_size({'head_chunk': 7}, 'cpu') == 7
    assert jt.head_chunk_size({'head_chunk': 7, 'prior_head': 'linear'},
                              'cuda') == 0
    print("head_chunk_size: ok")
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for dev in devices:
        ok &= check_device(dev)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
