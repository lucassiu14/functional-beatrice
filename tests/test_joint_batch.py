#!/usr/bin/env python3
"""Component test: the joint step's batched solve against the per-region path.

    python tests/test_joint_batch.py            # device from BEATRICE_DEVICE
    BEATRICE_DEVICE=cuda python tests/test_joint_batch.py

run_joint solves every region's K x K Woodbury system of a step in ONE
batched inverse + logdet (`_batched_log_likelihood`), and replaces the
per-draw host checks `if not torch.isfinite(ll): continue` and
`u.max() > best_u.max()` with device-side masks (`_region_finish`,
`_best_draw`). This checks, on fixed inputs:

1. the batched log-likelihoods against the per-matrix formula the old loop
   evaluated (torch.inverse / torch.logdet of one (K, K) matrix at a time),
   to float32 tolerance, and that the batch is no further from a float64
   evaluation than the per-matrix path is; mixed K (identity padding) too;
2. the non-finite masking against the old host `isfinite ... continue`
   loop: equal region loss, and the same (finite) gradients, including a
   region with a non-finite draw;
3. the best-draw choice against the old host scan `u.max() > best_u.max()`,
   identical indices over every combination of ties, NaN maxima and
   non-finite draws for up to 4 draws.

Uses the small preset's AR(1) LD and the medium preset's panel LD.
"""
import itertools
import math
import os
import subprocess
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scripts.convert_to_gpu import gpu                     # noqa: E402
from scripts.convert_to_gpu_scalar import gpu_ts           # noqa: E402
from scripts.ld_regularisation import regularize_ld        # noqa: E402
import scripts.joint_trainer as jt                         # noqa: E402

N_SUB, SIGMA_SQ = 50_000, 0.0899
REL_TOL = 2e-5      # |batched - single| / max(1, |single|) on a log-likelihood


def load(preset, region):
    data = os.path.join(REPO, {"small": "examples/data", "medium": "examples/data_medium"}[preset])
    if not os.path.exists(os.path.join(data, "manifest.tsv")):
        subprocess.run([sys.executable, os.path.join(REPO, "examples", "make_example_data.py"),
                        "--preset", preset], check=True, stdout=subprocess.DEVNULL)
    z = np.loadtxt(os.path.join(data, f"region{region}.z"), usecols=1)
    ld_path = os.path.join(data, f"region{region}.npy")
    ld = np.load(ld_path) if os.path.exists(ld_path) else np.loadtxt(
        os.path.join(data, f"region{region}.ld"))
    LD = regularize_ld(gpu(torch.from_numpy(ld.astype(np.float32))))
    Z = gpu(torch.from_numpy(z.astype(np.float32)))
    return Z, LD


def concrete(p, rng, n):
    """n draws of concrete-like weights: a few near 1, the rest small."""
    c = rng.uniform(0, 0.02, (n, p))
    for i in range(n):
        hot = rng.choice(p, 6, replace=False)
        c[i, hot] = rng.uniform(0.3, 1.0, 6)
    return gpu(torch.from_numpy(c.astype(np.float32)))


# ---- the old per-draw path, verbatim from the parent's _region_elbo --------
def old_ll(VU, zU, zA):
    K = VU.shape[0]
    eyeKC = gpu(torch.eye(K))
    inv = torch.inverse(eyeKC + VU)
    quad = -torch.mm(torch.mm(zU, inv), zA)
    sigma = eyeKC + VU + 1e-6 * eyeKC
    sigma2 = -quad / 2
    return -torch.logdet(sigma) / 2 + sigma2


def ll64(VU, zU, zA):
    VU, zU, zA = VU.double(), zU.double(), zA.double()
    K = VU.shape[0]
    eye = torch.eye(K, dtype=torch.float64, device=VU.device)
    inv = torch.inverse(eye + VU)
    quad = -(zU @ inv @ zA)
    return (-torch.logdet(eye + VU + 1e-6 * eye) / 2 - quad / 2).reshape(())


def old_region_loss(c, imp, p_0, draws_ll, draws, lambda_reg):
    """The parent's loop after the solve: host isfinite skip + best scan."""
    eps = gpu_ts(1e-7)
    loss = gpu_ts(0.0)
    valid_samples = 0
    best_u, best_ind = None, None
    for ll, (u, ind) in zip(draws_ll, draws):
        valid_samples += 1
        if not torch.isfinite(ll):
            continue
        loss += -ll.squeeze()
        if (best_u is None) or (u.max() > best_u.max()):
            best_u, best_ind = u, ind
    if valid_samples == 0:
        best_ind = torch.topk(c[0], 1).indices
        valid_samples = 1
    x2 = imp[best_ind]
    x1 = p_0[best_ind]
    kl_loss = torch.sum(x2 * (torch.log(x2 + eps) - torch.log(x1 + eps))) + \
        torch.sum((1 - x2) * (torch.log(1 - x2 + eps) - torch.log(1 - x1 + eps)))
    reg_loss = lambda_reg * torch.sum(p_0 ** 2)
    return (loss / valid_samples) + kl_loss + reg_loss


def old_best(umax, fin):
    best = None
    for k, (u, f) in enumerate(zip(umax, fin)):
        if not f:
            continue
        if best is None or u > umax[best]:
            best = k
    return -1 if best is None else best


# ---- 1. batched vs per-matrix log-likelihoods ------------------------------
def check_batched(regions, rng):
    ok = True
    pieces, Ks = [], []
    for Z, LD in regions:
        p = len(Z)
        for K in ([51, 51] if p > 1000 else [min(51, p), 7]):
            cc = concrete(p, rng, 1)[0]
            ind = torch.topk(cc, K).indices
            pieces.append(jt._woodbury_pieces(Z.unsqueeze(1), LD, N_SUB, SIGMA_SQ, cc, ind))
            Ks.append(K)
    for name, sel in (("all K=51", [i for i, k in enumerate(Ks) if k == 51]),
                      ("mixed K (padded)", list(range(len(Ks))))):
        ps = [pieces[i] for i in sel]
        b = jt._batched_log_likelihood(*zip(*ps))
        s = torch.stack([old_ll(*q).reshape(()) for q in ps])
        r = torch.stack([ll64(*q) for q in ps])
        rel = ((b - s).abs() / s.abs().clamp(min=1)).max().item()
        err_b = ((b.double() - r).abs() / r.abs().clamp(min=1)).max().item()
        err_s = ((s.double() - r).abs() / r.abs().clamp(min=1)).max().item()
        good = rel <= REL_TOL and err_b <= 2 * err_s + 1e-6
        print(f"  {name:18s} B={len(ps):2d}  max rel |batched-single| {rel:.2e} (tol {REL_TOL:.0e});"
              f" vs float64: batched {err_b:.2e}, single {err_s:.2e}  {'ok' if good else 'FAIL'}")
        ok &= good
    return ok


# ---- 2. masking: region loss and gradients, old loop vs new phases ---------
def check_masking(regions, rng):
    ok = True
    lambda_reg = 1e-3
    cases = [("finite, 1 draw", 1, []), ("finite, 3 draws", 3, []),
             ("draw 1 of 3 NaN", 3, [1]), ("draw 0 of 3 inf", 3, [0]),
             ("draws 0,2 of 3 bad", 3, [0, 2])]
    for Z, LD in regions:
        p = len(Z)
        K = min(51, p)
        for name, n, bad in cases:
            base = concrete(p, rng, n)
            imp0 = gpu(torch.from_numpy(rng.uniform(0.01, 0.9, p).astype(np.float32)))
            p00 = gpu(torch.from_numpy(rng.uniform(1e-4, 4e-2, p).astype(np.float32)))
            out = []
            for new in (False, True):
                c = base.clone().requires_grad_(True)
                p_0 = p00.clone().requires_grad_(True)
                imp = imp0 * 1.0
                draws, pcs = [], []
                for i in range(n):
                    u, ind = torch.topk(c[i], K)
                    VU, zU, zA = jt._woodbury_pieces(Z.unsqueeze(1), LD, N_SUB, SIGMA_SQ, c[i], ind)
                    if i in bad:          # a non-finite draw
                        zA = zA * (math.nan if i % 2 else math.inf)
                    draws.append((u, ind))
                    pcs.append((VU, zU, zA))
                if new:
                    ll = jt._batched_log_likelihood(*zip(*pcs))
                    st = dict(imp=imp, p_0=p_0, c=c,
                              draws=[(u, ind) + q for (u, ind), q in zip(draws, pcs)])
                    loss = jt._region_finish(st, ll, lambda_reg)
                else:
                    lls = [old_ll(*q) for q in pcs]
                    loss = old_region_loss(c, imp, p_0, lls, draws, lambda_reg)
                loss.backward()
                out.append((loss.detach(), c.grad.clone(), p_0.grad.clone()))
            (l0, gc0, gp0), (l1, gc1, gp1) = out
            fin = bool(torch.isfinite(gc1).all() and torch.isfinite(gp1).all())
            dl = abs(l1.item() - l0.item()) / max(1.0, abs(l0.item()))
            dgc = ((gc1 - gc0).abs().max() / gc0.abs().max().clamp(min=1e-12)).item()
            dgp = ((gp1 - gp0).abs().max() / gp0.abs().max().clamp(min=1e-12)).item()
            good = fin and dl <= REL_TOL and dgc <= 1e-3 and dgp <= 1e-3
            print(f"  p={p:5d} {name:20s} loss rel {dl:.1e}  grad c rel {dgc:.1e}"
                  f"  grad p0 rel {dgp:.1e}  finite grads {fin}  {'ok' if good else 'FAIL'}")
            ok &= good
    return ok


# ---- 3. best-draw choice: every combination for up to 4 draws --------------
def check_best():
    vals = [1.0, 2.0, 2.0, math.nan, 0.5]
    n_cases = n_bad = 0
    for n in range(1, 5):
        for umax in itertools.product(vals, repeat=n):
            for fin in itertools.product([True, False], repeat=n):
                want = old_best(umax, fin)
                got = jt._best_draw(gpu(torch.tensor(umax, dtype=torch.float32)),
                                    gpu(torch.tensor(fin))).item()
                n_cases += 1
                if got != want:
                    n_bad += 1
                    if n_bad <= 5:
                        print(f"  MISMATCH umax={umax} fin={fin}: old {want}, new {got}")
    print(f"  best-draw choice: {n_cases - n_bad} of {n_cases} identical (ties, NaN, non-finite)")
    return n_bad == 0


def main():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    print(f"device: {gpu(torch.zeros(1)).device}")
    regions = [load("small", 1), load("small", 2), load("medium", 6), load("medium", 3)]
    print("1. batched inverse/logdet vs per-matrix")
    ok1 = check_batched(regions, rng)
    print("2. non-finite masking: region loss and gradients vs host skip")
    ok2 = check_masking(regions, rng)
    print("3. best-draw selection vs host scan")
    ok3 = check_best()
    ok = ok1 and ok2 and ok3
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
