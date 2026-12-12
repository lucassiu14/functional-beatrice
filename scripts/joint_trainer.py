"""
joint_trainer.py  -  cross-region joint prior training for (Functional) BEATRICE.

Why. Functional BEATRICE fits its annotation prior (`LassoNetPrior`) from a
SINGLE locus. That is an underpowered estimation problem: one region supplies
too few causal variants to pin down what is a genome-wide quantity, so the prior
over-fits annotation noise and calibration suffers. This module trains ONE
shared prior head jointly across ALL regions given to it:

    L(phi, {psi_r}) = sum_r  ELBO_r( psi_r ; p0_r = f_phi(v_r) )

  - phi   = the ONE shared prior head (annotations -> per-SNP prior). It sees
            every region's evidence at every optimiser step.
  - psi_r = the region's own variational fine-mapping posterior (its own
            `network`). These stay SEPARATE: which SNPs are causal differs by
            region.
  - only p0 = f_phi(v) is shared; the likelihood (Z_r, LD_r) is per-region.

Each optimiser step accumulates the mean of the per-region losses, then does ONE
backward and ONE step, so phi's gradient is (1/R) sum_r d ELBO_r / d phi. This is
the JOINT scheme, not the sequential `--prior_weights` warm-start chain, which is
order-dependent and forgets earlier regions.

Regions are weighted EQUALLY, not by size: each locus is treated as one
exchangeable draw of the shared enrichment, so a large region does not get a
larger say in the annotation map.

Two swappable prior heads:
  - prior_head='lassonet' -> `LassoNetPrior` from trainer_annot.py
  - prior_head='linear'   -> `LinearPrior` below, a plain logistic map

The per-region ELBO maths (`_region_elbo`, `_abf`) is copied verbatim from
`finemapper_lassonet.train` / `.abf` in trainer_annot.py, so the joint and
single-region paths use identical likelihood, KL and regularisation terms and
differ only in the optimisation.
"""
import hashlib
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable

from scripts.convert_to_gpu import gpu
from scripts.convert_to_gpu_and_tensor import gpu_t
from scripts.convert_to_gpu_scalar import gpu_ts, gpu_const, gpu_eye
from scripts.convert_to_cpu import cpu
from scripts.device import rand_like_hostrng, device_report
from scripts.trainer_annot import (
    network, LassoNetPrior, regularize_ld, calculate_pip, reformat_memo,
    save_object,
)
import scripts.generate_credible_sets as gen_cred
from scripts.ld_regularisation import regularize_ld_cached
import scripts.ld_regularisation as _ld_reg


# ---------------------------------------------------------------------------
# A simple SHARED logistic map on annotations.
# Same forward interface as LassoNetPrior (returns ..., imp_o = p0), so the joint
# loop is head-agnostic. No hidden layers, no L1 / hierarchy (proximal ops are
# no-ops), giving a funmap/PolyFun-style global-coefficient prior.
# ---------------------------------------------------------------------------
class LinearPrior(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.skip = nn.Linear(m, 2, bias=True)   # 2-logit softmax, matches LassoNet
        self.imp = []
        self.feature_importance = None

    def compute_feature_importance(self):
        theta = self.skip.weight.T               # (m, 2)
        contrast = theta[:, 1] - theta[:, 0]     # identifiable logit contrast
        self.feature_importance = torch.abs(contrast).detach().cpu().numpy()
        return torch.abs(contrast)

    # L1 / hierarchy are meaningless for a plain linear head -> no-ops so the joint
    # loop can call them unconditionally.
    def proximal_l1(self, lambda_l1, lr):
        return
    def apply_hierarchy_constraint(self):
        return
    def l1_penalty(self):
        return gpu_ts(0.0)

    def gumbel(self, alpha, t):
        u = (-torch.log(-torch.log(rand_like_hostrng(alpha) + 1e-10) + 1e-10) + alpha) / t
        return torch.nn.functional.softmax(u, dim=1)

    def forward(self, X, T, samples, p0_only=False):
        eps = 1e-7
        out = self.skip(X)                       # (bp, 2)
        # Same identified logit LassoNetPrior stashes, so anchor_prior_mass can
        # renormalise in log space for either head.
        self.last_logit = out[:, 1] - out[:, 0]
        imp = torch.exp(out)
        imp_o = imp[:, 1] / (torch.sum(imp, dim=1) + eps)
        if not p0_only:                          # both lines are device syncs
            self.imp = imp_o.detach().cpu().numpy()
            self.compute_feature_importance()
        if self.training and not p0_only:
            z_N = self.gumbel(torch.log(imp.repeat(samples, 1) + eps), T)
            bin_concrete = z_N[:, 1].reshape(samples, len(imp_o))
            return bin_concrete, None, None, imp_o
        return None, None, None, imp_o


# ---------------------------------------------------------------------------
# Per-region ELBO. Copied from finemapper_lassonet.train / .abf (trainer_annot.py
# lines ~554-668) so JOINT and single-region share identical math. `S` and `memo`
# are per-region (passed in); the shared prior head supplies p_0 = f_phi(v).
# Returns the differentiable region loss; populates `memo` in place (for gen_cred).
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Contracted Woodbury pieces (results.tex eq:contract).
#
# U = n * diag(sigma^2 c) restricted to the K_C columns in `ind`, so U has
# exactly K_C non-zeros: U[ind[k], k] = n * sigma^2 * c[ind[k]] =: w[k]. The
# original code built U as a DENSE (m_r x m_r) diagonal and sliced it, then
# formed sigma_inv = U inv V as a DENSE (m_r x m_r), only to contract it to a
# scalar. That is the 2 m_r^2 K_C term. Every product below is O(m_r K_C) or
# O(K_C^2) instead, and no m_r x m_r matrix is ever allocated.
#
#   V U        = LD[ind][:, ind] * w            (K, K)
#   z^T U      = z[ind]^T * w                   (1, K)
#   V s        = z[ind]                         (K, 1)
#
# Algebraically identical to the dense form; floating-point results differ in
# the last bits because the contraction order changes.
#
# NO LINEAR SOLVE. These pieces were written in terms of s = LD^-1 z, and the
# only two things ever taken from s were
#   V s = LD[ind, :] LD^-1 z = z[ind]   - an identity, not an approximation;
#   z^T s                               - a constant per region: no gradient,
#                                         and a common factor of every ABF,
#                                         so it cancels in every PIP.
# So s is never needed, and neither is the O(m_r^3) solve per region that
# built it nor the O(K m_r) product per call that consumed it. The quadratic
# forms below are therefore exactly what they were, up to float32 rounding
# in LD^-1 z - which was the less accurate of the two routes.
# ---------------------------------------------------------------------------
def _woodbury_pieces(z, ld, n_sub, sigma_sq, cc, ind):
    """Return (VU, zU, zA) with no m_r x m_r intermediate. zA = z[ind] is
    V LD^-1 z; see the note above."""
    w = n_sub * sigma_sq * cc[ind]            # (K,) the non-zero entries of U
    VU = ld[ind][:, ind] * w.unsqueeze(0)     # (K, K)  == V @ U
    zU = (z[ind].squeeze(-1) * w).unsqueeze(0)  # (1, K) == z^T @ U
    zA = z[ind].reshape(-1, 1)                # (K, 1)  == V @ LD^-1 z
    return VU, zU, zA


def _abf(z, ld, memo, n_sub, sigma_sq, cc, p0, K_C, eps, top=None):
    """Populate memo[g] with the log-ABF of g = {j in top-K_C of cc : cc_j > eps}.

    `top` is the caller's torch.topk(cc, K_C) indices when it has them; the
    selection is then made on the device and only the <= K_C chosen indices
    cross to the host, once, for the memo key. U's weight is the constant
    n_sub * sigma_sq (the configuration's concrete values are not used), so it
    is applied as a scalar rather than through an M-length vector of ones."""
    if top is None:
        top = torch.topk(cc, K_C).indices
    top_v = cc[top]
    sel = torch.sort(top[top_v > eps]).values
    # A tie straddling the top-K boundary (a value above eps shared by a chosen
    # and an unchosen variant) is broken by torch.topk and np.argsort in
    # different orders. The memo key must not depend on that, so such a draw
    # takes the original host argsort below. The flag rides on the same
    # device-to-host copy as the indices.
    kth = top_v[-1]
    tie = ((kth > eps) & ((cc == kth).sum() != (top_v == kth).sum())).long()
    host = torch.cat([sel, tie.reshape(1)]).cpu().numpy()
    if host[-1]:
        id_sort = np.argsort(cpu(cc).data.numpy())[::-1][:K_C]
        ind = np.array(sorted(id_sort[cpu(torch.where(cc[list(id_sort)] > eps)[0]).data.numpy()]),
                       dtype=np.int64)
        sel = gpu(torch.from_numpy(ind))
    else:
        ind = host[:-1]
    ind_m = tuple(ind)
    if len(ind) > 0:
        if ind_m in memo:
            return memo[ind_m]
        w = n_sub * sigma_sq                      # U's non-zero entries
        VU = ld[sel][:, sel] * w                  # (K, K)  == V @ U
        zU = (z[sel].squeeze(-1) * w).unsqueeze(0)  # (1, K) == z^T @ U
        zA = z[sel].reshape(-1, 1)                # (K, 1)  == V @ LD^-1 z
        eyeK = gpu_eye(len(ind))
        inv = torch.inverse(eyeK + VU)
        # _abf's sigma_inv is U inv V (no identity term), so the quadratic form
        # is (z^T U) inv (V LD^-1 z) = (z^T U) inv z[ind].
        sigma2 = torch.mm(torch.mm(zU, inv), zA) / 2
        sigma = eyeK + VU
        prior = 1 - p0
        prior[sel] = p0[sel]
        res = -torch.logdet(sigma) / 2 + sigma2 + torch.sum(torch.log(prior))
        memo[ind_m] = float(res.detach().cpu().numpy().squeeze())
        return res
    return None


# ---------------------------------------------------------------------------
# Posterior completion
#
# `calculate_pip` (trainer_annot.py:38) forms
#
#     PIP_j = sum_{g in M, j in g} w(g) / sum_{g in M} w(g)
#
# over M = `memo`, the set of configurations the Concrete sampler happened to
# visit. The WEIGHTS are correct: with S = LD^{-1} z (trainer_annot.py:957),
# VS = LD[ind,:] LD^{-1} z = z[ind], so w(g) is the standard approximate Bayes
# factor times the independent-Bernoulli configuration prior. The INDEX SET is
# not: the posterior normalises over all 2^m configurations, this sum over the
# visited ones.
#
# Omitting a configuration drops it from the numerator AND the denominator.
#
# CORRECTED 2026-11-17. This comment used to argue that the omitted
# configurations are the ones that would DILUTE PIP_j, so the bias is upward /
# over-confident, and that the FDR@0.95 floor followed from it. The paired
# canary (jobs 4580/4581, 26 scenarios) refuted that: completing the sum raised
# realised mass in 26 of 26 scenarios. The mass M was missing therefore sits on
# LARGER configurations, so truncation biased the PIPs DOWNWARD, and completion
# cannot be the explanation for either the ece_hi=0.232 over-confidence or the
# FDR floor. Completion is still worth having on its own terms - mean dAP
# +0.0442 over those 26 scenarios, 19 wins / 6 losses - but as an accuracy fix,
# not an FDR fix.
#
# What the floor does follow from: sum_j PIP_j = E[|gamma| | gamma in M], and
# the trainer's draws have |gamma| = #{j in top-`sparse_concrete` : c_j >
# `gamma`} (:141-144, :395). The number of variants able to hold a high PIP is
# therefore set by `gamma`, which has been pinned at the Python default 0.1
# since it was first exposed (2026-11-10) and never searched. See the
# FB_SIZE_LOG diagnostic in generate_credible_sets.py, which measures the
# weighted size distribution the reported PIPs are formed from.
#
# Completing the sum changes NO model, NO prior and NO likelihood. It evaluates
# terms that were always in the definition of the posterior, using the same
# `w`. The moves are add / delete / swap - the neighbourhood of
# generate_credible_sets.py:241-290, which today runs only AFTER the PIPs, to
# build credible sets - i.e. FINEMAP's shotgun neighbourhood (Benner et al.
# 2016), applied where it belongs.
#
# `mass_gained` per round is reported so convergence is auditable: when a round
# discovers a negligible share of new mass, M covers the posterior and the PIPs
# are the posterior's, not the sampler's.
# ---------------------------------------------------------------------------
def _abf_at(z, ld, memo, n_sub, sigma_sq, p0, ind, mean_memo, _cap=10 ** 15):
    """ABF for an EXPLICIT configuration, on the post-`reformat_memo` scale.

    Identical formula to `_abf`; differs only in taking `ind` directly rather
    than deriving it from a Concrete draw, and in storing exp(res - mean_memo)
    instead of res - which is the scale the memo carries once `reformat_memo`
    has run, and the scale `generate_credible_sets.abf` writes, so the two
    interoperate on one memo.
    """
    key = tuple(sorted(int(i) for i in ind))
    if key in memo:
        return memo[key]
    if len(key) == 0:
        return None
    idx = list(key)
    # The training path hands `_woodbury_pieces` Zc = Z.unsqueeze(1), but a
    # region dict stores the 1-D Z that `_load_region` returns. Normalise here
    # so either shape is accepted.
    if z.dim() == 1:
        z = z.unsqueeze(-1)
    cc = gpu(torch.ones(len(z)))
    VU, zU, zA = _woodbury_pieces(z, ld, n_sub, sigma_sq, cc, idx)
    eyeK = gpu(torch.eye(len(idx)))
    inv = torch.inverse(eyeK + VU)
    # Same contraction as _abf: sigma_inv is U inv V, so the quadratic form is
    # (z^T U) inv z[ind].
    sigma2 = torch.mm(torch.mm(zU, inv), zA) / 2
    prior = 1 - p0
    prior[idx] = p0[idx]
    ex = (-torch.logdet(eyeK + VU) / 2 + sigma2
          + torch.sum(torch.log(prior)) - mean_memo)
    val = float(torch.clamp(torch.exp(torch.clamp(ex, max=math.log(_cap))),
                            max=_cap).detach().cpu().numpy().squeeze())
    memo[key] = val
    return val


def complete_posterior(memo, mean_memo, z, ld, n_sub, sigma_sq, p0, bp,
                       n_seed=8, width=32, max_rounds=4, tol=1e-3, kmax=None):
    """Enlarge `memo` by add/delete/swap until new mass falls below `tol`.

    Mutates `memo` in place and returns a per-round diagnostic. `kmax` defaults
    to the largest configuration the sampler itself reached, so completion
    finishes the sum over the configuration sizes the model already explores
    rather than widening the model's notion of sparsity.

    `width` restricts add/swap to the top-`width` variants by current PIP. A
    configuration that swaps in a variant with negligible marginal evidence
    carries negligible weight, so this costs little mass - and `mass_gained`
    reports what each round actually found, so the restriction is auditable
    rather than assumed.

    THE RESIDUAL MASS BOUNDS THE PIP ERROR. With W the total weight over all
    configurations, W_M the weight over the visited ones, delta = (W - W_M)/W,
    and A(j) = A_M(j) + a where 0 <= a <= W - W_M,

        PIP_M(j) - PIP_exact(j) = [delta*A_M(j) - (1 - delta)*a]
                                  / (W * (1 - delta))

    which is at most delta*PIP_M(j) (at a = 0, i.e. none of the omitted mass
    contains j) and at least -delta (at a maximal). So

        |PIP_M(j) - PIP_exact(j)| <= delta        for every j.

    The bias is therefore upward wherever the omitted configurations mostly
    exclude j - which is the common case, since an under-dispersed proposal
    misses the competing configurations first. `mass_gained` falling below the
    tolerance is evidence that delta is small, so it is a calibration bound and
    not merely a progress signal. Verified against exhaustive enumeration in
    scripts/tuning/test_posterior_completion.py.
    """
    sizes = [len(g) for g in memo if len(g) > 0]
    if not sizes:
        return []
    if z.dim() == 1:                    # see the note in `_abf_at`
        z = z.unsqueeze(-1)
    if kmax is None:
        kmax = max(sizes)
    history = []
    with torch.no_grad():
        for rnd in range(int(max_rounds)):
            before = float(sum(memo.values()))
            if before <= 0:
                break
            pip = calculate_pip(memo, bp)
            search = [int(i) for i in np.argsort(np.asarray(pip))[::-1][:width]]
            seeds = [g for g, _ in sorted(memo.items(),
                                          key=lambda kv: -kv[1])[:n_seed]]
            added = 0
            for g in seeds:
                cand = []
                for i in range(len(g)):                       # delete
                    cand.append(g[:i] + g[i + 1:])
                if len(g) < kmax:                             # add
                    for i in search:
                        if i not in g:
                            cand.append(tuple(sorted(g + (i,))))
                for i in range(len(g)):                       # swap
                    for j in search:
                        if j not in g:
                            cand.append(tuple(sorted(g[:i] + g[i + 1:] + (j,))))
                for c in cand:
                    if c and len(c) <= kmax and c not in memo:
                        _abf_at(z, ld, memo, n_sub, sigma_sq, p0, c,
                                mean_memo)
                        added += 1
            after = float(sum(memo.values()))
            gained = (after - before) / after if after > 0 else 0.0
            history.append({"round": rnd + 1, "added": added,
                            "configs": len(memo), "mass_gained": gained,
                            "mass_before": before, "mass_after": after})
            if gained < tol:
                break
    return history


def anchor_prior_mass(p0, mass, logit=None, eps=1e-7):
    """Rescale a region's prior so that sum(p0) == `mass`, differentiably.

    Why this exists. Published BEATRICE (sayangsep/Beatrice-Finemapping,
    scripts/trainer.py:386) does not learn the prior at all:

        p_0 = gpu_t(np.array([1/len(Z)]*len(Z)))

    i.e. p0_j = 1/m for every variant, so sum(p0) = 1 EXACTLY - a prior
    expectation of one causal variant per locus. `n_caus` does not change this;
    it only caps credible-set size in generate_credible_sets.py.

    Our LassoNetPrior instead emits p0_j = sigmoid(theta'x_j + f(x_j)) per
    variant, which fixes the SHAPE of the prior from annotations but leaves its
    SCALE unidentified: nothing in the ELBO ties sum(p0) to anything. The only
    term that touches the scale is lambda_reg * sum(p0**2), which pulls it
    toward 0 rather than toward a calibrated value. Measured on the v4 tuning
    grid, sum(PIP)/#causal ran 2.06 - 35.26 with a median of 5.73, and because
    `abf` uses a Bernoulli configuration prior,

        log p(config) = sum_{j in ind} log p0_j + sum_{j not in ind} log(1-p0_j)

    the posterior expected configuration size - hence sum_j PIP_j - is governed
    directly by sum_j p0_j. An unanchored scale therefore inflates every PIP,
    which is what drove worst-stratum FDR to 0.81.

    Renormalising restores the published scale while KEEPING the annotation
    head's contribution: the head now redistributes a fixed budget of prior
    mass across the locus instead of setting its total. With a flat logit this
    returns p0_j = mass/bp, which is published BEATRICE's 1/m when mass = 1, so
    mass = 1.0 is the faithful setting and larger values are a deliberate,
    documented relaxation for high-S strata.

    `mass <= 0` disables the anchor and returns p0 unchanged, which is the
    pre-existing (unanchored) behaviour.
    """
    if mass is None or mass <= 0:
        return p0
    if logit is not None:
        # The numerically sound form. softmax is invariant to a constant shift of
        # the logit - which is exactly the direction normalisation leaves
        # unidentified and therefore free to drift - and it subtracts the max
        # internally, so neither tail underflows.
        scaled = mass * torch.softmax(logit, dim=0)
    else:
        # Fallback for callers with no logit to hand. Renormalising the
        # probabilities is algebraically identical but NOT stable: see the note
        # above, and LassoNetPrior.forward's. Kept only so the function is total.
        tot = torch.sum(p0)
        tot_v = float(tot.detach())   # detach: `tot` carries requires_grad here
        if not (tot_v > 0.0) or tot_v != tot_v or tot_v == float("inf"):
            return p0
        scaled = p0 * (mass / tot)
    # log(1-p0) must stay finite, so cap just below 1. The cap only binds when a
    # single variant would take essentially the whole budget.
    return torch.clamp(scaled, eps, 1.0 - 1e-6)


def _region_sample(model, p_0, Z, LD, temp, n_samples, sigma_sq,
                   n_sub, K_C, gamma, memo):
    """Phase 1 of a region's loss: run the region's network, take the top-K_C
    of each draw, populate `memo` through _abf, and gather the contracted
    Woodbury pieces (VU, zU, zA). The K_C x K_C systems of every region are
    solved together, in one batch, by `_batched_log_likelihood`."""
    c, _, _, imp = model(temp, n_samples, lean=True)  # region posterior psi_r
    Zc = Z.unsqueeze(1)
    draws = []
    for i in range(n_samples):
        u, ind = torch.topk(c[i], max(1, K_C))
        if ind.numel() == 0:
            continue
        K_C_eff = ind.numel()
        cc = c[i]
        if gamma > 0:
            # _abf's return value is DISCARDED - it runs purely to populate
            # `memo`, which is read after training by reformat_memo /
            # calculate_pip. It therefore contributes nothing to the gradient,
            # yet without no_grad it builds an autograd graph on every one of
            # its ~15,000 calls per scenario. The memo entry is already
            # detached, so this is numerically identical.
            with torch.no_grad():
                _abf(Zc, LD, memo, n_sub, sigma_sq, cc, p_0, K_C_eff, gamma,
                     top=ind)
        VU, zU, zA = _woodbury_pieces(Zc, LD, n_sub, sigma_sq, cc, ind)
        draws.append((u, ind, VU, zU, zA))
    return dict(imp=imp, p_0=p_0, c=c, draws=draws)


def _abf_from_block(Zc, VUsel, sel, memo, key, n_sub, sigma_sq, p0):
    """_abf's memo-miss body, given VUsel = LD[sel][:, sel] (gathered on the
    host) in place of the device gather; the same operations in the same
    order, so the same memo value."""
    w = n_sub * sigma_sq                      # U's non-zero entries
    VU = VUsel * w                            # (K, K)  == V @ U
    zU = (Zc[sel].squeeze(-1) * w).unsqueeze(0)
    zA = Zc[sel].reshape(-1, 1)
    eyeK = gpu_eye(len(key))
    inv = torch.inverse(eyeK + VU)
    sigma2 = torch.mm(torch.mm(zU, inv), zA) / 2
    sigma = eyeK + VU
    prior = 1 - p0
    prior[sel] = p0[sel]
    res = -torch.logdet(sigma) / 2 + sigma2 + torch.sum(torch.log(prior))
    memo[key] = float(res.detach().cpu().numpy().squeeze())


def _sample_regions_host(reg, p0s, K_Cs, temp, n_samples, sigma_sq, gamma,
                         scratch):
    """_region_sample for every region at once, with each region's LD a
    HostLD. The same draws, memo entries and Woodbury pieces as calling
    _region_sample per region on the device-resident LD, with ONE
    device-to-host copy (every draw's top-K indices, its above-gamma mask and
    tie flag) and ONE host-to-device copy (every gathered block) per step in
    place of a device-to-host copy per draw."""
    dev = p0s[0].device
    pin = dev.type == 'cuda'
    eps = gamma
    # 1. Every region's network and top-K, on the device.
    pre, bits = [], []
    for r, p_0, K_C in zip(reg, p0s, K_Cs):
        c, _, _, imp = r['model'](temp, n_samples, lean=True)
        draws = []
        for i in range(n_samples):
            u, ind = torch.topk(c[i], max(1, K_C))
            if ind.numel() == 0:
                continue
            cc = c[i]
            bits.append(ind)
            if gamma > 0:
                with torch.no_grad():         # as _abf's selection
                    top_v = cc[ind]
                    kth = top_v[-1]
                    tie = ((kth > eps) & ((cc == kth).sum()
                                          != (top_v == kth).sum())).long()
                    bits.append((top_v > eps).long())
                    bits.append(tie.reshape(1))
            draws.append((u, ind, cc))
        pre.append((r, p_0, c, imp, draws))
    host = torch.cat(bits).cpu().numpy() if bits else np.zeros(0, np.int64)

    # 2. On the host: read and gather each draw's block, and decide the memo
    # misses (in draw order, so a key repeated within a region is scored once,
    # as the memo lookup did).
    Kmax = max([len(d[1]) for _, _, _, _, ds in pre for d in ds] or [1])
    n_draw = sum(len(ds) for _, _, _, _, ds in pre)
    plan, misses, at = [], [], 0
    for r, p_0, c, imp, draws in pre:
        new_keys = set()
        for (u, ind, cc) in draws:
            K = len(ind)
            ind_h = host[at:at + K]; at += K
            plan.append((ind_h,))
            if gamma > 0:
                mask = host[at:at + K].astype(bool); at += K
                tie = host[at]; at += 1
                if tie:
                    id_sort = np.argsort(cpu(cc).data.numpy())[::-1][:K]
                    cc_h = cpu(cc).data.numpy()
                    sel_h = np.array(sorted(id_sort[cc_h[id_sort] > eps]),
                                     dtype=np.int64)
                    pos = None                # not a subset of ind: read it
                else:
                    pos = np.flatnonzero(mask)
                    pos = pos[np.argsort(ind_h[pos], kind='stable')]
                    sel_h = ind_h[pos]        # == sorted(ind[mask])
                key = tuple(sel_h)
                if len(sel_h) > 0 and key not in r['memo'] \
                        and key not in new_keys:
                    new_keys.add(key)
                    misses.append((r, p_0, sel_h, key, len(plan) - 1, pos))
    n_blk = n_draw + len(misses)
    Kmax = max([Kmax] + [len(m[2]) for m in misses])
    # A miss's block LD[sel][:, sel] is a sub-block of its draw's block
    # LD[ind][:, ind] (sel is a subset of ind, at positions `pos`), so it is
    # cut from that block on the host, after the reads, with no read of its
    # own; only a tie (sel chosen by the host argsort) is read.
    if pin:
        buf = torch.empty((n_blk, Kmax, Kmax), dtype=torch.float32,
                          pin_memory=True)
        ibuf = torch.zeros((max(1, len(misses)), Kmax), dtype=torch.int64,
                           pin_memory=True)
    else:
        buf = torch.empty((n_blk, Kmax, Kmax), dtype=torch.float32)
        ibuf = torch.zeros((max(1, len(misses)), Kmax), dtype=torch.int64)
    buf_np, ibuf_np = buf.numpy(), ibuf.numpy()
    j = 0
    for (r, p_0, c, imp, draws) in pre:
        for _ in draws:
            r['LD'].gather(plan[j][0], buf_np[j], scratch)
            j += 1
    for m, (r, p_0, sel_h, key, jd, pos) in enumerate(misses):
        k = len(sel_h)
        if pos is None:
            r['LD'].gather(sel_h, buf_np[n_draw + m], scratch)
        else:
            buf_np[n_draw + m, :k, :k] = buf_np[jd][np.ix_(pos, pos)]
        ibuf_np[m, :k] = sel_h
    blocks = buf.to(dev, non_blocking=pin)
    sels = ibuf.to(dev, non_blocking=pin)

    # 3. The memo misses, scored as _abf scores them.
    with torch.no_grad():
        for m, (r, p_0, sel_h, key, jd, pos) in enumerate(misses):
            k = len(sel_h)
            _abf_from_block(r['Zc'], blocks[n_draw + m, :k, :k], sels[m, :k],
                            r['memo'], key, r['N'], sigma_sq, p_0)

    # 4. The Woodbury pieces, as _woodbury_pieces forms them.
    states, j = [], 0
    for (r, p_0, c, imp, draws) in pre:
        out = []
        Zc = r['Zc']
        for (u, ind, cc) in draws:
            K = len(ind)
            w = r['N'] * sigma_sq * cc[ind]
            VU = blocks[j, :K, :K] * w.unsqueeze(0)
            zU = (Zc[ind].squeeze(-1) * w).unsqueeze(0)
            zA = Zc[ind].reshape(-1, 1)
            out.append((u, ind, VU, zU, zA))
            j += 1
        states.append(dict(imp=imp, p_0=p_0, c=c, draws=out))
    return states


def _batched_log_likelihood(VUs, zUs, zAs, pad_to=None):
    """Log-likelihood of every (region, draw) system at once, shape (B,).

    Contracted Woodbury: no m_r x m_r matrix is formed. sigma_inv carries the
    identity term, so the quadratic form is
      z^T (I - U inv V) s = z^T s - (z^T U) inv z[ind],   s = LD^-1 z.
    z^T s is DROPPED: it is the same constant in every sample, every step and
    every configuration of a region, so it shifts the loss by a constant and
    leaves every gradient exactly as it was. Keeping it would cost an
    O(m_r^3) solve per region.

    Systems of different size K are padded to the largest with an identity
    block (zero rows/columns of VU, zU and zA, and no 1e-6 jitter there), so
    the padding adds exactly nothing to the quadratic form or the logdet.
    One batched LU differs from per-matrix LU in the last bits only.

    pad_to=(B, K): also pad to at least K and append identity systems up to a
    batch of B, returning only the real systems' results. The batched kernels
    (the M=1 bmm in particular) pick their algorithm by batch size, so a
    region chunk padded to the whole step's batch gets each system's result,
    and gradient, bit for bit as the unchunked batch does."""
    Ks = [v.shape[0] for v in VUs]
    n_real = len(Ks)
    Kmax = max(Ks)
    if pad_to is not None:
        Kmax = max(Kmax, int(pad_to[1]))
    dev = VUs[0].device
    eye = torch.eye(Kmax, device=dev, dtype=VUs[0].dtype)
    if all(k == Kmax for k in Ks):
        VU = torch.stack(VUs)                        # (B, K, K)
        zU = torch.stack(zUs)                        # (B, 1, K)
        zA = torch.stack(zAs)                        # (B, K, 1)
        jitter = 1e-6 * eye
    else:
        F_ = torch.nn.functional
        VU = torch.stack([F_.pad(v, (0, Kmax - k, 0, Kmax - k))
                          for v, k in zip(VUs, Ks)])
        zU = torch.stack([F_.pad(v, (0, Kmax - k)) for v, k in zip(zUs, Ks)])
        zA = torch.stack([F_.pad(v, (0, 0, 0, Kmax - k))
                          for v, k in zip(zAs, Ks)])
        mask = torch.stack([(torch.arange(Kmax, device=dev) < k).to(eye.dtype)
                            for k in Ks])            # (B, K)
        jitter = 1e-6 * torch.diag_embed(mask)
    n_pad = (int(pad_to[0]) - n_real) if pad_to is not None else 0
    if n_pad > 0:
        VU = torch.cat([VU, VU.new_zeros((n_pad, Kmax, Kmax))])
        zU = torch.cat([zU, zU.new_zeros((n_pad, 1, Kmax))])
        zA = torch.cat([zA, zA.new_zeros((n_pad, Kmax, 1))])
        if jitter.dim() == 3:
            jitter = torch.cat([jitter, jitter.new_zeros((n_pad, Kmax, Kmax))])
    # A draw with a non-finite input is solved as the identity system and its
    # result replaced by NaN, so the caller masks it out of the loss and no
    # NaN reaches the other draws' or its own gradients (the old per-draw
    # path skipped such a draw before anything was summed).
    ok = (torch.isfinite(VU).flatten(1).all(1) & torch.isfinite(zU).flatten(1).all(1)
          & torch.isfinite(zA).flatten(1).all(1))     # (B,)
    okm = ok.view(-1, 1, 1)
    VU = torch.where(okm, VU, torch.zeros_like(VU))
    zU = torch.where(okm, zU, torch.zeros_like(zU))
    zA = torch.where(okm, zA, torch.zeros_like(zA))
    A = eye + VU
    inv = torch.inverse(A)
    quad = -torch.bmm(torch.bmm(zU, inv), zA).reshape(-1)
    sigma = A + jitter
    sigma2 = -quad / 2
    ll = -torch.logdet(sigma) / 2 + sigma2
    ll = torch.where(ok, ll, torch.full_like(ll, math.nan))
    return ll[:n_real] if n_pad > 0 else ll


def region_chunk_size(options, reg, device=None):
    """Regions per backward in the joint loop. options['region_chunk'] > 0 is
    taken as given; 0 is auto.

    Between a chunk's forward and its backward the chunk's region networks
    hold about 2 * sum(NN) floats per variant; the shared head's own backward,
    which runs once over every variant whatever the chunking, holds about
    2 * max(prior hidden width) floats per variant on top of its saved
    activations, and so sets a floor that chunking cannot go below. Auto takes
    the fewest chunks whose activations fit under that floor:
    ceil(sum(NN) / max(prior hidden)) of them (2 at the default widths). A
    linear head has no such floor, so there each chunk holds about
    REGION_CHUNK_VARIANTS variants.

    Auto chunks only on CUDA, where the batched solve padded to the whole
    step's batch gives every result and gradient bit for bit; on the CPU
    (where the memory saved is host memory) it keeps one chunk, so the
    default CPU path is unchanged, and an explicit chunk there may differ in
    the last bits."""
    R = len(reg)
    c = int(options.get('region_chunk', 0) or 0)
    if c > 0:
        return min(c, R)
    if device is not None and torch.device(device).type != 'cuda':
        return R
    nn_width = sum(int(x) for x in options.get('NN', []) or [0])
    head_width = (max([int(x) for x in options.get('prior_neural_network', [])]
                      or [0])
                  if options.get('prior_head') != 'linear' else 0)
    if head_width > 0:
        n_chunks = -(-nn_width // head_width)
    else:
        n_chunks = -(-sum(r['bp'] for r in reg) // REGION_CHUNK_VARIANTS)
    n_chunks = min(R, max(1, n_chunks))
    return -(-R // n_chunks)


# Variants per region chunk under --region_chunk=0 with a linear head.
REGION_CHUNK_VARIANTS = 65536


def head_chunk_size(options, device=None):
    """Rows per chunk of the shared LassoNet head's hidden path in the joint
    training loop (see LassoNetPrior.forward's row_chunk); 0 = unchunked.
    options['head_chunk'] > 0 is taken as given; 0 is auto: HEAD_CHUNK_ROWS on
    CUDA, unchunked on the CPU, so the default CPU path is unchanged. The
    head's (variants x width) activations are then never all alive at once:
    at most one chunk's are, at the cost of one more forward of the head per
    step."""
    if options.get('prior_head') == 'linear':
        return 0
    c = int(options.get('head_chunk', 0) or 0)
    if c > 0:
        return c
    if device is not None and torch.device(device).type != 'cuda':
        return 0
    return HEAD_CHUNK_ROWS


# Rows per head chunk under --head_chunk=0 on CUDA: at the default widths
# (widest layer 200) one chunk's activation is 52 MB in float32.
HEAD_CHUNK_ROWS = 65536


def _best_draw(umax, fin):
    """Index (0-d device tensor) of the draw the sequential scan
        for each finite draw k: if best is None or umax[k] > umax[best]: best = k
    chooses, computed on the device with no host read: strict `>` keeps the
    first of tied maxima, a NaN umax never displaces a chosen draw and is
    displaced by nothing, and non-finite draws are skipped. -1 if no draw is
    finite."""
    best = torch.full((), -1, dtype=torch.long, device=umax.device)
    best_val = torch.full((), math.nan, dtype=umax.dtype, device=umax.device)
    for k in range(umax.shape[0]):
        take = fin[k] & ((best < 0) | (umax[k] > best_val))
        best = torch.where(take, torch.full_like(best, k), best)
        best_val = torch.where(take, umax[k], best_val)
    return best


def _region_finish(st, ll, lambda_reg):
    """Phase 2 of a region's loss, given the log-likelihoods `ll` of its draws
    (a slice of `_batched_log_likelihood`'s output). A non-finite draw is
    masked out of the loss and out of the choice of best draw on the device,
    in place of a host-side `isfinite` test per draw. (If no draw at all is
    finite, the old path indexed imp with None, a KL over every variant; this
    path takes the first draw's top-K. I + VU is positive definite for
    regularised LD, so no draw has been non-finite in any run.)"""
    eps = gpu_const(1e-7)
    p_0, imp, draws = st['p_0'], st['imp'], st['draws']
    loss = gpu_const(0.0)
    valid_samples = len(draws)
    if valid_samples == 0:
        best_ind = torch.topk(st['c'][0], 1).indices
        valid_samples = 1
    else:
        fin = torch.isfinite(ll)
        loss = loss + torch.sum(torch.where(fin, -ll, torch.zeros_like(ll)))
        if len(draws) == 1:
            best_ind = draws[0][1]
        else:
            umax = torch.stack([d[0].max() for d in draws])
            best = _best_draw(umax, fin).clamp(min=0)
            best_ind = torch.stack([d[1] for d in draws])[best]

    x2 = imp[best_ind]
    x1 = p_0[best_ind]
    kl_loss = torch.sum(x2 * (torch.log(x2 + eps) - torch.log(x1 + eps))) + \
              torch.sum((1 - x2) * (torch.log(1 - x2 + eps) - torch.log(1 - x1 + eps)))
    reg_loss = lambda_reg * torch.sum(p_0 ** 2)

    region_loss = (loss / valid_samples) + kl_loss + reg_loss
    return region_loss


def _region_elbo(model, p_0, Z, LD, temp, n_samples, sigma_sq,
                 n_sub, K_C, gamma, lambda_reg, memo):
    """One region's differentiable loss (lik + kl + reg), populating `memo`.
    Mirrors finemapper_lassonet.train's inner body; NO optimiser step here - the
    joint loop sums these across regions and steps ONCE.

    `p_0` is this region's slice of the SHARED prior head's output. The head is
    now evaluated ONCE per optimiser step on every region's annotations
    concatenated (see run_joint), rather than once per region: LassoNetPrior is
    purely per-variant - every reduction in it is over the 2-logit axis, none
    over the variant axis - so concatenating is exact and needs no padding.

    The joint loop does not call this: it runs `_region_sample` for every
    region, solves all regions' systems in one `_batched_log_likelihood`, then
    calls `_region_finish` per region. This is that sequence for one region."""
    st = _region_sample(model, p_0, Z, LD, temp, n_samples, sigma_sq,
                        n_sub, K_C, gamma, memo)
    ll = (_batched_log_likelihood(*zip(*[d[2:] for d in st['draws']]))
          if st['draws'] else None)
    return _region_finish(st, ll, lambda_reg), p_0


# ---------------------------------------------------------------------------
# The joint driver.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def rss_rescale_z(Z, n, mode='null'):
    """Put marginal z-scores on a COMMON residual scale -- the RSS model's S.

    The ABF likelihood is the Zhu & Stephens (2017) RSS model, in which
    z = S^-1 beta_hat is assumed to satisfy

        z | b  ~  N(R b, R),    b = S^-1 beta,    S = diag(se),

    with S treated as KNOWN. For a single causal at c that gives
    E[z_j] = r_jc E[z_c], so the standardised conditional residual

        t_j = (z_j - r_jc z_c) / sqrt(1 - r_jc^2)

    is N(0, 1). But S is ESTIMATED, and the sigma inside each se_j is the
    MARGINAL residual sd, not the full model's. That marginal residual variance
    is recoverable from z alone:

        sigma_hat_j^2 = RSS_j/(n-2) = (y'y_c)/(n - 2 + z_j^2)    EXACTLY

    (x_j'x_j cancels -- verified to 2.4e-16 on raw 1000G dosages with x_j'x_j
    spread 7.4, on standardised genotypes, and under random per-column
    rescaling, so this is free of the genotype coding). sigma_hat_j therefore
    SHRINKS for variants in LD with a strong causal, S becomes
    signal-dependent, the model's covariance R is wrong, and t is badly
    over-dispersed.

    MEASURED on tuning/local_sparse_grid9.rds scenario 7 (S=1, phi=0.6,
    pve=0.60, z_causal=85.15, n=5000, p=500): se spans 1.565x with
    corr(se, |r to causal|) = -0.93, and sd(t) = 4.61 against the assumed 1.0 --
    253 of 499 variants past |t|>2 and 39 past |t|>8 where N(0,1) predicts ~0.
    The ABF pays about 0.5 t_j^2 to add variant j against a prior + logdet cost
    of only ~8.3 nats, so variants are admitted until a cap binds: the memo held
    100% of its mass on configurations of size 8-10 and ZERO on size 1, giving
    sum(PIP) = 9.27 and FDR@0.95 = 0.857 against ONE true causal. The greedy
    argmax of the real log-BF was |gamma| = 10; every added variant RAISED the
    quadratic form (3617 -> 4252, a gain of 634 against a cost of ~70).

    The fix restores a common S, and needs only z and n:

        z_j  <-  z_j * sqrt( ref / (z_j^2 + n - 2) )

    `mode` picks the reference residual variance `ref`:

      'null'  ref = n - 1. EXACTLY what susieR applies whenever susie_rss is
              given n (susieR:::summary_stats_constructor:
              `adj <- (n-1)/(z^2 + n-2); z <- sqrt(adj)*z`), so FB and the
              SuSiE comparator share one convention. Conservative: it
              references the residual variance under the NULL, which exceeds
              the full model's when real signal is present, so it slightly
              over-shrinks (sd(t) -> 0.59 on scenario 7).

      'lead'  ref = n - 2 + max(z^2). References the FULL-model residual
              variance, estimated by the smallest marginal se -- which is the
              lead variant's, since se_j is monotone decreasing in |z_j|. It is
              the better-CALIBRATED target in-sample (sd(t) -> 0.93 against
              null's 0.59; Q/df closer to 1 in 47 of 50 region-scenarios
              against null's 3) and leaves max|z| UNCHANGED.

              It is NOT the default, because calibration is not the objective.
              Over the full 25-cell in-sample grid 'lead' and 'null' are
              indistinguishable on the metrics that matter -- mean AP 0.8243 vs
              0.8223, mean FDR@0.95 0.0164 vs 0.0193, mean |sum(PIP)-1| 0.223
              vs 0.220, AP better in 8 cells against 7 with 10 tied -- because
              conservatism costs calibration without costing a rank metric or a
              thresholded FDR. Under a MISSPECIFIED R it is much worse: the
              LD-induced residual scales with |z|, and 'lead' INFLATES weak z
              while 'null' SHRINKS strong z. At n_ref = 500, S = 1, phi = 0.4
              over 5 seeds, FDR@0.95 was 0.855 under 'lead' (sum(PIP) ~ 12.1)
              against 0.000 under 'null' (~2.9), with 'off' at 0.698; across
              that whole arm, mean FDR 0.289 'lead', 0.273 'off', 0.157 'null'.
              Selecting ONE mode on its worst stratum therefore picks 'null'.

      'off' / '' / None  no rescaling (the pre-fix behaviour, for A/B).

    Both are inert where they should be: adj -> 1 as z^2/n -> 0, so low-signal
    variants and low-phi scenarios are untouched, and the correction acts only
    where z^2 is an appreciable fraction of n -- exactly the regime that breaks
    the model's assumption.

    Applied to Z before `network(...)`, and before the
    region dict is built, so the trainer, generate_credible_sets' sweep and
    posterior completion all see ONE consistent z.

    PRECONDITION -- one requirement, and it is NOT idempotence. z must be the
    marginal z OF THESE summary statistics, z_j = beta_hat_j/se_j. Nothing is
    required of the genotype coding (see the sigma_hat identity above).
    Applied to z already on a common scale it inflates the LD partners a
    SECOND time and recreates the very pathology it fixes: measured on z drawn
    from N(Rb, R) with scenario 7's signal, mode 'off' gave AP 1.000 / FDR
    0.000 / sum(PIP) 1.34 while mode 'lead' gave FDR 0.882 / sum(PIP) 14.5
    with 84% of the mass on configurations of size 25.
    R/wrapper_fb_joint.R .fb_check_z_premise asserts z == beta_hat/se -- exact
    and coding-free, 0 deviation on every legitimate input tested against
    0.3-0.6 for pre-rescaled z -- so this cannot happen silently.

    Note the correction's SIZE is set by the per-causal variance explained,
    not by n: for one causal explaining a fraction v of the phenotype,
    max(z^2) = (n-2) v/(1-v), so the largest factor is sqrt(1/(1-v)) with n
    cancelling. v = 0.6 gives 1.58; a real GWAS hit with v < 0.001 gives
    1.0005. That is why the simulation grid is affected and the cholesterol
    application is not.
    """
    if mode in (None, '', 'off', 'none', 'OFF'):
        return Z
    n = float(n)
    if n <= 2.0:
        return Z
    z2 = Z * Z
    if mode == 'null':
        ref = n - 1.0
    elif mode == 'lead':
        # max() over the FINITE entries only. `_load_region` clamps +inf to 200
        # but leaves -inf and NaN alone, and a monomorphic variant standardises
        # to 0/0 = NaN, so a single bad z must not be allowed to set `ref`:
        # max(z^2) = inf or nan would make EVERY variant's factor non-finite and
        # destroy the whole region. Measured: one -inf among 5 variants left
        # 0/5 finite outputs before this guard. Bad entries stay bad (they were
        # already), good ones are scaled correctly.
        ok = torch.isfinite(z2)
        if not bool(torch.any(ok)):
            return Z
        ref = n - 2.0 + float(torch.max(z2[ok]))
    else:
        raise ValueError("rss_rescale_z mode must be 'lead', 'null' or 'off', "
                         f"got {mode!r}")
    return Z * torch.sqrt(ref / (z2 + n - 2.0))


# ---------------------------------------------------------------------------
# The regularised LD kept on the HOST, read on demand from the LD cache.
#
# Training reads a region's LD only through the gathers ld[ind][:, ind] and
# ld[sel][:, sel] (sel a subset of ind, or on a tie a host-chosen top-K), at
# most K_C x K_C entries per draw. Holding every region's full m_r x m_r
# matrix on the device for the whole run therefore cost almost all of the
# run's device memory (every block of LD at once) for a few thousand floats
# per region per step. With an LD cache, each region keeps only an open file
# on its cached regularised matrix; each step reads just the K_C rows a draw
# needs (positioned reads, through the OS page cache, so the host's resident
# memory does not grow with the LD), gathers the K_C x K_C block on the host
# and sends every region's blocks to the device in one copy. Post-processing
# loads ONE region's full matrix at a time and frees it after.
#
# The gathered entries are the same float32 values the device gather read, so
# every product formed from them is bit-identical.
# ---------------------------------------------------------------------------
def _ld_cache_path(ld_np, cache_dir):
    """The file regularize_ld_cached keeps this matrix's regularised form in.
    The same key as scripts/ld_regularisation.regularize_ld_cached (default
    floor); kept here so that module, and hence the cache key, is unchanged."""
    a = np.ascontiguousarray(ld_np)
    h = hashlib.blake2b(digest_size=20)
    h.update(f"{_ld_reg.REGULARISE_VERSION}|{_ld_reg.ADAPTIVE!r}|{a.dtype.str}|{a.shape}".encode())
    h.update(memoryview(a).cast("B"))
    return os.path.join(cache_dir, h.hexdigest() + ".npy")


# os.preadv (POSIX) reads at an offset in one call; elsewhere a seek +
# readinto reads the same bytes. The reads run on the calling thread: they
# are bound by the copy out of the page cache, and spreading them over a
# thread pool was slower here (8 threads: about 20x the summed read time,
# from contention for the GIL between the many short reads).
_PREADV = hasattr(os, 'preadv')


class HostLD:
    """A cached regularised LD matrix read by rows on demand.

    open() returns None unless the file is a C-ordered, square, float32 .npy
    of exactly the expected size, in which case the caller keeps the device
    copy instead."""

    def __init__(self, path, f, offset, p):
        self.path, self._f, self.offset, self.p = path, f, offset, p
        self.shape = (p, p)

    @classmethod
    def open(cls, path, p):
        try:
            f = open(path, 'rb', buffering=0)
        except OSError:
            return None
        try:
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                raise ValueError(version)
            offset = f.tell()
            ok = (not fortran and dtype == np.dtype('<f4')
                  and tuple(shape) == (p, p)
                  and os.fstat(f.fileno()).st_size == offset + 4 * p * p)
        except (OSError, ValueError):
            ok = False
        if not ok:
            f.close()
            return None
        return cls(path, f, offset, p)

    def gather(self, idx, out, scratch):
        """out[a, b] = LD[idx[a], idx[b]] for a (k,) int array idx; reads the
        k rows' span [min idx, max idx] only. `scratch` is a float32 buffer of
        at least k * p entries."""
        k = len(idx)
        lo = int(idx.min())
        w = int(idx.max()) + 1 - lo
        rows = scratch[:k * w].reshape(k, w)
        f, base, rb = self._f, self.offset + 4 * lo, 4 * self.p
        for a in range(k):
            off = base + rb * int(idx[a])
            mv = memoryview(rows[a]).cast('B')
            got = 0
            while got < 4 * w:
                if _PREADV:                      # positional: one syscall
                    n = os.preadv(f.fileno(), [mv[got:]], off + got)
                else:
                    f.seek(off + got)
                    n = f.readinto(mv[got:])
                if not n:
                    raise IOError(f"short read from {self.path}")
                got += n
        out[:k, :k] = rows[:, idx - lo]
        return out

    def load(self):
        """The full matrix on the device, as regularize_ld_cached returns it."""
        return gpu(torch.from_numpy(np.load(self.path)))

    def close(self):
        self._f.close()


def _load_region(z_path, ld_path, annot_path, ld_cache='', ld_on_host=False):
    """`ld_on_host` (with `ld_cache`): return the regularised LD as a HostLD
    on its cache file instead of a device tensor (see HostLD)."""
    names = list(pd_read_col0(z_path))
    Z = gpu_t(pd_read(z_path)[:, 1].astype(float))
    if torch.max(Z) == torch.inf:
        Z[torch.where(Z == torch.inf)[0]] = 200
    ld_np = read_ld(ld_path)
    v = gpu_t(pd_read_annot(annot_path)[:, 1:].astype(float))
    if torch.max(v) == torch.inf:
        v[torch.where(v == torch.inf)[0]] = 200
    if ld_cache and ld_on_host:
        path = _ld_cache_path(ld_np, ld_cache)
        h = HostLD.open(path, ld_np.shape[0])
        if h is None:
            # Not cached yet (or unreadable): regularize_ld_cached computes and
            # writes it; keep the device copy only if the file still will not
            # open.
            LD = regularize_ld_cached(ld_np, ld_cache)
            h = HostLD.open(path, ld_np.shape[0])
            if h is None:
                return names, Z, LD, v
            del LD
        return names, Z, h, v
    if ld_cache:
        # Bit-identical to the branch below; it skips the O(m^3)
        # regularisation for any LD block already seen. See
        # regularize_ld_cached.
        return names, Z, regularize_ld_cached(ld_np, ld_cache), v
    return names, Z, regularize_ld(gpu(torch.from_numpy(ld_np))), v


# small pandas readers kept local to avoid re-importing in hot code
import pandas as pd
def pd_read(path):
    return pd.read_table(path, sep=' ', header=None).to_numpy()
def pd_read_col0(path):
    return pd.read_table(path, sep=' ', header=None).to_numpy()[:, 0]
def pd_read_annot(path):
    return pd.read_table(path, sep=None, engine='python', header=None).to_numpy()


def read_ld(path):
    """Load an LD matrix, accepting .npy as well as whitespace text.

    The text path is the original format and still works. It is, however,
    unusable at scale: a block of p = 10,000 is an ~800 MB text file, and a
    genome-wide run over ~250 blocks would spend longer parsing ASCII than
    fitting the model. A float32 .npy of the same matrix is ~400 MB, memory-
    maps, and loads in milliseconds. Values are identical; only the encoding
    differs.

    Returned as float32 and C-contiguous so the caller can wrap it with
    torch.from_numpy directly. gpu_t() would be wrong here: it does
    `torch.tensor(x.astype(float)).float()`, round-tripping through float64,
    which transiently costs 4x the matrix for no benefit - about 1.6 GB for a
    single p = 10,000 block.
    """
    a = np.load(path) if str(path).endswith('.npy') else pd_read(path)
    return np.ascontiguousarray(a, dtype=np.float32)


def run_joint(options):
    """
    options keys:
      regions            : list of dicts {z, LD, annot, target, N}
      prior_head         : 'lassonet' | 'linear'
      NN                 : finemapping-net hidden dims  (default [10,200,10])
      prior_neural_network : LassoNet hidden dims       (default [10,200,10])
      max_iter, sigma_sq, sparse_concrete, MCMC_samples, temp_lower_bound,
      gamma, prior_regularisation, lambda_l1, hierarchy_M,
      n_causal, coverage_ths, selection_prob, key_thres, allow_duplicates,
      save_prior_weights (path or '')
    """
    # Seeded so a configuration is reproducible. FB_SEED overrides it, which is
    # how run-to-run variance gets measured: the variational optimiser is
    # sensitive to initial conditions, so a single run cannot tell a systematic
    # effect from a trajectory flip. Default 1 = the historical value, so
    # nothing changes unless FB_SEED is set.
    _seed = int(os.environ.get('FB_SEED', '1'))
    torch.manual_seed(_seed)
    import random; random.seed(_seed)

    regions_cfg = options['regions']
    R = len(regions_cfg)
    if R == 0:
        raise ValueError("run_joint: no regions supplied")

    sigma_sq = options['sigma_sq']
    n_samples = options['MCMC_samples']
    n_epochs = options['max_iter']
    temp_lb = gpu_ts(options['temp_lower_bound'])
    gamma = options['gamma']
    lambda_reg = options['prior_regularisation']
    lambda_l1 = options.get('lambda_l1', 0.01)
    hierarchy_M = options.get('hierarchy_M', 10.0)
    NN = options['NN']
    prior_hidden = options['prior_neural_network']

    # --- load every region + build region-specific state --------------------
    reg = []
    m_annots = None
    # With an LD cache the regularised LD stays on the host and training
    # reads only the entries it uses (see HostLD); without one, every region's
    # LD is held on the device as before.
    ld_cache = options.get('ld_cache', '')
    ld_on_host = bool(ld_cache) and bool(options.get('ld_on_host', True))
    loaded = []
    for rc in regions_cfg:
        names, Z, LD, v = _load_region(rc['z'], rc['LD'], rc['annot'],
                                       ld_cache, ld_on_host=ld_on_host)
        loaded.append((rc, names, Z, LD, v))
    if ld_on_host and not all(isinstance(x[3], HostLD) for x in loaded):
        # A cache file that would not open: keep every region on the device.
        ld_on_host = False
        loaded = [(rc, names, Z, (LD.load() if isinstance(LD, HostLD) else LD), v)
                  for rc, names, Z, LD, v in loaded]
    for rc, names, Z, LD, v in loaded:
        # Put z on a common residual scale BEFORE anything derives from it:
        # `network` below, the training memo, gen_cred's sweep and posterior
        # completion must all see the same z. See rss_rescale_z.
        Z = rss_rescale_z(Z, rc['N'], options.get('rss_z_rescale', 'null'))
        if m_annots is None:
            m_annots = v.shape[1]
        elif v.shape[1] != m_annots:
            raise ValueError(f"annotation count differs across regions: "
                             f"{v.shape[1]} vs {m_annots}")
        # network keeps its LD argument as self.A but never reads it.
        model = gpu(network(len(Z), [1] + NN, 3,
                            None if ld_on_host else LD, Z))
        # No S = LD^-1 Z: nothing needs it (see _woodbury_pieces), and it was
        # an O(m_r^3) solve per region.
        reg.append(dict(names=names, Z=Z, LD=LD, v=v, model=model,
                        memo={}, bp=len(Z), N=rc['N'], target=rc['target'],
                        z=rc['z'], LD_path=rc['LD'], Zc=Z.unsqueeze(1)))
    del loaded
    scratch = None
    if ld_on_host:
        _kmax = max(min(r['bp'], options['sparse_concrete']) for r in reg)
        scratch = np.empty(max(1, _kmax) * max(r['bp'] for r in reg),
                           dtype=np.float32)

    # --- annotations of every region, concatenated ONCE ----------------------
    # The shared head is applied per variant, so evaluating it on the stacked
    # (sum_r m_r, d) matrix and slicing gives exactly the same p_0 as calling it
    # per region, with one dispatch per step instead of R. `offs` holds the
    # split points.
    v_all = torch.cat([r['v'] for r in reg], dim=0)
    offs, _acc = [], 0
    for r in reg:
        offs.append((_acc, _acc + r['bp'])); _acc += r['bp']
    # Each region's own copy is now redundant: keep only the contiguous row
    # view into v_all, so the annotations are resident once, not twice.
    for r, (lo, hi) in zip(reg, offs):
        r['v'] = v_all[lo:hi]

    # --- ONE shared prior head phi ------------------------------------------
    if options['prior_head'] == 'linear':
        prior_head = gpu(LinearPrior(m=m_annots))
        head_desc = "LinearPrior (shared logistic annotation prior)"
    else:
        prior_head = gpu(LassoNetPrior(m=m_annots, hidden_dims=prior_hidden,
                                       M=hierarchy_M))
        head_desc = (f"LassoNetPrior (shared, hidden={prior_hidden}, "
                     f"M={hierarchy_M}, one logit per variant)")
    print(f"[joint] {R} regions, {m_annots} annotations, head={head_desc}")
    print(f"[joint] {device_report()}")

    # --- ONE optimiser over all region posteriors + the shared prior --------
    params = list(prior_head.parameters())
    for r in reg:
        params += list(r['model'].parameters())
    opt = optim.Adam(params, lr=0.002, betas=(0.9, 0.999), weight_decay=0)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1000, gamma=0.5)

    prior_head.train()
    for r in reg:
        r['model'].train()

    # --- JOINT training loop: equal-weight mean over regions, ONE step ------
    from tqdm.auto import tqdm
    sigma_sq_t = gpu_ts(sigma_sq)   # one device copy for the run, not per region per step
    prior_mass = options.get('prior_mass', 0.0)
    chunk = region_chunk_size(options, reg, v_all.device)
    head_kw = {}
    _hc = head_chunk_size(options, v_all.device)
    if _hc > 0:
        head_kw['row_chunk'] = _hc
        print(f"[joint] prior head in chunks of {_hc} variants")
    chunked = chunk < R
    # Every chunk's batched solve is padded to the batch the whole step would
    # have (n_samples draws of K = min(bp, sparse_concrete) per region).
    pad_to = ((n_samples * R,
               max(max(1, min(r['bp'], options['sparse_concrete'])) for r in reg))
              if chunked else None)
    print(f"[joint] {chunk} regions per backward "
          f"({-(-R // chunk)} chunks per step)")
    for n in tqdm(range(n_epochs + 1), desc="joint"):
        temp = torch.max(temp_lb, gpu_ts(np.exp(-0.0001 * n)))
        opt.zero_grad()
        # ONE evaluation of the shared head for the whole scenario, then slice.
        _, _, _, p0_all = prior_head(v_all, temp, 1, p0_only=True, **head_kw)
        # The head sees every region's annotations concatenated, so the
        # logit must be sliced per region exactly as p0_all is: the
        # anchor is a PER-REGION budget, and a softmax over the whole
        # concatenation would instead split one budget across regions.
        logit_all = getattr(prior_head, 'last_logit', None)
        # Regions are processed in chunks, each with its own backward, so the
        # region networks' activations of only one chunk are alive at a time.
        # The chunks read detached leaves of the head's outputs; their grads
        # (disjoint slices) accumulate, and the head runs ONE backward with
        # them after the last chunk. Each region's loss is still scaled by
        # 1/R, so every gradient is the one the single backward gave.
        if chunked:
            p0_src = p0_all.detach().requires_grad_()
            lg_src = (logit_all.detach().requires_grad_()
                      if logit_all is not None and logit_all.requires_grad
                      else logit_all)
        else:
            p0_src, lg_src = p0_all, logit_all
        for c0 in range(0, R, chunk):
            creg = reg[c0:c0 + chunk]
            coffs = offs[c0:c0 + chunk]
            p0s = [anchor_prior_mass(p0_src[lo:hi], prior_mass,
                                     logit=(lg_src[lo:hi]
                                            if lg_src is not None else None))
                   for lo, hi in coffs]
            # Phase 1, per region: network, top-K, memo, Woodbury pieces.
            if ld_on_host:
                states = _sample_regions_host(
                    creg, p0s, [min(r['bp'], options['sparse_concrete'])
                                for r in creg],
                    temp, n_samples, sigma_sq_t, gamma, scratch)
            else:
                states = [_region_sample(
                    r['model'], p_0, r['Z'], r['LD'], temp, n_samples,
                    sigma_sq_t, r['N'], min(r['bp'], options['sparse_concrete']),
                    gamma, r['memo']) for r, p_0 in zip(creg, p0s)]
            # Phase 2: every K_C x K_C system of the chunk in ONE batched
            # inverse and logdet (padded to the whole step's batch), then
            # each region's loss with no host round trip.
            pieces = [d[2:] for st in states for d in st['draws']]
            ll_all = (_batched_log_likelihood(*zip(*pieces), pad_to=pad_to)
                      if pieces else None)
            total = gpu_const(0.0)
            at = 0
            for st in states:
                nd = len(st['draws'])
                region_loss = _region_finish(
                    st, ll_all[at:at + nd] if nd else None, lambda_reg)
                at += nd
                total = total + region_loss / R      # EQUAL weight per region
            total.backward()
            del states, pieces, ll_all, total, region_loss, p0s
        if chunked:
            outs = [(p0_all, p0_src.grad)]
            if lg_src is not None and lg_src is not logit_all:
                outs.append((logit_all, lg_src.grad))
            outs = [(o, g) for o, g in outs if g is not None]
            if outs:
                torch.autograd.backward([o for o, _ in outs],
                                        [g for _, g in outs])
            del p0_src, lg_src, outs
        del p0_all, logit_all
        opt.step()
        scheduler.step()
        # proximal L1 + hierarchy on the SHARED head, once per step (no-ops for linear)
        prior_head.proximal_l1(lambda_l1, opt.param_groups[0]['lr'])
        prior_head.apply_hierarchy_constraint()

    # --- per-region outputs: save res + generate credible sets --------------
    prior_head.eval()
    for r in reg:
        # One region's full LD on the device at a time (see HostLD).
        LD = r['LD'].load() if ld_on_host else r['LD']
        with torch.no_grad():
            _, _, _, p_0 = prior_head(r['v'], temp, 1)
            # This call is already per region, so last_logit needs no slicing.
            p_0 = anchor_prior_mass(p_0, options.get('prior_mass', 0.0),
                                    logit=getattr(prior_head, 'last_logit', None))
        mean_memo = reformat_memo(r['memo'], p_0)
        # Finish the partial sum BEFORE reading PIPs off it. `calculate_pip`
        # normalises over the visited configurations, which biases PIPs upward
        # by the omitted posterior mass; see complete_posterior above. Tolerance
        # 0 disables it, so the effect is measurable against the memo the
        # sampler alone produced.
        completion = []
        _tol = float(options.get('posterior_completion', 0) or 0)
        if _tol > 0:
            completion = complete_posterior(
                # Zc, not Z: `_woodbury_pieces` needs a matrix, and training
                # passes Z.unsqueeze(1) for exactly this reason (:381).
                r['memo'], mean_memo, r['Z'].unsqueeze(1),
                LD, r['N'],
                gpu_ts(sigma_sq), p_0, r['bp'],
                n_seed=int(options.get('completion_seeds', 8)),
                width=int(options.get('completion_width', 32)),
                max_rounds=int(options.get('completion_rounds', 4)),
                tol=_tol)
        if completion:
            # The ONLY stdout trace that completion ran. `res` is pickled into
            # a wrapper tempdir that R deletes, so without this line a silent
            # no-op is indistinguishable from "ran, but changed nothing" - the
            # ambiguity that wasted an earlier canary. delta_hat is the share
            # of the FINAL posterior mass that the sampler alone had MISSED,
            # i.e. the measured, production value of the delta that bounds the
            # PIP error above. last_gain is what the final round still found:
            # small means the enlarged sum has converged, so delta_hat is a
            # credible estimate of the omitted mass rather than a floor.
            _w0 = completion[0]['mass_before']
            _w1 = completion[-1]['mass_after']
            _d = (_w1 - _w0) / _w1 if _w1 > 0 else 0.0
            print(f"[completion] region={os.path.basename(r['target'])} "
                  f"rounds={len(completion)} "
                  f"configs={completion[-1]['configs']} "
                  f"delta_hat={_d:.4f} "
                  f"last_gain={completion[-1]['mass_gained']:.2e}",
                  flush=True)
        res = {'memo': r['memo'], 'mean_memo': mean_memo,
               'names': r['names'], 'pip': calculate_pip(r['memo'], r['bp']),
               'completion': completion,
               'feature_importance': prior_head.feature_importance}
        os.makedirs(r['target'], exist_ok=True)
        save_object(res, os.path.join(r['target'], 'res'))

        # Annotation importance for the SHARED head. Identical for every region
        # by construction (one head across all R), but written into each
        # region's target so the per-region wrapper parser picks it up without
        # needing to know about the joint layout. Same schema as the
        # single-locus path in trainer_annot.py so downstream analysis code
        # (wrapper -> extract_aux.R -> iter004_annotation_recovery.R) is
        # unchanged. Before this, the joint head's importances were computed and
        # then discarded with the wrapper's tempfile work_dir.
        if prior_head.feature_importance is not None:
            fi_df = pd.DataFrame({
                'annotation_index': range(len(prior_head.feature_importance)),
                'importance': prior_head.feature_importance
            })
            fi_df = fi_df.sort_values('importance', ascending=False)
            fi_df.to_csv(os.path.join(r['target'], 'feature_importance.csv'),
                         index=False)
        gen_opts = {
            'z': r['z'], 'LD': r['LD_path'], 'prior_location': '',
            'sigma_sq': sigma_sq, 'n_sub': r['N'], 'target': r['target'],
            'names': r['names'], 'key_thres': options['key_thres'],
            # hand over what we already hold: saves a second text parse of the
            # LD matrix and a second eigendecomposition, per region.
            'Z_t': r['Z'], 'LD_t': LD,
            # The SAME p_0 the training memo was scored and normalised
            # with. Without it generate_credible_sets falls back to a
            # uniform prior and the annotations never reach the PIPs.
            'p0_t': p_0,
            # gen_cred recomputes the PIPs after its own sweep and writes
            # pip.csv, which is the only PIP anything downstream reads, so it
            # needs these to complete the sum at that point too.
            'posterior_completion': options.get('posterior_completion', 0),
            'completion_seeds': options.get('completion_seeds', 8),
            'completion_width': options.get('completion_width', 32),
            'completion_rounds': options.get('completion_rounds', 4),
            'n_causal': options['n_causal'], 'allow_duplicates': options['allow_duplicates'],
            'coverage_ths': options['coverage_ths'], 'selection_prob': options['selection_prob'],
            'purity': options.get('purity', 0.0),
        }
        gen_cred.main(gen_opts)
        del gen_opts, LD
        if ld_on_host:
            r['LD'].close()

    # --- save the shared prior head (for inspection / reuse) ----------------
    if options.get('save_prior_weights'):
        ckpt = {'state_dict': prior_head.state_dict(),
                'n_annotations': m_annots, 'hidden_dims': prior_hidden,
                'hierarchy_M': hierarchy_M, 'prior_head': options['prior_head'],
                'feature_importance': prior_head.feature_importance}
        torch.save(ckpt, options['save_prior_weights'])
        print(f"[joint] saved shared prior head -> {options['save_prior_weights']}")
