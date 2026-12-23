"""Sparse genome-wide variant of the joint Gaussian ABF posterior.

Enumerate the null, singletons and all unordered pairs. A genome-wide odds
grid and shared annotation effects replace the unconstrained prior scale.
Only other chromosomes inform the hyperprior used to predict a block.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


# Odds, not a required positive count. Equal mass per grid point, including zero.
RATES = np.r_[0., np.logspace(-8, -2, 13)]


@dataclass
class Evidence:
    # Columns are shared annotation models, rows are variants.
    singles: np.ndarray
    pairs: np.ndarray  # each endpoint receives the full incident pair weight
    normalizer: np.ndarray
    log_scale: float

    def marginal(self):
        """Scaled likelihoods relative to the null, one per hyperparameter."""
        return (np.exp(-self.log_scale)
                + RATES * self.singles.sum(0)[:, None]
                + RATES**2 * (0.5 * self.pairs.sum(0))[:, None]) / self.normalizer

    def predict(self, hyper):
        """Integrate block probabilities, including the no-effect configuration."""
        if hyper.shape != self.normalizer.shape or not np.isfinite(hyper).all() or (
                hyper < 0).any() or not np.isclose(hyper.sum(), 1):
            raise ValueError('invalid hyperparameter distribution')
        weights = hyper / self.normalizer
        joint = self.singles @ (weights @ RATES) + self.pairs @ (weights @ (RATES**2))
        total = (self.marginal() * hyper).sum()
        if not np.isfinite(total) or total <= 0:
            raise ArithmeticError('posterior normalisation failed')
        p = joint / total
        empty = np.exp(-self.log_scale) * weights.sum() / total
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1 + 1e-10:
            raise ArithmeticError('invalid posterior')
        return np.minimum(p, 1.), float(empty)


def evidence(z, ld, annotations, n, df, sigma_sq=.0899, relative_odds=None):
    """Apply the joint model's Gaussian BF to a complete sparse support.

    df is the residual degrees of freedom of the univariate t statistic.
    The residual subspace has df+1 dimensions. Use the same RSS convention
    as the original N-2 adjustment, with effective sample size df+2.
    """
    z, r, x = (np.asarray(a, dtype=float) for a in (z, ld, annotations))
    if (z.ndim != 1 or not z.size or r.shape != (z.size, z.size) or x.ndim != 2
            or x.shape[0] != z.size or not x.shape[1] or not (0 < df <= n-2)
            or not all(np.isfinite(a).all() for a in (z, r, x, sigma_sq, df, n))
            or sigma_sq <= 0 or not np.isin(x, [0, 1]).all()):
        raise ValueError('invalid inputs, df, binary annotations or variance')
    if not np.allclose(r, r.T, atol=1e-7, rtol=0) or not np.allclose(
            np.diag(r), 1, atol=1e-7, rtol=0) or np.max(abs(r)) > 1 + 1e-7:
        raise ValueError('invalid LD')
    r = (r + r.T) * .5
    np.fill_diagonal(r, 1.)
    # Permit singular in-sample LD, reject indefinite matrices beyond rounding.
    np.linalg.cholesky(r + 1e-6 * np.eye(len(z)))
    z = np.sqrt(df+1) * z / np.hypot(np.sqrt(df), z)
    s = (df+2) * sigma_sq
    # For C, log BF = (s z_C' (I+sR_CC)^-1 z_C - log det(I+sR_CC))/2.
    d = 1+s
    one = .5 * (s/d * z**2 - np.log(d))
    off = s * r
    det = (d - off) * (d + off)
    two = .5 * (s * (d * np.add.outer(z*z, z*z) - 2 * off * np.outer(z, z))
                / det - np.log(det))
    np.fill_diagonal(two, -np.inf)
    scale = max(0., one.max(), two.max())
    # One flat model and one positive and negative tilt per annotation.
    # No assumption that any particular feature must enrich causal variants.
    if relative_odds is None:
        w = np.column_stack((np.ones(len(z)), 4.**x, .25**x))
    else:
        # Preserve the fitted neural ranking, replacing only its global scale.
        w = np.asarray(relative_odds, dtype=float)
        if w.shape != z.shape or not np.isfinite(w).all() or w.min() <= 0:
            raise ValueError('invalid relative odds')
        w = w[:, None]
    first = w.sum(0)[:, None]
    second = (first**2 - (w*w).sum(0)[:, None]) / 2
    # Account for the prior partition after conditioning the Bernoulli
    # product on <=2 effects. Omitting this term favours dense priors.
    normalizer = 1 + first * RATES + second * RATES**2
    return Evidence(np.exp(one[:, None] - scale) * w,
                    w * (np.exp(two - scale) @ w), normalizer, scale)


def held_out_prior(blocks, flat=False):
    """Return a distribution per chromosome, with no local evidence reuse."""
    if len(blocks) < 2 or not all(blocks.values()):
        raise ValueError('need at least two nonempty chromosomes')
    totals = {}
    k = blocks[next(iter(blocks))][0].singles.shape[1]
    for chrom, group in blocks.items():
        if any(b.singles.shape[1] != k for b in group):
            raise ValueError('inconsistent annotations')
        terms = []
        for b in group:
            # Add the log scale back here for the zero-rate component,
            # whose exp(-scale) could underflow on strong associations.
            m = b.marginal()
            with np.errstate(divide='ignore'):
                value = np.log(m) + b.log_scale
            value[:, 0] = 0.
            terms.append(value)
        totals[chrom] = np.sum(terms, axis=0)
    flat = flat or k == 1
    base = np.zeros(k)
    base[0] = 1. if flat else .5
    if not flat:
        base[1:] = .5/(k-1)
    result = {}
    for chrom in blocks:
        scores = sum(v for key, v in totals.items() if key != chrom)
        if flat:
            scores[1:] = -np.inf
        weights = np.exp(scores - scores.max()) * base[:, None]
        result[chrom] = weights / weights.sum()
    return result


def run_manifest(path, sigma_sq):
    """Strict extended joint manifest. Write PIPs and a no-annotation control."""
    frame = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    required = ['z', 'LD', 'annot', 'target', 'N', 'chrom', 'df']
    if (list(frame) not in (required, required + ['odds'])
            or frame.empty or (frame == '').any().any()):
        raise ValueError('expected header z LD annot target N chrom df')
    seen, targets, blocks, entries = set(), set(), {}, []
    profiles = {}
    if 'odds' in frame:
        for row in frame.itertuples(index=False):
            t = pd.read_csv(row.odds, sep='\t', dtype={'variant_names': str}, keep_default_na=False)
            if list(t) != ['variant_names', 'odds']:
                raise ValueError('expected variant_names and odds')
            profiles[row.target] = t
        mean_odds = np.concatenate([t.odds.to_numpy(float) for t in profiles.values()]).mean()
    for row in frame.itertuples(index=False):
        dest = Path(row.target).resolve()
        if dest in targets or (dest.exists() and any(dest.iterdir())):
            raise ValueError('duplicate or nonempty output directory')
        targets.add(dest)
        z = pd.read_csv(row.z, sep=r'\s+', header=None, dtype={0: str}, keep_default_na=False)
        a = pd.read_csv(row.annot, sep=r'\s+', header=None, dtype={0: str}, keep_default_na=False)
        if (z.shape[1] != 2 or not z[0].equals(a[0]) or not z[0].is_unique
                or seen.intersection(z[0])):
            raise ValueError('duplicate or misaligned variant IDs')
        seen.update(z[0])
        ld = (np.load(row.LD, allow_pickle=False) if row.LD.endswith('.npy')
              else np.loadtxt(row.LD, ndmin=2))
        rel = None
        if profiles:
            t = profiles[row.target]
            if (not t.variant_names.equals(z[0]) or not np.isfinite(mean_odds)
                    or mean_odds <= 0 or (t.odds.to_numpy(float) <= 0).any()):
                raise ValueError('misaligned or invalid prior odds')
            rel = t.odds.to_numpy(float) / mean_odds
        block = evidence(z[1], ld, a.iloc[:, 1:], int(row.N), int(row.df), sigma_sq, rel)
        blocks.setdefault(row.chrom, []).append(block)
        entries.append((dest, row.chrom, z[0].to_numpy(), block))
    priors = held_out_prior(blocks)
    flat = None if profiles else held_out_prior(blocks, flat=True)
    for dest, chrom, names, block in entries:
        p, empty = block.predict(priors[chrom])
        scores = dict(variant_names=names, pip=p)
        diagnostics = dict(chrom=chrom, null_probability=empty, mass=p.sum(),
                           prior_mean_odds=priors[chrom].sum(0) @ RATES)
        if flat is not None:
            scores['flat_pip'], diagnostics['flat_null_probability'] = block.predict(flat[chrom])
        dest.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(scores).to_csv(dest/'pip.csv', index=False)
        pd.DataFrame([diagnostics]).to_csv(dest/'genome_diagnostics.csv', index=False)
