## Sparse genome-wide posterior (experimental)

An ascertained locus and an arbitrary block of a whole genome have very
different prior chances of containing an effect. The neural head's absolute
scale can be much too large for unselected blocks. A thresholded search can
also include a large model while omitting the model formed by dropping one
of its members. The following **opt-in** analysis addresses both issues.

    BEATRICE_DEVICE=cpu python beatrice_joint.py --genome_pairs --manifest genome.tsv

Use a tab-separated header with these columns in order.

    z   LD   annot   target   N   chrom   df

Supply disjoint blocks on at least two chromosomes, unique variant IDs, a
new or empty directory per block, ordered LD aligned to the two-column
ID and marginal t-statistic file, and identically ordered ID plus binary
annotation columns. Use identical annotation definitions in every block.
Orient LD to the same alleles as t. Match the covariate projection of LD
to the scan. Use univariate residual degrees of freedom, e.g. N minus
the rank of the baseline design including intercept, minus one. The score
uses the joint trainer's RSS adjustment with effective N = df + 2 and
effect variance `--sigma_sq` (default 0.0899). This model does not support
mixed sample sizes within blocks, external-LD correction or case-control
effective N conventions. Genome mode bypasses neural training and refuses
unrelated tuning flags.

Two ways to specify relative odds are supported.

* **Neural head.** Run the usual joint model with `--export_prior_odds` and
  append an eighth header field `odds` containing each path to the resulting
  prior_odds.tsv. This preserves the relative fitted odds and removes their
  genome-wide mean. Supply only discovery-derived or independent weights.
  Weights learned on the same scan still reuse data, even though the new
  scale calculation withholds the target chromosome. This is an empirical
  Bayes sensitivity analysis.
* **Annotation model averaging.** Without that column, the prior gives half
  its mass to a flat profile, dividing the rest equally among fourfold and
  one-quarter odds for each individual annotated feature. No interactions
  or neural head are fitted here. A matched flat-only control is returned
  in the additional flat_pip column.

For each profile multiply its weights by a common odds parameter. The
hyperprior is discrete uniform over zero and 13 half-decades from 1e-8 to
1e-2. Condition the Bernoulli product on at most two effects per block,
including its profile-dependent prior normalizer. Compute all singleton
and unordered pair Gaussian Bayes factors against empty. Multiply the
resulting marginal likelihoods of blocks on **other chromosomes** to learn
the hyperparameter distribution, then condition once on this block.
The calculation sums over the grid, without choosing the best setting.
A typical block requires quadratic time and workspace in its variant
count. The two-effect limit is a statistical assumption. Avoid this model
for dense local architectures. Correlated blocks, small discovery sets
and model misspecification can still compromise calibration.

Each directory receives pip.csv and genome_diagnostics.csv (block null
probability, expected count and mean baseline odds). There are no credible
sets in this mode. Compare false and true calls, ranking, posterior mass
and held-out performance across seeds. Lower call counts alone cannot
establish improvement.

For the original neural trainer, `--full_kl` evaluates the factorised
Bernoulli divergence over every variant. The original sampled top-k
likelihood approximation remains. This optional contrast isolates the
objective from the new posterior and does not enforce a sparse prevalence.
Defaults for existing neural runs are preserved.

    BEATRICE_DEVICE=cpu python -m unittest scripts.test_genome_posterior

Tests include independent multivariate normal enumeration, chromosome
isolation, correlated and tied markers, sign flips, input alignment, invalid
LD, a null model and unselected-variant gradients.
