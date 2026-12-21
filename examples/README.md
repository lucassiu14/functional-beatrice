# A worked example

A complete run on simulated data, from nothing to scored output, in about half a
minute on a laptop CPU. Every number below is from an actual run of these
commands; the data generator is seeded, so you should get the same ones.

Run everything from the repository root.

## 1. Make the data

```bash
python examples/make_example_data.py
```

Three regions of 300 variants, each with ten binary annotation columns. **Only
columns 0 and 1 carry any signal** — the other eight are noise. Causal variants
(three per region) are drawn with probability driven by those two columns, so
there is a real annotation-to-causality map for the prior to find, and a known
answer to check against.

LD is block-structured with correlation decaying inside each block, which is
what makes fine-mapping hard: a causal variant is nearly indistinguishable from
its neighbours. The strongest marginal signal is often *not* the causal variant.

```
region1: causal at [5, 72, 74]; largest |z| at [70, 71, 72, 73, 74]
region2: causal at [30, 151, 210]; largest |z| at [28, 29, 30, 31, 32]
region3: causal at [89, 251, 266]; largest |z| at [264, 265, 266, 267, 268]
```

This writes `examples/data/`: one `.z`, `.ld` and `.annot` per region, a
`manifest.tsv` for the joint model, and `truth.tsv` recording which variants are
really causal. The files are not in git — regenerate them with the command above.

## 2. One locus

```bash
python beatrice_annot.py \
    --z examples/data/region1.z \
    --LD examples/data/region1.ld \
    --annot examples/data/region1.annot \
    --N 50000 --n_caus 3 --max_iter 1500 \
    --target examples/results_single/region1
```

In the CPU example the prior retains all ten columns. The two informative
annotations rank first and eighth by skip weight. The single-locus model
puts variants 74 and 72 first and second. The third causal variant is
outside the first five.

## 3. All three loci, one shared prior

```bash
python beatrice_joint.py \
    --manifest examples/data/manifest.tsv \
    --N 50000 --n_caus 3 --max_iter 1500 \
    --prior_head lassonet \
    --save_prior_weights examples/results_joint/prior_head.pt
```

One prior head is trained across all three regions at once, while each region
keeps its own posterior. Every optimiser step sees all three regions' evidence.

## 4. Score it

```bash
python examples/check_results.py examples/results_joint
```

```
  region1
    causal variants      [5, 72, 74]
    their PIPs           5:0.000 (rank 50), 72:0.997 (rank 2), 74:1.000 (rank 1)
    top-ranked variant   74 (PIP 1.000)  <- causal
    credible sets        [[74], [72]]
    sets containing a causal variant   2/2
    causal variants captured by a set  2/3

  region2
    causal variants      [30, 151, 210]
    their PIPs           30:1.000 (rank 1), 151:1.000 (rank 2), 210:0.000 (rank 179)
    top-ranked variant   30 (PIP 1.000)  <- causal
    credible sets        [[30], [151]]
    sets containing a causal variant   2/2
    causal variants captured by a set  2/3

  region3
    causal variants      [89, 251, 266]
    their PIPs           89:0.108 (rank 3), 251:1.000 (rank 2), 266:1.000 (rank 1)
    top-ranked variant   266 (PIP 1.000)  <- causal
    credible sets        [[266], [251], [90, 85]]
    sets containing a causal variant   2/3
    causal variants captured by a set  2/3


  Annotation selection (the shared prior head)
    informative columns  [0, 1] of 0..9
    their ranks          col 0: rank 2 of 10, col 1: rank 3 of 10
    columns driven to exactly zero by the L1 penalty  0/10
    informative columns in the top 2: 1/2 (expected 0.4 by chance)

  Overall
    causal variants ranked first in their region   3/9
    ranked in the top 5                            7/9
    median rank of a causal variant (of 300)       2
```

The top variant is causal in all three regions. Seven of nine causal
variants rank in their region's first five. Six of the seven reported sets
contain a causal variant. The set containing 90 and 85 misses variant 89.
These are illustrative results on one simulated example.

**The shared prior does better on the annotations.** Pooling three regions puts
both informative columns in the top 3 of 10; the single-region run in step 2 had
one of them 8th, below five noise columns. Nothing is driven to exactly zero
here — with ten annotations and three regions the penalty has little to work
with. Three regions is very little evidence, and the real gain shows up over
hundreds of loci.

## On `--lambda_l1`

`--lambda_l1` is the L1 penalty on the LassoNet skip connections, and it decides
how many annotations the prior may use at all. It matters more than any other
knob here, and the default (0.1223) is the value a sweep of this penalty found
best over 500–2000 cells per stratum of a full benchmark.

Below about 0.06 the shared head selects annotations **no better than chance**.
Try it on this example:

```bash
# Output paths come from the manifest, so this overwrites examples/results_joint.
python beatrice_joint.py --manifest examples/data/manifest.tsv \
    --N 50000 --n_caus 3 --max_iter 1500 --lambda_l1 0.01 --prior_head lassonet
python examples/check_results.py examples/results_joint
```

The historical sweep below predates the posterior correction.

| `--lambda_l1` | informative columns 0 and 1 | zeroed |
|---|---|---|
| 0.01 | ranks **7** and **9** of 10 | 0/10 |
| **0.1223** (default) | ranks **2** and **3** | 0/10 |
| 0.2 | ranks 1 and 5 | 1/10 |
| 0.5 | ranks 2 and 1 | 3/10 |

At 0.01 the informative columns sit below most of the noise — worse than
chance. The default puts both in the top 3.

On this three-region toy the larger penalties look at least as good, which is a
reminder that three regions is not enough to tune on: on the full benchmark
0.1223 had the highest average precision in three of the four
model-by-annotation strata, 0.5 lost 0.021-0.025 against it, and above 0.5
accuracy falls away everywhere.

Above about 0.5 average precision falls away in every stratum, so the penalty
starts costing accuracy rather than buying interpretability.

## What each output file is

| File | Contents |
|---|---|
| `pip.csv` | `variant_index`, `pip`, `variant_names` — the posterior inclusion probability per variant |
| `search_pip.csv` | conditional search diagnostic, excluded from the marginal ranking |
| `credible_set.txt` | one credible set per line, as variant indices |
| `conditional_credible_variants_probability.txt` | within-set selection probabilities, aligned with `credible_set.txt` |
| `feature_importance.csv` | `annotation_index`, `importance` — the LassoNet skip-connection magnitude per annotation, so a zero means the prior does not use that annotation |
| `res` | the full fit, pickled |
| `prior_head.pt` | the trained shared prior head, reusable via `--prior_weights` |

## Scaling up

`--max_iter 1500` and three 300-variant regions keep this fast. For real loci
expect a few thousand iterations and correspondingly longer runs; set
`BEATRICE_DEVICE=cuda` to use a GPU.
