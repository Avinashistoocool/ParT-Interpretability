# KMNG stronger input baseline

Local measured study. The locked primary result is unchanged. No held-out JetClass test was used; no ParT/GDS model was trained or changed.

## Hypothesis and design

Hypothesis: an input-only ranker that uses jet context and/or label-supervised, separately trained feature representations could remove the apparent 128-pool gain. Generic baselines use feature distances only. Supervised comparators use parent labels only to train classifiers on separate source entries; probabilities are ranking inputs derived from raw features, not labels or logits from ParT/GDS. Hellinger is distance between square-root probabilities; Euclidean is distance between probabilities. No ranking method sees reference labels; class equality is used only for scoring and tuning.

The fixed 8,000 validation jets and 128 candidate pool are reused. The 6,000 separate entries from the same ten authorized validation shards are split 400 train / 200 tune per class; tune is split 100 queries / 100 references per class. All are disjoint from primary and discovery by (shard, original entry); there is no held-out test. Generic scaling is learned from training inputs only. The tune winner per family is frozen before primary evaluation; no query/reference-bank labels are used to fit or choose a baseline. The reference banks reuse the same query jets and are not independent replications. The 95% paired jet-bootstrap intervals are conditional on fixed checkpoints and banks, not across-seed uncertainty.

## Tune selection

| Method | Macro top-15 precision |
|---|---:|
| particle | 11.23% |
| physics_0.5 | 15.37% |
| physics_1 | 16.34% |
| physics_2 | 17.23% |
| hgb_hellinger | 37.61% |
| hgb_euclidean | 35.97% |
| extra_hellinger | 34.46% |
| extra_euclidean | 34.21% |
| ensemble_hellinger | 37.11% |
| ensemble_euclidean | 36.26% |

Chosen generic: `physics_2`; chosen supervised: `hgb_hellinger`.

## Primary (128-pool)

| Bank | Generic | Supervised | kinematic | input17 | ParT (seed 11/23/37) | GDS (seed 11/23/37) |
|---|---:|---:|---:|---:|---|---|
| 1 | 17.73% | 39.04% | 11.20% | 11.07% | 18.16 / 17.82 / 18.08 | 18.97 / 17.02 / 19.69 |
| 2 | 17.03% | 38.36% | 11.05% | 10.97% | 17.70 / 17.50 / 17.40 | 18.60 / 16.47 / 19.17 |
| 3 | 17.27% | 39.68% | 11.35% | 10.76% | 18.18 / 17.66 / 17.98 | 18.72 / 16.59 / 19.10 |

### Latent minus selected input comparator (percentage points)

| Bank | Arm | Seed | Generic [95%] | Supervised [95%] |
|---|---|---:|---:|---:|
| 1 | part | 11 | 0.43 [-0.15, 1.01] | -20.88 [-21.88, -19.87] |
| 1 | part | 23 | 0.09 [-0.49, 0.64] | -21.22 [-22.24, -20.23] |
| 1 | part | 37 | 0.36 [-0.24, 0.95] | -20.95 [-21.95, -19.95] |
| 1 | gds-v3 | 11 | 1.24 [0.66, 1.82] | -20.07 [-21.09, -19.05] |
| 1 | gds-v3 | 23 | -0.70 [-1.22, -0.18] | -22.01 [-23.01, -21.01] |
| 1 | gds-v3 | 37 | 1.97 [1.41, 2.52] | -19.34 [-20.33, -18.35] |
| 2 | part | 11 | 0.67 [0.12, 1.26] | -20.66 [-21.65, -19.66] |
| 2 | part | 23 | 0.48 [-0.09, 1.05] | -20.86 [-21.87, -19.87] |
| 2 | part | 37 | 0.38 [-0.18, 0.96] | -20.96 [-21.95, -19.95] |
| 2 | gds-v3 | 11 | 1.58 [1.04, 2.14] | -19.76 [-20.74, -18.75] |
| 2 | gds-v3 | 23 | -0.56 [-1.08, -0.02] | -21.90 [-22.89, -20.89] |
| 2 | gds-v3 | 37 | 2.14 [1.60, 2.69] | -19.20 [-20.19, -18.20] |
| 3 | part | 11 | 0.91 [0.31, 1.51] | -21.49 [-22.51, -20.46] |
| 3 | part | 23 | 0.39 [-0.18, 0.98] | -22.01 [-23.02, -20.99] |
| 3 | part | 37 | 0.71 [0.13, 1.30] | -21.69 [-22.70, -20.69] |
| 3 | gds-v3 | 11 | 1.45 [0.86, 2.05] | -20.96 [-21.97, -19.94] |
| 3 | gds-v3 | 23 | -0.68 [-1.22, -0.14] | -23.09 [-24.10, -22.04] |
| 3 | gds-v3 | 37 | 1.83 [1.26, 2.40] | -20.58 [-21.59, -19.55] |

## Scientific reading

- `part` minus `physics_2`: mean 0.49 pp; seed-bank range [0.09, 0.91] pp; 3/9 conditional intervals entirely positive, 0/9 entirely negative; class/seed/bank range [-5.10, 8.40] pp.
- `gds-v3` minus `physics_2`: mean 0.92 pp; seed-bank range [-0.70, 2.14] pp; 6/9 conditional intervals entirely positive, 3/9 entirely negative; class/seed/bank range [-5.37, 8.77] pp.
- `part` minus `hgb_hellinger`: mean -21.19 pp; seed-bank range [-22.01, -20.66] pp; 0/9 conditional intervals entirely positive, 9/9 entirely negative; class/seed/bank range [-37.97, -6.10] pp.
- `gds-v3` minus `hgb_hellinger`: mean -20.77 pp; seed-bank range [-23.09, -19.20] pp; 0/9 conditional intervals entirely positive, 9/9 entirely negative; class/seed/bank range [-38.43, -5.83] pp.

Conclusion: the physics-informed generic comparator narrows but does not uniformly erase the gain; ParT is positive in all nine cells but only three conditional intervals exclude zero, while GDS changes sign and is below this comparator for seed 23 in all banks. The separately label-trained comparator erases and reverses the apparent gain in all 18 arm/seed/bank cells; this does not imply that a generic feature distance explains the representations. The classifier is explicitly a supervised comparator, not generic and not a ParT/GDS training control. The locked paired GDS-minus-ParT mean remains +0.43 pp and seed 23 reverses in every bank; these data do not establish GDS superiority. The complete JSON contains class/seed/bank outputs and conditional intervals; range across seeds is descriptive, not a confidence interval.

## Reproduction

Run `python scripts/kmng_stronger_baseline.py --evidence-dir <private-evidence-dir> --production-repo <local-production-repo> --val D:\JetClass\val --out results/kmng_stronger_baseline`. Run `python -m pytest tests/test_kmng_stronger_baseline.py -q`. Exact selected identities and query-level arrays stay private; the locked primary protocol and results are not modified.
