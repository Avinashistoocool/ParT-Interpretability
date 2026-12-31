# Measured KMNG epoch-50 summary

All values below are descriptive macro top-15 precision in percent, except explicit differences in percentage points. The full aggregate data and diagnostics are in `aggregate.json`; `summary.json` gives compact figure data.

| Method | ParT | GDS-v3 | GDS minus ParT |
|---|---:|---:|---:|
| Three-variable kinematics, 128-pool | 11.20 | 11.20 | 0.00 |
| Prespecified 17-input comparator, 128-pool | 10.93 | 10.93 | 0.00 |
| Latent, same 128-pool | 17.83 | 18.26 | +0.43 |
| Latent, unrestricted 2,000-jet bank | 28.27 | 30.55 | +2.28 |
| Prespecified 17-input comparator, nested 32-pool | 10.93 | 10.93 | 0.00 |
| Latent, same nested 32-pool | 13.69 | 14.17 | +0.48 |

The primary 128-pool paired contrast is positive in all three banks for seeds 11 and 37 and negative in all three banks for seed 23. The observed seed-bank range is −1.07 to +1.76 percentage points; this is not a confidence interval. The 95% paired query-bootstrap intervals are conditional on each fixed checkpoint and bank; the banks reuse the same queries and are not independent replications. The unrestricted latent score is not matched to an input ranker. The 17-input comparator scored 0.27 percentage points below the three-variable comparator on this sample; this does not establish superiority over an optimized input baseline.

The 128-pool averaged 13.44–13.67 relevant candidates across banks, with an 81.58–82.90% mean precision ceiling. The 32-pool had 3.38–3.49 relevant candidates and a 22.55–23.29% ceiling. The ceiling is computed per query before averaging. In 1,000 label permutations per bank, reported contrast null means were within 0.013 percentage points of zero; this is a pipeline diagnostic, not a test of conditional independence.

With GDS weights frozen and inputs, masks and additive biases unchanged, identity Q/K multipliers lowered 128-pool precision by 0.84 percentage points on average (0.48–1.27 drop in every seed-bank cell; all nine conditional intervals excluded zero). The 32-pool and unrestricted drops averaged 0.20 and 3.29 percentage points. Gates-on matched primary precision exactly; removing hooks restored the warmed-up gates-on vectors bit-for-bit. This is inference reliance, not evidence about separately trained neutral-gate models. Separately trained neutral-gate and matched relational controls were not authorized or run.

Eligibility: six model-only files and matching resumes authenticated and tensor-matched; 50 completed epochs and no pending validation; matched recipe and ordered histories; within-seed training/validation stream fingerprints, counts and class distributions matched. The 8,000 jets were distinct source keys and excluded all 2,256 known discovery/viewer keys, while sharing ten validation source shards with discovery. This is new entry-level evidence, not independent-shard replication and not a disjointness claim relative to production periodic validation monitoring. No training or held-out test data were used for evaluation.
