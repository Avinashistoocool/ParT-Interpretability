# Figure data: KMNG epoch 50

- `FINDINGS.md`: measured aggregate narrative and limitations, without per-query examples.
- `summary.json`: descriptive macro means, observed seed-bank ranges and the primary paired seed/bank contrasts and conditional intervals; these are aggregates, not per-query arrays. All numerical values are in percentage points unless explicitly labeled as a precision fraction.
- `aggregate.json`: sanitized published-run aggregate output (per model/seed/bank/class, pool composition, bootstrap and permutation diagnostics, and across-seed/bank spread). The per-query example is omitted. Aggregate `values` fields in `seed_bank_spread` contain three seed- or bank-level summaries, not per-query arrays.
- `gate.json`: sanitized gate intervention aggregate and restoration diagnostics (three seeds and three banks); no per-query arrays.

The measured outputs were supplied by the experiment owner and have not been regenerated here. The ranges are descriptive, not confidence intervals. Banks reuse queries and are not independent replications; bootstrap intervals are conditional on fixed checkpoints and banks. The gate intervention tests inference reliance only, not separately trained controls.
