# Same-jet kinematic controls on JetClass validation file 121

**Scope and provenance.** The official `ParT_full` and `ParT_kin` checkpoints
were run on the first 300 Hbb and 300 QCD jets from `HToBB_121.root` and
`ZJetsToNuNu_121.root`, seed 29, RTX 4050 GPU. The `_121` files are
non-overlapping with the previous focused `_120` controls, but the first
entries **overlap the pre-existing Kaggle `_121` replica**. This is a new
paired *intervention*, not an independent replication of the main/replica
experiment or a new training seed. The exact results and matching diagnostics
are in [`results.json`](results.json). All intervals below are 68% stratified
jet-bootstrap intervals (100 resamples), not systematic errors. Baseline
Hbb-vs-QCD AUC: `ParT_full` 0.99970; `ParT_kin` 0.98326. R50 is saturated
and R99 is unstable on 300 QCD jets, so only AUC and logit shifts are
interpreted.

**Matching.** Within each jet, a one-to-one minimum-cost assignment pairs
displaced charged tracks (abs(d0)/d0err > 3) with prompt charged tracks.
Candidates must have the same PID and charge. The cost is squared distance
in eight model-visible kinematic/charge features, each scaled by its pooled
charged-track standard deviation, with a Euclidean caliper of 2. Unmatched
targets are **excluded from both matched interventions**. Of 2,786
displaced-labelled tracks, 1,567 (56.2%) match; 1,219 do not. Hbb: 1,278
of 2,389; QCD: 289 of 397. Median/p90 standardized match distance is
0.94/1.69. Mean standardized differences are 0.058 (log pT), 0.075
(deltaR), and -0.009/-0.007 (deta/dphi); mean absolute pairwise differences
remain 0.28–0.37 standard deviations on these features. This improves
balance, **not** exchangeability: unmeasured geometry and track quality may
still differ, and 44% of labelled tracks lack a match.

| Model; intervention | Delta AUC versus baseline [68% interval] |
|---|---:|
| ParT_full; all displaced keys removed | -0.01458 [-0.01814, -0.01100] |
| ParT_full; only matched displaced keys removed | -0.00272 [-0.00383, -0.00161] |
| ParT_full; their matched prompt keys removed | -0.00013 [-0.00022, -0.00002] |
| ParT_full; matched displaced minus matched prompt AUC | -0.00259 [-0.00334, -0.00132] |
| ParT_kin; all displaced keys removed | -0.03911 [-0.04461, -0.03418] |
| ParT_kin; only matched displaced keys removed | -0.00683 [-0.00873, -0.00559] |
| ParT_kin; their matched prompt keys removed | -0.00261 [-0.00346, -0.00174] |
| ParT_kin; matched displaced minus matched prompt AUC | -0.00422 [-0.00576, -0.00210] |

The matched-key contrast is negative for **both** models. `ParT_kin` cannot
read impact-parameter inputs, so its contrast is direct evidence that even
this improved matching leaves non-impact-parameter differences. Neither
contrast identifies a displacement-specific key-attention mechanism. The
smaller matched-subset knockout cannot be compared directly with the
all-displaced result as though selection were random. AUC effect sizes across
the differently trained models, with different baseline AUC, are also not
a causal difference-in-differences.

| `ParT_full` feature intervention | Delta AUC [68% interval] |
|---|---:|
| Zero d0 and dz on **all** selected displaced tracks | -0.02157 [-0.02581, -0.01566] |
| Zero d0 on matched displaced tracks | -0.00116 [-0.00158, -0.00052] |
| Zero dz on matched displaced tracks | -0.00008 [-0.00017, +0.00001] |
| Zero d0 and dz on matched displaced tracks | -0.00346 [-0.00487, -0.00195] |
| Replace matched d0 and dz with matched prompt donor values | -0.00260 [-0.00371, -0.00173] |
| **Swap all four d0/d0err/dz/dzerr features** between matched pairs | -0.00040 [-0.00074, -0.00014] |

Direct feature interventions show a **measurable dependence on impact-parameter
inputs** in `ParT_full`; they do not prove a specific attention circuit.
The near-zero dz-only effect does not exclude dz interactions: combined
zeroing changes more than either single-feature intervention. Donor-value
replacement keeps kinematics fixed but does **not** replace d0err/dzerr;
its resulting value/error combination can be off-distribution. The swap
preserves each jet's marginal distribution over the four impact-parameter
features, but changes their assignment to particles and may break
kinematics/impact-parameter correlations; its smaller AUC change cautions
against treating zeroing as a clean physics counterfactual. The raw
68% intervals do not include uncertainty from caliper choice, matching,
corruption design, or data-file selection.

**Reproduce.** Download both official checkpoints and validation files
as in the [README](../../README.md), then run:

```powershell
python scripts\run_independent_controls.py --ckpt checkpoints\ParT_full.pt `
  --kin_ckpt checkpoints\ParT_kin.pt --data_dir data\JetClass\val `
  --file_index 1 --n_per_class 300 --batch_size 16 --n_boot 100 `
  --seed 29 --device cuda --out results\independent_controls
```

SHA-256: `HToBB_121.root`
`BB74B20926EBCD7DA64276961905A488AE859BFA3ACC3D0B43CE582BC3C7959E`;
`ZJetsToNuNu_121.root`
`F14443CDEFF2611B2DF5D004787BC92D2CF150074F62DB1674DFC0BC2DC3A31D`.
The checkpoint hashes are in the [previous control report](../robustness_val/REPORT.md).

**Next discriminating experiment.** Pre-register a sufficiently powered,
non-overlapping test file and a matched/counterfactual design with balanced
track quality and spatial neighbourhoods. Recheck impact-parameter
interventions and both trained-model controls across seeds and alternative
calipers; only then test a held-out QK path-patching hypothesis. The
present results narrow the claim to model sensitivity to impact-parameter
features, *not* a discovered secondary-vertex circuit.
