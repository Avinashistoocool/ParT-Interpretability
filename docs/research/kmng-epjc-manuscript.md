# What do jet-tagger embeddings retrieve? Same-candidate validation with three paired JetClass training seeds

**Avinash Chandra Gupta** · Indian Institute of Technology Delhi (IIT Delhi)

*EPJ C research-article draft for supervisor review. Not in the publisher template.*

## Abstract

Three-dimensional projections can lose neighbors without changing a jet tagger. We ask how full-embedding parent-class retrieval depends on the baseline used to rank the same candidates. A locked epoch-50 evaluation used three paired training seeds and 8,000 JetClass validation jets with no source-entry overlap with discovery. Macro top-15 precision in the 128-pool was 17.83% for Particle Transformer (ParT) and 18.26% for a variant that rescales attention queries and keys using within-jet pair features, versus 11.20% for three-variable kinematics and 10.93% for a prespecified 17-input rank. Follow-up rankings on the same pools reached 17.34% using a physics-informed feature distance and 39.03% using a separately label-trained boosted-tree classifier. The latter reversed latent gains in every evaluated cell. Gated-minus-ParT averaged +0.43 percentage points (observed range −1.07 to +1.76, not a confidence interval), with opposite signs across seeds. Setting query/key multipliers to one in frozen gated models reduced precision by 0.84 points on average. The findings demonstrate baseline dependence and inference reliance, not a training benefit or improved tagging.

## 1. Introduction

Jet-tagging networks infer jet-level labels from reconstructed constituents. The Particle Transformer (ParT) incorporates pair information in attention and was introduced alongside JetClass [1,2]. PCA [5] and UMAP [6] preserve different sets of full-space neighbors in a display of the same constituents. That is a statement about projection fidelity. Display colors represent reconstructed particle categories; retrieval uses parent-jet labels; tagging accuracy scores predictions for whole jets. Lost neighbors motivate measuring retrieval in full space but do not establish that the neighbors carry class information.

Even in full space, high same-label precision can reflect a candidate pool already rich in that label. We ask what changes when the embedding rather than input distance orders the same cross-jet candidates. Prior top-tagger interpretability work probes what trained classifiers use [3], and prior self-supervised work studies how to learn jet representations [4]. This protocol does not attribute classifier decisions or propose a learning objective. It compares constituent retrieval against explicit input-only ranks.

![PCA and UMAP on identical released-ParT validation constituents after block 8 and before class attention. Colors mark reconstructed particle categories, not parent-jet classes. Source: exploratory projection panel, not epoch-50 evidence.](kmng-figures/part_3d_paper.pdf){width=84%}

## 2. Diagnostic and model comparison

For query constituent $i$, form its candidate pool from the $M$ nearest constituents in a jet-disjoint reference bank under the kinematic distance. Let $P_k(i;r)$ be the fraction of the top $k$ under ranker $r$ whose parent jet shares the query label. Kinematics-matched neighbor gain (KMNG) in percentage points is $100[P_k(i;\mathrm{latent})-P_k(i;\mathrm{kinematic})]$. The primary endpoint uses $M=128$ and $k=15$. Average within query jet, then within class, then equally across classes. If the pool contains $n$ relevant candidates, precision cannot exceed $\min(n,k)/k$. Class weighting does not equalize this ceiling. Both model gains subtract the same kinematic precision, so the between-model KMNG contrast equals the same-pool latent precision difference.

![Candidate selection and reranking. All methods score parent-jet agreement using top neighbors from the same pool. Source: original candidate-pool schematic, not data.](kmng-figures/kmng_candidate_pool.pdf){width=75%}

Baseline ParT adds a learned pair-specific bias to each query–key logit [1]. Relation gating retains the additive path and uses a separate masked softmax to form a weighted summary of within-jet pair features. Separate transformations turn that summary into channel-wise multipliers of projected queries and keys. This changes their dot product without directly rescaling the value projection. We call this implementation **GDS-ParT v3** (gated ParT). Comparing independently trained checkpoints does not isolate a training effect of these multipliers.

![Standard ParT and the relation-gated variant, with the input-embedding and block-8 readouts. Both use an additive pair-bias path; only the gated variant also applies query and key multipliers. Source: original architecture schematic.](kmng-figures/part_gds_qk_gate.pdf){width=75%}

## 3. Locked epoch-50 evaluation

**Checkpoint eligibility.** The protocol was locked before confirmatory scoring [7], not publicly preregistered. We verified six model-only files and six matching epoch-50 resumes against authenticated digests, checked tensor agreement, loaded the frozen production architecture strictly and verified paired sample-order histories and validation streams within seed. Successful updates (ParT / gated ParT) were 999,586 / 999,572 for seed 11, 999,584 / 999,615 for seed 23, and 999,564 / 999,545 for seed 37. These differences are accounted for by automatic mixed-precision (AMP) skips, not differences in the recorded sample streams.

**Validation sample.** We selected 2,000 query jets and three mutually disjoint banks of 2,000 reference jets (200 jets per class per split), retaining one eligible constituent per jet. The 8,000 jets have distinct source-shard and tree-entry keys, with zero overlap with 2,256 excluded discovery/viewer keys. The ten source shards were shared with discovery; this is neither independent-shard replication nor held-out testing. Entry disjointness is relative to discovery, not to periodic production validation monitoring. All arms use the same selected constituent slots and pools. The readout is the 128-dimensional activation after particle block 8 and before class attention.

**Rankers.** Screen by bank-scaled log transverse momentum from raw four-vectors, jet-relative pseudorapidity and wrapped jet-relative azimuth. Use bank standard deviations for the first two variables and a circular scale for azimuth. Rank the common 128-pool by this distance, by unscaled Euclidean distance on full activations, and by a prespecified distance on the 17 production inputs: seven continuous kinematic channels, four tracking channels, charge and five type flags. Continuous channels are scaled by bank interquartile ranges with periodic azimuth handling; each of the four feature blocks receives equal weight. No query-fitted scaling or labels enter ranking. The nested pool contains the first 32 references by the frozen 17-input ranking inside the 128-pool. Unrestricted latent ranking uses all 2,000 bank entries and is reported separately. Stable reference keys break ties [7].

**Uncertainty and pipeline check.** Use 10,000 paired, class-stratified query-jet bootstrap draws per seed–bank cell. The 95% percentile intervals are conditional on that checkpoint pair and bank. The nine cells reuse queries; their observed range is descriptive, not a confidence interval or nine independent replications. Permute reference-jet labels across each entire bank in 1,000 draws per bank with ranks and pools fixed; this is a pipeline sanity check, not a conditional-independence test.

## 4. Epoch-50 findings

Table: Macro top-15 precision (%). Each value is the descriptive mean across three seeds and three banks. Bracketed values are observed seed–bank contrast ranges, not confidence intervals. The unrestricted bank is not a matched comparison.

| Pool and ranker | ParT | Gated ParT | Gated minus ParT (pp) |
|---|---:|---:|---:|
| 128: three-variable kinematics | 11.20 | 11.20 | 0.00 |
| 128: prespecified 17-input rank | 10.93 | 10.93 | 0.00 |
| 128: latent (primary) | **17.83** | **18.26** | **+0.43 [−1.07, +1.76]** |
| Nested 32: 17-input rank | 10.93 | 10.93 | 0.00 |
| Nested 32: latent | 13.69 | 14.17 | +0.48 [−0.15, +1.11] |
| Unrestricted 2,000: latent | 28.27 | 30.55 | +2.28 [−0.21, +4.73] |

Both representations retrieved more relevant constituents than the two locked input ranks in the primary pool. Relative to kinematics, latent gains were +6.63 pp for ParT and +7.06 pp for gated ParT; relative to the 17-input rank they were +6.90 and +7.33 pp. The 17-input rank scored 0.27 pp below kinematics and is distinct from the follow-up physics-informed rank. The average per-query precision ceiling was 81.58–82.90% across the 128-pool banks and 22.55–23.29% for the nested pools, whose latent gains over the 17-input rank were +2.76 and +3.24 pp. Unrestricted precision and its contrast use a different reference set and cannot be interpreted as matched gains.

Table: Direct paired gated-minus-ParT contrast in the primary pool, pp. Brackets are 95% paired query-jet intervals conditional on that seed's checkpoint pair and fixed bank.

| Seed | Bank 1 | Bank 2 | Bank 3 |
|---:|---:|---:|---:|
| 11 | +0.81 [+0.49, +1.13] | +0.90 [+0.57, +1.23] | +0.54 [+0.22, +0.86] |
| 23 | −0.79 [−1.13, −0.44] | −1.04 [−1.41, −0.67] | −1.07 [−1.43, −0.72] |
| 37 | +1.61 [+1.26, +1.97] | +1.76 [+1.39, +2.13] | +1.12 [+0.76, +1.46] |

All banks favored gated ParT for seeds 11 and 37 and favored ParT for seed 23. The +0.43 pp mean is not a seed-robust architecture advantage. Class-level descriptive contrasts ranged from −0.27 pp (Hcc) to +1.11 pp (Wqq), with mixed cell signs in every class. Every reported permutation null mean was within 0.013 pp of zero [7].

**Prespecified Hbb example.** For the first qualifying query (gated ParT, seed 11, bank 1), 14 eligible candidates in the 128-pool shared the query label. Latent ranked 3/15 relevant neighbors versus 1/15 for kinematics; the 17-input rank tied latent at 3/15. In the nested 32-pool, which contained five relevant candidates, latent found 2/15 versus 3/15 for the 17-input rank. Thus the apparent +13.33 pp gain falls to zero against the richer comparator and becomes −6.67 pp under tighter matching. This selected case shows how the conclusion can depend on the comparison; it is not a prevalence estimate.

## 5. Follow-up: stronger input ranks in the same 128-pool

The follow-up retained the locked checkpoints, 8,000 evaluation jets and 128-candidate pools, verified against the locked records [8]. From the same ten validation shards, 4,000 source entries were used for training or scaling and 2,000 for tuning (400 and 200 per class). These splits were entry-disjoint from each other, discovery and the locked evaluation. Tuning selected one ranker per family before scoring on the fixed pools. No evaluation query or reference label was used to fit or choose either ranker.

The selected generic distance combines particle features with physics-informed jet summaries, including jet momentum, mass, composition and shape; it uses features, not a classifier, at ranking time. The separately supervised ranker uses Hellinger distance (Euclidean distance between square-root probabilities, up to a constant) between histogram gradient-boosted classifier outputs. Parent-jet labels train that classifier on the separate training split; it sees no ParT/GDS logits and uses no reference labels at ranking time. It is a supervised comparator, not a generic feature-distance baseline or a ParT/GDS training control.

Table: Follow-up macro top-15 precision (%) and mean latent-minus-ranker differences (pp) in the verified locked 128-pool. Locked latent precision remains 17.83% for ParT and 18.26% for gated ParT. Differences are calculated before rounding.

| Follow-up ranker | Precision (%) | ParT minus rank (pp) | Gated minus rank (pp) |
|---|---:|---:|---:|
| Physics-informed feature distance | 17.34 | +0.49 | +0.92 |
| Label-trained boosted trees | 39.03 | −21.19 | −20.77 |

ParT's physics-informed residual was positive in all nine seed–bank cells, but only three conditional 95% intervals excluded zero. Gated ParT was below that ranker for seed 23 on every bank. The supervised comparator reversed the latent gains in all 18 arm–seed–bank cells, with all conditional intervals negative [8]. These intervals condition on fixed checkpoints and banks; neither the cells nor the intervals measure across-seed uncertainty. The results show how the reference ranking changes the apparent gain. They do not show that a generic feature distance explains the representations or establish a seed-robust gated advantage.

## 6. Frozen-model gate intervention

We set the Q/K gains to one in all eight particle blocks of each frozen gated checkpoint, retaining weights, masks, inputs and the additive pair bias. Primary 128-pool precision fell by **0.84 pp** on average; it fell in all nine cells (0.48–1.27 pp, all nine conditional intervals excluded zero). The gates-on prediction reproduced primary query-level precision, and removing the hooks restored the warmed-up gates-on latent vectors bitwise in all three seeds [7]. This intervention shows inference reliance for these frozen models. It does not show what separately trained neutral-gate or relation-control models would learn. No such matched retraining was performed.

## 7. Exploratory discovery, not primary evidence

In the released-ParT two-class validation pilot, agreement rose from 57.34% to 78.57% (+21.22 pp, conditional interval +19.71 to +22.70 pp). On a partially overlapping display, PCA and UMAP retained 26.23% and 55.43% of full-space 15-neighbor relationships; PCA explained 50.12% of variance. The pilot confounds class and source shard and is not a replication or architecture comparison.

In the exploratory epoch-33 ten-class comparison (one checkpoint pair, seed 11), the pre-attention paired contrast was +0.05 pp [−0.17, +0.27]; post-block-8 it was +0.50 pp [+0.06, +0.95]. These are conditional 95% query-jet intervals, not a stage-by-model interaction. Historical tagging accuracy was 84.8782% for ParT and 84.6847% for gated ParT on a separate validation evaluation. No new tagging accuracy was estimated for this work. Earlier operating-point exploration is omitted.

## 8. Limitations and access

KMNG is relative to the named kinematic baseline; the follow-up differences are relative to their own named rankers. None demonstrates a gain beyond arbitrary available input information. Same-pool reranking does not remove residual kinematics, tracking, particle identification or jet context, and the permutation check does not establish kinematic independence. Different seeds gave opposite model contrasts. All studies use simulated validation data; no held-out test, independent-shard validation, collision data, or ParT/GDS retraining was used. Matched neutral-gate and relational retraining controls remain open.

JetClass and released ParT weights are public [1,2]. A local reproduction package for the locked epoch-50 analysis and frozen gate intervention contains a runnable evaluator, README, provenance/dependency manifests and sanitized aggregate figure data [9]. Eight package tests plus integrity/privacy checks passed; a full-data rerun from this package has not occurred. The follow-up comparator has a separate local report and runner (14 targeted tests passed) [8]. Authorized reproduction requires custodian-approved access to exact inputs, checkpoint and resume files, and the discovery/selection audit. Raw data and checkpoints, exact identities and query arrays are excluded from the package. External publication is not authorized; no reviewer access has been granted by creating the package.

**Acknowledgment.** The author acknowledges Prof. Abhishek M. Iyer (IIT Delhi) for supervision.

## References {.unnumbered}

1. H. Qu, C. Li and S. Qian, [*Particle Transformer for Jet Tagging*](https://proceedings.mlr.press/v162/qu22b.html), ICML 2022; [implementation and weights](https://github.com/jet-universe/particle_transformer).
2. H. Qu, C. Li and S. Qian, [*JetClass*](https://doi.org/10.5281/zenodo.6619768), Zenodo, 2022.
3. [*A detailed study of interpretability of deep neural network based top taggers*](https://doi.org/10.1088/2632-2153/ace0a1), *Machine Learning: Science and Technology*.
4. [*Self-supervised learning strategies for jet physics*](https://doi.org/10.1088/2632-2153/ae1100), *Machine Learning: Science and Technology*.
5. I. T. Jolliffe and J. Cadima, [*Principal component analysis: a review and recent developments*](https://doi.org/10.1098/rsta.2015.0202), 2016.
6. L. McInnes, J. Healy and J. Melville, [*UMAP*](https://arxiv.org/abs/1802.03426), 2018.
7. *KMNG at completed epoch 50*: locked protocol, aggregate results, gate intervention, verification manifest and reproduction instructions, internal research record (2026), controlled access.
8. *KMNG stronger input baseline*: report, aggregate results and local runner, internal research record (2026), controlled access.
9. *KMNG epoch-50 reproducibility package*: local evaluator, README, manifests and aggregate figure data (2026), not externally released.
