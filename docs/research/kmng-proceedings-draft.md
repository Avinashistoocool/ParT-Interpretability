# Beyond the 3D plot: same-candidate retrieval in JetClass taggers

**Avinash Chandra Gupta** · Indian Institute of Technology Delhi (IIT Delhi)

*Short proceedings manuscript for supervisor review. Not in a publisher template.*

## Abstract

Three-dimensional displays can lose neighbors without changing a jet tagger. We ask how parent-class retrieval in full embeddings depends on the ranking used as a baseline for the same candidates. In a locked epoch-50 evaluation on 8,000 JetClass validation jets with no source-entry overlap with discovery, macro top-15 precision in a 128-candidate pool was 17.83% for Particle Transformer (ParT) and 18.26% for a variant that uses within-jet pair features to rescale attention queries and keys. On the same pools, a follow-up physics-informed feature distance reached 17.34%; a separately label-trained boosted-tree ranker reached 39.03%, reversing the apparent latent gains. The gated-minus-ParT mean remained +0.43 percentage points across three seeds and three banks (observed range −1.07 to +1.76, not a confidence interval), with opposite signs across seeds. Setting query/key multipliers to one in frozen gated models lowered precision by 0.84 points on average, showing inference reliance, not a training benefit.

## 1. From projection to retrieval

Particle Transformer (ParT) uses constituent pairs in attention [1]. In an exploratory display of 2,000 JetClass validation constituents [2], three-dimensional PCA and UMAP [3] retained 26.23% and 55.43% of full-space 15-neighbor relationships, respectively. Colors show reconstructed particle categories, not the parent-jet classes used for retrieval. Neither projection fidelity nor retrieval is jet-label prediction accuracy. Rather than attributing classifier decisions, as in related interpretability work [4], we test whether an embedding improves parent-class retrieval over specified input rankings.

![PCA and UMAP on identical released-ParT block-8 constituents. Source: original exploratory projection panel; not part of epoch-50 confirmation.](kmng-figures/part_3d_paper.pdf){width=80%}

## 2. Locked same-candidate evaluation

At completed epoch 50 (paired seeds 11, 23 and 37), checkpoint and resume digests, tensor agreement and paired sample-order histories were verified; differing update counts were reconciled with automatic mixed-precision skips [5]. We used one constituent per jet, 2,000 query jets and three disjoint 2,000-jet reference banks. The evaluation excluded 2,256 known discovery/viewer keys. Discovery and confirmation share ten source shards but no source entries. This is validation, not held-out testing or independent-shard replication.

Within each bank, three-variable distance (log transverse momentum and two jet-relative angles) screens the same 128 candidates for every model. We compare top-15 precision under that distance, a prespecified distance on 17 production inputs, and full 128-dimensional post-block-8 latent distance. Kinematics-matched neighbor gain subtracts the kinematic precision from latent precision; the common term cancels in the between-model contrast. If only $n$ candidates share the query label, precision cannot exceed $\min(n,15)/15$. A nested 32-pool uses the highest-ranked 32 candidates under the frozen 17-input ranking.

![Both rankings use the same cross-jet candidate pool; its size is fixed before scoring. Source: original protocol schematic, not data.](kmng-figures/kmng_candidate_pool.pdf){width=68%}

## 3. Epoch-50 findings

Table: Macro top-15 precision in the primary 128-pool. Entries are descriptive averages over three paired seeds and three reference banks.

| Three-variable rank | 17-input rank | ParT latent | Gated latent |
|---:|---:|---:|---:|
| 11.20% | 10.93% | 17.83% | 18.26% |

Both embeddings outperformed the original three-variable and 17-input ranks; the latter scored 0.27 pp below kinematics. Gated-minus-ParT averaged **+0.43 pp** (observed range **−1.07 to +1.76 pp**, not a confidence interval). Every bank favored gated ParT for seeds 11 and 37 and favored ParT for seed 23. Paired query-bootstrap intervals are conditional on each checkpoint pair and bank [5]; the nine cells reuse queries. The nested 32-pool contrast averaged +0.48 pp with mixed signs. The unrestricted contrast (+2.28 pp) uses a different candidate set and is not a matched result.

**Stronger baselines on the same pools.** We selected each follow-up ranker using train/tune splits of 4,000/2,000 source entries disjoint from each other, discovery and the fixed evaluation. Both used the same 8,000 evaluation jets and 128-pools [6]. The physics-informed feature distance reached 17.34%, leaving ParT +0.49 pp (3/9 conditional intervals exclude zero) and gated ParT +0.92 pp, negative on all banks for seed 23. A separately label-trained boosted-tree ranker reached 39.03%, reversing latent gains in all 18 arm–seed–bank cells (ParT −21.19 pp, gated ParT −20.77 pp). That ranker uses class supervision during fitting and is not a generic feature-distance comparator.

In the prespecified Hbb example, latent retrieval gave 3/15 versus kinematics' 1/15, but tied the 17-input rank at 3/15. Inside the nested 32-pool it returned 2/15 versus 3/15. This example shows how the comparator can change the interpretation, not how common such reversals are. Across 1,000 label permutations per bank, null means were within 0.013 pp of zero: a pipeline check, not a test of kinematic independence.

The gated model retains additive pair bias and uses within-jet pair features to multiply projected query and key channels (GDS-ParT v3). Forcing those multipliers to one in all eight blocks of frozen models lowered same-pool precision by 0.84 pp on average and in all nine seed–bank cells. Removing the intervention restored baseline vectors bitwise. No neutral-gate or relational retraining control was run.

## 4. Scope and access

At epoch 33 the exploratory single-pair late-layer contrast was +0.50 pp (conditional 95% query interval +0.06 to +0.95 pp). The epoch-50 results show that KMNG depends on the named baseline; they do not establish an advantage over arbitrary input rankers, a seed-robust gated advantage, or improved tagging. No held-out test, ParT/GDS retraining, or new tagging-accuracy measurement was performed.

JetClass and released ParT weights are public [1,2]. A local package for the locked epoch-50 analysis contains evaluator code, a README, manifests and sanitized aggregate figure data [7]. Package tests and integrity/privacy checks passed; the package has not been used for a full-data rerun. Reproduction requires authorized inputs. Raw checkpoints, exact event identities and query arrays are excluded, and external publication is not authorized.

**Acknowledgment.** The author acknowledges Prof. Abhishek M. Iyer (IIT Delhi) for supervision.

## References {.unnumbered}

1. H. Qu, C. Li and S. Qian, [*Particle Transformer for Jet Tagging*](https://proceedings.mlr.press/v162/qu22b.html), ICML 2022; [implementation and weights](https://github.com/jet-universe/particle_transformer).
2. H. Qu, C. Li and S. Qian, [*JetClass*](https://doi.org/10.5281/zenodo.6619768), Zenodo, 2022.
3. L. McInnes, J. Healy and J. Melville, [*UMAP*](https://arxiv.org/abs/1802.03426), 2018.
4. [*A detailed study of interpretability of deep neural network based top taggers*](https://doi.org/10.1088/2632-2153/ace0a1), *Machine Learning: Science and Technology*.
5. *KMNG at completed epoch 50*: aggregate results, verification manifest and reproduction instructions, internal research record (2026), controlled access.
6. *KMNG stronger input baseline*: report and aggregate results, internal research record (2026), controlled access.
7. *KMNG epoch-50 reproducibility package*: local evaluator, README, manifests and aggregate figure data (2026), not externally released.
