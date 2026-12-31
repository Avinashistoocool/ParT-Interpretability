# KMNG epoch-50 reproducibility package

This package provides a runnable evaluator and sanitized, aggregate figure data for the completed-epoch-50 comparison of ParT and GDS-v3. It does not provide or publish raw ROOT data, checkpoint/resume files, exact event identities, constituent slots, query-level arrays or embeddings. No training or held-out test is run. The repository’s existing pretrained/attention analyses are separate; this package targets the production KMNG experiment.

## Quick start (synthetic; no external access)

From the checkout root, Python 3.11+ (the supplied evidence uses Python 3.14.4):

```powershell
python -m pip install -r kmng/requirements.txt
python -m kmng synthetic --out <temporary-directory>
python -m pytest tests/test_kmng.py -q
python -m kmng privacy kmng
```

The synthetic command explicitly writes `synthetic.json` (not measured results); it generates fixed-seed inputs and reports deterministic precision. The tests also exercise selection hashing, ranking ties, circular wrapping, 17-input block scaling, paired bootstrap stratification and privacy. The public package itself is runnable without data/checkpoints for these operations. Real evaluation requires external dependencies and independent authorization (below).

## Review and access policy

- Publicly shareable package artifacts: evaluator source, protocol, aggregate figures, authenticated digest manifests and reviewer documentation. No raw checkpoint/data, exact event identities or per-query arrays are included. The hashes are public provenance, not permission to access private files.
- Local reviewer access: only the experiment owner or an approved custodian can independently provide the production checkout, six matching model/resume pairs, the private selection, mapping and discovery exclusion inputs. The original IITD route is a custodian/access process, not a public URL. No access grant or local data transfer has been performed here. Do not assume that a reviewer has access simply because this repository is public.
- The JetClass public dataset reference is [Zenodo 6619768](https://doi.org/10.5281/zenodo.6619768); the repository’s existing README identifies Kaggle `suryatrainer/jetclass-val` for `*_120…124.root`. Public availability of that dataset does not establish access to the exact local inputs, private checkpoint files or private discovery mapping. The exact ten `*_120.root` shard names, counts and recorded digests are listed in `manifests/selection.json`. The reviewer must independently obtain and verify those bytes.
- No external publication is part of this package. Do not upload private files, event lists, query arrays or checkpoints. The `private/` working directory is ignored; `--query-arrays` is an explicit opt-in for a private rerun and must never be placed in a public artifact folder. The privacy command is a conservative pattern scan, not a security guarantee; inspect outputs before external sharing.

## Authorized real rerun

Create an authorized private directory outside the checkout (recommended) and populate it with the exact following files from the owner/custodian; none is supplied here:

```text
<private>/kmng-validation-source-audit.json     # optional copy; public manifest is fallback
<private>/kmng-discovery-jet-keys-private.csv   # mapping hash in manifests/selection.json
<private>/discovery/constituent_keys.csv        # prior released-discovery input (private identities)
<private>/discovery/metrics.json                # prior viewer shard ranges
<private>/kmng-authenticated-digests.json       # trusted input manifest, supplied by custodian
<private>/kmng-epoch50-selection-private.json   # optional only if freeze is not being run
<private>/kmng-weights-private/<arm>-s<seed>/net_epoch-49_state.pt
<private>/kmng-weights-private/<arm>-s<seed>/resume_epoch_50.pt
<private>/released/ParT_full.pt                # smoke only; public released checkpoint hash in run.json
```

The released checkpoint is optional and is a software smoke only, not evidence. Obtain an independently authorized checkout containing production commit `cbf55f2e35e4341578cf66aeac1153957f8e6c2b`; the evaluator reads this revision from Git and checks the production model/config digests. It must be accessible in that checkout. The private selection must be present for confirm/gate unless freshly frozen; freeze refuses to overwrite it. The selection is based on the ten validation shards, 2,000 queries plus three disjoint banks of 2,000 jets, 200 per class per split; it shares source shards with discovery but excludes all 2,256 known discovery/viewer keys. No held-out data is used. The gate intervention requires a prior confirmation (its result and provenance manifest must exist); it can compare optional private NPZs when explicitly supplied.

From the checkout root (replace placeholders with authorized local paths):

```powershell
python -m kmng verify --authenticated-manifest <private>/kmng-authenticated-digests.json --checkpoint-directory <private>/kmng-weights-private --output <private>/kmng-final-checkpoint-audit.json
python -m kmng evaluate freeze --val <val> --private <private> --production-checkout <production-checkout>
python -m kmng evaluate smoke --val <val> --private <private> --production-checkout <production-checkout> --device cuda
python -m kmng evaluate confirm --val <val> --private <private> --production-checkout <production-checkout> --device cuda
python -m kmng gate --val <val> --private <private> --production-checkout <production-checkout> --device cuda
```

`--device cpu` is available but not guaranteed bitwise identical to CUDA. To reproduce the historical private per-query NPZs and per-query example exactly, explicitly pass `--query-arrays` to `evaluate confirm`; use `--query-arrays <private>` for the gate comparison. The default omits those outputs. The adapted runner’s `script_sha256` is its own bytes; the historical hashes in `manifests/run.json` identify the supplied originals, not this package’s scripts. The historical aggregate result hash includes the omitted per-query example: compare aggregate metrics separately with `figures/aggregate.json`; exact historical hash matching of that private result requires the original historical runner or the opt-in output plus an explicit hash comparison. The original private selection hash is always `4a0d7e2781bcb730bb528bb3ed709395d7d613eb065c43494a31c6cfd6dd3b82` and the original result hash is `81f64de49cabb20ef3a59e96f72e8a1fade1cf2a7f5adeb7c3b145eeef28c913`. The historical and package-local hashes are separate scopes; never infer that public sanitized data hashes to the historical private result.

## Dependencies and numerical contract

The historical CUDA environment is recorded in `manifests/run.json`: `weaver-core==0.4.17`, `torch==2.11.0+cu128`, `numpy==2.5.5`, `scipy==1.17.1`, `uproot==5.7.5`, `awkward==2.10.0`. The source loader also imports Pillow and Matplotlib; exact historical versions were not recorded in that manifest, so `requirements.txt` uses ranges for those two, with a note that this is not a fully locked environment. PyTorch CUDA build and Python version must be chosen independently; CPU-only installs may differ. The primary method uses 15 neighbors, 128 fixed kinematic candidates and a nested 32-candidate stronger-input pool; stable reference ID breaks ties. The scorer uses float64 distances, squared Euclidean (same order as square root), and periodic azimuth. Bootstrap uses 10,000 paired stratified PCG64 draws (5011); permutation uses 1,000 label permutations (5012). The gate uses identical weights, masks and biases, then verifies bitwise restoration of gates-on embeddings. See `protocol.md` for the complete contract and `figures/README.md` for interpretation.

## Provenance and artifact privacy

- `figures/aggregate.json`: sanitized measured aggregate estimates, paired contrasts, class reports, pool composition, spread and permutation diagnostics; original per-query example removed.
- `figures/summary.json`: compact measured macro means, primary seed-bank contrasts and gate contrasts (fractions).
- `figures/FINDINGS.md`: measured aggregate narrative and limitations without per-query examples.
- `figures/gate.json`: measured gate intervention aggregate and restoration diagnostics.
- `manifests/selection.json`: fixed-selection digest, source shard hashes and aggregate split/exclusion counts; no exact event rows.
- `manifests/checkpoints.json`: exact authorized checkpoint/resume digests and audit; no raw weights.
- `manifests/run.json`: historical digests, dependency versions and provenance; separate from package-local hashes.
- `manifests/artifact-hashes.json`: local digests for the public deliverables; excludes itself. Verify with `python -m kmng.hashes` from checkout root.

The package does not include the original external production network/config sources; an authorized checkout is required. Separately trained neutral-gate and matched relational controls were not authorized or run. The 128-pool primary paired contrast changes sign by seed; do not interpret the descriptive average as a seed-robust advantage. The unrestricted bank comparison is not matched to an input ranker. No external publication or PR is requested or performed.
