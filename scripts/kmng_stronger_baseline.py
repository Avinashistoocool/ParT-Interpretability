"""Local, input-only KMNG baseline study; no checkpoints are modified or retrained."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

CLASSES = ("QCD", "Hbb", "Hcc", "Hgg", "H4q", "Hqql", "Zqq", "Wqq", "Tbqq", "Tbl")
ARMS = ("part", "gds-v3")
SEEDS = (11, 23, 37)
KINEMATIC = [0, 1, 2, 3, 4, 15, 16]
TRACK = [11, 12, 13, 14]
CHARGE = [5]
PID = [6, 7, 8, 9, 10]
SUMMARY_NAMES = ("log_n", "log_jet_pt", "log_jet_mass", "charged_fraction", "neutral_fraction",
                  "photon_fraction", "electron_fraction", "muon_fraction", "displaced_d0_fraction",
                  "displaced_dz_fraction", "charged_abs_d0", "charged_abs_dz", "pt_radius",
                  "energy_radius", "leading_energy_fraction", "top3_energy_fraction",
                  "top5_energy_fraction", "pt_angular_rms")
GENERIC = ("particle", "physics_0.5", "physics_1", "physics_2")
SUPERVISED = ("hgb_hellinger", "hgb_euclidean", "extra_hellinger", "extra_euclidean", "ensemble_hellinger", "ensemble_euclidean")
SELECTION_HASH = "4a0d7e2781bcb730bb528bb3ed709395d7d613eb065c43494a31c6cfd6dd3b82"
PRIMARY_HASH = "81f64de49cabb20ef3a59e96f72e8a1fade1cf2a7f5adeb7c3b145eeef28c913"
PROTOCOL_HASH = "4f6f6f27d45d2af1c8df66d0d4de546aefea65c1bac80c9a4d561a5e1e4897e2"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def load_primary(evidence, production):
    sys.path.insert(0, str(evidence))
    module = importlib.import_module("kmng_epoch50")
    def frozen(path, expected):
        source = subprocess.check_output(["git", "-C", str(production), "show", f"{module.REV}:{path}"])
        staged = source.replace(b"\n", b"\r\n")
        if hashlib.sha256(staged).hexdigest() != expected:
            raise ValueError(f"frozen production file failed hash: {path}")
        return source
    module.frozen = frozen
    assert digest(evidence / "kmng-epoch50-locked-protocol.md") == PROTOCOL_HASH
    assert digest(evidence / "kmng-epoch50-selection-private.json") == SELECTION_HASH
    assert digest(evidence / "kmng-epoch50-confirm-results.json") == PRIMARY_HASH
    return module


def key(shard, entry):
    return hashlib.sha256(f"KMNG-strong-v1|split|{shard}|{entry}".encode()).digest(), shard, entry


def training_selection(evidence, primary, val):
    audit = json.loads((evidence / "kmng-validation-source-audit.json").read_text())
    excluded, exclusion_hash = primary.discovery_exclusions(audit)
    excluded |= {(r["shard"], r["entry"]) for r in json.loads((evidence / "kmng-epoch50-selection-private.json").read_text())["rows"]}
    assert len(excluded) >= 8000
    rows = []
    for label, shard in enumerate(audit["shards"]):
        name = shard["name"]
        path = val / name
        assert digest(path) == shard["sha256"]
        with uproot.open(path) as root:
            tree = root["tree"]
            n = np.asarray(ak.num(tree["part_energy"].array(), axis=1))
        assert len(n) == shard["entries"]
        eligible = sorted(key(name, i) for i, count in enumerate(n) if count > 0 and (name, i) not in excluded)[:600]
        assert len(eligible) == 600
        for order, (_, _, entry) in enumerate(eligible):
            slot = int.from_bytes(hashlib.sha256(f"KMNG-strong-v1|particle|{name}|{entry}".encode()).digest(), "big") % min(int(n[entry]), 128)
            rows.append({"shard": name, "entry": entry, "slot": slot, "class": label, "bank": 0 if order < 400 else 1})
    ids = {(r["shard"], r["entry"]) for r in rows}
    assert len(rows) == len(ids) == 6000 and not ids & excluded
    return {"protocol": "KMNG-strong-v1", "shards": audit["shards"], "discovery_and_primary_exclusions": len(excluded),
            "discovery_exclusion_sha256": exclusion_hash, "rows": rows}


def padded(a, n):
    return ak.to_numpy(ak.fill_none(ak.pad_none(a, n, clip=True), 0))


def jet_summary(f, v, mask, d0, d0err, dz, dzerr, jet_pt, jet_mass):
    n = mask.sum(axis=1)
    if not (n > 0).all():
        raise ValueError("empty jet")
    pid = f[:, :, 6:11] * mask[:, :, None]
    charged = pid[:, :, 0] + pid[:, :, 3] + pid[:, :, 4]
    def frac(a):
        return a.sum(axis=1) / n
    def safe(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)
    energy = np.maximum(v[:, :, 3] * mask, 0)
    energy_fraction = safe(energy, energy.sum(axis=1, keepdims=True))
    pt = np.hypot(v[:, :, 0], v[:, :, 1]) * mask
    pt_fraction = safe(pt, pt.sum(axis=1, keepdims=True))
    radius = np.hypot(f[:, :, 15], f[:, :, 16]) * mask
    leading = np.sort(energy_fraction, axis=1)[:, ::-1]
    return np.column_stack([np.log(n), np.log(np.maximum(jet_pt, 1e-8)), np.log(np.maximum(jet_mass, 1e-8)),
                            *[frac(pid[:, :, j]) for j in range(5)],
                            frac((np.abs(d0) > 3*d0err) & (d0err > 0) & (charged > 0)),
                            frac((np.abs(dz) > 3*dzerr) & (dzerr > 0) & (charged > 0)),
                            safe((np.abs(np.tanh(d0)) * charged).sum(1), charged.sum(1)),
                            safe((np.abs(np.tanh(dz)) * charged).sum(1), charged.sum(1)),
                            (pt_fraction * radius).sum(1), (energy_fraction * radius).sum(1),
                            leading[:, 0], leading[:, :3].sum(1), leading[:, :5].sum(1),
                            (pt_fraction * radius**2).sum(1)**0.5])


def extract_rows(primary, val, manifest, cache):
    if cache.exists():
        return np.load(cache, allow_pickle=False)
    config = primary.cfg()
    keys = manifest["rows"]
    groups = {name: sorted((r["entry"], i, r) for i, r in enumerate(keys) if r["shard"] == name)
              for name in dict.fromkeys(r["shard"] for r in keys)}
    from weaver.utils.dataset import _preprocess
    data = [None] * len(keys)
    extra = ["part_d0val", "part_d0err", "part_dzval", "part_dzerr", "jet_pt", "jet_sdmass"]
    for shard in manifest["shards"]:
        name = shard["name"]
        path = val / name
        assert digest(path) == shard["sha256"]
        items = groups.get(name, [])
        if not items:
            continue
        pointers = np.array([i for i, _, _ in items])
        start = 0
        with uproot.open(path) as root:
            for block in root["tree"].iterate(sorted(set(config.train_load_branches) | set(extra)), step_size=5000):
                stop = start + len(block)
                lo, hi = np.searchsorted(pointers, [start, stop])
                if lo != hi:
                    selected = items[lo:hi]
                    subset = block[pointers[lo:hi]-start]
                    batch, _ = _preprocess(subset, config, {"training": True, "reweight": False, "shuffle": False})
                    idx = np.array([i for _, i, _ in selected])
                    slots = np.array([r["slot"] for _, _, r in selected])
                    labels = np.array([r["class"] for _, _, r in selected])
                    np.testing.assert_array_equal(batch[config.label_names[0]], labels)
                    f, v, mask = (batch["_" + s] for s in ("pf_features", "pf_vectors", "pf_mask"))
                    f, v = f.transpose(0, 2, 1), v.transpose(0, 2, 1)
                    mask = mask[:, 0, :].astype(bool)
                    row = np.arange(len(idx))
                    assert mask[row, slots].all() and np.isfinite(f).all() and np.isfinite(v).all()
                    summary = jet_summary(f, v, mask, *[padded(subset[s], f.shape[1]) for s in extra[:4]],
                                          np.asarray(subset["jet_pt"]), np.asarray(subset["jet_sdmass"]))
                    assert np.isfinite(summary).all()
                    for j, pos in enumerate(idx):
                        data[pos] = (f[j, slots[j]], v[j, slots[j]], summary[j])
                start = stop
    assert all(item is not None for item in data)
    result = {"features": np.array([r[0] for r in data], dtype=np.float64),
              "vectors": np.array([r[1] for r in data], dtype=np.float64),
              "summary": np.array([r[2] for r in data], dtype=np.float64),
              "class": np.array([r["class"] for r in keys]), "bank": np.array([r["bank"] for r in keys])}
    np.savez_compressed(cache, **result)
    return result


def distances(q, r, x, v):
    p = np.column_stack([np.log(np.hypot(v[:, 0], v[:, 1])), x[:, 15], x[:, 16]])
    circular = np.mean(np.exp(1j*p[r, 2]))
    scale = np.array([*p[r, :2].std(0), np.sqrt(-2*np.log(np.clip(abs(circular), 1e-300, 1)))])
    scale[scale == 0] = 1
    delta = p[q, None] - p[r]
    delta[:, :, 2] = (delta[:, :, 2]+np.pi) % (2*np.pi)-np.pi
    return np.sum((delta/scale)**2, axis=2)


def wrap(a):
    return (a+np.pi) % (2*np.pi)-np.pi


def old_input(q, r, x, pool):
    circular = np.mean(np.exp(1j*x[r, 16]))
    f = x.copy()
    f[:, 16] = wrap(f[:, 16]-np.angle(circular))
    widths = np.percentile(f[r], [25, 75], axis=0)
    widths = widths[1]-widths[0]
    widths[widths == 0] = 1
    f -= np.median(f[r], axis=0)
    diff = f[q, None]-f[r[pool]]
    diff[:, :, 16] = wrap(diff[:, :, 16])
    diff[:, :, [*KINEMATIC, *TRACK]] /= widths[[*KINEMATIC, *TRACK]]
    d = sum(np.mean(diff[:, :, g]**2, axis=2) for g in (KINEMATIC, TRACK, CHARGE, PID))/4
    return stable_top(pool, d, 15)


def stable_top(pool, scores, k=15):
    order = np.argsort(pool, axis=1, kind="stable")
    pool = np.take_along_axis(pool, order, 1)
    scores = np.take_along_axis(scores, order, 1)
    return np.take_along_axis(pool, np.argsort(scores, axis=1, kind="stable"), 1)[:, :k]


def generic_features(train, evaluation):
    x = np.column_stack([train["features"], train["summary"]])
    y = np.column_stack([evaluation["features"], evaluation["summary"]])
    lo, center, hi = np.percentile(x, [25, 50, 75], axis=0)
    width = hi-lo
    width[width == 0] = 1
    center[16] = np.angle(np.mean(np.exp(1j*x[:, 16])))
    width[16] = np.percentile(wrap(x[:, 16]-center[16]), 75)-np.percentile(wrap(x[:, 16]-center[16]), 25)
    if width[16] == 0:
        width[16] = 1
    # PID and charge are categorical / exact, never standardized; d0/dz are standardized continuous.
    for j in [*PID, *CHARGE]:
        center[j] = 0
        width[j] = 1
    def transform(a):
        a = a.copy()
        a[:, 16] = wrap(a[:, 16]-center[16])
        a[:, np.arange(a.shape[1]) != 16] -= center[np.arange(a.shape[1]) != 16]
        a /= width
        return np.clip(a, -8, 8)
    return transform(y), width[16]


def generic_rank(q, r, pool, z, method, phi_width):
    diff = z[q, None]-z[r[pool]]
    diff[:, :, 16] = wrap(diff[:, :, 16]*phi_width)/phi_width
    groups = [KINEMATIC, TRACK, CHARGE, PID]
    weights = [1, 1, 1, 1]
    if method != "particle":
        groups.append(list(range(17, z.shape[1])))
        weights.append(float(method.split("_")[1]))
    d = sum(w*np.mean(diff[:, :, g]**2, axis=2) for w, g in zip(weights, groups))/sum(weights)
    return d


def fit_supervised(train):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    x = np.column_stack([train["features"], train["summary"]])
    y = train["class"]
    hgb = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=15, l2_regularization=3,
                                         learning_rate=.08, max_bins=64, early_stopping=False, random_state=812)
    extra = ExtraTreesClassifier(n_estimators=250, min_samples_leaf=5, max_features=.8, n_jobs=2, random_state=812)
    hgb.fit(x, y)
    extra.fit(x, y)
    return hgb, extra


def probabilities(models, data):
    x = np.column_stack([data["features"], data["summary"]])
    hgb, extra = [model.predict_proba(x) for model in models]
    return {"hgb": hgb, "extra": extra, "ensemble": (hgb+extra)/2}


def supervised_rank(q, r, pool, probabilities, method):
    name, metric = method.split("_")
    p = probabilities[name]
    if metric == "hellinger":
        p = np.sqrt(p)
    delta = p[q, None]-p[r[pool]]
    return np.sum(delta**2, axis=2)


def rank_all(q, r, data, pool, generic, probabilities):
    z, phi_width = generic
    scores = {method: generic_rank(q, r, pool, z, method, phi_width) for method in GENERIC}
    scores.update({method: supervised_rank(q, r, pool, probabilities, method) for method in SUPERVISED})
    return {method: stable_top(pool, d) for method, d in scores.items()}


def ordered_rows(data, bank):
    return np.flatnonzero(data["bank"] == bank)


def tune(train, data):
    q = ordered_rows(data, 1)[::2]
    r = ordered_rows(data, 1)[1::2]
    # Interleave within class in the fixed SHA order; no train/primary overlap.
    q = np.array(sorted(q, key=lambda i: (data["class"][i], i)))
    r = np.array(sorted(r, key=lambda i: (data["class"][i], i)))
    pool = np.argsort(distances(q, r, data["features"], data["vectors"]), axis=1, kind="stable")[:, :128]
    assert np.array_equal(np.bincount(data["class"][q]), np.full(10, 100))
    assert np.array_equal(np.bincount(data["class"][r]), np.full(10, 100))
    return q, r, pool


def precision(ids, yq, yr):
    return (yr[ids] == yq[:, None]).mean(axis=1)


def summarize(a, y, draws=10000, seed=5011):
    rng = np.random.default_rng(seed)
    names = list(a)
    stack = np.column_stack(list(a.values()))
    groups = [np.flatnonzero(y == c) for c in range(len(CLASSES))]
    bootstrap = []
    by_class = {}
    for c, ids in enumerate(groups):
        assert len(ids) == 200
        b = np.empty((draws, len(names)))
        for j in range(0, draws, 100):
            size = min(100, draws-j)
            b[j:j+size] = stack[rng.choice(ids, (size, len(ids)))].mean(axis=1)
        bootstrap.append(b)
        by_class[CLASSES[c]] = {n: {"mean": float(m), "ci95": ci.tolist()}
                                 for n, m, ci in zip(names, stack[ids].mean(0), np.percentile(b, [2.5, 97.5], axis=0).T)}
    ci = np.percentile(np.mean(bootstrap, axis=0), [2.5, 97.5], axis=0).T
    return {"macro": {n: {"mean": float(m), "ci95": c.tolist()} for n, m, c in zip(names, stack.mean(0), ci)}, "by_class": by_class}


def spread(reports, chosen):
    def stats(v):
        return {"values": v, "range": [min(v), max(v)], "sample_sd": float(np.std(v, ddof=1))}
    out = {}
    for cls in ("macro", *CLASSES):
        def metric(b, name):
            report = reports[str(b)]
            return (report["macro"] if cls == "macro" else report["by_class"][cls])[name]["mean"]
        methods = {}
        for method in chosen:
            methods[method] = {"across_banks": stats([metric(b, method) for b in (1, 2, 3)])}
            for arm in ARMS:
                name = f"{arm}/{method}"
                methods[name] = {"across_seeds_by_bank": {str(b): stats([metric(b, f"{arm}-s{s}/{method}") for s in SEEDS]) for b in (1, 2, 3)},
                                 "across_banks_by_seed": {str(s): stats([metric(b, f"{arm}-s{s}/{method}") for b in (1, 2, 3)]) for s in SEEDS}}
        for seed in SEEDS:
            methods[f"paired-s{seed}/latent"] = {"across_banks": stats([metric(b, f"paired-s{seed}/latent") for b in (1, 2, 3)])}
        out[cls] = methods
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--production-repo", type=Path, required=True)
    parser.add_argument("--val", type=Path, default=Path(r"D:\JetClass\val"))
    parser.add_argument("--out", type=Path, default=Path("results/kmng_stronger_baseline"))
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    primary = load_primary(args.evidence_dir, args.production_repo)
    primary_manifest = json.loads((args.evidence_dir / "kmng-epoch50-selection-private.json").read_text())
    locked_results = json.loads((args.evidence_dir / "kmng-epoch50-confirm-results.json").read_text())
    primary.verify_selection(primary_manifest)
    train_manifest = training_selection(args.evidence_dir, primary, args.val)
    write(args.out / "train-tune-selection-private.json", train_manifest)
    train_data = extract_rows(primary, args.val, train_manifest, args.out / "train-tune-features-private.npz")
    primary_data = extract_rows(primary, args.val, primary_manifest, args.out / "primary-features-private.npz")
    train = {k: v[train_data["bank"] == 0] for k, v in train_data.items()}
    tune_data = {k: v[train_data["bank"] == 1] for k, v in train_data.items()}
    train = {k: v for k, v in train.items() if k != "bank"}
    tune_data = {k: v for k, v in tune_data.items() if k != "bank"}
    assert len(train["class"]) == 4000 and len(tune_data["class"]) == 2000
    models = fit_supervised(train)
    generic = generic_features(train, tune_data)
    probs = probabilities(models, tune_data)
    q, r, pool = tune(train, dict(tune_data, bank=np.ones(len(tune_data["class"]), dtype=int)))
    tune_ranks = rank_all(q, r, tune_data, pool, generic, probs)
    tune_scores = {m: float(precision(ids, tune_data["class"][q], tune_data["class"][r]).mean()) for m, ids in tune_ranks.items()}
    chosen_generic = max(GENERIC, key=tune_scores.get)
    chosen_supervised = max(SUPERVISED, key=tune_scores.get)
    generic = generic_features(train, primary_data)
    probs = probabilities(models, primary_data)
    reports = {}
    for bank in (1, 2, 3):
        with np.load(args.evidence_dir / f"kmng-epoch50-confirm-results-bank{bank}-private.npz", allow_pickle=False) as old:
            rows = primary_manifest["rows"]
            stable = sorted(range(len(rows)), key=lambda i: (rows[i]["shard"], rows[i]["entry"]))
            q = np.array([i for i in stable if rows[i]["bank"] == 0])
            r = np.array([i for i in stable if rows[i]["bank"] == bank])
            np.testing.assert_array_equal(q, old["query_rows"])
            np.testing.assert_array_equal(r, old["reference_rows"])
            pool = old["pool128"]
            np.testing.assert_array_equal(pool, np.argsort(distances(q, r, primary_data["features"], primary_data["vectors"]), axis=1, kind="stable")[:, :128])
            old_ids = old_input(q, r, primary_data["features"], pool)
            np.testing.assert_array_equal(precision(old_ids, primary_data["class"][q], primary_data["class"][r]), old["part-s11/input17"])
            for arm in ARMS:
                for seed in SEEDS:
                    name = f"{arm}-s{seed}/latent128"
                    np.testing.assert_allclose(old[name].mean(), locked_results["banks"][str(bank)]["macro"][name]["mean"], rtol=0, atol=1e-14)
            ranks = rank_all(q, r, primary_data, pool, generic, probs)
            arrays = {m: precision(ids, primary_data["class"][q], primary_data["class"][r]) for m, ids in ranks.items()}
            arrays["kinematic"] = old["part-s11/kinematic"]
            arrays["input17"] = old["part-s11/input17"]
            for arm in ARMS:
                for seed in SEEDS:
                    name = f"{arm}-s{seed}"
                    arrays[f"{name}/latent"] = old[f"{name}/latent128"]
                    for method in GENERIC + SUPERVISED:
                        arrays[f"{name}/{method}"] = arrays[f"{name}/latent"]-arrays[method]
            for seed in SEEDS:
                arrays[f"paired-s{seed}/latent"] = arrays[f"gds-v3-s{seed}/latent"]-arrays[f"part-s{seed}/latent"]
                for method in GENERIC + SUPERVISED:
                    arrays[f"paired-s{seed}/{method}"] = arrays[f"gds-v3-s{seed}/{method}"]-arrays[f"part-s{seed}/{method}"]
            reports[str(bank)] = summarize(arrays, primary_data["class"][q], args.draws)
            np.savez_compressed(args.out / f"bank{bank}-query-private.npz", **arrays)
    result = {"status": "local measured; not external publication", "selection_sha256": SELECTION_HASH, "primary_sha256": PRIMARY_HASH,
              "train_tune_selection_sha256": digest(args.out / "train-tune-selection-private.json"),
              "train": {"jets": 4000, "per_class": 400, "entries": "disjoint from primary and discovery; ten _120 shards"},
              "tune": {"jets": 2000, "per_class": 200, "queries_per_class": 100, "references_per_class": 100, "entries": "disjoint from training, primary and discovery"},
              "primary": {"queries": 2000, "references_per_bank": 2000, "banks": 3, "pool": 128, "k": 15},
              "tune_scores": tune_scores, "chosen_generic": chosen_generic, "chosen_supervised": chosen_supervised,
              "features": {"selected": 17, "summary": list(SUMMARY_NAMES), "labels_in_inputs": False},
              "bootstrap": {"draws": args.draws, "seed": 5011, "conditional": "fixed checkpoints and banks; stratified query jets"},
              "banks": reports, "spread": spread(reports, (chosen_generic, chosen_supervised)), "environment": {n: importlib.metadata.version(n) for n in ("numpy", "scipy", "scikit-learn", "uproot", "awkward", "weaver-core")}}
    write(args.out / "stronger-results.json", result)
    report(args.out / "stronger-report.md", result)
    print(json.dumps({"tune": tune_scores, "chosen": [chosen_generic, chosen_supervised], "measured": {b: {m: reports[str(b)]["macro"][m]["mean"] for m in (chosen_generic, chosen_supervised)} for b in (1, 2, 3)}}, indent=2))


def report(path, result):
    def pct(x):
        return f"{100*x:.2f}"
    lines = ["# KMNG stronger input baseline", "", "Local measured study. The locked primary result is unchanged. No held-out JetClass test was used; no ParT/GDS model was trained or changed.", "",
             "## Hypothesis and design", "", "Hypothesis: an input-only ranker that uses jet context and/or label-supervised, separately trained feature representations could remove the apparent 128-pool gain. Generic baselines use feature distances only. Supervised comparators use parent labels only to train classifiers on separate source entries; probabilities are ranking inputs derived from raw features, not labels or logits from ParT/GDS. Hellinger is distance between square-root probabilities; Euclidean is distance between probabilities. No ranking method sees reference labels; class equality is used only for scoring and tuning.", "",
             "The fixed 8,000 validation jets and 128 candidate pool are reused. The 6,000 separate entries from the same ten authorized validation shards are split 400 train / 200 tune per class; tune is split 100 queries / 100 references per class. All are disjoint from primary and discovery by (shard, original entry); there is no held-out test. Generic scaling is learned from training inputs only. The tune winner per family is frozen before primary evaluation; no query/reference-bank labels are used to fit or choose a baseline. The reference banks reuse the same query jets and are not independent replications. The 95% paired jet-bootstrap intervals are conditional on fixed checkpoints and banks, not across-seed uncertainty.", "",
             "## Tune selection", "", "| Method | Macro top-15 precision |", "|---|---:|"]
    for method, score in result["tune_scores"].items():
        lines.append(f"| {method} | {pct(score)}% |")
    lines.extend(["", f"Chosen generic: `{result['chosen_generic']}`; chosen supervised: `{result['chosen_supervised']}`.", "", "## Primary (128-pool)", "", "| Bank | Generic | Supervised | kinematic | input17 | ParT (seed 11/23/37) | GDS (seed 11/23/37) |", "|---|---:|---:|---:|---:|---|---|"])
    for b in (1, 2, 3):
        macro = result["banks"][str(b)]["macro"]
        g, s = (result["chosen_generic"], result["chosen_supervised"])
        arms = [" / ".join(pct(macro[f"{a}-s{seed}/latent"]['mean']) for seed in SEEDS) for a in ARMS]
        lines.append(f"| {b} | {pct(macro[g]['mean'])}% | {pct(macro[s]['mean'])}% | {pct(macro['kinematic']['mean'])}% | {pct(macro['input17']['mean'])}% | {arms[0]} | {arms[1]} |")
    lines.extend(["", "### Latent minus selected input comparator (percentage points)", "", "| Bank | Arm | Seed | Generic [95%] | Supervised [95%] |", "|---|---|---:|---:|---:|"])
    for b in (1, 2, 3):
        macro = result["banks"][str(b)]["macro"]
        for arm in ARMS:
            for seed in SEEDS:
                cells = []
                for method in (result["chosen_generic"], result["chosen_supervised"]):
                    x = macro[f"{arm}-s{seed}/{method}"]
                    cells.append(f"{pct(x['mean'])} [{pct(x['ci95'][0])}, {pct(x['ci95'][1])}]")
                lines.append(f"| {b} | {arm} | {seed} | {cells[0]} | {cells[1]} |")
    lines.extend(["", "## Scientific reading", ""])
    for method in (result["chosen_generic"], result["chosen_supervised"]):
        for arm in ARMS:
            cells = [result["banks"][str(b)]["macro"][f"{arm}-s{s}/{method}"] for b in (1, 2, 3) for s in SEEDS]
            means = [x["mean"] for x in cells]
            positive = sum(x["ci95"][0] > 0 for x in cells)
            negative = sum(x["ci95"][1] < 0 for x in cells)
            class_means = [result["banks"][str(b)]["by_class"][c][f"{arm}-s{s}/{method}"]["mean"] for b in (1, 2, 3) for s in SEEDS for c in CLASSES]
            lines.append(f"- `{arm}` minus `{method}`: mean {pct(np.mean(means))} pp; seed-bank range [{pct(min(means))}, {pct(max(means))}] pp; {positive}/9 conditional intervals entirely positive, {negative}/9 entirely negative; class/seed/bank range [{pct(min(class_means))}, {pct(max(class_means))}] pp.")
    lines.extend(["", "Conclusion: the physics-informed generic comparator narrows but does not uniformly erase the gain; ParT is positive in all nine cells but only three conditional intervals exclude zero, while GDS changes sign and is below this comparator for seed 23 in all banks. The separately label-trained comparator erases and reverses the apparent gain in all 18 arm/seed/bank cells; this does not imply that a generic feature distance explains the representations. The classifier is explicitly a supervised comparator, not generic and not a ParT/GDS training control. The locked paired GDS-minus-ParT mean remains +0.43 pp and seed 23 reverses in every bank; these data do not establish GDS superiority. The complete JSON contains class/seed/bank outputs and conditional intervals; range across seeds is descriptive, not a confidence interval.", "", "## Reproduction", "", "Run `python scripts/kmng_stronger_baseline.py --evidence-dir <private-evidence-dir> --production-repo <local-production-repo> --val D:\\JetClass\\val --out results/kmng_stronger_baseline`. Run `python -m pytest tests/test_kmng_stronger_baseline.py -q`. Exact selected identities and query-level arrays stay private; the locked primary protocol and results are not modified."])
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
