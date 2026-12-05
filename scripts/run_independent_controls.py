"""Independent-file, same-jet matched knockout and impact-parameter controls."""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from partinterp import CLASS_LIST, analyses  # noqa: E402
from partinterp.data import FEAT, find_file, load_jetclass  # noqa: E402
from partinterp.models import CLS_LAYERS, PARTICLE_LAYERS, Ctrl, load_part, load_part_kin  # noqa: E402
from run_robustness import corrupt_features  # noqa: E402


KIN = [FEAT[k] for k in ("part_pt_log", "part_e_log", "part_logptrel",
       "part_logerel", "part_deltaR", "part_deta", "part_dphi", "part_charge")]
KIN_NAMES = ("pt_log", "e_log", "logptrel", "logerel", "deltaR", "deta", "dphi", "charge")
MAX_DISTANCE = 2.0


def match_tracks(store, cut=3):
    """One-to-one within-jet assignment in standardized kinematics; never use d0/dz."""
    ph = analyses.particle_physics(store, np.arange(len(store)), store.mask.shape[1], sig_cut=cut)
    feat = store.feats[:, :, KIN]
    scales = feat[ph["charged"]].std(axis=0).clip(min=0.05)
    sources = np.full(store.mask.shape, -1, dtype=np.int16)
    distances, differences = [], []
    for j in range(len(store)):
        target = np.where(ph["displaced"][j])[0]
        prompt = np.where(ph["charged"][j] & ~ph["displaced"][j])[0]
        if not len(target) or not len(prompt):
            continue
        delta = (feat[j, target][:, None, :] - feat[j, prompt][None, :, :]) / scales
        cost = (delta ** 2).sum(-1)
        same_pid = (store.raw["pid"][j, target][:, None]
                    == store.raw["pid"][j, prompt][None, :])
        same_charge = (store.raw["charge"][j, target][:, None]
                       == store.raw["charge"][j, prompt][None, :])
        eligible = same_pid & same_charge & (cost < MAX_DISTANCE ** 2)
        cost = np.where(eligible, cost, MAX_DISTANCE ** 2 + 1)
        dummy = np.full((len(target), len(target)), MAX_DISTANCE ** 2)
        rows, cols = linear_sum_assignment(np.concatenate([cost, dummy], axis=1))
        take = cols < len(prompt)
        rows, cols = rows[take], cols[take]
        sources[j, target[rows]] = prompt[cols]
        distances.extend(np.sqrt((delta[rows, cols] ** 2).sum(-1)).tolist())
        differences.extend(delta[rows, cols].tolist())
    matched = sources >= 0
    diag = {"n_displaced": int(ph["displaced"].sum()), "n_matched": int(matched.sum()),
            "n_unmatched": int(ph["displaced"].sum() - matched.sum()),
            "max_standardized_distance": MAX_DISTANCE,
            "require_same_pid_and_charge": True,
            "by_class": {cls: {"n_displaced": int(ph["displaced"][sel].sum()),
                               "n_matched": int(matched[sel].sum())}
                         for cls in ("QCD", "Hbb")
                         for sel in (store.labels == CLASS_LIST.index(cls),)},
            "n_jets_without_prompt": int((ph["displaced"].any(1)
                                         & ~(ph["charged"] & ~ph["displaced"]).any(1)).sum()),
            "scales": dict(zip(KIN_NAMES, scales.astype(float).tolist()))}
    if distances:
        diag["median_standardized_distance"] = float(np.median(distances))
        diag["p90_standardized_distance"] = float(np.quantile(distances, 0.9))
        diag["mean_standardized_feature_difference"] = dict(
            zip(KIN_NAMES, np.mean(differences, axis=0).tolist()))
        diag["mean_absolute_standardized_feature_difference"] = dict(
            zip(KIN_NAMES, np.mean(np.abs(differences), axis=0).tolist()))
    return sources, diag


def intervene_features(feats, batch, P, sources, method):
    out = feats.clone()
    src = sources[batch, :P]
    rows, cols = np.where(src >= 0)
    if not len(rows):
        return out
    row = torch.as_tensor(rows, device=out.device)
    col = torch.as_tensor(cols, device=out.device)
    donor = torch.as_tensor(src[rows, cols].astype(np.int64), device=out.device)
    channels = {
        "zero_d0": (FEAT["part_d0"],),
        "zero_dz": (FEAT["part_dz"],),
        "zero_both": (FEAT["part_d0"], FEAT["part_dz"]),
        "resample_both": (FEAT["part_d0"], FEAT["part_dz"]),
        "swap_impact": tuple(FEAT[k] for k in ("part_d0", "part_d0err",
                                              "part_dz", "part_dzerr")),
    }[method]
    for channel in channels:
        out[row, channel, col] = (feats[row, channel, donor]
                                  if method in ("resample_both", "swap_impact") else 0)
        if method == "swap_impact":
            out[row, channel, donor] = feats[row, channel, col]
    return out


def measure(ad, store, sources, device, batch_size, n_boot, seed, with_corruptions):
    idx = np.arange(len(store))
    labels = store.labels
    pair = [("Hbb", "QCD")]
    rng = np.random.default_rng(seed)
    base = analyses.predict(ad, store, idx, device, batch_size)
    selected = sources >= 0
    all_displaced = analyses.particle_physics(store, idx, store.mask.shape[1])["displaced"]
    masks = {"all_displaced": all_displaced, "matched_displaced": selected,
             "matched_prompt": np.zeros_like(selected)}
    row, col = np.where(selected)
    masks["matched_prompt"][row, sources[row, col]] = True
    result = {"baseline": analyses.performance(base, labels, pair)["pairs"]["Hbb_vs_QCD"],
              "knockout": {}, "corruptions": {}}
    scores = {}
    for name, mask in masks.items():
        scores[name] = analyses.predict(ad, store, idx, device, batch_size,
            make_ctrl=lambda b, P, mk, m=mask: Ctrl(
                key_knockout=torch.as_tensor(m[b, :P], device=mk.device),
                knockout_layers=set(PARTICLE_LAYERS + CLS_LAYERS)))
        result["knockout"][name] = analyses._pair_metrics(
            base, scores[name], labels, pair, n_boot, rng)["Hbb_vs_QCD"]
    result["knockout"]["displaced_minus_prompt"] = analyses._pair_metrics(
        scores["matched_prompt"], scores["matched_displaced"], labels, pair, n_boot, rng)["Hbb_vs_QCD"]
    if with_corruptions:
        probs = analyses.predict(ad, store, idx, device, batch_size,
            feats_fn=lambda f, b, P: corrupt_features(
                f, analyses.particle_physics(store, b, P), "zero_d0_dz"))
        result["corruptions"]["zero_both_all"] = analyses._pair_metrics(
            base, probs, labels, pair, n_boot, rng)["Hbb_vs_QCD"]
        for name in ("zero_d0", "zero_dz", "zero_both", "resample_both", "swap_impact"):
            probs = analyses.predict(ad, store, idx, device, batch_size,
                feats_fn=lambda f, b, P, m=name: intervene_features(f, b, P, sources, m))
            result["corruptions"][name] = analyses._pair_metrics(
                base, probs, labels, pair, n_boot, rng)["Hbb_vs_QCD"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--kin_ckpt", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--file_index", type=int, default=1)
    parser.add_argument("--n_per_class", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_boot", type=int, default=100)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.n_per_class < 2 or args.batch_size < 1 or args.n_boot < 1 or args.file_index < 0:
        parser.error("n_per_class >= 2, batch_size >= 1, n_boot >= 1 and file_index >= 0 required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    store = load_jetclass(args.data_dir, ["QCD", "Hbb"], args.n_per_class, file_index=args.file_index)
    sources, diag = match_tracks(store)
    out = {"args": vars(args), "source": {cls: os.path.basename(find_file(args.data_dir, cls, args.file_index))
           for cls in ("QCD", "Hbb")}, "matching": diag,
           "part": measure(load_part(args.ckpt, args.device), store, sources, args.device,
                           args.batch_size, args.n_boot, args.seed, True),
           "part_kin": measure(load_part_kin(args.kin_ckpt, args.device), store, sources, args.device,
                               args.batch_size, args.n_boot, args.seed, False)}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "results.json")
    with open(path, "w") as f:
        json.dump(analyses._jsonable(out), f, indent=1)
    print(f"[done] {path}", flush=True)


if __name__ == "__main__":
    main()
