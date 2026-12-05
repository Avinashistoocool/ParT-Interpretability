import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from partinterp import analyses  # noqa: E402
from partinterp.data import FEAT, synthetic_store  # noqa: E402
from partinterp.models import ParTKinAdapter, ParTAdapter  # noqa: E402
from run_robustness import corrupt_features, knockout_mask  # noqa: E402
from run_independent_controls import KIN, MAX_DISTANCE, intervene_features, match_tracks  # noqa: E402


def test_threshold_and_matched_knockout():
    store = synthetic_store(n_jets=12, max_particles=24, seed=4)
    idx = np.arange(len(store))
    low = knockout_mask(store, idx, 24, 2, False)
    high = knockout_mask(store, idx, 24, 5, False)
    assert low.sum() >= high.sum()
    assert (low & ~store.mask).sum() == 0
    matched = knockout_mask(store, idx, 24, 3, True)
    assert not (matched & knockout_mask(store, idx, 24, 3, False)).any()
    assert (matched.sum(1) <= knockout_mask(store, idx, 24, 3, False).sum(1)).all()


def test_corruptions_touch_only_selected_features():
    store = synthetic_store(n_jets=8, max_particles=20, seed=8)
    idx = np.arange(len(store))
    feats, _, _ = ParTAdapter.inputs(store, idx, 20, "cpu")
    flags = analyses.particle_physics(store, idx, 20)
    mask = torch.as_tensor(flags["displaced"])
    for method, channels in (("zero_d0", [FEAT["part_d0"]]),
                             ("zero_d0_dz", [FEAT["part_d0"], FEAT["part_dz"]]),
                             ("prompt_mean", [FEAT["part_d0"], FEAT["part_dz"]])):
        altered = corrupt_features(feats, flags, method)
        other = [i for i in range(feats.shape[1]) if i not in channels]
        torch.testing.assert_close(altered[:, other], feats[:, other])
        torch.testing.assert_close(altered[:, channels].transpose(1, 2)[~mask],
                                   feats[:, channels].transpose(1, 2)[~mask])
        if method.startswith("zero"):
            assert (altered[:, channels].transpose(1, 2)[mask] == 0).all()


def test_kin_adapter_uses_exact_official_feature_order():
    store = synthetic_store(n_jets=3, max_particles=12)
    idx = np.arange(3)
    full, v, mk = ParTAdapter.inputs(store, idx, 12, "cpu")
    kin, vk, mkk = ParTKinAdapter.inputs(store, idx, 12, "cpu")
    torch.testing.assert_close(kin, full[:, [0, 1, 2, 3, 4, 15, 16]])
    torch.testing.assert_close(v, vk)
    torch.testing.assert_close(mk, mkk)


def test_prompt_mean_leaves_jets_without_prompt_reference_unchanged():
    store = synthetic_store(n_jets=2, max_particles=12)
    feats, _, _ = ParTAdapter.inputs(store, np.arange(2), 12, "cpu")
    flags = {"charged": np.zeros((2, 12), dtype=bool), "displaced": np.ones((2, 12), dtype=bool)}
    torch.testing.assert_close(corrupt_features(feats, flags, "prompt_mean"), feats)


def test_same_jet_matching_is_unique_and_ignores_impact_parameters():
    store = synthetic_store(n_jets=12, max_particles=24, seed=4)
    sources, diag = match_tracks(store)
    flags = analyses.particle_physics(store, np.arange(len(store)), 24)
    row, col = np.where(sources >= 0)
    assert len(row) == diag["n_matched"]
    assert len(row) > 0
    assert flags["displaced"][row, col].all()
    assert (flags["charged"][row, sources[row, col]]
            & ~flags["displaced"][row, sources[row, col]]).all()
    np.testing.assert_array_equal(store.raw["pid"][row, col],
                                  store.raw["pid"][row, sources[row, col]])
    np.testing.assert_array_equal(store.raw["charge"][row, col],
                                  store.raw["charge"][row, sources[row, col]])
    scales = np.array([diag["scales"][key] for key in
                       ("pt_log", "e_log", "logptrel", "logerel", "deltaR",
                        "deta", "dphi", "charge")])
    delta = (store.feats[row, col][:, KIN] -
             store.feats[row, sources[row, col]][:, KIN]) / scales
    assert (np.linalg.norm(delta, axis=1) < MAX_DISTANCE + 1e-6).all()
    for j in range(len(store)):
        picked = sources[j, sources[j] >= 0]
        assert len(picked) == len(set(picked))
    changed = store.subset(np.arange(len(store)))
    changed.feats[:, :, [FEAT["part_d0"], FEAT["part_dz"]]] *= -1
    np.testing.assert_array_equal(sources, match_tracks(changed)[0])


def test_no_eligible_prompt_keeps_all_interventions_unchanged():
    store = synthetic_store(n_jets=2, max_particles=12)
    store.raw["d0"] = np.where(store.raw["charge"] != 0, 10 * store.raw["d0err"], 0)
    sources, diag = match_tracks(store)
    assert diag["n_matched"] == 0
    feats, _, _ = ParTAdapter.inputs(store, np.arange(2), 12, "cpu")
    torch.testing.assert_close(intervene_features(feats, np.arange(2), 12, sources, "resample_both"),
                               feats)


def test_resampling_and_dz_only_touch_matched_targets():
    store = synthetic_store(n_jets=12, max_particles=24, seed=4)
    sources, _ = match_tracks(store)
    idx = np.arange(len(store))
    feats, _, _ = ParTAdapter.inputs(store, idx, 24, "cpu")
    row, col = np.where(sources >= 0)
    for name in ("zero_d0", "zero_dz", "zero_both", "resample_both", "swap_impact"):
        out = intervene_features(feats, idx, 24, sources, name)
        channels = {"zero_d0": [FEAT["part_d0"]], "zero_dz": [FEAT["part_dz"]],
                    "zero_both": [FEAT["part_d0"], FEAT["part_dz"]],
                    "resample_both": [FEAT["part_d0"], FEAT["part_dz"]],
                    "swap_impact": [FEAT[k] for k in ("part_d0", "part_d0err",
                                                     "part_dz", "part_dzerr")]}[name]
        untouched = torch.ones_like(feats, dtype=torch.bool)
        for ch in channels:
            untouched[row, ch, col] = False
            donor = torch.as_tensor(sources[row, col], dtype=torch.long)
            expected = (feats[row, ch, donor]
                        if name in ("resample_both", "swap_impact") else torch.zeros(len(row)))
            torch.testing.assert_close(out[row, ch, col], expected)
            if name == "swap_impact":
                torch.testing.assert_close(out[row, ch, donor], feats[row, ch, col])
                untouched[row, ch, donor] = False
        torch.testing.assert_close(out[untouched], feats[untouched])
