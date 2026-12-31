"""Focused synthetic tests; no JetClass data or checkpoints are read."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kmng import epoch50, privacy


ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_cli(tmp_path):
    cmd = [sys.executable, "-m", "kmng", "synthetic", "--out", str(tmp_path)]
    first = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    second = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    assert first.stdout == second.stdout
    result = json.loads((tmp_path / "synthetic.json").read_text())
    assert result["kind"].startswith("synthetic only")
    assert result["pool_shape"] == [20, 128] and result["nested_shape"] == [20, 32]
    assert len(result["synthetic_precision"]) == 20
    assert all(0 <= n <= 1 for n in result["synthetic_precision"])


def test_hash_and_private_scan(tmp_path):
    path = tmp_path / "data.txt"
    path.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert epoch50.verify_hash(path, expected) == expected
    with pytest.raises(ValueError, match="digest mismatch"):
        epoch50.verify_hash(path, "0" * 64)
    assert epoch50.sha_key("split", "x", 1) == epoch50.sha_key("split", "x", 1)
    assert epoch50.sha_key("split", "x", 1) != epoch50.sha_key("split", "x", 2)
    (tmp_path / "weights.pt").touch()
    (tmp_path / "selection-private.json").write_text('{"rows": []}')
    (tmp_path / "safe.json").write_text('{"values": [1, 2, 3]}')
    issues = privacy.scan(tmp_path)
    assert len(issues) == 3
    assert any("weights.pt" in i for i in issues)
    assert any("rows" in i for i in issues)


def test_rank_ties_and_pool_restrictions():
    n = 200
    x = np.zeros((n, 17))
    v = np.ones((n, 4))
    z = np.zeros((n, 128))
    q, r = np.array([0, 1]), np.arange(2, n)
    pool, small, _, ranks = epoch50.rank(q, r, x, v, {"synthetic": z})
    np.testing.assert_array_equal(pool, np.tile(np.arange(128), (2, 1)))
    np.testing.assert_array_equal(small, np.tile(np.arange(32), (2, 1)))
    for name in ("kinematic", "input17", "input32", "latent128", "latent32", "latent_all"):
        expected = np.arange(15)
        np.testing.assert_array_equal(ranks["synthetic"][name], np.tile(expected, (2, 1)))
    z[:, 0] = 0
    z[:2, 0] = 1
    z[15, 0] = 1
    _, _, _, changed = epoch50.rank(q, r, x, v, {"synthetic": z})
    assert changed["synthetic"]["latent_all"][0, 0] == 13


def test_periodic_and_scaled_input():
    np.testing.assert_allclose(epoch50.wrap(np.array([-np.pi, np.pi, 3*np.pi])), [-np.pi, -np.pi, -np.pi])
    n = 160
    x = np.zeros((n, 17))
    v = np.ones((n, 4))
    z = np.zeros((n, 128))
    x[:, 16] = np.pi - .01
    x[1, 16] = -np.pi + .01
    x[2, 16] = 0
    q, r = np.array([1]), np.arange(2, n)
    _, _, distance, _ = epoch50.rank(q, r, x, v, {"synthetic": z})
    assert distance[0, 1] < distance[0, 0]
    # The reference azimuth width is replaced by 1 if all its values are equal.
    x[:, 16] = 0
    x[1, 16] = np.pi - .01
    _, _, distance, _ = epoch50.rank(q, r, x, v, {"synthetic": z})
    np.testing.assert_allclose(distance[0], (np.pi - .01) ** 2)


def test_paired_bootstrap_stratified_and_reproducible():
    labels = np.repeat(np.arange(10), 4)
    a = labels.astype(float)
    b = a + 1
    scores = {"a": a, "b": b, "contrast": b-a}
    report = epoch50.intervals(scores, labels, 100, np.random.default_rng(5011))
    same = epoch50.intervals(scores, labels, 100, np.random.default_rng(5011))
    assert report == same
    assert report["macro"]["a"] == {"mean": 4.5, "ci95": [4.5, 4.5]}
    assert report["macro"]["contrast"] == {"mean": 1.0, "ci95": [1.0, 1.0]}
    assert report["by_class"]["Hbb"]["a"] == {"mean": 1.0, "ci95": [1.0, 1.0]}


def test_checkpoint_history_synthetic():
    from kmng.verify import verify_history
    rows = [{"epoch": i, "amp_backoffs": [], "attempted_steps": 2, "successful_updates": 2,
             "train_jets": 1024, "valid_jets": 512, "class_distribution": {"A": 512},
             "sample_order_sha256": "a"*64, "valid_sample_order_sha256": "b"*64} for i in range(1, 51)]
    assert verify_history(rows, 2, 1) == [2]*50
    rows[0]["amp_backoffs"] = [{"batch": 1, "scale_before": 128.0}]
    rows[0]["successful_updates"] = 1
    assert verify_history(rows, 2, 1)[0] == 1
    rows[0]["successful_updates"] = 2
    with pytest.raises(ValueError, match="Invalid order"):
        verify_history(rows, 2, 1)


def test_evaluation_query_arrays_are_opt_in(tmp_path, monkeypatch):
    labels = np.tile(np.arange(10), 6)
    manifest = {"rows": [{"class": int(c), "slot": 0, "bank": i//15, "shard": "fixture", "entry": i}
                         for i, c in enumerate(labels)]}
    tensors = (np.zeros((60, 17, 1)), np.zeros((60, 4, 1)))
    arms = [f"{arm}-s{seed}" for arm in ("part", "gds-v3") for seed in (11, 23, 37)]
    def rank(q, r, x, v, data):
        ids = np.tile(np.arange(15), (15, 1))
        return ids, ids, np.zeros((15, 15)), {name: {m: ids for m in epoch50.METHODS} for name in data}
    monkeypatch.setattr(epoch50, "rank", rank)
    monkeypatch.setattr(epoch50, "intervals", lambda scores, labels, draws, rng: {
        "macro": {k: {"mean": 0} for k in scores},
        "by_class": {c: {k: {"mean": 0} for k in scores} for c in epoch50.CLASSES}})
    result = tmp_path / "result.json"
    epoch50.evaluate(tensors, manifest, {a: None for a in arms}, result, smoke=False)
    assert list(tmp_path.glob("*.npz")) == []
    assert "example" not in json.loads(result.read_text())
    epoch50.evaluate(tensors, manifest, {a: None for a in arms}, result, smoke=False, query_arrays=True)
    assert len(list(tmp_path.glob("*.npz"))) == 3


def test_public_aggregate_privacy():
    package = ROOT / "kmng"
    assert privacy.scan(package) == []
    agg = json.loads((package / "figures" / "aggregate.json").read_text())
    assert "example" not in agg
    assert set(agg["banks"]) == {"1", "2", "3"}
    assert len(agg["seed_bank_spread"]["macro"]["latent128"]["across_seeds_by_bank"]["1"]["values"]) == 3
    manifest = json.loads((package / "manifests" / "selection.json").read_text())
    assert manifest["distinct_source_keys"] == 8000 and manifest["intersection"] == 0
    assert len(manifest["shards"]) == 10
