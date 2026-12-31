import importlib.util
from pathlib import Path

import numpy as np

path = Path(__file__).resolve().parents[1] / "scripts" / "kmng_stronger_baseline.py"
spec = importlib.util.spec_from_file_location("kmng_stronger_baseline", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_stable_ties_and_pool_reordering():
    pool = np.array([[8, 3, 6, 1], [2, 7, 0, 9]])
    distances = np.array([[0, 0, 1, 0], [1, 0, 0, 0]])
    np.testing.assert_array_equal(m.stable_top(pool, distances, 3), [[1, 3, 8], [0, 7, 9]])


def test_periodic_generic_distance_and_reference_scaling():
    x = np.zeros((4, 35))
    x[:, 16] = [3.1, -3.1, 0, 0]
    train = {"features": x[:, :17], "summary": x[:, 17:]}
    z, width = m.generic_features(train, train)
    assert width > 0
    pool = np.array([[0, 1]])
    d = m.generic_rank(np.array([0]), np.array([0, 1]), pool, z, "particle", width)
    assert d[0, 0] == 0
    assert d[0, 1] < .01
    assert z.shape == (4, 35)


def test_supervised_ranking_uses_probabilities_only():
    p = np.array([[.8, .2], [.1, .9], [.8, .2]])
    pool = np.array([[0, 1]])
    d = m.supervised_rank(np.array([2]), np.array([0, 1]), pool, {"hgb": p}, "hgb_euclidean")
    np.testing.assert_allclose(d, [[0, .98]])
    assert m.stable_top(pool, d, 1)[0, 0] == 0


def test_physics_summary_masks_padding_and_tracks():
    f = np.zeros((1, 3, 17)); f[0, 0, 6] = 1; f[0, 1, 8] = 1; f[0, 2, 6] = 1
    v = np.zeros((1, 3, 4)); v[0, :, 3] = [9, 1, 1000]
    mask = np.array([[True, True, False]])
    d0 = np.array([[5., 0, 100.]]); err = np.array([[1., 0, 1.]])
    z = m.jet_summary(f, v, mask, d0, err, d0, err, np.array([10.]), np.array([2.]))
    assert z.shape == (1, len(m.SUMMARY_NAMES))
    np.testing.assert_allclose(z[0, [3, 4, 5, 8, 9, 14, 15, 16]], [.5, 0, .5, .5, .5, .9, 1, 1])


def test_precision_is_reference_label_relevance():
    np.testing.assert_array_equal(m.precision(np.array([[0, 1], [1, 0]]), np.array([1, 0]), np.array([0, 1])), [.5, .5])
