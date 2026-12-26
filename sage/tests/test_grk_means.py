"""GRK-Means++ on synthetic data with three risk levels."""
import numpy as np
from models.grk_means import GRKMeansPP, pi_of


def test_grk_finds_valid_clustering():
    rng = np.random.default_rng(2)
    centres = np.array([[-2, -2, 0], [0, 2, 0], [2, -1, 0]]); risk = [0.1, 0.5, 0.9]
    Z = np.vstack([c + rng.normal(0, 0.5, (400, 3)) for c in centres]); y = np.concatenate([rng.random(400) < p for p in risk]).astype(int)
    g = GRKMeansPP(pop=8, gens=4, sample=900, seed=0).fit(Z, y)
    assert 3 <= g.k <= 8 and len(g.labels_) == len(y) and g.w.shape == (3,)


def test_cluster_risk_is_shrunk_towards_the_mean():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0]); lab = np.array([0, 0, 1, 1, 1, 1, 1, 1])
    raw = np.array([1.0, 0.0]); p = pi_of(lab, y, 2, m=4)
    assert np.all(np.abs(p - y.mean()) < np.abs(raw - y.mean()))
