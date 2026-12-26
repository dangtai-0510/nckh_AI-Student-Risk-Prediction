"""Genetic weighting returns weights on the simplex and favours the informative component."""
import numpy as np
from models import alert_rule as ar
from models.genetic_weighting import GAWeights


def test_weights_on_simplex_and_informative_component():
    ar.set_qmax("oulad")
    rng = np.random.default_rng(1); n = 3000; y = rng.integers(0, 2, n)
    good = ar.rank_pct(y + rng.normal(0, 0.5, n)); noise = ar.rank_pct(rng.normal(size=n))
    w = GAWeights(pop=20, gens=10, seed=0).fit(np.column_stack([good, noise, noise]), y, 0.55).w
    assert np.all(w >= -1e-12) and abs(w.sum() - 1) < 1e-9 and w[0] > 0.5
