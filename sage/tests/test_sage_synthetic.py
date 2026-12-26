"""End-to-end SAGE aggregation on synthetic component scores (no data files needed)."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from models import alert_rule as ar
from models.sage import sage, COMPS


def test_sage_returns_simplex_weights_and_valid_rate():
    ar.set_qmax("oulad")
    rng = np.random.default_rng(3); n, nt = 1500, 800; y = rng.integers(0, 2, n); yt = rng.integers(0, 2, nt)
    OOF = {c: y + rng.normal(0, 0.6 + 0.2 * i, n) for i, c in enumerate(COMPS)}
    TE = {c: yt + rng.normal(0, 0.6 + 0.2 * i, nt) for i, c in enumerate(COMPS)}
    splits = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), y))
    s, s_oof, q, d = sage(OOF, TE, splits, y, seed=0, B=2)
    assert s.shape == (nt,) and s_oof.shape == (n,)
    assert np.all(d["w"] >= -1e-12) and abs(d["w"].sum() - 1) < 1e-9 and 0.10 <= q <= 0.60 + 1e-9
