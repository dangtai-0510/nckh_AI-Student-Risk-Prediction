"""Top-q% alert rule and metrics."""
import numpy as np
from models import alert_rule as ar


def test_alert_top_flags_exact_share():
    s = np.arange(100, dtype=float)
    yh = ar.alert_top(s, 0.10)
    assert yh.sum() == 10 and yh[-10:].all()


def test_curve_and_pick_respect_precision_floor():
    ar.set_qmax("oulad")
    rng = np.random.default_rng(0); y = rng.integers(0, 2, 2000); s = y + rng.normal(0, 0.8, 2000)
    f2, p, r = ar.curve_q(y, s)
    assert len(f2) == len(ar.QGRID) and np.all((p >= 0) & (p <= 1)) and np.all(np.diff(r) >= -1e-12)
    q, _ = ar.best_q(y, s, p_min=0.6)
    assert 0.10 <= q <= 0.60 + 1e-9
    i = int(np.argmin(np.abs(ar.QGRID - q))); assert p[i] >= 0.6


def test_set_qmax_changes_grid():
    ar.set_qmax("uci"); assert abs(ar.QGRID[-1] - 0.50) < 1e-9
    ar.set_qmax("oulad"); assert abs(ar.QGRID[-1] - 0.60) < 1e-9


def test_p_min_rule():
    assert ar.p_min_of(np.array([0, 0, 0, 1])) == 0.5
    assert abs(ar.p_min_of(np.array([1, 1, 1, 0, 0])) - 0.70) < 1e-12   # at-risk rate 0.6 -> 0.6 + 0.10
