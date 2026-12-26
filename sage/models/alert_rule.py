"""Capacity-aware top-q% alert rule, F2/precision curves over q, and evaluation metrics."""
from data_preprocessing.config import *

QGRID = np.arange(.10, Q_MAX + 1e-9, .005)
Q_MAX_DS = {'oulad': 0.60, 'uci': 0.50}
def set_qmax(ds):
    global QGRID; QGRID = np.arange(.10, Q_MAX_DS[ds] + 1e-9, .005)
def p_min_of(y): return max(0.50, y.mean() + 0.10)
def rank_pct(s): return rankdata(s) / len(s)
def rank_oof(oof, splits):
    r = np.zeros(len(oof))
    for _, b in splits: r[b] = rank_pct(oof[b])
    return r
def curve_q(y, s):
    """F2, Precision, Recall khi cảnh báo top-q% theo điểm s, với mọi q trong QGRID."""
    o = np.argsort(-s, kind="stable"); ctp = np.concatenate([[0], np.cumsum(y[o])])
    k = np.maximum(1, np.round(QGRID * len(y)).astype(int)); tp = ctp[k]
    prec, rec = tp / k, tp / y.sum(); f2 = np.where(tp > 0, 5 * prec * rec / (4 * prec + rec), 0)
    return f2, prec, rec
def pick_q(F2, P, p_min):
    """q* = argmax F2 với Precision ≥ P_min (F2, P có thể là trung bình nhiều đường cong)."""
    ok = P >= p_min
    if not ok.any(): return float(QGRID[int(np.argmax(P))]), float(F2.max())
    i = int(np.argmax(np.where(ok, F2 + 1e-3 * P, -9))); return float(QGRID[i]), float(F2[i])
def best_q(y, s, p_min): f2, p, _ = curve_q(y, s); return pick_q(f2, p, p_min)
def alert_top(s, q):
    yh = np.zeros(len(s), int); yh[np.argsort(-s, kind="stable")[:max(1, int(round(q * len(s))))]] = 1; return yh
def q_for_recall(y, s, target=0.80):
    """% SV phải cảnh báo (theo thứ tự điểm s) để đạt Recall = target, và Precision khi đó – thước đo 'giỏi hơn' (nhỏ = tốt)."""
    o = np.argsort(-s, kind="stable"); c = np.cumsum(y[o]); k = int(np.argmax(c >= target * y.sum())) + 1
    return k / len(y), c[k - 1] / k
def metrics(y, yh):
    return dict(recall=recall_score(y, yh), f2=fbeta_score(y, yh, beta=2), precision=precision_score(y, yh, zero_division=0),
                f1=f1_score(y, yh), q=yh.mean())
