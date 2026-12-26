"""Is the genetic algorithm needed? Compares SAGE's GA weights with simpler weightings of the same six components and the same q* rule:
  GA    : SAGE (GA + bootstrap, B = 5)
  RS    : random search on the simplex with exactly the GA's evaluation budget per bootstrap sample, B = 5
  NNLS  : non-negative least squares of the label on the out-of-fold ranks, normalised to sum 1; q* chosen out of fold
  Equal : equal weights; q* chosen out of bag as in SAGE
Usage: python experiments/weighting_baselines.py <oulad_full|oulad_noscore|uci> a b   (paper: OULAD runs 0-20, UCI 697 runs 0-10)
Requires results/res_noscore/grk.pkl from capacity_analysis.py noscore for oulad_noscore.
Summary: python experiments/summarise_weighting_academic.py"""
import sys, os, pickle, time
from _common import *
from scipy.optimize import nnls
from sklearn.metrics import roc_auc_score
CFG = sys.argv[1]; OUT = Path(f"res_wt_{CFG}"); OUT.mkdir(exist_ok=True)
BUD = (0.10, 0.15, 0.20, 0.25)
SCORE_F = {"n_fail_assess", "score_rel_course", "mean_score", "min_score", "weighted_score"}


class RSWeights:
    """Tìm ngẫu nhiên: cùng số lần đánh giá F2 như GAWeights (pop + gens*pop), cùng điểm khởi đầu (đỉnh đơn hình và trọng số đều)."""
    def __init__(self, pop=40, gens=40, seed=0): self.n, self.rng = pop * (gens + 1), np.random.default_rng(seed)
    def fit(self, Rm, y, p_min):
        M = Rm.shape[1]; W = self.rng.dirichlet(np.ones(M), self.n); W[:M] = np.eye(M); W[M] = 1 / M
        F = np.array([best_q(y, Rm @ w, p_min)[1] for w in W]); self.w = W[np.argmax(F)]; return self


class EqualWeights:
    def __init__(self, **k): pass
    def fit(self, Rm, y, p_min): self.w = np.ones(Rm.shape[1]) / Rm.shape[1]; return self


def bagged(OOF, TE, splits, y, seed, Wcls, B=5):
    """Như sage(): B mẫu bootstrap, q* và việc giữ/bỏ rho chọn trên OOB; chỉ khác bộ tìm trọng số."""
    p_min = p_min_of(y); rng = np.random.default_rng(seed + 7919); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    Rm = np.column_stack([rank_oof(OOF[c], splits) for c in COMPS]); Rt = np.column_stack([rank_pct(TE[c]) for c in COMPS])
    bags = []
    for b in range(B):
        ib = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); bags.append((ib, np.setdiff1d(np.arange(len(y)), ib)))
    best = None
    for cols in (list(range(6)), list(range(5))):
        W, F2s, Ps = [], [], []
        for b, (ib, oob) in enumerate(bags):
            w = Wcls(seed=seed * 10 + b).fit(Rm[ib][:, cols], y[ib], p_min).w; W.append(w)
            f2, pr, _ = curve_q(y[oob], Rm[oob][:, cols] @ w); F2s.append(f2); Ps.append(pr)
        q, f = pick_q(np.mean(F2s, 0), np.mean(Ps, 0), p_min)
        if best is None or f > best["f"] + 1e-12: w = np.mean(W, 0); best = dict(cols=cols, w=w / w.sum(), q=q, f=f)
    w = np.zeros(len(COMPS)); w[best["cols"]] = best["w"]; return Rt @ w, best["q"], w


def nnls_w(OOF, TE, splits, y):
    Rm = np.column_stack([rank_oof(OOF[c], splits) for c in COMPS]); Rt = np.column_stack([rank_pct(TE[c]) for c in COMPS])
    w, _ = nnls(Rm, y.astype(float)); w = w / w.sum() if w.sum() > 0 else np.ones(len(COMPS)) / len(COMPS)
    q, _ = best_q(y, Rm @ w, p_min_of(y)); return Rt @ w, q, w


def one_split(tr, te, feats, cat_list, cl, seed, G):
    ytr, yte = tr.at_risk.values, te.at_risk.values
    OOF, TE, splits, info = components(tr, te, feats, cat_list, cl, seed, G)
    t0 = time.time(); s, _, q, d = sage(OOF, TE, splits, ytr, seed); out = {"GA": (s, q, d["w"], time.time() - t0)}
    t0 = time.time(); out["RS"] = (*bagged(OOF, TE, splits, ytr, seed, RSWeights), time.time() - t0)
    t0 = time.time(); out["NNLS"] = (*nnls_w(OOF, TE, splits, ytr), time.time() - t0)
    t0 = time.time(); out["Equal"] = (*bagged(OOF, TE, splits, ytr, seed, EqualWeights), time.time() - t0)
    R = {}
    for m, (sc, qq, w, sec) in out.items():
        R[m] = dict(**metrics(yte, alert_top(sc, qq)), auc=roc_auc_score(yte, sc), w=w, sec=sec,
                    **{f"p{int(b*100)}": float(yte[np.argsort(-sc, kind="stable")[:int(round(b * len(yte)))]].mean()) for b in BUD})
    return R


D = prep()
if CFG.startswith("oulad"):
    set_qmax("oulad"); tr, te, feats, cat_list, cl = get_split(D, "oulad", 28)
    if CFG == "oulad_noscore":
        feats = [f for f in feats if f not in SCORE_F]; cl = [f for f in cl if f not in SCORE_F]
        G = pickle.load(open("res_noscore/grk.pkl", "rb"))
    else:
        G = grk_oulad(D)[28]
else:
    set_qmax("uci"); U, _, feats, cat_list, cl = get_split(D, "uci", "HK1")
for r in range(int(sys.argv[2]), int(sys.argv[3])):
    f = OUT / f"run{r:03d}.pkl"
    if f.exists(): continue
    t0, seed = time.time(), 100 + r
    if CFG.startswith("oulad"): res = one_split(tr, te, feats, cat_list, cl, seed, G)
    else:
        Fs = [one_split(U.iloc[a], U.iloc[b], feats, cat_list, cl, seed, None)
              for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(U, U.at_risk)]
        res = {m: {k: (np.mean([F[m][k] for F in Fs], 0)) for k in Fs[0][m]} for m in Fs[0]}
    pickle.dump(dict(run=r, res=res), open(f, "wb"))
    print(f"{CFG} r{r} {time.time()-t0:.0f}s " + " ".join(f"{m}: F2={v['f2']:.4f} p10={v['p10']:.3f}" for m, v in res.items()), flush=True)
