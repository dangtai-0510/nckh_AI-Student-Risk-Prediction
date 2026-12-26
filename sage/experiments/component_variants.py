"""Kiểm tra phụ: đổi tập thành phần của SAGE trên OULAD (ngày 28, 2013 -> 2014).
  SAGE        : LR, DT, RF, XGB, XGB+Cluster, rho (thiết kế trong bài, làm đối chứng ghép cặp)
  SAGE-noLRDT : RF, XGB, XGB+Cluster, rho (bỏ LR và DT)
  SAGE-cat    : RF, XGB, CatBoost, XGB+Cluster, rho (thay LR, DT bằng CatBoost)
Cùng fold, cùng seed, cùng GA; chỉ khác tập cột đưa vào GA.
Dùng: python exp_components.py <full|noscore> a b"""
import sys, os, pickle, time
from _common import *
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
CFG = sys.argv[1]; OUT = Path(f"res_comp_{CFG}"); OUT.mkdir(exist_ok=True)
BUD = (0.10, 0.15, 0.20, 0.25)
SCORE_F = {"n_fail_assess", "score_rel_course", "mean_score", "min_score", "weighted_score"}
VARIANTS = {"SAGE": COMPS,
            "SAGE-noLRDT": ["RandomForest", "XGBoost", "XGB+Cluster", "ClusterRisk"],
            "SAGE-cat": ["RandomForest", "XGBoost", "CatBoost", "XGB+Cluster", "ClusterRisk"]}

D = prep(); set_qmax("oulad"); tr, te, feats, cat_list, cl = get_split(D, "oulad", 28)
if CFG == "noscore":
    feats = [f for f in feats if f not in SCORE_F]; cl = [f for f in cl if f not in SCORE_F]
    G = pickle.load(open("res_noscore/grk.pkl", "rb"))
else:
    G = grk_oulad(D)[28]
ytr, yte = tr.at_risk.values, te.at_risk.values


def sage_g(OOF, TE, splits, y, seed, comps, B=5):
    """Như sage() của bài, nhưng với tập thành phần tuỳ ý (rho luôn đứng cuối)."""
    p_min = p_min_of(y); rng = np.random.default_rng(seed + 7919); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    Rm = np.column_stack([rank_oof(OOF[c], splits) for c in comps]); Rt = np.column_stack([rank_pct(TE[c]) for c in comps])
    bags = []
    for b in range(B):
        ib = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); bags.append((ib, np.setdiff1d(np.arange(len(y)), ib)))
    M = len(comps); best = None
    for cols in (list(range(M)), list(range(M - 1))):
        W, F2s, Ps = [], [], []
        for b, (ib, oob) in enumerate(bags):
            w = GAWeights(seed=seed * 10 + b).fit(Rm[ib][:, cols], y[ib], p_min).w; W.append(w)
            f2, pr, _ = curve_q(y[oob], Rm[oob][:, cols] @ w); F2s.append(f2); Ps.append(pr)
        q, f = pick_q(np.mean(F2s, 0), np.mean(Ps, 0), p_min)
        if best is None or f > best["oob_f2"] + 1e-12:
            w = np.mean(W, 0); best = dict(cols=cols, w=w / w.sum(), q=q, oob_f2=f)
    w = np.zeros(M); w[best["cols"]] = best["w"]
    return Rt @ w, best["q"], w


for r in range(int(sys.argv[2]), int(sys.argv[3])):
    f = OUT / f"run{r:03d}.pkl"
    if f.exists(): continue
    t0, seed = time.time(), 100 + r
    OOF, TE, splits, info = components(tr, te, feats, cat_list, cl, seed, G)
    t2, e2 = tr.copy(), te.copy(); num, cat = split_cols(t2, feats, cat_list)
    for c in cat: t2[c], e2[c] = t2[c].astype(str), e2[c].astype(str)
    pw = (ytr == 0).sum() / (ytr == 1).sum()
    extra = {"CatBoost": CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, scale_pos_weight=pw, thread_count=1,
                                            random_seed=seed, verbose=0, allow_writing_files=False)}
    for m, est in extra.items():
        mk = lambda: make_pipe(clone(est), num, cat, False)
        oof = np.zeros(len(ytr))
        for a, b in splits: oof[b] = mk().fit(t2.iloc[a][num + cat], ytr[a]).predict_proba(t2.iloc[b][num + cat])[:, 1]
        OOF[m], TE[m] = oof, mk().fit(t2[num + cat], ytr).predict_proba(e2[num + cat])[:, 1]
    S, Q, W = {}, {}, {}
    for v, comps in VARIANTS.items():
        S[v], Q[v], W[v] = sage_g(OOF, TE, splits, ytr, seed, comps)
    for m in ["RandomForest", "CatBoost", "XGBoost", "LogReg"]: S[m] = TE[m]
    res = {b: {m: int((alert_top(v, b) & (yte == 1)).sum()) for m, v in S.items()} | {"_n": int(round(b * len(yte)))} for b in BUD}
    auc = {m: roc_auc_score(yte, v) for m, v in S.items()}
    qstar = {v: dict(metrics(yte, alert_top(S[v], Q[v])), qstar=Q[v]) for v in VARIANTS}
    pickle.dump(dict(run=r, res=res, auc=auc, qstar=qstar, w=W, pos=int(yte.sum()), n=len(yte)), open(f, "wb"))
    n = res[0.1]["_n"]
    print(f"{CFG} r{r} {time.time()-t0:.0f}s top10%: " + " ".join(f"{m}={res[0.1][m]/n:.3f}" for m in S), flush=True)
