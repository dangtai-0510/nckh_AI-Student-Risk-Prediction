"""SAGE: out-of-fold component scores (Equation 3) and bootstrap-averaged genetic weighting with the capacity-aware alert rate (Equation 4)."""
from data_preprocessing.config import *
from data_preprocessing.features import *
from models.baselines import *
from models.alert_rule import *
from models.grk_means import *
from models.genetic_weighting import *

def components(tr, te, feats, cat_list, cl_feats, seed, grk=None):
    """Điểm OOF (5 fold trong train) và điểm test của 6 thành phần: 4 baseline, XGB+Cluster, ρ."""
    tr, te = tr.copy(), te.copy(); num, cat = split_cols(tr, feats, cat_list)
    for c in cat: tr[c], te[c] = tr[c].astype(str), te[c].astype(str)
    y = tr.at_risk.values; pw = (y == 0).sum() / (y == 1).sum()
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y))
    fit = lambda m, A, yy, cols, sc: make_pipe(make_baselines(pw, seed)[m], cols, cat, sc).fit(A, yy)
    OOF, TE = {}, {}
    for m in BASE:
        oof = np.zeros(len(y))
        for a, b in splits: oof[b] = fit(m, tr.iloc[a][num + cat], y[a], num, m == "LogReg").predict_proba(tr.iloc[b][num + cat])[:, 1]
        OOF[m], TE[m] = oof, fit(m, tr[num + cat], y, num, m == "LogReg").predict_proba(te[num + cat])[:, 1]
    Ztr, Zte = prep_cluster_matrix(tr, te, cl_feats, seed)
    g = grk if grk is not None else GRKMeansPP(seed=seed).fit(Ztr, y, final_seed=seed)
    T, mm = calibrate(g, Ztr, y, splits); s_tr, s_te = g.soft(Ztr, T), g.soft(Zte, T); K = g.k
    anum = num + [f"s_{j}" for j in range(K)] + ["rho"]
    def aug(df, s, rho):
        A = df[num + cat].copy()
        for j in range(K): A[f"s_{j}"] = s[:, j]
        A["rho"] = rho; return A
    rho_oof, xc_oof = np.zeros(len(y)), np.zeros(len(y))
    for a, b in splits:                                   # π_k học trên 4 fold, áp vào fold còn lại → không rò rỉ nhãn
        pa = pi_of(g.labels_[a], y[a], K, mm); rho_oof[b] = s_tr[b] @ pa
        xc_oof[b] = fit("XGBoost", aug(tr.iloc[a], s_tr[a], s_tr[a] @ pa), y[a], anum, False).predict_proba(aug(tr.iloc[b], s_tr[b], s_tr[b] @ pa))[:, 1]
    pf = pi_of(g.labels_, y, K, mm)
    OOF["XGB+Cluster"], TE["XGB+Cluster"] = xc_oof, fit("XGBoost", aug(tr, s_tr, s_tr @ pf), y, anum, False).predict_proba(aug(te, s_te, s_te @ pf))[:, 1]
    OOF["ClusterRisk"], TE["ClusterRisk"] = rho_oof, s_te @ pf
    lvl = {c: ("Xanh" if pf[c] < .25 else "Vàng" if pf[c] < .5 else "Cam" if pf[c] < .75 else "Đỏ") for c in range(K)}
    info = dict(k=K, T=T, m=mm, pi=np.sort(pf), level_te=np.array([lvl[c] for c in g.predict(Zte)]))
    return OOF, TE, splits, info



def sage(OOF, TE, splits, y, seed, B=5):
    """w* = trung bình B nghiệm GA trên B mẫu bootstrap; F2/Precision đo trên phần out-of-bag → chọn tập thành phần và q*."""
    p_min = p_min_of(y); rng = np.random.default_rng(seed + 7919); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    Rm = np.column_stack([rank_oof(OOF[c], splits) for c in COMPS]); Rt = np.column_stack([rank_pct(TE[c]) for c in COMPS])
    bags = []
    for b in range(B):
        ib = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); bags.append((ib, np.setdiff1d(np.arange(len(y)), ib)))
    best = None
    for cols in (list(range(6)), list(range(5))):            # giữ ρ (6 thành phần) hay bỏ ρ (5)
        W, F2s, Ps = [], [], []
        for b, (ib, oob) in enumerate(bags):
            w = GAWeights(seed=seed * 10 + b).fit(Rm[ib][:, cols], y[ib], p_min).w; W.append(w)
            f2, pr, _ = curve_q(y[oob], Rm[oob][:, cols] @ w); F2s.append(f2); Ps.append(pr)
        q, f = pick_q(np.mean(F2s, 0), np.mean(Ps, 0), p_min)
        if best is None or f > best["oob_f2"] + 1e-12:
            w = np.mean(W, 0); best = dict(cols=cols, w=w / w.sum(), q=q, oob_f2=f)
    w = np.zeros(len(COMPS)); w[best["cols"]] = best["w"]
    return Rt @ w, Rm @ w, best["q"], dict(w=w, q=best["q"], oob_f2=best["oob_f2"], n_comp=len(best["cols"]))
