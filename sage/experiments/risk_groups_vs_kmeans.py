"""SAGE so với 'stacking + K-means gắn thêm': (1) nhóm rủi ro, (2) tín hiệu đồng thuận.
Cùng giao thức, cùng seed (100 + r) với các phân tích khác.
Dùng: python group_compare.py {oulad|uci} a b -> results_grp/{ds}_runXXX.pkl"""
import sys, os, pickle, time
from _common import *
exec(open(EXP / "ablation_study.py", encoding="utf-8").read().split("def cluster_parts")[0].split("KGRID =")[1].split("\n", 1)[1])
from sklearn.metrics import roc_auc_score
OUT = Path("results_grp"); OUT.mkdir(exist_ok=True)
HI, LO = 0.20, 0.35


def group_stats(pi_k, lab_te, yte):
    """Nhóm cứng: π của nhóm (học trên train) so với tỷ lệ nguy cơ quan sát trên test."""
    K = len(pi_k); n = np.bincount(lab_te, minlength=K); pos = np.bincount(lab_te, weights=yte, minlength=K)
    rate = np.where(n > 0, pos / np.maximum(n, 1), np.nan); share = n / n.sum(); yb = yte.mean()
    ok = n > 0; p_x = pi_k[lab_te]
    eta2 = (n[ok] * (rate[ok] - yb) ** 2).sum() / ((yte - yb) ** 2).sum()
    red, green = pi_k >= .75, pi_k < .25
    return dict(K=K, eta2=eta2, wmae=np.nansum(share * np.abs(pi_k - np.nan_to_num(rate))), corr=np.corrcoef(pi_k[ok], rate[ok])[0, 1] if ok.sum() > 2 else np.nan,
                brier=np.mean((p_x - yte) ** 2), auc=roc_auc_score(yte, p_x),
                red_n=n[red].sum(), red_pos=pos[red].sum(), green_n=n[green].sum(), green_pos=pos[green].sum(), n=len(yte), pos=yte.sum())


def agree_stats(R, yte, yh):
    """R: thứ hạng phần trăm của các thành phần (cột), độ đồng thuận = max − min."""
    rg = R.max(1) - R.min(1); hi, lo = rg < HI, rg >= LO; a, na = yh == 1, yh == 0
    c = lambda m: np.array([m.sum(), (m & (yte == 1)).sum()], float)
    auc = roc_auc_score(yte[a], -rg[a]) if len(np.unique(yte[a])) > 1 else np.nan
    return dict(a_hi=c(a & hi), a_lo=c(a & lo), a_all=c(a), n_hi=c(na & hi), n_lo=c(na & lo), auc_alert=auc)


def one_split(tr, te, feats, cat_list, cl, seed, grk, km):
    ytr, yte = tr.at_risk.values, te.at_risk.values; p_min = p_min_of(ytr)
    OOF, TE, splits, info = components(tr, te, feats, cat_list, cl, seed, grk)
    X, Xt = np.column_stack([OOF[m] for m in BASE]), np.column_stack([TE[m] for m in BASE])
    meta = lambda: LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"); st = np.zeros(len(ytr))
    for a, b in splits: st[b] = meta().fit(X[a], ytr[a]).predict_proba(X[b])[:, 1]
    p_st = meta().fit(X, ytr).predict_proba(Xt)[:, 1]
    yh_st = alert_top(p_st, best_q(ytr, st, p_min)[0])
    s_te, _, q, d = sage(OOF, TE, splits, ytr, seed); yh_sg = alert_top(s_te, q)
    Rt = np.column_stack([rank_pct(TE[c]) for c in COMPS]); act = d["w"] > 0
    Rb = np.column_stack([rank_pct(TE[c]) for c in BASE])
    # nhóm rủi ro
    Ztr, Zte = prep_cluster_matrix(tr, te, cl, seed)
    g = grk if grk is not None else GRKMeansPP(seed=seed).fit(Ztr, ytr, final_seed=seed)
    T, mm = calibrate(g, Ztr, ytr, splits); pi_s = pi_of(g.labels_, ytr, g.k, mm)
    if not hasattr(km, "labels_"): km = km.fit(Ztr, ytr, final_seed=seed)
    pi_k = pi_of(km.labels_, ytr, km.k, 0)
    return dict(grp_sage=group_stats(pi_s, g.predict(Zte), yte), grp_km=group_stats(pi_k, km.predict(Zte), yte),
                agr_sage=agree_stats(Rt[:, act], yte, yh_sg), agr_stack=agree_stats(Rb, yte, yh_st))


if __name__ == "__main__":
    ds, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = prep(); set_qmax(ds)
    for r in range(a, b):
        f = OUT / f"{ds}_run{r:03d}.pkl"
        if f.exists(): continue
        t0, seed = time.time(), 100 + r
        if ds == "oulad":
            tr, te, feats, cat_list, cl = get_split(D, "oulad", 28)
            Ztr, _ = prep_cluster_matrix(tr, te, cl, FEAT_SEED)
            km = PlainKM(seed=FEAT_SEED).fit(Ztr, tr.at_risk.values, final_seed=FEAT_SEED)   # cố định như GRK của OULAD
            O = [one_split(tr, te, feats, cat_list, cl, seed, grk_oulad(D)[28], km)]
        else:
            tr, _, feats, cat_list, cl = get_split(D, "uci", "HK1"); O = []
            for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, tr.at_risk):
                O.append(one_split(tr.iloc[a_], tr.iloc[b_], feats, cat_list, cl, seed, None, PlainKM(seed=seed)))
        pickle.dump(dict(run=r, seed=seed, splits=O), open(f, "wb"))
        g1, g2 = O[0]["grp_sage"], O[0]["grp_km"]
        print(f"{ds} r{r} {time.time()-t0:.0f}s GRK K={g1['K']} eta2={g1['eta2']:.3f} mae={g1['wmae']:.3f} | KM K={g2['K']} eta2={g2['eta2']:.3f} mae={g2['wmae']:.3f}", flush=True)
