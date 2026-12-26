"""Ablation SAGE (code tuần 4) + Recall@k cho hình bài báo.
Biến thể (cùng seed, cùng thành phần cơ sở):
  full      : SAGE đầy đủ
  no_ga     : bỏ GA – trọng số đều trên 6 thành phần (vẫn bootstrap/OOB để chọn q)
  no_boot   : bỏ bootstrap – GA chạy 1 lần trên toàn bộ OOF, q chọn trên OOF (B = 1)
  no_clust  : bỏ thông tin cụm – chỉ 4 mô hình cơ sở (bỏ ρ và XGB+Cluster)
  kmeans    : K-means++ thường (trọng số đặc trưng đều, K chọn theo Silhouette) thay GRK-Means++
Dùng: python ablation.py oulad a b | python ablation.py uci a b   → results_abl/{ds}_runXXX.pkl"""
import sys, os, pickle, time
from _common import *
OUT = Path("results_abl"); OUT.mkdir(exist_ok=True)
KGRID = np.round(np.arange(0.05, 0.7001, 0.025), 4)


class PlainKM(GRKMeansPP):
    """K-means++ thường: w = 1, K ∈ [3, 8] chọn theo Silhouette (không dùng nhãn)."""
    def fit(self, Z, y, prev=None, final_seed=0):
        n, d = Z.shape; self.d = d; self.w = np.ones(d)
        idx = self.rng.choice(n, min(self.sample, n), replace=False); sil_idx = self.rng.choice(len(idx), min(1500, len(idx)), replace=False)
        best = None
        for k in range(self.k_range[0], self.k_range[1] + 1):
            lab = KMeans(k, init="k-means++", n_init=2, max_iter=150, random_state=final_seed).fit(Z[idx]).labels_
            s = silhouette_score(Z[idx][sil_idx], lab[sil_idx])
            if best is None or s > best[0]: best = (s, k)
        self.k = best[1]
        km = KMeans(self.k, init="k-means++", n_init=5, random_state=final_seed).fit(Z)
        self.labels_, self.centers_w = km.labels_, km.cluster_centers_
        d2 = ((Z[:, None, :] - self.centers_w[None]) ** 2).sum(-1); self.T0 = np.median(d2.min(1)) + 1e-9
        return self


def cluster_parts(tr, te, feats, cat_list, cl, seed, g, splits):
    """ρ và XGB+Cluster với một bộ phân cụm g cho sẵn (giống phần cuối của components())."""
    tr, te = tr.copy(), te.copy(); num, cat = split_cols(tr, feats, cat_list)
    for c in cat: tr[c], te[c] = tr[c].astype(str), te[c].astype(str)
    y = tr.at_risk.values; pw = (y == 0).sum() / (y == 1).sum()
    fit = lambda m, A, yy, cols, sc: make_pipe(make_baselines(pw, seed)[m], cols, cat, sc).fit(A, yy)
    Ztr, Zte = prep_cluster_matrix(tr, te, cl, seed)
    if not hasattr(g, "labels_"): g = g.fit(Ztr, y, final_seed=seed)
    T, mm = calibrate(g, Ztr, y, splits); s_tr, s_te = g.soft(Ztr, T), g.soft(Zte, T); K = g.k
    anum = num + [f"s_{j}" for j in range(K)] + ["rho"]
    def aug(df, s, rho):
        A = df[num + cat].copy()
        for j in range(K): A[f"s_{j}"] = s[:, j]
        A["rho"] = rho; return A
    rho_oof, xc_oof = np.zeros(len(y)), np.zeros(len(y))
    for a, b in splits:
        pa = pi_of(g.labels_[a], y[a], K, mm); rho_oof[b] = s_tr[b] @ pa
        xc_oof[b] = fit("XGBoost", aug(tr.iloc[a], s_tr[a], s_tr[a] @ pa), y[a], anum, False).predict_proba(aug(tr.iloc[b], s_tr[b], s_tr[b] @ pa))[:, 1]
    pf = pi_of(g.labels_, y, K, mm)
    xc_te = fit("XGBoost", aug(tr, s_tr, s_tr @ pf), y, anum, False).predict_proba(aug(te, s_te, s_te @ pf))[:, 1]
    return dict(oof={"XGB+Cluster": xc_oof, "ClusterRisk": rho_oof}, te={"XGB+Cluster": xc_te, "ClusterRisk": s_te @ pf}, k=K)


def sage_var(OOF, TE, splits, y, seed, mode, B=5):
    """Các biến thể của công thức (2)–(3)."""
    p_min = p_min_of(y); rng = np.random.default_rng(seed + 7919); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    Rm = np.column_stack([rank_oof(OOF[c], splits) for c in COMPS]); Rt = np.column_stack([rank_pct(TE[c]) for c in COMPS])
    if mode == "no_boot":
        best = None
        for cols in (list(range(6)), list(range(5))):
            w = GAWeights(seed=seed * 10).fit(Rm[:, cols], y, p_min).w; q, f = best_q(y, Rm[:, cols] @ w, p_min)
            if best is None or f > best[2] + 1e-12: best = (cols, w, f, q)
        w = np.zeros(6); w[best[0]] = best[1]; return Rt @ w, best[3]
    bags = []
    for b in range(B):
        ib = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); bags.append((ib, np.setdiff1d(np.arange(len(y)), ib)))
    col_sets = [list(range(4))] if mode == "no_clust" else [list(range(6)), list(range(5))]
    best = None
    for cols in col_sets:
        W, F2s, Ps = [], [], []
        for b, (ib, oob) in enumerate(bags):
            w = np.ones(len(cols)) / len(cols) if mode == "no_ga" else GAWeights(seed=seed * 10 + b).fit(Rm[ib][:, cols], y[ib], p_min).w
            W.append(w); f2, pr, _ = curve_q(y[oob], Rm[oob][:, cols] @ w); F2s.append(f2); Ps.append(pr)
        q, f = pick_q(np.mean(F2s, 0), np.mean(Ps, 0), p_min)
        if best is None or f > best[2] + 1e-12: w = np.mean(W, 0); best = (cols, w / w.sum(), f, q)
    w = np.zeros(6); w[best[0]] = best[1]; return Rt @ w, best[3]


def recall_at(y, s):
    o = np.argsort(-s, kind="stable"); c = np.cumsum(y[o]) / y.sum(); n = len(y)
    return np.array([c[max(1, int(round(k * n))) - 1] for k in KGRID])


def one_split(tr, te, feats, cat_list, cl, seed, grk=None):
    ytr, yte = tr.at_risk.values, te.at_risk.values
    OOF, TE, splits, info = components(tr, te, feats, cat_list, cl, seed, grk)
    res, rk = {}, {m: recall_at(yte, TE[m]) for m in BASE}
    for mode in ("full", "no_ga", "no_boot", "no_clust"):
        if mode == "full": s, _, q, _ = sage(OOF, TE, splits, ytr, seed)
        else: s, q = sage_var(OOF, TE, splits, ytr, seed, mode)
        res[mode] = metrics(yte, alert_top(s, q))
        if mode == "full": rk["SAGE"] = recall_at(yte, s)
    cp = cluster_parts(tr, te, feats, cat_list, cl, seed, PlainKM(seed=seed), splits)
    O2, T2 = dict(OOF), dict(TE); O2.update(cp["oof"]); T2.update(cp["te"])
    s, _, q, _ = sage(O2, T2, splits, ytr, seed); res["kmeans"] = metrics(yte, alert_top(s, q))
    return res, rk, dict(k_grk=info["k"], k_km=cp["k"])


if __name__ == "__main__":
    ds, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = prep(); set_qmax(ds)
    for r in range(a, b):
        f = OUT / f"{ds}_run{r:03d}.pkl"
        if f.exists(): continue
        t0, seed = time.time(), 100 + r
        if ds == "oulad":
            tr, te, feats, cat_list, cl = get_split(D, "oulad", 28)
            res, rk, ks = one_split(tr, te, feats, cat_list, cl, seed, grk_oulad(D)[28]); R, RK, KS = res, rk, [ks]
        else:
            tr, _, feats, cat_list, cl = get_split(D, "uci", "HK1"); RS, RKS, KS = [], [], []
            for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, tr.at_risk):
                res, rk, ks = one_split(tr.iloc[a_], tr.iloc[b_], feats, cat_list, cl, seed); RS.append(res); RKS.append(rk); KS.append(ks)
            R = {m: {k: np.mean([x[m][k] for x in RS]) for k in RS[0][m]} for m in RS[0]}
            RK = {m: np.mean([x[m] for x in RKS], 0) for m in RKS[0]}
        pickle.dump(dict(run=r, seed=seed, res=R, rk=RK, K=KGRID, ks=KS), open(f, "wb"))
        print(f"{ds} r{r} {time.time()-t0:.0f}s " + " ".join(f"{m}:F2={R[m]['f2']*100:.2f}" for m in R), flush=True)
