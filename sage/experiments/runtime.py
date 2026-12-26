"""Runtime of SAGE by step (Table 22 of the paper).
Không tính: đọc CSV và dựng đặc trưng (prep). Tính: từ bảng đặc trưng train/test → danh sách cảnh báo.
Cùng điều kiện: 1 nhân CPU (OMP 1 luồng, n_jobs=1), cùng cách chia, cùng seed.
OULAD: mốc ngày 28, train khóa 2013 → test khóa 2014. UCI 697: mốc sau HK1, 1 lần chia 80/20 (fold 0 của 5-fold phân tầng).
Dùng: python timing.py <ds: oulad|uci> <r>   → results_time/<ds>_runXXX.pkl"""
import sys, os
from _common import *
from time import perf_counter as now
OUT = Path("results_time"); OUT.mkdir(exist_ok=True)

class Timer:
    def __init__(self): self.t = {}
    def __call__(self, name):
        T = self
        class C:
            def __enter__(s): s.t0 = now()
            def __exit__(s, *a): T.t[name] = T.t.get(name, 0) + now() - s.t0
        return C()

# ============================== SAGE (đo từng bước) ==============================
def run_sage(tr, te, feats, cat_list, cl, seed):
    T = Timer(); tr, te = tr.copy(), te.copy(); num, cat = split_cols(tr, feats, cat_list)
    for c in cat: tr[c], te[c] = tr[c].astype(str), te[c].astype(str)
    y = tr.at_risk.values; pw = (y == 0).sum() / (y == 1).sum()
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y))
    fit = lambda m, A, yy, cols, sc: make_pipe(make_baselines(pw, seed)[m], cols, cat, sc).fit(A, yy)
    OOF, FULL = {}, {}
    with T("1. 4 mô hình nền: OOF 5-fold + huấn luyện toàn bộ"):
        for m in BASE:
            oof = np.zeros(len(y))
            for a, b in splits: oof[b] = fit(m, tr.iloc[a][num + cat], y[a], num, m == "LogReg").predict_proba(tr.iloc[b][num + cat])[:, 1]
            OOF[m], FULL[m] = oof, fit(m, tr[num + cat], y, num, m == "LogReg")
    with T("2. GRK-Means++ (GA chọn K và trọng số w)"):
        Ztr, _ = prep_cluster_matrix(tr, te, cl, seed); g = GRKMeansPP(seed=seed).fit(Ztr, y, final_seed=seed)
    with T("3. Hiệu chỉnh ρ(x): chọn (T*, m*)"):
        Tm, mm = calibrate(g, Ztr, y, splits); s_tr = g.soft(Ztr, Tm); K = g.k
    anum = num + [f"s_{j}" for j in range(K)] + ["rho"]
    def aug(df, s, rho):
        A = df[num + cat].copy()
        for j in range(K): A[f"s_{j}"] = s[:, j]
        A["rho"] = rho; return A
    with T("4. XGB+Cluster và ρ: OOF 5-fold + huấn luyện toàn bộ"):
        rho_oof, xc_oof = np.zeros(len(y)), np.zeros(len(y))
        for a, b in splits:
            pa = pi_of(g.labels_[a], y[a], K, mm); rho_oof[b] = s_tr[b] @ pa
            xc_oof[b] = fit("XGBoost", aug(tr.iloc[a], s_tr[a], s_tr[a] @ pa), y[a], anum, False).predict_proba(aug(tr.iloc[b], s_tr[b], s_tr[b] @ pa))[:, 1]
        pf = pi_of(g.labels_, y, K, mm); FULL["XGB+Cluster"] = fit("XGBoost", aug(tr, s_tr, s_tr @ pf), y, anum, False)
        OOF["XGB+Cluster"], OOF["ClusterRisk"] = xc_oof, rho_oof
    with T("5. GA trên 5 bootstrap → w*, chọn M* và q*"):
        p_min = p_min_of(y); rng = np.random.default_rng(seed + 7919); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        Rm = np.column_stack([rank_oof(OOF[c], splits) for c in COMPS]); bags = []
        for b in range(5):
            ib = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); bags.append((ib, np.setdiff1d(np.arange(len(y)), ib)))
        best = None
        for cols in (list(range(6)), list(range(5))):
            W, F2s, Ps = [], [], []
            for b, (ib, oob) in enumerate(bags):
                w = GAWeights(seed=seed * 10 + b).fit(Rm[ib][:, cols], y[ib], p_min).w; W.append(w)
                f2, pr, _ = curve_q(y[oob], Rm[oob][:, cols] @ w); F2s.append(f2); Ps.append(pr)
            q, f = pick_q(np.mean(F2s, 0), np.mean(Ps, 0), p_min)
            if best is None or f > best["f"] + 1e-12: wm = np.mean(W, 0); best = dict(cols=cols, w=wm / wm.sum(), q=q, f=f)
        wstar = np.zeros(len(COMPS)); wstar[best["cols"]] = best["w"]; qstar = best["q"]
    t_pred0 = now()                                          # ---- DỰ BÁO cho sinh viên mới (tập test) ----
    TE = {m: FULL[m].predict_proba(te[num + cat])[:, 1] for m in BASE}
    _, Zte = prep_cluster_matrix(tr, te, cl, seed); s_te = g.soft(Zte, Tm)
    TE["XGB+Cluster"] = FULL["XGB+Cluster"].predict_proba(aug(te, s_te, s_te @ pf))[:, 1]; TE["ClusterRisk"] = s_te @ pf
    R = np.column_stack([rank_pct(TE[c]) for c in COMPS]) @ wstar; yh = alert_top(R, qstar)
    T.t["Dự báo (test)"] = now() - t_pred0
    return T.t, dict(**metrics(te.at_risk.values, yh), K=K, n_comp=len(best["cols"]))

if __name__ == "__main__":
    ds, r = sys.argv[1], int(sys.argv[2]); seed = 100 + r; D = prep(); set_qmax(ds)
    if ds == "oulad": tr, te, feats, cat_list, cl = get_split(D, "oulad", 28)
    else:
        U, _, feats, cat_list, cl = get_split(D, "uci", "HK1")
        i, j = next(iter(StratifiedKFold(5, shuffle=True, random_state=seed).split(U, U.at_risk))); tr, te = U.iloc[i], U.iloc[j]
    out = dict(ds=ds, run=r, n_train=len(tr), n_test=len(te), n_feat=len(feats))
    t0 = now(); out["sage_t"], out["sage_m"] = run_sage(tr, te, feats, cat_list, cl, seed); out["sage_total"] = now() - t0
    pickle.dump(out, open(OUT / f"{ds}_run{r:03d}.pkl", "wb"))
    print(ds, r, f"SAGE {out['sage_total']:.1f}s", flush=True)
