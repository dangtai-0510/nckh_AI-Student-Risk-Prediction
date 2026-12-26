"""Phân tích bổ sung cho bài báo: hiệu chỉnh xác suất (Brier, ECE), khả năng xếp hạng (ROC-AUC, PR-AUC) và công bằng theo nhóm.
Cùng giao thức, cùng seed với strong_baselines.py / ablation.py (seed = 100 + r).
Mỗi mô hình: q chọn trên OOF train (best_q), cảnh báo top-q% trên test.
Hiệu chỉnh: (a) xác suất gốc; (b) isotonic học trên điểm OOF của train rồi áp lên test (SAGE: điểm R(x), là thứ hạng nên chỉ có (b)).
Lần r = 0 của OULAD lưu thêm chi tiết từng sinh viên cho ví dụ minh hoạ.
Dùng: python extra_eval.py {oulad|uci} a b  -> results_extra/{ds}_runXXX.pkl"""
import sys, os, pickle, time
from _common import *
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score
OUT = Path("results_extra"); OUT.mkdir(exist_ok=True)
ALL = ["LogReg", "DecisionTree", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "Stacking", "SoftVoting", "SAGE"]


def ece(y, p, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1); e = 0.0
    for k in range(nb):
        m = b == k
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def groups_of(te, ds):
    if ds == "oulad":
        g = {"Gender: female": te.gender_M.values == 0, "Gender: male": te.gender_M.values == 1,
             "Disability: yes": te.disability_Y.values == 1, "Disability: no": te.disability_Y.values == 0,
             "IMD: most deprived 30%": te.imd_ord.values <= 2, "IMD: other 70%": te.imd_ord.values >= 3,
             "Age: 35+": te.age_ord.values >= 1, "Age: under 35": te.age_ord.values == 0}
    else:
        a = te["Age at enrollment"].values
        g = {"Gender: female": te.Gender.values == 0, "Gender: male": te.Gender.values == 1,
             "Age: 25+": a >= 25, "Age: under 25": a < 25,
             "Scholarship: yes": te["Scholarship holder"].values == 1, "Scholarship: no": te["Scholarship holder"].values == 0}
    return g


def counts(y, yh, m):
    y, yh = y[m], yh[m]
    return np.array([m.sum(), y.sum(), (yh & (y == 1)).sum(), yh.sum(), (yh & (y == 0)).sum()], float)  # n, pos, tp, alerts, fp


def one_split(tr, te, feats, cat_list, cl, seed, ds, grk=None, detail=False):
    ytr, yte = tr.at_risk.values, te.at_risk.values; p_min = p_min_of(ytr)
    OOF, TE, splits, info = components(tr, te, feats, cat_list, cl, seed, grk)
    # LightGBM, CatBoost (giống strong_baselines.py)
    t2, e2 = tr.copy(), te.copy(); num, cat = split_cols(t2, feats, cat_list)
    for c in cat: t2[c], e2[c] = t2[c].astype(str), e2[c].astype(str)
    pw = (ytr == 0).sum() / (ytr == 1).sum()
    ext = {"LightGBM": LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=.8, subsample_freq=1,
                                      colsample_bytree=.8, scale_pos_weight=pw, n_jobs=1, random_state=seed, verbose=-1),
           "CatBoost": CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, scale_pos_weight=pw, thread_count=1,
                                          random_seed=seed, verbose=0, allow_writing_files=False)}
    from sklearn.base import clone
    for m, est in ext.items():
        mk = lambda: make_pipe(clone(est), num, cat, False); oof = np.zeros(len(ytr))
        for a, b in splits: oof[b] = mk().fit(t2.iloc[a][num + cat], ytr[a]).predict_proba(t2.iloc[b][num + cat])[:, 1]
        OOF[m], TE[m] = oof, mk().fit(t2[num + cat], ytr).predict_proba(e2[num + cat])[:, 1]
    X, Xt = np.column_stack([OOF[m] for m in BASE]), np.column_stack([TE[m] for m in BASE])
    meta = lambda: LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"); st = np.zeros(len(ytr))
    for a, b in splits: st[b] = meta().fit(X[a], ytr[a]).predict_proba(X[b])[:, 1]
    mf = meta().fit(X, ytr); OOF["Stacking"], TE["Stacking"] = st, mf.predict_proba(Xt)[:, 1]
    OOF["SoftVoting"], TE["SoftVoting"] = X.mean(1), Xt.mean(1)
    s_te, s_oof, q_s, d = sage(OOF, TE, splits, ytr, seed); OOF["SAGE"], TE["SAGE"] = s_oof, s_te
    G = groups_of(te, ds); cal, fair, alerts = {}, {}, {}
    for m in ALL + ["ClusterRisk"]:
        p = TE[m]; row = dict(auc=roc_auc_score(yte, p), ap=average_precision_score(yte, p))
        if m not in ("SAGE",):
            pc = np.clip(p, 0, 1); row.update(brier_raw=np.mean((pc - yte) ** 2), ece_raw=ece(yte, pc))
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(OOF[m], ytr); pi = iso.predict(p)
        row.update(brier_iso=np.mean((pi - yte) ** 2), ece_iso=ece(yte, pi)); cal[m] = row
        if m == "ClusterRisk": continue
        q = q_s if m == "SAGE" else best_q(ytr, OOF[m], p_min)[0]; yh = alert_top(p, q).astype(bool); alerts[m] = yh
        fair[m] = {g: counts(yte, yh, msk) for g, msk in G.items()} | {"All": counts(yte, yh, np.ones(len(yte), bool))}
    out = dict(cal=cal, fair=fair, prev=yte.mean())
    if detail:
        Rt = np.column_stack([rank_pct(TE[c]) for c in COMPS])
        Ztr, Zte = prep_cluster_matrix(tr, te, cl, seed); g = grk
        T, mm = calibrate(g, Ztr, ytr, splits); lab_te = g.predict(Zte); pf = pi_of(g.labels_, ytr, g.k, mm)
        out["detail"] = dict(id=te.id_student.values, module=te.code_module.astype(str).values, y=yte, Rt=Rt, comps=COMPS,
                             w=d["w"], q=q_s, sage=s_te, alert_sage=alerts["SAGE"], stack=TE["Stacking"], alert_stack=alerts["Stacking"],
                             probs={m: TE[m] for m in COMPS}, lab=lab_te, pi=pf, size_tr=np.bincount(g.labels_, minlength=g.k),
                             meta_coef=mf.coef_.ravel(), meta_int=mf.intercept_[0],
                             feats=te[["mean_score", "n_missed", "submit_rate", "active_pct_in_course", "days_since_last_active",
                                       "weeks_inactive", "clicks_last14"]].reset_index(drop=True) if "submit_rate" in te else None)
    return out


if __name__ == "__main__":
    ds, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = prep(); set_qmax(ds)
    for r in range(a, b):
        f = OUT / f"{ds}_run{r:03d}.pkl"
        if f.exists(): continue
        t0, seed = time.time(), 100 + r
        if ds == "oulad":
            tr, te, feats, cat_list, cl = get_split(D, "oulad", 28)
            o = one_split(tr, te, feats, cat_list, cl, seed, ds, grk_oulad(D)[28], detail=(r == 0)); O = [o]
        else:
            tr, _, feats, cat_list, cl = get_split(D, "uci", "HK1"); O = []
            for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, tr.at_risk):
                O.append(one_split(tr.iloc[a_], tr.iloc[b_], feats, cat_list, cl, seed, ds))
        cal = {m: {k: np.mean([x["cal"][m][k] for x in O]) for k in O[0]["cal"][m]} for m in O[0]["cal"]}
        fair = {m: {g: sum(x["fair"][m][g] for x in O) for g in O[0]["fair"][m]} for m in O[0]["fair"]}
        res = dict(run=r, seed=seed, cal=cal, fair=fair)
        if "detail" in O[0]: res["detail"] = O[0]["detail"]
        pickle.dump(res, open(f, "wb"))
        print(f"{ds} r{r} {time.time()-t0:.0f}s " + " ".join(f"{m[:5]}:AUC={cal[m]['auc']:.4f},B={cal[m]['brier_iso']:.4f}" for m in ["XGBoost", "Stacking", "SAGE"]), flush=True)
