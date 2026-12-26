"""Baseline mạnh hơn: LightGBM, CatBoost, Stacking (meta-LR trên OOF của 4 baseline), Soft voting (trung bình 4 baseline).
Cùng đặc trưng, cùng chia fold, cùng quy tắc chọn q (best_q trên OOF) như week-4. SAGE lấy từ results_abl (cùng seed).
Dùng: python strong_baselines.py {oulad|uci} a b  → results_strong/{ds}_runXXX.pkl"""
import sys, os, pickle, time
from _common import *
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.base import clone
OUT = Path("results_strong"); OUT.mkdir(exist_ok=True)
KGRID = np.round(np.arange(0.05, 0.7001, 0.025), 4)

def recall_at(y, s):
    o = np.argsort(-s, kind="stable"); c = np.cumsum(y[o]) / y.sum(); n = len(y)
    return np.array([c[max(1, int(round(k * n))) - 1] for k in KGRID])



def extra_models(pw, seed):
    return {"LightGBM": LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=.8, subsample_freq=1, colsample_bytree=.8,
                                       scale_pos_weight=pw, n_jobs=1, random_state=seed, verbose=-1),
            "CatBoost": CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, scale_pos_weight=pw, thread_count=1,
                                           random_seed=seed, verbose=0, allow_writing_files=False)}


def one_split(tr, te, feats, cat_list, seed):
    tr, te = tr.copy(), te.copy(); num, cat = split_cols(tr, feats, cat_list)
    for c in cat: tr[c], te[c] = tr[c].astype(str), te[c].astype(str)
    y, yte = tr.at_risk.values, te.at_risk.values; pw = (y == 0).sum() / (y == 1).sum(); p_min = p_min_of(y)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y))
    models = {**make_baselines(pw, seed), **extra_models(pw, seed)}
    OOF, TE = {}, {}
    for m, est in models.items():
        mk = lambda: make_pipe(clone(est), num, cat, m == "LogReg")
        oof = np.zeros(len(y))
        for a, b in splits: oof[b] = mk().fit(tr.iloc[a][num + cat], y[a]).predict_proba(tr.iloc[b][num + cat])[:, 1]
        OOF[m], TE[m] = oof, mk().fit(tr[num + cat], y).predict_proba(te[num + cat])[:, 1]
    X, Xt = np.column_stack([OOF[m] for m in BASE]), np.column_stack([TE[m] for m in BASE])
    meta = lambda: LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    st_oof = np.zeros(len(y))
    for a, b in splits: st_oof[b] = meta().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    OOF["Stacking"], TE["Stacking"] = st_oof, meta().fit(X, y).predict_proba(Xt)[:, 1]
    OOF["SoftVoting"], TE["SoftVoting"] = X.mean(1), Xt.mean(1)
    res, rk = {}, {}
    for m in ["LogReg", "DecisionTree", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "Stacking", "SoftVoting"]:
        q, _ = best_q(y, OOF[m], p_min); res[m] = metrics(yte, alert_top(TE[m], q)); rk[m] = recall_at(yte, TE[m])
    return res, rk


if __name__ == "__main__":
    ds, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = prep(); set_qmax(ds)
    for r in range(a, b):
        f = OUT / f"{ds}_run{r:03d}.pkl"
        if f.exists() and "rk" in pickle.load(open(f, "rb")): continue
        t0, seed = time.time(), 100 + r
        if ds == "oulad":
            tr, te, feats, cat_list, cl = get_split(D, "oulad", 28); R, RK = one_split(tr, te, feats, cat_list, seed)
        else:
            tr, _, feats, cat_list, cl = get_split(D, "uci", "HK1"); RS, RKS = [], []
            for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, tr.at_risk):
                r_, k_ = one_split(tr.iloc[a_], tr.iloc[b_], feats, cat_list, seed); RS.append(r_); RKS.append(k_)
            R = {m: {k: np.mean([x[m][k] for x in RS]) for k in RS[0][m]} for m in RS[0]}
            RK = {m: np.mean([x[m] for x in RKS], 0) for m in RKS[0]}
        pickle.dump(dict(run=r, seed=seed, res=R, rk=RK, K=KGRID), open(f, "wb"))
        print(f"{ds} r{r} {time.time()-t0:.0f}s " + " ".join(f"{m}:{R[m]['f2']*100:.2f}" for m in R), flush=True)
