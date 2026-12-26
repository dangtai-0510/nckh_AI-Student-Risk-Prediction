"""UCI 697 sau HK1: (a) bộ lọc tương quan chọn trên 80% dữ liệu như bài (global) và (b) chọn lại trong từng fold (in-fold).
Ghi % thật sự nguy cơ ở top 10/15/20/25% cho mọi mô hình + chỉ số SAGE tại q*. Dùng: python uci_infold_filter.py a b"""
import sys, os, pickle, time
from _common import *
from catboost import CatBoostClassifier
OUT = Path("res_uci"); OUT.mkdir(exist_ok=True); BUD = (0.10, 0.15, 0.20, 0.25)
D = prep(); set_qmax("uci"); U, _, feats_g, cat_list, cl = get_split(D, "uci", "HK1")
all_hk1 = [c for c in sum(UCI_GROUPS.values(), []) if UCI_STAGE["Sau HK1"](c)]
def one(trf, tef, feats, seed):
    ytr, yte = trf.at_risk.values, tef.at_risk.values
    OOF, TE, splits, info = components(trf, tef, feats, cat_list, cl, seed, None)
    X, Xt = np.column_stack([OOF[m] for m in BASE]), np.column_stack([TE[m] for m in BASE])
    st = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, ytr)
    S = {m: TE[m] for m in BASE}; S["Stacking"] = st.predict_proba(Xt)[:, 1]; S["SoftVoting"] = Xt.mean(1)
    t2, e2 = trf.copy(), tef.copy(); num, cat = split_cols(t2, feats, cat_list)
    for c in cat: t2[c], e2[c] = t2[c].astype(str), e2[c].astype(str)
    pw = (ytr == 0).sum() / (ytr == 1).sum()
    cb = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, scale_pos_weight=pw, thread_count=1, random_seed=seed, verbose=0, allow_writing_files=False)
    S["CatBoost"] = make_pipe(cb, num, cat, False).fit(t2[num + cat], ytr).predict_proba(e2[num + cat])[:, 1]
    set_qmax("uci"); s, _, q, d = sage(OOF, TE, splits, ytr, seed); S["SAGE"] = s
    res = {b: {m: int((alert_top(v, b) & (yte == 1)).sum()) for m, v in S.items()} | {"_n": int(round(b * len(yte)))} for b in BUD}
    return dict(res=res, qstar=dict(metrics(yte, alert_top(s, q)), qstar=q), pos=int(yte.sum()))
for r in range(int(sys.argv[1]), int(sys.argv[2])):
    f = OUT / f"run{r:03d}.pkl"
    if f.exists(): continue
    t0, seed = time.time(), 100 + r; out = {"global": [], "infold": []}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(U, U.at_risk):
        trf, tef = U.iloc[a], U.iloc[b]
        out["global"].append(one(trf, tef, feats_g, seed))
        fin = corr_filter(trf, all_hk1, trf.at_risk.values); same = set(fin) == set(feats_g)
        out["infold"].append((out["global"][-1] if same else one(trf, tef, fin, seed)) | {"n_feat": len(fin), "same": same})
    pickle.dump(out, open(f, "wb"))
    g = lambda k, m: np.mean([o["qstar"][m] for o in out[k]])
    print(f"r{r} {time.time()-t0:.0f}s SAGE recall global {g('global','recall'):.4f} infold {g('infold','recall'):.4f} | F2 {g('global','f2'):.4f} {g('infold','f2'):.4f} | same feats {[o['same'] for o in out['infold']]}", flush=True)
