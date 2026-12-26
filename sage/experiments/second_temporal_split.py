"""Second temporal split on OULAD at day 28 (paper: Table "Second temporal split").
Train on presentations 2013B, 2013J, 2014B; test on 2014J excluding students seen in training. Saves the test scores of every model,
SAGE's weights and alert rate, and each component's top-10% out-of-fold share, to results/res_s2_<variant>/runXXX.pkl.
Usage: python experiments/second_temporal_split.py <full|noscore> <first_run> <last_run_exclusive>   (paper: runs 0-20)
Summary: python experiments/summarise_second_split.py"""
import sys, os, pickle, time
from _common import *
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
VAR = sys.argv[1]; OUT = Path(f"res_s2_{VAR}"); OUT.mkdir(exist_ok=True)
GDIR = OUT
BUD = (0.10, 0.15, 0.20, 0.25)
SCORE_F = {"n_fail_assess", "score_rel_course", "mean_score", "min_score", "weighted_score"}
D = prep(); set_qmax("oulad"); _tr, _te, feats, cat_list, cl = get_split(D, "oulad", 28)
X = D["XO"][28]; tr = X[X.code_presentation.isin(["2013B", "2013J", "2014B"])].reset_index(drop=True)
te = X[(X.code_presentation == "2014J") & (~X.id_student.isin(tr.id_student))].reset_index(drop=True)
print("split2 sizes", len(tr), len(te), round(tr.at_risk.mean(), 4), round(te.at_risk.mean(), 4), flush=True)
if VAR.endswith("noscore"):
    feats = [f for f in feats if f not in SCORE_F]; cl = [f for f in cl if f not in SCORE_F]
if True:
    gf = GDIR / "grk.pkl"
    if gf.exists(): G = pickle.load(open(gf, "rb"))
    else:
        Ztr, _ = prep_cluster_matrix(tr, te, cl, FEAT_SEED); G = GRKMeansPP(seed=FEAT_SEED).fit(Ztr, tr.at_risk.values, final_seed=FEAT_SEED); pickle.dump(G, open(gf, "wb"))
else:
    G = grk_oulad(D)[28]
print(VAR, "features", len(feats), "cluster feats", cl, flush=True)
ytr, yte = tr.at_risk.values, te.at_risk.values
for r in range(int(sys.argv[2]), int(sys.argv[3])):
    f = OUT / f"run{r:03d}.pkl"
    if f.exists(): continue
    t0, seed = time.time(), 100 + r
    OOF, TE, splits, info = components(tr, te, feats, cat_list, cl, seed, G)
    X, Xt = np.column_stack([OOF[m] for m in BASE]), np.column_stack([TE[m] for m in BASE])
    st = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(X, ytr)
    S = {m: TE[m] for m in BASE}; S["Stacking"] = st.predict_proba(Xt)[:, 1]; S["SoftVoting"] = Xt.mean(1)
    t2, e2 = tr.copy(), te.copy(); num, cat = split_cols(t2, feats, cat_list)
    for c in cat: t2[c], e2[c] = t2[c].astype(str), e2[c].astype(str)
    pw = (ytr == 0).sum() / (ytr == 1).sum()
    cb = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, scale_pos_weight=pw, thread_count=1, random_seed=seed, verbose=0, allow_writing_files=False)
    S["CatBoost"] = make_pipe(cb, num, cat, False).fit(t2[num + cat], ytr).predict_proba(e2[num + cat])[:, 1]
    set_qmax("oulad"); s, _, q, d = sage(OOF, TE, splits, ytr, seed); S["SAGE"] = s
    S["SAGE-P"] = np.column_stack([TE[c] for c in COMPS]) @ d["w"]
    for c in ("XGB+Cluster", "ClusterRisk"): S[c] = TE[c]
    oof10 = {c: float(ytr[np.argsort(-rank_oof(OOF[c], splits), kind="stable")[:int(round(0.1 * len(ytr)))]].mean()) for c in COMPS}
    pickle.dump(dict(run=r, S={m: v.astype(np.float32) for m, v in S.items()}, y=yte.astype(np.int8), w=d["w"], q=q, oof10=oof10), open(f, "wb"))
    print(f"r{r} {time.time()-t0:.0f}s", flush=True)
