"""Ngân sách nhỏ trên OULAD (ngày 28, 2013 -> 2014): % thật sự nguy cơ trong top-b% cho mọi mô hình.
Biến thể: full (như bài) | noscore (bỏ mọi đặc trưng tính từ điểm bài kiểm tra – kiểm tra giả định ngày công bố điểm).
SAGE-P = cùng trọng số w của SAGE nhưng gộp theo xác suất thay vì thứ hạng.
Dùng: python exp_budget.py <variant> a b"""
import sys, os, pickle, time
from _common import *
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
VAR = sys.argv[1]; OUT = Path(f"res_{VAR}"); OUT.mkdir(exist_ok=True)
BUD = (0.10, 0.15, 0.20, 0.25)
SCORE_F = {"n_fail_assess", "score_rel_course", "mean_score", "min_score", "weighted_score"}
D = prep(); set_qmax("oulad"); tr, te, feats, cat_list, cl = get_split(D, "oulad", 28)
if VAR.startswith("strict"):
    # Siết tập SV: bỏ rút đúng ngày 28, đăng ký sau ngày 28; test bỏ mọi SV có bất kỳ bản ghi 2013 nào; OOF chia theo SV (GroupKFold)
    from sklearn.model_selection import StratifiedGroupKFold
    info0 = pd.read_csv(DATA / "oulad" / "studentInfo.csv"); prior = set(info0[info0.code_presentation.str[:4] == "2013"].id_student)
    ok = lambda X: (X.date_unregistration != 28) & ~(X.date_registration > 28)
    tr = tr[ok(tr)].reset_index(drop=True); te = te[ok(te) & ~te.id_student.isin(prior)].reset_index(drop=True)
    class _GKF:
        def __init__(self, n, shuffle=True, random_state=0): self.k = StratifiedGroupKFold(n, shuffle=True, random_state=random_state)
        def split(self, X, y): return self.k.split(X, y, groups=X["id_student"].values)
    StratifiedKFold = _GKF; import models.sage as _ms; _ms.StratifiedKFold = _GKF
    print("strict sizes", len(tr), len(te), flush=True)
if VAR.endswith("noscore"):
    feats = [f for f in feats if f not in SCORE_F]; cl = [f for f in cl if f not in SCORE_F]
if VAR != "full":
    gf = OUT / "grk.pkl"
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
    res = {b: {m: int((alert_top(v, b) & (yte == 1)).sum()) for m, v in S.items()} | {"_n": int(round(b * len(yte)))} for b in BUD}
    auc = {m: roc_auc_score(yte, v) for m, v in S.items()}
    qstar = dict(metrics(yte, alert_top(s, q)), qstar=q)
    pickle.dump(dict(run=r, res=res, auc=auc, qstar=qstar, w=d["w"], pos=int(yte.sum()), n=len(yte)), open(f, "wb"))
    n = res[0.1]["_n"]
    print(f"r{r} {time.time()-t0:.0f}s top10%: " + " ".join(f"{m[:6]}={res[0.1][m]/n:.3f}" for m in ["RandomForest", "CatBoost", "Stacking", "SAGE", "SAGE-P", "LogReg"]) + f" | w={np.round(d['w'],2)}", flush=True)
