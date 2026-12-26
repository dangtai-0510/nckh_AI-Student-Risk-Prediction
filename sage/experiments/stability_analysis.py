"""Ý 1 – cải thiện độ ổn định của nhóm: GRK-S = chạy GA của GRK-Means++ M lần (seed khác), K* = K xuất hiện nhiều nhất,
w* = trung bình w của các lần có K = K*, phân cụm cuối k-means++ n_init = 20. So với GRK (bài) và K-means thường.
Mỗi seed ngoài s: ARI giữa các seed, chênh lệch rủi ro của SV, % SV giữ màu, và chất lượng nhóm trên test (η², AUC nhóm, sai số chuyển giao, % đỏ+xanh).
Dùng: python stability.py {oulad|oulad_noscore|uci}"""
import sys, os, pickle, itertools
from _common import *
exec(open(EXP / "ablation_study.py", encoding="utf-8").read().split("def cluster_parts")[0].split("KGRID =")[1].split("\n", 1)[1])
exec(open(EXP / "risk_groups_vs_kmeans.py", encoding="utf-8").read().split("def agree_stats")[0].split("HI, LO = 0.20, 0.35")[1])
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from collections import Counter
SCORE_F = {"n_fail_assess", "score_rel_course", "mean_score", "min_score", "weighted_score"}

# GRKStable (consensus GRK-Means++) is defined in models/consensus_clustering.py

col = lambda p: np.digitize(p, [.25, .5, .75])
ds = sys.argv[1]; D = prep(); set_qmax("uci" if ds == "uci" else "oulad")
if ds.startswith("oulad"):
    tr, te, feats, cat_list, cl = get_split(D, "oulad", 28)
    if ds.endswith("noscore"): cl = [c for c in cl if c not in SCORE_F]
else:
    U, _, feats, cat_list, cl = get_split(D, "uci", "HK1")
    from sklearn.model_selection import train_test_split
    a, b = train_test_split(np.arange(len(U)), test_size=0.2, stratify=U.at_risk, random_state=FEAT_SEED); tr, te = U.iloc[a], U.iloc[b]
y, yte = tr.at_risk.values, te.at_risk.values
R = {"grk": [], "grks": [], "km": []}
for s in range(100, 106):
    Ztr, Zte = prep_cluster_matrix(tr, te, cl, s); splits = list(StratifiedKFold(5, shuffle=True, random_state=s).split(Ztr, y))
    models = {"grk": GRKMeansPP(seed=s), "grks": GRKStable(seed=s), "km": PlainKM(seed=s)}
    for name, m in models.items():
        m.fit(Ztr, y, final_seed=s)
        if name == "km": p = pi_of(m.labels_, y, m.k, 0)
        else: T, mm = calibrate(m, Ztr, y, splits); p = pi_of(m.labels_, y, m.k, mm)
        lab_te = m.predict(Zte)
        R[name].append(dict(K=m.k, lab=m.labels_.copy(), risk_te=p[lab_te], gs=group_stats(p, lab_te, yte)))
    print(ds, s, {k: v[-1]["K"] for k, v in R.items()}, "GRK-S inner K", models["grks"].ks, flush=True)
out = {}
for name, L in R.items():
    pairs = list(itertools.combinations(range(len(L)), 2))
    ari = [adjusted_rand_score(L[a]["lab"], L[b]["lab"]) for a, b in pairs]
    dr = [np.mean(np.abs(L[a]["risk_te"] - L[b]["risk_te"])) * 100 for a, b in pairs]
    same = [np.mean(col(L[a]["risk_te"]) == col(L[b]["risk_te"])) * 100 for a, b in pairs]
    G = pd.DataFrame([x["gs"] for x in L]); G["redgreen"] = (G.red_n + G.green_n) / G.n * 100
    out[name] = dict(K=[x["K"] for x in L], ari=np.mean(ari), risk_diff=np.mean(dr), same_colour=np.mean(same),
                     eta2=G.eta2.mean(), auc=G.auc.mean(), wmae=G.wmae.mean() * 100, redgreen=G.redgreen.mean(), brier=G.brier.mean())
    print(name, {k: (np.round(v, 3) if not isinstance(v, list) else v) for k, v in out[name].items()}, flush=True)
pickle.dump(dict(out=out, R=R), open(f"stab2_{ds}.pkl", "wb"))
