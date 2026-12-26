import os, pickle
from _common import *
D = prep(); res = {}
tr, te, feats, cat_list, cl = get_split(D, "oulad", 28); g = grk_oulad(D)[28]
Ztr, Zte = prep_cluster_matrix(tr, te, cl, FEAT_SEED); ytr, yte = tr.at_risk.values, te.at_risk.values
splits = list(StratifiedKFold(5, shuffle=True, random_state=100).split(tr, ytr)); T, mm = calibrate(g, Ztr, ytr, splits)
pi = pi_of(g.labels_, ytr, g.k, mm); lte = g.predict(Zte)
F = ["active_pct_in_course", "weeks_inactive", "mean_score", "n_missed", "days_since_last_active"]
rows = []
for k in np.argsort(pi):
    b = lte == k; row = dict(pi=pi[k], share_tr=(g.labels_ == k).mean(), share_te=b.mean(), n_te=int(b.sum()), rate_te=yte[b].mean())
    for f in F: row[f] = te.loc[b, f].median() if f != "mean_score" else te.loc[b, f].mean()
    rows.append(row)
res["oulad"] = pd.DataFrame(rows)
tr0, _, feats, cat_list, cl = get_split(D, "uci", "HK1")
a_, b_ = next(StratifiedKFold(5, shuffle=True, random_state=100).split(tr0, tr0.at_risk))
tr, te = tr0.iloc[a_], tr0.iloc[b_]; Ztr, Zte = prep_cluster_matrix(tr, te, cl, 100); ytr, yte = tr.at_risk.values, te.at_risk.values
g = GRKMeansPP(seed=100).fit(Ztr, ytr, final_seed=100); splits = list(StratifiedKFold(5, shuffle=True, random_state=100).split(tr, ytr)); T, mm = calibrate(g, Ztr, ytr, splits)
pi = pi_of(g.labels_, ytr, g.k, mm); lte = g.predict(Zte)
F = ["pass_ratio_1", "grade_1", "Tuition fees up to date", "Scholarship holder", "Debtor", "Age at enrollment"]
rows = []
for k in np.argsort(pi):
    b = lte == k; row = dict(pi=pi[k], share_tr=(g.labels_ == k).mean(), share_te=b.mean(), n_te=int(b.sum()), rate_te=yte[b].mean())
    for f in F: row[f] = te.loc[b, f].mean()
    rows.append(row)
res["uci"] = pd.DataFrame(rows)
pickle.dump(res, open("cluster_profile2.pkl", "wb"))
pd.set_option("display.width", 250)
for k, v in res.items(): print(k); print(v.round(3))
