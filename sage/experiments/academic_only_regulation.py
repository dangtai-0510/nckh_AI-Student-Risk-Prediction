"""Like-for-like comparison with the academic-warning regulation on UCI 697 after semester 1: SAGE uses only the semester-1
academic results that the regulation uses, 5-fold cross-validation per run.
Usage: python experiments/academic_only_regulation.py a b   (paper: runs 0-20)"""
import sys, os, pickle, time
from _common import *
OUT = Path("res_academic"); OUT.mkdir(exist_ok=True)
ACAD = ["approved_1", "grade_1", "pass_ratio_1", "enrolled_1", "eval_per_unit_1", "credited_share_1", "no_eval_ratio_1"]
D = prep(); set_qmax("uci"); U, _, feats, cat_list, cl = get_split(D, "uci", "HK1")
feats_a = [f for f in feats if f in ACAD]; cl_a = [f for f in cl if f in ACAD]
print("academic features", feats_a, "cluster", cl_a, flush=True)
for r in range(int(sys.argv[1]), int(sys.argv[2])):
    f = OUT / f"run{r:03d}.pkl"
    if f.exists(): continue
    t0, seed, F = time.time(), 100 + r, []
    for fo, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(U, U.at_risk)):
        wt = warning_rule(U.iloc[b], "Sau HK1")
        res, info, _ = evaluate(U.iloc[a], U.iloc[b], feats_a, [], cl_a, seed, warn_te=wt); F.append(res.assign(fold=fo))
    F = pd.concat(F); rows = F.groupby("model", sort=False).mean(numeric_only=True).drop(columns="fold").reset_index()
    pickle.dump(dict(run=r, rows=rows, folds=F), open(f, "wb"))
    g = rows.set_index("model"); print(f"r{r} {time.time()-t0:.0f}s " + " | ".join(f"{m[:14]} R={g.loc[m,'recall']:.3f} P={g.loc[m,'precision']:.3f}" for m in g.index[-3:]), flush=True)
