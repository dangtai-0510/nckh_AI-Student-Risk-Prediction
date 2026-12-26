"""Tổng hợp cấu hình không điểm (score-free) trên OULAD qua mọi lần chạy có trong res_<var>/.
Dùng: python summ_budget.py [noscore|strict_noscore]"""
from _common import *
import sys, glob, pickle, json
import numpy as np
from scipy.stats import wilcoxon

VAR = sys.argv[1] if len(sys.argv) > 1 else "noscore"
R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"res_{VAR}/run*.pkl"))]
print(VAR, "runs:", len(R), "seeds", 100 + R[0]["run"], "-", 100 + R[-1]["run"], "| n_test", R[0]["n"], "pos", R[0]["pos"])
BUD = (0.10, 0.15, 0.20, 0.25)
M = ["SAGE", "RandomForest", "CatBoost", "XGBoost", "Stacking", "SoftVoting", "LogReg", "DecisionTree", "SAGE-P"]
P = {m: {b: np.array([100 * r["res"][b][m] / r["res"][b]["_n"] for r in R]) for b in BUD} for m in M}
out = {"runs": len(R), "prec": {}, "wilcoxon": {}, "auc": {}, "qstar": {}}
print("\n% at risk among top-k (mean, SD ddof=1)")
print("model".ljust(13) + "".join(f"{int(b*100):>14d}%" for b in BUD))
for m in M:
    print(m.ljust(13) + "".join(f"{P[m][b].mean():9.2f} ({P[m][b].std(ddof=1):.2f})" for b in BUD))
    out["prec"][m] = {str(b): [round(P[m][b].mean(), 3), round(P[m][b].std(ddof=1), 3)] for b in BUD}
print("\nWilcoxon SAGE - other (mean diff, p two-sided)")
for m in ["RandomForest", "CatBoost", "XGBoost", "Stacking", "SoftVoting", "LogReg"]:
    row = []
    for b in BUD:
        d = P["SAGE"][b] - P[m][b]
        p = 1.0 if np.allclose(d, 0) else wilcoxon(P["SAGE"][b], P[m][b]).pvalue
        row.append((round(d.mean(), 3), float(p)))
    out["wilcoxon"][m] = {str(b): row[i] for i, b in enumerate(BUD)}
    print(m.ljust(13) + "".join(f"  {x:+.2f} (p={p:.3g})" for x, p in row))
print("\nROC-AUC mean (SD)")
for m in M:
    a = np.array([r["auc"][m] for r in R]); out["auc"][m] = [round(a.mean(), 4), round(a.std(ddof=1), 4)]
    print(f"  {m:13s} {a.mean():.4f} ({a.std(ddof=1):.4f})")
print("\nSAGE at q* (default alert rate)")
for k in ["recall", "precision", "f2", "f1", "qstar"]:
    a = np.array([float(r["qstar"][k]) for r in R]); out["qstar"][k] = [round(a.mean(), 5), round(a.std(ddof=1), 5)]
    print(f"  {k:9s} {a.mean():.4f} ({a.std(ddof=1):.4f})")
pos = R[0]["pos"]
for b in (0.10, 0.20):
    tp = np.array([r["res"][b]["SAGE"] for r in R]); n = R[0]["res"][b]["_n"]
    print(f"SAGE top {int(b*100)}%: TP {tp.mean():.1f} of {n}; recall {100*tp.mean()/pos:.2f}%; per 1000 students: "
          f"{1000*b*tp.mean()/n:.1f} at risk of {1000*b:.0f} contacted")
    out[f"recall_{int(b*100)}"] = round(100 * tp.mean() / pos, 3)
W = np.array([r["w"] for r in R]); print("\nweights mean", W.mean(0).round(3), "LR weight range", W[:, 0].min().round(2), W[:, 0].max().round(2))
json.dump(out, open(f"summ_{VAR}.json", "w"), indent=1)
