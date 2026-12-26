"""Tóm tắt kiểm tra phụ về tập thành phần (exp_comp.py)."""
from _common import *
import glob, pickle, numpy as np
from scipy.stats import wilcoxon
BUD = (0.10, 0.15, 0.20, 0.25)
M = ["SAGE", "SAGE-noLRDT", "SAGE-cat", "RandomForest", "CatBoost", "XGBoost", "LogReg"]
for cfg in ("full", "noscore"):
    R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"res_comp_{cfg}/run*.pkl"))]
    print(f"\n=== {cfg}: {len(R)} runs (seeds {[100 + r['run'] for r in R]})")
    P = {m: {b: np.array([100 * r["res"][b][m] / r["res"][b]["_n"] for r in R]) for b in BUD} for m in M}
    print("model".ljust(13) + "".join(f"{int(b*100):>13d}%" for b in BUD) + "     ROC-AUC")
    for m in M:
        a = np.array([r["auc"][m] for r in R])
        print(m.ljust(13) + "".join(f"{P[m][b].mean():8.1f} ({P[m][b].std(ddof=1):.1f})" for b in BUD) + f"   {a.mean():.4f}")
    for v in ("SAGE-noLRDT", "SAGE-cat"):
        row = []
        for b in BUD:
            d = P[v][b] - P["SAGE"][b]; p = wilcoxon(P[v][b], P["SAGE"][b]).pvalue if np.any(d != 0) else 1.0
            row.append(f"{d.mean():+.2f} (p={p:.3f})")
        print(f"  {v} - SAGE: " + "  ".join(row))
    for v in ("SAGE", "SAGE-noLRDT", "SAGE-cat"):
        q = {k: np.mean([float(r["qstar"][v][k]) for r in R]) for k in ("recall", "precision", "f2", "qstar")}
        w = np.mean([r["w"][v] for r in R], 0).round(2)
        print(f"  q* {v:12s} recall {100*q['recall']:.2f}  prec {100*q['precision']:.2f}  F2 {100*q['f2']:.2f}  q {q['qstar']:.2f}  w {w}")
    # so với RF ở top 10%
    for v in ("SAGE-noLRDT", "SAGE-cat"):
        d = P[v][0.10] - P["RandomForest"][0.10]; print(f"  {v} - RF at 10%: {d.mean():+.2f} (p={wilcoxon(P[v][0.10], P['RandomForest'][0.10]).pvalue:.3f})")
