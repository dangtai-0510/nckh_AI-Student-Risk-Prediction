"""Độ ổn định danh sách cảnh báo khi huấn luyện lại (10 seed, cùng tập test 2014):
Jaccard của top-k% giữa mọi cặp lần chạy, % SV nằm trong top-k% ở mọi lần chạy, tương quan Spearman của toàn bộ thứ hạng."""
from _common import *
import glob, pickle, itertools, json, numpy as np
from scipy.stats import spearmanr
M = ["SAGE", "RandomForest", "CatBoost", "XGBoost", "Stacking", "SoftVoting"]
out = {}
for var in ("noscore", "full"):
    R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"res_ov_{var}/run*.pkl"))]
    n = len(R[0]["y"]); print(f"\n=== {var}: {len(R)} runs, n={n}")
    out[var] = {}
    for m in M:
        row = {}
        for k in (0.10, 0.20):
            kk = int(round(k * n))
            T = [set(np.argsort(-r["S"][m], kind="stable")[:kk]) for r in R]
            J = [len(a & b) / len(a | b) for a, b in itertools.combinations(T, 2)]
            core = set.intersection(*T)
            row[f"jac{int(k*100)}"] = float(np.mean(J)); row[f"jacmin{int(k*100)}"] = float(np.min(J))
            row[f"always{int(k*100)}"] = 100 * len(core) / kk
        rho = [spearmanr(a["S"][m], b["S"][m]).statistic for a, b in itertools.combinations(R, 2)]
        row["spearman"] = float(np.mean(rho))
        out[var][m] = row
        print(f"{m:13s} J10 {row['jac10']:.3f} (min {row['jacmin10']:.3f})  always10 {row['always10']:.1f}%  "
              f"J20 {row['jac20']:.3f}  always20 {row['always20']:.1f}%  rho {row['spearman']:.4f}")
json.dump(out, open("overlap.json", "w"), indent=1)
