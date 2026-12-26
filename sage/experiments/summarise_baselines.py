"""Tổng hợp 50 lần chạy: bảng baseline mạnh, Recall@k (9 mô hình), ablation; vẽ hình recall_k.png, ablation.png."""
from _common import *
from pathlib import Path
import pickle, glob, json, numpy as np, matplotlib.pyplot as plt
from scipy.stats import wilcoxon
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORG = "#1f5a85", "#e8712d"
W = "."; N = 50
NAMES = {"LogReg": "LR", "DecisionTree": "DT", "RandomForest": "RF", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "CatBoost": "CatBoost",
         "Stacking": "Stacking", "SoftVoting": "Soft voting"}
K = ["recall", "f2", "precision", "f1"]
out = {}
for ds in ["oulad", "uci"]:
    S = [pickle.load(open(f"{W}/results_strong/{ds}_run{r:03d}.pkl", "rb")) for r in range(N)]
    A = [pickle.load(open(f"{W}/results_abl/{ds}_run{r:03d}.pkl", "rb")) for r in range(N)]
    sage = {k: np.array([a["res"]["full"][k] for a in A]) * 100 for k in K + ["q"]}
    strong = {}
    for m in NAMES:
        v = {k: np.array([s["res"][m][k] for s in S]) * 100 for k in K + ["q"]}
        d = sage["f2"] - v["f2"]
        p = wilcoxon(sage["f2"], v["f2"]).pvalue if np.any(d != 0) else 1.0
        strong[m] = dict(mean={k: v[k].mean() for k in v}, sd={k: v[k].std(ddof=1) for k in v}, dF2=d.mean(), p=p)
    strong["SAGE"] = dict(mean={k: sage[k].mean() for k in sage}, sd={k: sage[k].std(ddof=1) for k in sage})
    # Recall@k
    Kg = S[0]["K"]; rk = {NAMES[m]: np.mean([s["rk"][m] for s in S], 0) * 100 for m in NAMES}
    rk["SAGE"] = np.mean([a["rk"]["SAGE"] for a in A], 0) * 100
    # ablation
    abl = {}
    for v in ["full", "no_ga", "no_boot", "no_clust", "kmeans"]:
        x = {k: np.array([a["res"][v][k] for a in A]) * 100 for k in K}
        d = x["f2"] - sage["f2"]
        p = wilcoxon(x["f2"], sage["f2"]).pvalue if (v != "full" and np.any(d != 0)) else np.nan
        abl[v] = dict(mean={k: x[k].mean() for k in K}, sdF2=x["f2"].std(ddof=1), dF2=d.mean(), se=d.std(ddof=1) / np.sqrt(N), p=p)
    ks = [a["ks"] for a in A]
    out[ds] = dict(strong=strong, rk={m: v.tolist() for m, v in rk.items()}, K=Kg.tolist(), abl=abl,
                   k_grk=float(np.mean([np.mean([x["k_grk"] for x in k]) for k in ks])), k_km=float(np.mean([np.mean([x["k_km"] for x in k]) for k in ks])))
Path("figures").mkdir(exist_ok=True)
json.dump(out, open("res50.json", "w"), indent=1, default=float)

# ---- printout
for ds in out:
    print("=====", ds)
    for m, r in out[ds]["strong"].items():
        print(f"{m:12s}", " ".join(f"{r['mean'][k]:6.2f}±{r['sd'][k]:.2f}" for k in K), f"q={r['mean']['q']:.2f}",
              f"dF2={r.get('dF2', 0):+.2f} p={r.get('p', np.nan):.4f}" if m != "SAGE" else "")
    Kg = np.array(out[ds]["K"]) * 100
    for k in [20, 30, 40, 50, 60]:
        i = int(np.argmin(abs(Kg - k))); print(f"  k={k}%", " ".join(f"{m}:{v[i]:.2f}" for m, v in out[ds]["rk"].items()))
    rk = out[ds]["rk"]; best = np.max([rk[m] for m in rk if m != "SAGE"], 0); d = np.array(rk["SAGE"]) - best
    print("  SAGE best at", int((d >= -1e-9).sum()), "/", len(d), "k; min diff", d.min().round(2), "at", Kg[d.argmin()], "max diff", d.max().round(2))
    for m in ["Stacking", "Soft voting"]:
        dd = np.array(rk["SAGE"]) - np.array(rk[m]); print(f"  vs {m}: mean diff {dd.mean():+.2f}, k>=30: {dd[Kg>=29.9].mean():+.2f}, min {dd.min():+.2f} max {dd.max():+.2f}")
    for v, r in out[ds]["abl"].items():
        print(f"  abl {v:9s}", " ".join(f"{r['mean'][k]:.2f}" for k in K), f"sdF2={r['sdF2']:.2f} dF2={r['dF2']:+.2f} p={r['p']:.4f}")
    print("  K grk/km", out[ds]["k_grk"], out[ds]["k_km"])

# ---- figures
sty = {"LR": "#9bb7d4", "DT": "#b0b0b0", "RF": "#5b8db8", "XGBoost": NAVY, "LightGBM": "#7f7f7f", "CatBoost": "#3d3d3d",
       "Stacking": "#2ca02c", "Soft voting": "#8c564b", "SAGE": ORG}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.8), gridspec_kw=dict(height_ratios=[2.2, 1]), sharex="col")
for j, (ds, lab) in enumerate([("oulad", "OULAD (day 28)"), ("uci", "UCI 697 (after semester 1)")]):
    Kg = np.array(out[ds]["K"]) * 100; rk = {m: np.array(v) for m, v in out[ds]["rk"].items()}; a = axs[0, j]
    for m, y in rk.items():
        a.plot(Kg, y, color=sty[m], lw=2.2 if m == "SAGE" else 1.0, ls="--" if m in ("Stacking", "Soft voting") else "-", label=m, zorder=3 if m == "SAGE" else 2)
    a.set_title(f"({'ab'[j]}) {lab}", fontsize=9, loc="left"); a.set_ylabel("Recall (%)"); a.grid(alpha=.3)
    best = np.max([rk[m] for m in rk if m != "SAGE"], 0); d = rk["SAGE"] - best
    b = axs[1, j]; b.bar(Kg, d, width=2.0, color=[ORG if v >= 0 else NAVY for v in d]); b.axhline(0, color="k", lw=.6)
    b.set_ylabel("SAGE − best\nother (pt)"); b.set_xlabel("Students alerted, k (%)"); b.grid(axis="y", alpha=.3)
axs[0, 0].legend(frameon=False, fontsize=6.8, ncol=2)
fig.tight_layout(); fig.savefig("figures/recall_k.png", dpi=300); plt.close(fig)

V = [("no_ga", "w/o GA weighting"), ("no_boot", "w/o bootstrap"), ("no_clust", "w/o cluster components"), ("kmeans", "K-means++ instead of\nGRK-Means++")]
fig, ax = plt.subplots(figsize=(3.5, 2.9)); y = np.arange(len(V)); h = .36
for i, (ds, c, n) in enumerate([("oulad", NAVY, "OULAD"), ("uci", ORG, "UCI 697")]):
    ab = out[ds]["abl"]
    ax.barh(y + (i - .5) * h, [ab[v]["dF2"] for v, _ in V], h, xerr=[ab[v]["se"] for v, _ in V], color=c, label=n, error_kw=dict(lw=.8, capsize=2))
ax.axvline(0, color="k", lw=.6); ax.set_yticks(y, [n for _, n in V], fontsize=8); ax.invert_yaxis()
ax.set_xlabel("ΔF2 vs. full SAGE (points)"); ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="x", alpha=.3)
fig.tight_layout(); fig.savefig("figures/ablation.png", dpi=300); plt.close(fig)
