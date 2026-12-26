from _common import *
import pickle, glob, numpy as np, json
from scipy.stats import wilcoxon
def load(ds): return [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"results_grp/{ds}_run*.pkl"))]
out = {}
for ds in ("oulad", "uci"):
    R = load(ds); res = {"runs": len(R)}
    for key in ("grp_sage", "grp_km"):
        per = []
        for r in R:
            S = [s[key] for s in r["splits"]]; m = {k: np.mean([x[k] for x in S]) for k in ("K", "eta2", "wmae", "corr", "brier", "auc")}
            tot = {k: sum(x[k] for x in S) for k in ("red_n", "red_pos", "green_n", "green_pos", "n", "pos")}
            m.update(red_share=tot["red_n"] / tot["n"], red_rate=tot["red_pos"] / max(tot["red_n"], 1),
                     green_share=tot["green_n"] / tot["n"], green_rate=tot["green_pos"] / max(tot["green_n"], 1),
                     redgreen_share=(tot["red_n"] + tot["green_n"]) / tot["n"])
            per.append(m)
        res[key] = {k: (float(np.mean([p[k] for p in per])), float(np.std([p[k] for p in per], ddof=1)) if len(per) > 1 else 0.0) for k in per[0]}
        res[key + "_runs"] = per
    for key in ("agr_sage", "agr_stack"):
        per = []
        for r in R:
            S = [s[key] for s in r["splits"]]; t = {k: sum(x[k] for x in S) for k in ("a_hi", "a_lo", "a_all", "n_hi", "n_lo")}
            per.append(dict(prec_hi=t["a_hi"][1] / t["a_hi"][0], prec_lo=t["a_lo"][1] / t["a_lo"][0], prec_all=t["a_all"][1] / t["a_all"][0],
                            share_hi=t["a_hi"][0] / t["a_all"][0], share_lo=t["a_lo"][0] / t["a_all"][0],
                            miss_hi=t["n_hi"][1] / max(t["n_hi"][0], 1), miss_lo=t["n_lo"][1] / max(t["n_lo"][0], 1),
                            gap=t["a_hi"][1] / t["a_hi"][0] - t["a_lo"][1] / t["a_lo"][0],
                            auc=float(np.nanmean([x["auc_alert"] for x in S]))))
        res[key] = {k: (float(np.mean([p[k] for p in per])), float(np.std([p[k] for p in per], ddof=1)) if len(per) > 1 else 0.0) for k in per[0]}
        res[key + "_runs"] = per
    tests = {}
    for k in ("eta2", "wmae", "brier", "auc", "redgreen_share"):
        d = np.array([a[k] - b[k] for a, b in zip(res["grp_sage_runs"], res["grp_km_runs"])])
        tests["grp_" + k] = float(wilcoxon(d).pvalue) if len(d) > 5 and np.any(d != 0) else None
    for k in ("gap", "auc"):
        d = np.array([a[k] - b[k] for a, b in zip(res["agr_sage_runs"], res["agr_stack_runs"])])
        tests["agr_" + k] = float(wilcoxon(d).pvalue) if len(d) > 5 and np.any(d != 0) else None
    res["tests"] = tests
    for k in list(res):
        if k.endswith("_runs"): del res[k]
    out[ds] = res
json.dump(out, open("group_compare.json", "w"), indent=1)
for ds in out:
    print("=====", ds, "runs", out[ds]["runs"])
    for key in ("grp_sage", "grp_km", "agr_sage", "agr_stack"):
        print(key, {k: f"{v[0]:.4f}±{v[1]:.4f}" for k, v in out[ds][key].items()})
    print("tests", out[ds]["tests"])
