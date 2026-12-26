"""RQ1 and RQ3 main experiments: the four base models and SAGE over 100 runs (Tables 4a, 5, 6, 14, 15) and the other milestones (Figure 3).
  python experiments/baseline_comparison.py run --ds oulad --cutoff 28 --runs 0 100    # train 2013 -> test 2014, seeds 100-199
  python experiments/baseline_comparison.py run --ds uci --cutoff HK1 --runs 0 100     # UCI 697 after semester 1, 5-fold CV
  python experiments/baseline_comparison.py summary --ds oulad --cutoff 28 --runs 0 100 # mean and SD per model and the tests of Table 5
  python experiments/baseline_comparison.py curve --runs 0 20                          # days 14/56/84 and enrolment / semester 2
Runs are stored in results/runs/<ds>_<cutoff>/runXXX.pkl."""
import argparse
from _common import *


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "summary", "curve"])
    ap.add_argument("--ds", default="uci", choices=["oulad", "uci"]); ap.add_argument("--cutoff", default="HK1")
    ap.add_argument("--runs", nargs=2, type=int, default=[0, 1]); ap.add_argument("--warn", action="store_true")
    a = ap.parse_args(); D = prep(); set_qmax(a.ds)
    cut = int(a.cutoff) if a.ds == "oulad" else a.cutoff
    if a.cmd == "run":
        run_many(D, a.ds, cut, range(*a.runs), warn=a.warn)
    elif a.cmd == "summary":
        R = run_many(D, a.ds, cut, range(*a.runs), warn=a.warn, verbose=False)
        T = R[R.model.isin(MODELS)].groupby("model", sort=False)[["recall", "f2", "precision", "f1"]].agg(["mean", "std"]) * 100
        print(T.round(2).to_string())
        F, A, y = load_detail(a.ds, cut, range(*a.runs))
        print(kiem_dinh(R, a.ds, F, A, y).round(4).to_string(index=False))
    else:
        sub = RES / "curve"; sub.mkdir(parents=True, exist_ok=True)
        for r in range(*a.runs):
            f = sub / f"run{r:03d}.pkl"
            if not f.exists(): pickle.dump(run_curve_once(D, r), open(f, "wb")); print(f"curve run {r}", flush=True)


if __name__ == "__main__":
    main()
