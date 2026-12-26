"""Thí nghiệm theo cỡ dữ liệu: SAGE trên OULAD (Figure 6 of the paper) (mốc ngày 28, train khóa 2013 → test khóa 2014).
Giữ nguyên tập test và đặc trưng; huấn luyện trên 25/50/75/100% tập train (lấy mẫu phân tầng theo nhãn).
Mỗi mức 3 lần (seed 100–102). Cùng điều kiện đo như timing.py: 1 luồng CPU, không tính thời gian đọc CSV.
Dùng: python scaling.py   → results_scale/oulad_f{frac}_r{r}.pkl"""
from _common import *
import sys
sys.argv = ["timing.py"]
exec(open(EXP / "runtime.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0])
from sklearn.model_selection import train_test_split
OUTS = Path("results_scale"); OUTS.mkdir(exist_ok=True)
FRACS, REPS = (0.25, 0.50, 0.75, 1.00), 3

D = prep(); set_qmax("oulad")
TR, te, feats, cat_list, cl = get_split(D, "oulad", 28)
for r in range(REPS):
    seed = 100 + r
    for frac in FRACS:
        f = OUTS / f"oulad_f{int(frac*100):03d}_r{r}.pkl"
        if f.exists(): continue
        tr = TR if frac == 1.0 else TR.iloc[train_test_split(np.arange(len(TR)), train_size=frac, stratify=TR.at_risk, random_state=seed)[0]]
        out = dict(frac=frac, run=r, seed=seed, n_train=len(tr), n_test=len(te))
        t0 = now(); out["sage_t"], out["sage_m"] = run_sage(tr, te, feats, cat_list, cl, seed); out["sage_total"] = now() - t0
        pickle.dump(out, open(f, "wb"))
        print(f"{int(frac*100)}% r{r} n={len(tr)}  SAGE {out['sage_total']:.1f}s R={out['sage_m']['recall']*100:.2f}", flush=True)
