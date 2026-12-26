"""Cách 1 (thứ tự trong danh sách), OULAD ngày 28, cấu hình CÓ điểm như bài. Mọi lựa chọn chỉ dựa trên dữ liệu train (OOF 2013):
SAGE      : bài (gộp thứ hạng, w của GA).
SAGE-P    : cùng w, gộp theo xác suất.
SAGE-Strong: tập cảnh báo của SAGE tại q*; trong tập đó xếp theo trung bình xác suất có trọng số của 3 thành phần mạnh nhất
             (mạnh = precision top-10% cao nhất trên OOF train), trọng số ∝ precision OOF đó.
SAGE-Top  : GA chọn lại w trên xác suất OOF với mục tiêu precision top-10% (thay vì F2)."""
import sys, os, pickle, time
from _common import *
OUT = Path("res_order"); OUT.mkdir(exist_ok=True); BUD = (0.10, 0.15, 0.20, 0.25)
D = prep(); set_qmax("oulad"); tr, te, feats, cat_list, cl = get_split(D, "oulad", 28); G = grk_oulad(D)[28]
ytr, yte = tr.at_risk.values, te.at_risk.values
def prec_at(y, s, b): k = int(round(b * len(y))); return y[np.argsort(-s, kind="stable")[:k]].mean()
class GATop(GAWeights):
    def fit(self, Rm, y, b):
        M = Rm.shape[1]; fit = lambda w: prec_at(y, Rm @ w, b)
        W = self.rng.dirichlet(np.ones(M), self.pop); W[:M] = np.eye(M); W[M] = 1 / M; F = np.array([fit(w) for w in W])
        for _ in range(self.gens):
            o = np.argsort(-F); W, F = W[o], F[o]; new = [W[0], W[1]]
            while len(new) < self.pop:
                i, j = self.rng.choice(self.pop // 2, 2, replace=False); a = self.rng.random(); w = a * W[i] + (1 - a) * W[j]
                if self.rng.random() < .5: w = .8 * w + .2 * self.rng.dirichlet(np.ones(M))
                new.append(w / w.sum())
            W = np.array(new); F = np.array([fit(w) for w in W])
        self.w = W[np.argmax(F)]; return self
for r in range(int(sys.argv[1]), int(sys.argv[2])):
    f = OUT / f"run{r:03d}.pkl"
    if f.exists(): continue
    t0, seed = time.time(), 100 + r
    OOF, TE, splits, info = components(tr, te, feats, cat_list, cl, seed, G)
    s, _, q, d = sage(OOF, TE, splits, ytr, seed)
    Pm, Pt = np.column_stack([OOF[c] for c in COMPS]), np.column_stack([TE[c] for c in COMPS])
    S = {"SAGE": s, "SAGE-P": Pt @ d["w"], "RandomForest": TE["RandomForest"]}
    po = np.array([prec_at(ytr, OOF[c], .10) for c in COMPS]); strong = np.argsort(-po)[:3]
    ws = np.zeros(len(COMPS)); ws[strong] = po[strong] / po[strong].sum()
    pool = alert_top(s, q).astype(bool); S["SAGE-Strong"] = np.where(pool, 1 + Pt @ ws, Pt @ ws - 1)
    wt = GATop(seed=seed).fit(Pm, ytr, .10).w; S["SAGE-Top"] = Pt @ wt
    res = {b: {m: int((alert_top(v, b) & (yte == 1)).sum()) for m, v in S.items()} | {"_n": int(round(b * len(yte)))} for b in BUD}
    pickle.dump(dict(res=res, strong=[COMPS[i] for i in strong], po=po, wt=wt, w=d["w"]), open(f, "wb"))
    n = res[.1]["_n"]
    print(f"r{r} {time.time()-t0:.0f}s top10: " + " ".join(f"{m}={res[.1][m]/n:.3f}" for m in S) + f" | strong={[COMPS[i] for i in strong]} wTop={np.round(wt,2)}", flush=True)
