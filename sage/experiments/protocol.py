"""Shared experimental protocol: one run of the four base models and SAGE (seed = 100 + r), repeated runs, and the statistical tests
(Wilcoxon, student-level bootstrap on OULAD, Nadeau-Bengio corrected t-test on UCI 697)."""
from data_preprocessing.config import *
from data_preprocessing.features import *
from models.baselines import *
from models.alert_rule import *
from models.grk_means import *
from models.sage import *


# %% [code] Một lần chạy
def grk_oulad(D):
    """OULAD giữ giao thức tuần 3: GRK-Means++ tính một lần (seed 42, khởi tạo ấm 14 → 28 → 56 → 84) rồi cố định qua các lần chạy."""
    f = CACHE / "grk_oulad.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    G, prev = {}, None
    for t in (14, 28, 56, 84):
        tr, te, feats, cat_list, cl = get_split(D, "oulad", t); Ztr, _ = prep_cluster_matrix(tr, te, cl, FEAT_SEED)
        G[t] = prev = GRKMeansPP(seed=FEAT_SEED).fit(Ztr, tr.at_risk.values, prev=prev, final_seed=FEAT_SEED)
    pickle.dump(G, open(f, "wb")); return G


def evaluate(tr, te, feats, cat_list, cl, seed, grk=None, warn_te=None):
    """Huấn luyện 4 baseline + SAGE trên tr, đánh giá trên te. Mỗi mô hình: chỉ số test, F2 trên train (OOF), % SV cần cảnh báo để Recall 80%."""
    ytr, yte = tr.at_risk.values, te.at_risk.values; p_min = p_min_of(ytr)
    OOF, TE, splits, info = components(tr, te, feats, cat_list, cl, seed, grk)
    rows, alerts = [], {}
    for m in BASE:
        q, f2tr = best_q(ytr, OOF[m], p_min); yh = alert_top(TE[m], q); alerts[m] = yh
        q80, p80 = q_for_recall(yte, TE[m]); rows.append(dict(model=m, **metrics(yte, yh), f2_train=f2tr, q80=q80, p80=p80))
    s, s_oof, q, d = sage(OOF, TE, splits, ytr, seed); yh = alert_top(s, q); alerts["SAGE"] = yh; info.update(d)
    q80, p80 = q_for_recall(yte, s); rows.append(dict(model="SAGE", **metrics(yte, yh), f2_train=d["oob_f2"], q80=q80, p80=p80))
    if warn_te is not None:                                  # quy chế cảnh báo học vụ của trường và SAGE ở cùng tỷ lệ cảnh báo
        rows.append(dict(model="Quy chế Phenikaa", **metrics(yte, warn_te)))
        rows.append(dict(model="SAGE @ cùng tỷ lệ", **metrics(yte, alert_top(s, warn_te.mean()))))
    return pd.DataFrame(rows), info, alerts


def run_once(D, ds, cutoff, r, warn=False):
    """Lần chạy r (seed = 100 + r). OULAD: train 2013 → test 2014. UCI 697: 5-fold, kết quả = trung bình 5 fold."""
    seed, t0 = 100 + r, time.time(); tr, te, feats, cat_list, cl = get_split(D, ds, cutoff)
    if ds == "oulad":
        res, info, alerts = evaluate(tr, te, feats, cat_list, cl, seed, grk=grk_oulad(D)[int(cutoff)])
        out = dict(rows=res, info=info, yte=te.at_risk.values.astype(np.int8), alerts={m: np.packbits(a) for m, a in alerts.items()})
    else:
        st = UCI_CUT[cutoff]; feats = feats + (WARN_FEATS[st] if warn else []); F, infos = [], []
        for fo, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, tr.at_risk)):
            wt = warning_rule(tr.iloc[b], st) if st != "Nhập học" else None
            res, info, _ = evaluate(tr.iloc[a], tr.iloc[b], feats, cat_list, cl, seed, warn_te=wt); F.append(res.assign(fold=fo)); infos.append(info)
        F = pd.concat(F); out = dict(rows=F.groupby("model", sort=False).mean(numeric_only=True).drop(columns="fold").reset_index(), folds=F, info=infos)
    out.update(run=r, seed=seed, sec=time.time() - t0); return out


def run_many(D, ds, cutoff, runs, warn=False, verbose=True):
    """Chạy các lần trong `runs`; lần nào đã có file thì đọc lại. Trả về bảng kết quả từng lần (mỗi mô hình 1 dòng)."""
    sub = RES / f"{ds}_{cutoff}{'_warn' if warn else ''}"; sub.mkdir(parents=True, exist_ok=True); rows = []
    for r in runs:
        f = sub / f"run{r:03d}.pkl"
        if f.exists(): o = pickle.load(open(f, "rb"))
        else:
            o = run_once(D, ds, cutoff, r, warn); pickle.dump(o, open(f, "wb"))
            if verbose:
                g = o["rows"].set_index("model")
                print(f"{sub.name} lần {r + 1}: " + " | ".join(f"{m[:6]} R={g.loc[m, 'recall']:.4f} F2={g.loc[m, 'f2']:.4f}" for m in MODELS) + f" | {o['sec']:.0f}s", flush=True)
        rows.append(o["rows"].assign(run=r))
    return pd.concat(rows)


def bang_tung_lan(R, k):
    """Bảng: mỗi lần chạy 1 hàng, mỗi mô hình 1 cột (%), cuối bảng avg(n) và sd – làm tròn 2 chữ số."""
    P = R[R.model.isin(MODELS)].pivot(index="run", columns="model", values=k)[MODELS] * 100
    P.index = [f"Lần {i + 1}" for i in P.index]
    return pd.concat([P, P.mean().to_frame(f"avg(n={len(P)})").T, P.std(ddof=1).to_frame("sd").T]).round(2)


def so_lan_cao_nhat(R, k):
    """Số lần SAGE cao hơn TẤT CẢ 4 baseline (so sánh sau khi làm tròn 2 chữ số)."""
    P = (R[R.model.isin(MODELS)].pivot(index="run", columns="model", values=k) * 100).round(2)
    return int((P["SAGE"] > P[BASE].max(1)).sum()), len(P)


# %% [code] Kiểm định thống kê
def wilcoxon_p(d):
    d = np.asarray(d); return float(stats.wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0

def nadeau_bengio(d, n_train, n_test):
    """t hiệu chỉnh cho kiểm định chéo lặp: Var = (1/J + n_test/n_train)·σ², J = số fold × số lần chạy."""
    d = np.asarray(d, float); J = len(d); v = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * v) if v > 0 else np.inf; return float(2 * stats.t.sf(abs(t), J - 1))

def bootstrap_sv(y, A, Bm, metric, B=1000, seed=1):
    """Bootstrap theo SINH VIÊN của tập test (OULAD): khoảng tin cậy 95% và p hai phía của chênh lệch (TB qua các lần chạy)."""
    rng = np.random.default_rng(seed); A, Bm = np.array(A), np.array(Bm); n = len(y); out = []
    for _ in range(B):
        i = rng.integers(0, n, n); yb = y[i]; a, b = A[:, i], Bm[:, i]
        tpa, tpb = (a & yb).sum(1), (b & yb).sum(1); P = yb.sum()
        ra, rb, pa, pb = tpa / P, tpb / P, tpa / np.maximum(a.sum(1), 1), tpb / np.maximum(b.sum(1), 1)
        f = {"recall": (ra, rb), "precision": (pa, pb), "f2": (5 * pa * ra / (4 * pa + ra), 5 * pb * rb / (4 * pb + rb))}[metric]
        out.append(np.mean(f[0] - f[1]))
    out = np.array(out); p1 = (out <= 0).mean()
    return float(np.percentile(out, 2.5) * 100), float(np.percentile(out, 97.5) * 100), float(2 * min(p1, 1 - p1))


def kiem_dinh(R, ds, F=None, alerts=None, yte=None):
    """SAGE so với từng baseline: chênh lệch TB (điểm %), p Wilcoxon (100 cặp lần chạy), p kiểm định chặt."""
    out = []
    for b in BASE:
        for k in ("recall", "f2", "precision"):
            P = R.pivot(index="run", columns="model", values=k) * 100; d = P["SAGE"] - P[b]
            row = dict(so_voi=b, chi_so=k, chenh=d.mean(), p_wilcoxon=wilcoxon_p(d))
            if ds == "uci":
                Fp = F.pivot_table(index=["run", "fold"], columns="model", values=k) * 100
                row["p_chat (Nadeau–Bengio)"] = nadeau_bengio(Fp["SAGE"] - Fp[b], 3539, 885)
            else:
                lo, hi, p = bootstrap_sv(yte.astype(bool), alerts["SAGE"], alerts[b], k); row.update({"KTC95 (bootstrap SV)": f"[{lo:.2f}; {hi:.2f}]", "p_chat (bootstrap SV)": p})
            out.append(row)
    return pd.DataFrame(out)


def load_detail(ds, cutoff, runs):
    """Đọc thêm: các fold (UCI) hoặc vectơ cảnh báo trên test (OULAD) để kiểm định chặt."""
    sub = RES / f"{ds}_{cutoff}"; F, A, y = [], {}, None
    for r in runs:
        o = pickle.load(open(sub / f"run{r:03d}.pkl", "rb"))
        if ds == "uci": F.append(o["folds"].assign(run=r))
        else:
            y = o["yte"]
            for m, v in o["alerts"].items(): A.setdefault(m, []).append(np.unpackbits(v)[:len(y)].astype(bool))
    return (pd.concat(F) if F else None), A, y


def run_curve_once(D, r):
    """Đường cong theo mốc (OULAD ngày 14/56/84; UCI nhập học/sau HK2) và có/không đặc trưng cảnh báo học vụ (UCI sau HK1/HK2).
    Mốc chính (OULAD ngày 28, UCI sau HK1, không có đặc trưng học vụ) lấy từ các lần chạy chính cùng seed."""
    out = {}
    for t in (14, 56, 84):
        tr, te, feats, cat_list, cl = get_split(D, "oulad", t)
        out[("OULAD", f"Ngày {t}")] = evaluate(tr, te, feats, cat_list, cl, 100 + r, grk=grk_oulad(D)[t])[0]
    for c, w in (("NH", False), ("HK2", False), ("HK1", True), ("HK2", True)):
        out[("UCI 697 + cảnh báo HV" if w else "UCI 697", UCI_CUT[c])] = run_once(D, "uci", c, r, warn=w)["rows"]
    return dict(run=r, curve=out)
