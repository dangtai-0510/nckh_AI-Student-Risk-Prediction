"""Feature table for both datasets, correlation filter, train/test split and the clustering matrix."""
from data_preprocessing.config import *
from data_preprocessing.oulad import *
from data_preprocessing.oulad import _load_oulad_raw
from data_preprocessing.uci697 import *

def corr_filter(df, feats, y, thr=0.85):
    """Loại 1 trong 2 đặc trưng có |ρ Spearman| > thr (giữ biến tương quan với nhãn mạnh hơn) – tính trên train."""
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    cm = df[num].corr(method="spearman").abs()
    rel = df[num].corrwith(pd.Series(y, index=df.index), method="spearman").abs()
    drop = set()
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            if a in drop or b in drop: continue
            if cm.loc[a, b] > thr: drop.add(a if rel[a] < rel[b] else b)
    return [c for c in feats if c not in drop]



def prep(force=False):
    """Dựng và lưu toàn bộ đặc trưng (chạy một lần)."""
    f = CACHE / "data.pkl"
    if f.exists() and not force: return pickle.load(open(f, "rb"))
    t0 = time.time(); base, daily, A, SA = _load_oulad_raw()
    XO = {t: oulad_features(t, base, daily, A, SA) for t in (14, 28, 56, 84)}
    del daily; gc.collect()
    X28 = XO[28]; tr28 = X28[X28.year == 2013]
    FEAT_O = corr_filter(tr28, sum(OULAD_GROUPS.values(), []), tr28.at_risk.values)
    CL_O = [c for c in ["clicks_pct_in_course", "active_pct_in_course", "clicks_last14", "days_since_last_active", "weeks_inactive",
                        "clicks_week_slope", "activity_diversity", "mean_score", "n_missed", "mean_days_early", "submit_rate"]
            if c in FEAT_O or c == "mean_score"]
    U = load_uci(); W = phenikaa_features(U); U = U.join(W)
    idx_tr, _ = train_test_split(U.index, test_size=0.2, stratify=U.at_risk, random_state=FEAT_SEED)
    all_u = sum(UCI_GROUPS.values(), [])
    FEAT_U = {st: corr_filter(U.loc[idx_tr], [c for c in all_u if f_(c)], U.loc[idx_tr, "at_risk"].values) for st, f_ in UCI_STAGE.items()}
    D = dict(XO=XO, tr_ids=set(tr28.id_student), FEAT_O=FEAT_O, CL_O=CL_O, U=U, FEAT_U=FEAT_U)
    pickle.dump(D, open(f, "wb")); print(f"prep xong {time.time()-t0:.0f}s"); return D


def get_split(D, ds, cutoff):
    """OULAD: train 2013 → test 2014 (bỏ SV đã có ở train); UCI: toàn bộ dữ liệu (chia 5-fold trong run_once)."""
    if ds == "oulad":
        X = D["XO"][int(cutoff)]; tr = X[X.year == 2013]; te = X[(X.year == 2014) & (~X.id_student.isin(D["tr_ids"]))]
        return tr, te, D["FEAT_O"], ["code_module"], D["CL_O"]
    st = UCI_CUT[cutoff]; cl = sum((CL_U[s] for s in list(CL_U)[:list(CL_U).index(st) + 1]), [])
    return D["U"], None, D["FEAT_U"][st], UCI_CAT, cl




def prep_cluster_matrix(df_tr, df_te, feats, seed):
    """Điền khuyết (median train) + biến đổi phân vị → phân phối chuẩn (fit train), cắt ±3."""
    tr, te = df_tr[feats].astype(float).copy(), df_te[feats].astype(float).copy()
    med = tr.median(); tr, te = tr.fillna(med), te.fillna(med)
    qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=100_000, random_state=seed).fit(tr)
    return np.clip(qt.transform(tr), -3, 3), np.clip(qt.transform(te), -3, 3)
