"""Bước 1 của hướng A: xuất gói bằng chứng (JSON) cho từng sinh viên từ kết quả SAGE.

Mỗi gói gồm: mức ưu tiên, nhóm nguy cơ, hồ sơ nhóm, mức đồng thuận, các yếu tố TreeSHAP (của thành phần XGBoost) kèm số đo thật.
Gói KHÔNG chứa nhãn kết quả, mã sinh viên gốc hay thông tin nhạy cảm; nhãn và bảng nối mã nằm ở thư mục private/ để chấm sau.

Dùng (từ thư mục gốc repo SAGE):
    python -m decision_support.evidence_pack oulad          # ngày 28, học 2013 -> áp dụng 2014, không dùng điểm
    python -m decision_support.evidence_pack oulad --with-scores
    python -m decision_support.evidence_pack uci            # sau học kỳ 1, fold 1/5
Kết quả: results/evidence/{ds}/packs.jsonl, results/evidence/{ds}/summary.json, results/evidence/private/{ds}_key.csv"""
import argparse, json
import xgboost as xgb
from data_preprocessing.config import *
from data_preprocessing.features import *
from models.sage import *
from decision_support.factors import GROUPS, SHOW, PROFILE, LABEL, adverse, group_of

SCHEMA_VERSION = "1.0"
SCORE_F = {"n_fail_assess", "score_rel_course", "mean_score", "min_score", "weighted_score"}
HI, LO = 0.20, 0.35                                   # ngưỡng mức đồng thuận, giống bài SAGE
COLOUR = {"Xanh": "green", "Vàng": "yellow", "Cam": "orange", "Đỏ": "red"}
SEED = 100
MIN_STRENGTH = 0.05                                   # bỏ yếu tố chiếm dưới 5% tổng |TreeSHAP|
OUT = REPO / "results" / "evidence"


def fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)): return None
    if kind == "bool": return bool(round(float(v)))
    if kind == "int": return int(round(float(v)))
    if kind == "pct": return f"{100 * float(v):.0f}%"
    return round(float(v), 2)


def load(ds, with_scores):
    D = prep(); set_qmax(ds)
    if ds == "oulad":
        tr, te, feats, cat_list, cl = get_split(D, "oulad", 28)
        if not with_scores:
            feats = [f for f in feats if f not in SCORE_F]; cl = [f for f in cl if f not in SCORE_F]
        A = pd.read_csv(DATA / "oulad" / "assessments.csv", na_values=["?", ""])
        due = A[(A.assessment_type != "Exam") & (A.date < 28)].groupby(CRS).size().rename("n_due").reset_index()
        tr, te = (x.merge(due, on=CRS, how="left").fillna({"n_due": 0}) for x in (tr, te))
        ids = te.id_student.astype(str) + "|" + te.code_module + "|" + te.code_presentation
        grk_seed = FEAT_SEED
    else:
        U, _, feats, cat_list, cl = get_split(D, "uci", "HK1")
        a, b = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(U, U.at_risk))
        ids = pd.Series(U.index[b].astype(str)); tr, te = U.iloc[a].reset_index(drop=True), U.iloc[b].reset_index(drop=True); grk_seed = SEED
    return tr.reset_index(drop=True), te.reset_index(drop=True), feats, cat_list, cl, ids.reset_index(drop=True), grk_seed


def tree_shap(tr, te, feats, cat_list, seed, p_ref=None):
    """TreeSHAP chính xác (pred_contribs của XGBoost) trên thành phần XGBoost của SAGE, gộp về đặc trưng gốc. Đơn vị: log-odds."""
    t, e = tr.copy(), te.copy(); num, cat = split_cols(t, feats, cat_list)
    for c in cat: t[c], e[c] = t[c].astype(str), e[c].astype(str)
    y = t.at_risk.values; pw = (y == 0).sum() / (y == 1).sum()
    m = make_pipe(make_baselines(pw, seed)["XGBoost"], num, cat, False).fit(t[num + cat], y)
    X = m[0].transform(e[num + cat]); names = list(m[0].get_feature_names_out())
    p = m.predict_proba(e[num + cat])[:, 1]
    assert p_ref is None or np.allclose(p, p_ref, atol=1e-5), "XGBoost huấn luyện lại không trùng thành phần XGBoost của SAGE"
    C = m[-1].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    assert np.allclose(1 / (1 + np.exp(-C.sum(1))), p, atol=1e-3), "TreeSHAP không cộng đúng về dự báo"
    def origin(n):
        k, r = n.split("__", 1)
        if k == "num": return r.removeprefix("missingindicator_")
        return max((c for c in cat if r.startswith(c + "_")), key=len)
    S = pd.DataFrame(0.0, index=e.index, columns=num + cat)
    for j, n in enumerate(names): S[origin(n)] += C[:, j]
    return S


def build(ds, with_scores=False, seed=SEED):
    tr, te, feats, cat_list, cl, ids, gs = load(ds, with_scores); y, yte = tr.at_risk.values, te.at_risk.values
    Ztr, Zte = prep_cluster_matrix(tr, te, cl, gs); g = GRKMeansPP(seed=gs).fit(Ztr, y, final_seed=gs)
    OOF, TE, splits, info = components(tr, te, feats, cat_list, cl, seed, g)
    s, _, q, d = sage(OOF, TE, splits, y, seed)
    # nhóm nguy cơ: đúng như trong components()
    Z1, Z2 = prep_cluster_matrix(tr, te, cl, seed); T, mm = calibrate(g, Z1, y, splits)
    pi, lab = pi_of(g.labels_, y, g.k, mm), g.predict(Z2)
    act = np.where(d["w"] > 0)[0]; R = np.column_stack([rank_pct(TE[c]) for c in COMPS])
    rg = R[:, act].max(1) - R[:, act].min(1); level = np.where(rg < HI, "high", np.where(rg >= LO, "low", "medium"))
    n = len(te); order = np.argsort(-s, kind="stable"); pos = np.empty(n, int); pos[order] = np.arange(1, n + 1)
    top = 100 * pos / n; alert = alert_top(s, q).astype(bool)
    tier = np.where(~alert, "not_alerted", np.where(top <= 10, "top10", np.where(top <= 25, "top10_25", "top25_q")))
    S = tree_shap(tr, te, feats, cat_list, seed, TE["XGBoost"]); g2 = group_of(ds)
    miss = [f for f in S if f not in g2]; assert not miss, f"đặc trưng chưa xếp nhóm: {miss}"
    SG = S.T.groupby(g2).sum().T; tot = SG.abs().sum(1); role = {k: v[1] for k, v in GROUPS[ds].items()}
    actionable = [c for c in SG if role[c] == "actionable" and c in SHOW[ds]]
    bg = SG[[c for c in SG if role[c] != "actionable"]].abs().sum(1) / tot
    # giá trị "typical": trung vị của lớp hiện tại (OULAD; số đo đã có tại mốc dự báo) hoặc của tập huấn luyện (UCI); bỏ nhãn trước khi tính
    med = te.drop(columns="at_risk").groupby(CRS).median(numeric_only=True) if ds == "oulad" else tr.drop(columns="at_risk").median(numeric_only=True)
    gap = np.abs(rank_pct(TE["XGBoost"]) - rank_pct(s))            # XGBoost và SAGE xếp hạng lệch nhau bao nhiêu
    prof = {k: {f: float(tr.loc[g.labels_ == k, f].astype(float).agg("mean" if f == "Tuition fees up to date" else "median")) for f in PROFILE[ds]} for k in range(g.k)}
    prof_all = {f: float(tr[f].astype(float).agg("mean" if f == "Tuition fees up to date" else "median")) for f in PROFILE[ds]}
    lvl = lambda p: "green" if p < .25 else "yellow" if p < .5 else "orange" if p < .75 else "red"
    perm = np.random.default_rng(20261226).permutation(n); pre = "OU" if ds == "oulad" else "UC"
    packs, dropped = [], np.zeros(n, int)
    for i in range(n):
        k = lab[i]; ev = [dict(id="E1", type="priority", top_percent=int(np.ceil(top[i])), cohort_size=n),
              dict(id="E2", type="group_risk", colour=lvl(pi[k]), value=round(float(pi[k]), 3), group_size_train=int((g.labels_ == k).sum()),
                   note="Tỷ lệ kết quả không tốt của nhóm sinh viên tương tự ở khóa trước, không phải xác suất của cá nhân."),
              dict(id="E3", type="group_profile", items=[dict(label=LABEL[f], group=round(prof[k][f], 2), all_students=round(prof_all[f], 2)) for f in PROFILE[ds]]),
              dict(id="E4", type="agreement", level=str(level[i]), range=round(float(rg[i]), 2))]
        sg = SG.loc[i, actionable].sort_values(ascending=False); ref = med.loc[tuple(te.loc[i, CRS])] if ds == "oulad" else med
        def bad(c):                                                # có số đo nào của nhóm c thật sự bất lợi so với thường gặp không
            return any(adverse(f, kd, float(te.at[i, f]), None if kd == "bool" else ref[f]) for f, _, kd in SHOW[ds][c]
                       if (with_scores or f not in SCORE_F) and not (ds == "uci" and c == "results" and f == "enrolled_1"))
        big = [c for c in sg.index if abs(sg[c]) / tot[i] >= MIN_STRENGTH and not (c == "submission" and te.n_due[i] == 0)]
        cand = [c for c in big if sg[c] > 0]; up = [c for c in cand if bad(c)][:3]; dropped[i] = len(cand) - sum(map(bad, cand))
        dn = [c for c in big[::-1] if sg[c] < 0 and not bad(c)][:1]
        for c, dr in [(c, "raises") for c in up] + [(c, "lowers") for c in dn]:
            obs = []
            for f, lb, kd in SHOW[ds][c]:
                if f in SCORE_F and not with_scores: continue
                v = fmt(te.at[i, f], kd)
                o = dict(label=lb, value=v if v is not None else "không có dữ liệu")
                if kd != "bool": o["typical"] = fmt(ref[f], kd)
                obs.append(o)
            ev.append(dict(id=f"E{len(ev) + 1}", type="model_factor", factor=c, label=GROUPS[ds][c][0], direction=dr,
                           strength=round(float(abs(sg[c]) / tot[i]), 2), observations=obs))
        lim = ["Yếu tố E5 trở đi giải thích thành phần XGBoost của SAGE, là liên hệ thống kê, không phải nguyên nhân.",
               "Không có dữ liệu về sức khỏe, tâm lý hoặc hoàn cảnh gia đình; cần cố vấn trao đổi trực tiếp."]
        if ds == "oulad": lim.append("Không có dữ liệu tài chính.")
        if ds == "oulad" and te.n_due[i] == 0: lim.append("Học phần chưa có bài đánh giá nào đến hạn tại mốc dự báo.")
        if level[i] == "low": lim.append("Các thành phần dự báo không thống nhất; cần cố vấn xem lại trước khi can thiệp.")
        if bg[i] >= .4: lim.append("Dự báo của trường hợp này dựa nhiều vào thông tin nền không hiển thị; các yếu tố nêu trên chỉ giải thích một phần.")
        if gap[i] >= .15: lim.append("Thứ hạng của XGBoost lệch nhiều so với SAGE ở trường hợp này; các yếu tố E5 trở đi có thể không phản ánh đúng kết quả SAGE.")
        if ds == "uci" and te.enrolled_1[i] == 0: lim.append("Dữ liệu ghi 0 học phần đăng ký ở học kỳ 1; có thể là trường hợp đặc biệt hoặc lỗi dữ liệu, cần kiểm tra trước khi can thiệp.")
        if not up: lim.append("Không tìm thấy số đo bất lợi rõ rệt trong các yếu tố có thể hỗ trợ; cần cố vấn trao đổi để tìm hiểu.")
        packs.append(dict(schema_version=SCHEMA_VERSION, case_id=f"{pre}-{perm[i] + 1:05d}", dataset=ds,
                          cutoff="ngày 28 của học phần" if ds == "oulad" else "sau học kỳ 1", uses_scores=bool(with_scores or ds == "uci"),
                          alert=bool(alert[i]), alert_rate=round(float(q), 3), tier=str(tier[i]), evidence=ev, limitations=lim))
    key = pd.DataFrame(dict(case_id=[p["case_id"] for p in packs], source_id=ids.values, at_risk=yte, tier=tier, agreement=level,
                            colour=[lvl(pi[k]) for k in lab], cluster=lab, background_share=bg.round(3).values, xgb_sage_gap=gap.round(3), sage_score=s))
    a = alert; h = lambda m: None if not m.any() else round(float(yte[m].mean()), 4)
    summ = dict(dataset=ds, with_scores=with_scores, seed=seed, n_train=len(tr), n_test=n, q_star=round(float(q), 3), k=int(g.k),
                weights=dict(zip(COMPS, np.round(d["w"], 3).tolist())), prevalence=h(np.ones(n, bool)),
                precision_top10=h(alert_top(s, .10) == 1), precision_top25=h(alert_top(s, .25) == 1), precision_alert=h(a),
                precision_alert_by_agreement={l: h(a & (level == l)) for l in ("high", "medium", "low")},
                tier_counts=pd.Series(tier).value_counts().to_dict(), agreement_alerted=pd.Series(level[a]).value_counts().to_dict(),
                spearman_xgb_sage=round(float(stats.spearmanr(TE["XGBoost"], s)[0]), 3),
                xgb_gap_ge_015_alerted=round(float((gap[a] >= .15).mean()), 3),
                alerted_with_dropped_factor=round(float((dropped[a] > 0).mean()), 3),
                top1_factor_alerted=pd.Series([next((e["factor"] for e in p["evidence"] if e.get("direction") == "raises"), "none") for p in packs])[a].value_counts().to_dict(),
                background_share_median_alerted=round(float(bg[a].median()), 3), background_ge_40pct_alerted=round(float((bg[a] >= .4).mean()), 3))
    return packs, key, summ


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ds", choices=["oulad", "uci"]); ap.add_argument("--with-scores", action="store_true"); a = ap.parse_args()
    packs, key, summ = build(a.ds, a.with_scores); tag = a.ds + ("_scores" if a.with_scores and a.ds == "oulad" else "")
    (OUT / tag).mkdir(parents=True, exist_ok=True); (OUT / "private").mkdir(exist_ok=True)
    packs.sort(key=lambda p: p["case_id"])
    with open(OUT / tag / "packs.jsonl", "w", encoding="utf-8") as f:
        for p in packs: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    json.dump(summ, open(OUT / tag / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    key.sort_values("case_id").to_csv(OUT / "private" / f"{tag}_key.csv", index=False)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
