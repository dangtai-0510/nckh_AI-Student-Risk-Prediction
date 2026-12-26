"""OULAD: raw tables and features at a cut-off day (only data dated before the cut-off)."""
from data_preprocessing.config import *

def _load_oulad_raw():
    d = DATA / "oulad"; NA = ["?", ""]
    O = {k: pd.read_csv(d / f"{k}.csv", na_values=NA) for k in ["courses", "assessments", "vle", "studentInfo",
                                                                  "studentRegistration", "studentAssessment"]}
    O["studentVle"] = pd.read_csv(d / "studentVle.csv", dtype={"code_module": "category", "code_presentation": "category",
                                  "id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32"})
    base = O["studentInfo"].merge(O["studentRegistration"], on=ENR)
    base["at_risk"] = base.final_result.isin(["Fail", "Withdrawn"]).astype(int)
    base["year"] = base.code_presentation.str[:4].astype(int)
    base["edu_ord"] = base.highest_education.map(EDU); base["imd_ord"] = base.imd_band.map(IMD); base["age_ord"] = base.age_band.map(AGE)
    base["gender_M"] = (base.gender == "M").astype(int); base["disability_Y"] = (base.disability == "Y").astype(int)
    sv = O["studentVle"].merge(O["vle"][["id_site", "activity_type"]], on="id_site")
    for k in CRS: sv[k] = sv[k].astype(str)
    daily = sv.groupby(ENR + ["date", "activity_type"]).sum_click.sum().rename("clicks").reset_index()
    del sv; gc.collect()
    A = O["assessments"]; A = A[A.assessment_type != "Exam"]
    SA = O["studentAssessment"].merge(A, on="id_assessment"); SA = SA[SA.is_banked == 0]
    return base, daily, A, SA


def oulad_features(t, base, daily, A, SA):
    """Đặc trưng OULAD tại mốc ngày t – chỉ dùng dữ liệu trước ngày t (chống rò rỉ)."""
    X = base[base.date_unregistration.isna() | (base.date_unregistration >= t)].copy()
    dv = daily[daily.date < t]; g = dv.groupby(ENR)
    f = pd.DataFrame({"clicks_total": g.clicks.sum(), "active_days": g.date.nunique(), "last_day": g.date.max(),
                      "activity_diversity": g.activity_type.nunique(),
                      "clicks_prestart": dv[dv.date < 0].groupby(ENR).clicks.sum(),
                      "clk_forum": dv[dv.activity_type == "forumng"].groupby(ENR).clicks.sum(),
                      "clk_quiz": dv[dv.activity_type == "quiz"].groupby(ENR).clicks.sum()})
    rec = dv[dv.date >= t - 14].groupby(ENR)
    f["clicks_last14"] = rec.clicks.sum(); f["active_days_last14"] = rec.date.nunique()
    nw = max(1, int(np.ceil(t / 7)))
    wk = dv[dv.date >= 0].assign(w=lambda x: x.date // 7).groupby(ENR + ["w"]).clicks.sum().unstack(fill_value=0)
    wk = wk.reindex(columns=range(nw), fill_value=0); xs = np.arange(nw) - (nw - 1) / 2
    f = f.join(pd.DataFrame({
        "clicks_week_slope": (np.log1p(wk.values) @ xs / max(1e-9, xs @ xs)) if nw > 1 else 0.0,
        "weeks_inactive": (wk.values == 0).sum(1), "engagement_cv": wk.std(1).values / (wk.mean(1).values + 1)}, index=wk.index))
    X = X.merge(f.reset_index(), on=ENR, how="left")
    for c in ["clicks_total", "active_days", "activity_diversity", "clicks_prestart", "clk_forum", "clk_quiz",
              "clicks_last14", "active_days_last14", "clicks_week_slope", "engagement_cv"]:
        X[c] = X[c].fillna(0)
    X["weeks_inactive"] = X.weeks_inactive.fillna(nw)
    X["days_since_last_active"] = (t - X.last_day).fillna(t + 30)
    X["clicks_pct_in_course"] = X.groupby(CRS).clicks_total.rank(pct=True)
    X["active_pct_in_course"] = X.groupby(CRS).active_days.rank(pct=True)
    X["recent_share"] = X.clicks_last14 / (X.clicks_total + 1)
    X["forum_share"] = X.clk_forum / (X.clicks_total + 1); X["quiz_share"] = X.clk_quiz / (X.clicks_total + 1)
    s = SA[SA.date_submitted < t]; gs = s.groupby(ENR); key = [s[k] for k in ENR]
    fa = pd.DataFrame({"n_submitted": gs.size(), "mean_score": gs.score.mean(), "min_score": gs.score.min(),
                       "weighted_score": (s.score * s.weight).groupby(key).sum() / s.weight.groupby(key).sum().replace(0, np.nan),
                       "mean_days_early": (s.date - s.date_submitted).groupby(key).mean(),
                       "n_fail_assess": (s.score < 40).groupby(key).sum()})
    X = X.merge(fa.reset_index(), on=ENR, how="left")
    due = A[A.date < t].groupby(CRS).size().rename("n_due").reset_index()
    sub = s[s.date < t].groupby(ENR).size().rename("n_sub_due").reset_index()
    X = X.merge(due, on=CRS, how="left").merge(sub, on=ENR, how="left")
    X[["n_due", "n_sub_due", "n_submitted", "n_fail_assess"]] = X[["n_due", "n_sub_due", "n_submitted", "n_fail_assess"]].fillna(0)
    X["n_missed"] = (X.n_due - X.n_sub_due).clip(lower=0)
    X["submit_rate"] = np.where(X.n_due > 0, X.n_sub_due / X.n_due.replace(0, 1), 1.0)
    X["score_rel_course"] = X.mean_score - X.groupby(CRS).mean_score.transform("median")
    return X.drop(columns=["last_day", "clk_forum", "clk_quiz", "n_sub_due", "n_due"])
