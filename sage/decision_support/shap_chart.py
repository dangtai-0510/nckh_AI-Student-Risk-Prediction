"""Biểu đồ TreeSHAP theo nhóm yếu tố, tính trên thành phần XGBoost của SAGE (mọi sinh viên trong tập áp dụng).
Mức đóng góp của một nhóm = trung bình |tổng SHAP của nhóm|, quy về 100% trên tất cả các nhóm.
Dùng: python -m decision_support.shap_chart        -> decision_support/figures/shap_factors_vi.png, shap_factors_en.png, shap_factors.csv"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from decision_support.evidence_pack import *

OUT = Path(__file__).resolve().parent / "figures"
BLUE, ORG, INK = "#1f5a85", "#e8712d", "#333333"
VI = {"activity": "Mức độ hoạt động trực tuyến", "activity_trend": "Xu hướng hoạt động theo tuần", "pre_course": "Hoạt động trước khai giảng",
      "resource_use": "Mức đa dạng tài nguyên học", "submission": "Tình hình nộp bài", "study_history": "Số lần đã học học phần", "study_load": "Khối lượng đăng ký",
      "results": "Kết quả học kỳ 1", "assessment": "Tham gia đánh giá", "finance": "Học phí và tài chính", "sensitive": "Thông tin cá nhân"}
EN = {"activity": "Online activity level", "activity_trend": "Weekly activity trend", "pre_course": "Activity before course start",
      "resource_use": "Variety of resources used", "submission": "Assessment submission", "study_history": "Previous attempts", "study_load": "Study load",
      "results": "Semester 1 results", "assessment": "Assessment participation", "finance": "Tuition and finance", "sensitive": "Personal information"}
CTX = {"oulad": ("Học phần, thời điểm đăng ký", "Module and registration date"), "uci": ("Đầu vào và ngành học", "Admission and programme")}
TITLE = {"oulad": ("OULAD, ngày 28", "OULAD, day 28"), "uci": ("UCI 697, sau học kỳ 1", "UCI 697, after semester 1")}
TXT = (("Mức đóng góp vào dự báo (%)", "Cố vấn có thể hỗ trợ", "Thông tin nền"), ("Contribution to the prediction (%)", "Advisors can act on", "Background information"))


def shares(ds):
    tr, te, feats, cat_list, *_ = load(ds, False)
    G = tree_shap(tr, te, feats, cat_list, SEED).T.groupby(group_of(ds)).sum().T.abs().mean()
    return 100 * G / G.sum(), len(te)


def draw(R, lang):
    n = [len(R[d][0]) for d in R]; fig, axs = plt.subplots(2, 1, figsize=(6.6, 5.6), gridspec_kw={"height_ratios": n})
    for a, (ds, (s, _)), l in zip(axs, R.items(), "ab"):
        s = s.sort_values(); names = [(CTX[ds][lang] if g == "context" else (VI, EN)[lang][g]) for g in s.index]
        a.barh(names, s, height=.62, color=[ORG if GROUPS[ds][g][1] == "actionable" else BLUE for g in s.index])
        for i, v in enumerate(s): a.text(v + .6, i, f"{v:.1f}".replace(".", "," if lang == 0 else "."), va="center", fontsize=9, color=INK)
        a.set_title(f"({l}) {TITLE[ds][lang]}", loc="left", fontsize=10.5); a.set_xlim(0, max(x[0].max() for x in R.values()) * 1.12)
        a.spines[["top", "right", "left"]].set_visible(False); a.tick_params(axis="y", length=0, labelsize=9.5); a.tick_params(axis="x", labelsize=8.5); a.grid(axis="x", alpha=.25); a.set_axisbelow(True)
    axs[1].set_xlabel(TXT[lang][0], fontsize=9.5)
    axs[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORG, BLUE)], labels=TXT[lang][1:], frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / f"shap_factors_{('vi', 'en')[lang]}.png", dpi=250); plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["font.family"] = "DejaVu Sans"; OUT.mkdir(parents=True, exist_ok=True)
    R = {ds: shares(ds) for ds in ("oulad", "uci")}
    pd.concat({d: r[0].round(2) for d, r in R.items()}, names=["dataset", "factor"]).rename("share_percent").to_csv(OUT / "shap_factors.csv")
    for lang in (0, 1): draw(R, lang)
    for d, (s, n) in R.items(): print(d, n, s.sort_values(ascending=False).round(1).to_dict())
