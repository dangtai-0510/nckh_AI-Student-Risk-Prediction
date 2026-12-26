"""UCI 697: loading, features at enrolment / semester 1 / semester 2, and the simulated academic-warning regulation."""
from data_preprocessing.config import *

def load_uci():
    f = DATA / "uci_697" / "data.csv"; head = f.read_text(encoding="utf-8-sig", errors="ignore")[:4000]
    uci = pd.read_csv(f, sep=";" if head.count(";") > head.count(",") else ",", encoding="utf-8-sig")
    uci.columns = [re.sub(r"\s+", " ", c).strip() for c in uci.columns]
    uci = uci.rename(columns={"Nacionality": "Nationality"}); uci["Target"] = uci.Target.astype(str).str.strip()
    U = uci.copy(); U["at_risk"] = (U.Target == "Dropout").astype(int)
    for s, tag in [("1st", "1"), ("2nd", "2")]:
        cu = lambda k: U[f"Curricular units {s} sem ({k})"]
        U[f"enrolled_{tag}"] = cu("enrolled"); U[f"approved_{tag}"] = cu("approved"); U[f"grade_{tag}"] = cu("grade")
        U[f"pass_ratio_{tag}"] = np.where(cu("enrolled") > 0, cu("approved") / cu("enrolled").replace(0, 1), np.nan)
        U[f"eval_per_unit_{tag}"] = np.where(cu("enrolled") > 0, cu("evaluations") / cu("enrolled").replace(0, 1), np.nan)
        U[f"no_eval_ratio_{tag}"] = np.where(cu("enrolled") > 0, cu("without evaluations") / cu("enrolled").replace(0, 1), np.nan)
        U[f"credited_share_{tag}"] = cu("credited") / (cu("credited") + cu("enrolled") + 1)
    U["financial_risk_index"] = U.Debtor + (1 - U["Tuition fees up to date"]) + (1 - U["Scholarship holder"])
    U["admission_gap"] = U["Admission grade"] - U["Previous qualification (grade)"]
    U["grade_delta"] = U.grade_2 - U.grade_1
    U["pass_ratio_delta"] = U.pass_ratio_2 - U.pass_ratio_1
    U["approved_delta"] = U.approved_2 - U.approved_1
    return U


# ---------- Đặc trưng cảnh báo học vụ theo Sổ tay sinh viên Phenikaa (mục 4.7 và 6) ----------
# Cảnh báo cuối mỗi học kỳ nếu: (1) ĐTB học kỳ < 0,80 (HK đầu) / < 1,00 (HK sau); (2) ĐTB tích lũy < 1,20 (năm 1);
# (3) nợ đọng > 24 tín chỉ. Buộc thôi học nếu: cảnh báo > 2 lần liên tiếp; không đăng ký học 2 học kỳ chính liên tiếp.
# Thang điểm Phenikaa (thang 10 → thang 4): A+ ≥9,0→4,0; A ≥8,5→3,7; B+ ≥8,0→3,5; B ≥7,0→3,0; C+ ≥6,5→2,5; C ≥5,5→2,0;
# D+ ≥5,0→1,5; D ≥4,0→1,0; F <4,0→0.
# Giả định khi áp vào UCI (ghi rõ trong báo cáo): điểm UCI thang 20 → thang 10 (chia 2); UCI chỉ có ĐTB của các học phần ĐẠT
# nên quy đổi ĐTB đó; học phần không đạt (kể cả không dự thi) = F = 0; mỗi học phần 3 tín chỉ, các học phần cùng trọng số;
# ĐTB tích lũy tính trên học phần đã tích lũy (đạt) như cách tính phổ biến → với UCI luôn ≥ 1,5 nên điều kiện (2) không xảy ra.
PHX_SCALE = [(9.0, 4.0), (8.5, 3.7), (8.0, 3.5), (7.0, 3.0), (6.5, 2.5), (5.5, 2.0), (5.0, 1.5), (4.0, 1.0)]
TC_PER_UNIT = 3


def g10_to_g4(g10):
    g = np.round(np.asarray(g10, float), 1); out = np.zeros_like(g)
    for thr, val in reversed(PHX_SCALE): out = np.where(g >= thr, val, out)
    return out


def phenikaa_features(U, tc=TC_PER_UNIT):
    W = pd.DataFrame(index=U.index)
    for s in ("1", "2"):
        enr, app, g20 = U[f"enrolled_{s}"].values, U[f"approved_{s}"].values, U[f"grade_{s}"].values
        g4 = np.where(app > 0, g10_to_g4(g20 / 2), 0.0)
        W[f"gpa4_{s}"] = np.where(enr > 0, app * g4 / np.maximum(enr, 1), np.nan)             # ĐTB học kỳ (thang 4), F = 0
        W[f"tc_no_{s}"] = np.clip(enr - app, 0, None) * tc                                     # tín chỉ không đạt trong kỳ
        W[f"khong_dk_{s}"] = (enr == 0).astype(int)                                            # không đăng ký học kỳ
    W["no_dong_1"] = W.tc_no_1; W["no_dong_2"] = W.tc_no_1 + W.tc_no_2                          # nợ đọng từ đầu khóa
    gpa_tl = lambda cols: (sum(U[f"approved_{s}"] * np.where(U[f"approved_{s}"] > 0, g10_to_g4(U[f"grade_{s}"] / 2), 0) for s in cols) /
                           np.maximum(sum(U[f"approved_{s}"] for s in cols), 1))                # ĐTB tích lũy (học phần đạt)
    W["gpa4_tl_1"] = np.where(U.approved_1 > 0, gpa_tl(["1"]), np.nan)
    W["gpa4_tl_2"] = np.where((U.approved_1 + U.approved_2) > 0, gpa_tl(["1", "2"]), np.nan)
    W["canh_bao_1"] = (((W.gpa4_1 < 0.80) | (W.gpa4_tl_1 < 1.20) | (W.no_dong_1 > 24)) & (W.khong_dk_1 == 0)).astype(int)
    W["canh_bao_2"] = (((W.gpa4_2 < 1.00) | (W.gpa4_tl_2 < 1.20) | (W.no_dong_2 > 24)) & (W.khong_dk_2 == 0)).astype(int)
    W["so_lan_canh_bao"] = W.canh_bao_1 + W.canh_bao_2
    W["canh_bao_lien_tiep"] = (W.canh_bao_1 & W.canh_bao_2).astype(int)
    W["dk_buoc_thoi_hoc"] = (W.khong_dk_1 & W.khong_dk_2).astype(int)                          # không ĐK 2 kỳ chính liên tiếp
    return W


WARN_FEATS = {"Sau HK1": ["gpa4_1", "canh_bao_1", "khong_dk_1", "no_dong_1"],
              "Sau HK2": ["gpa4_1", "canh_bao_1", "khong_dk_1", "gpa4_2", "canh_bao_2", "khong_dk_2", "no_dong_2",
                          "so_lan_canh_bao", "canh_bao_lien_tiep", "dk_buoc_thoi_hoc"]}


def warning_rule(W, cutoff):
    """Quy tắc của nhà trường (không dùng mô hình): cảnh báo SV đã bị cảnh báo học vụ hoặc không đăng ký học kỳ gần nhất."""
    if cutoff == "Sau HK1": return ((W.canh_bao_1 == 1) | (W.khong_dk_1 == 1)).astype(int).values
    return ((W.canh_bao_1 == 1) | (W.canh_bao_2 == 1) | (W.khong_dk_2 == 1)).astype(int).values
