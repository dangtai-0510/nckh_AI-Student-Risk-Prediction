"""Nhóm yếu tố dùng để diễn giải: gộp các đặc trưng cùng ý nghĩa, tách riêng thông tin nền và thông tin nhạy cảm."""

# role: "actionable" = cố vấn có thể trao đổi/hỗ trợ; "context" = bối cảnh; "sensitive" = không bao giờ đưa vào gói bằng chứng
OULAD = {
    "activity": ("Mức độ hoạt động trên hệ thống học trực tuyến", "actionable",
                 ["active_pct_in_course", "active_days_last14", "weeks_inactive", "days_since_last_active", "recent_share"]),
    "activity_trend": ("Xu hướng và độ đều của hoạt động theo tuần", "actionable", ["clicks_week_slope", "engagement_cv"]),
    "pre_course": ("Hoạt động trước khi khóa học bắt đầu", "actionable", ["clicks_prestart"]),
    "resource_use": ("Mức đa dạng khi dùng tài nguyên học tập", "actionable", ["activity_diversity", "forum_share", "quiz_share"]),
    "submission": ("Tình hình nộp bài đánh giá", "actionable", ["n_submitted", "n_missed", "mean_days_early"]),
    "scores": ("Điểm các bài đã nộp", "actionable", ["mean_score", "score_rel_course", "n_fail_assess"]),
    "study_history": ("Số lần đã học học phần này trước đây", "actionable", ["num_of_prev_attempts"]),
    "study_load": ("Khối lượng tín chỉ đăng ký", "actionable", ["studied_credits"]),
    "context": ("Bối cảnh học phần và thời điểm đăng ký", "context", ["code_module", "date_registration"]),
    "sensitive": ("Thông tin cá nhân", "sensitive", ["gender_M", "age_ord", "disability_Y", "imd_ord", "edu_ord"]),
}
UCI = {
    "results": ("Kết quả học kỳ 1", "actionable", ["approved_1", "pass_ratio_1", "grade_1"]),
    "assessment": ("Mức độ tham gia đánh giá ở học kỳ 1", "actionable", ["eval_per_unit_1", "no_eval_ratio_1"]),
    "study_load": ("Số học phần đăng ký ở học kỳ 1", "actionable", ["enrolled_1", "credited_share_1"]),
    "finance": ("Tình trạng học phí và hỗ trợ tài chính", "actionable",
                ["Debtor", "Tuition fees up to date", "Scholarship holder", "financial_risk_index"]),
    "context": ("Đầu vào và ngành học", "context",
                ["Application mode", "Application order", "Course", "Daytime/evening attendance", "Previous qualification",
                 "Previous qualification (grade)", "Admission grade", "admission_gap"]),
    "sensitive": ("Thông tin cá nhân", "sensitive",
                  ["Gender", "Age at enrollment", "Marital status", "International", "Displaced", "Educational special needs",
                   "Mother's qualification", "Father's qualification"]),
}
GROUPS = {"oulad": OULAD, "uci": UCI}

# Quan sát được hiển thị cho từng nhóm yếu tố: (đặc trưng, nhãn, kiểu). Chỉ là số đo, không suy luận nguyên nhân.
SHOW = {
    "oulad": {
        "activity": [("active_pct_in_course", "Số ngày hoạt động cao hơn hoặc bằng bao nhiêu % sinh viên cùng học phần", "pct"),
                     ("active_days_last14", "Số ngày có hoạt động trong 14 ngày gần nhất", "int"),
                     ("days_since_last_active", "Số ngày kể từ lần hoạt động gần nhất", "int"),
                     ("weeks_inactive", "Số tuần không có hoạt động (trên 4 tuần)", "int")],
        "activity_trend": [("clicks_week_slope", "Độ dốc hoạt động theo tuần (âm = giảm dần)", "num"),
                           ("engagement_cv", "Độ dao động hoạt động giữa các tuần (cao = thất thường)", "num")],
        "pre_course": [("clicks_prestart", "Số lượt truy cập trước ngày khai giảng", "int")],
        "resource_use": [("activity_diversity", "Số loại tài nguyên đã dùng", "int"),
                         ("forum_share", "Tỷ trọng truy cập diễn đàn", "pct"), ("quiz_share", "Tỷ trọng truy cập bài trắc nghiệm", "pct")],
        "submission": [("n_due", "Số bài đánh giá đã đến hạn", "int"), ("n_missed", "Số bài đến hạn chưa nộp", "int"),
                       ("n_submitted", "Số bài đã nộp", "int"), ("mean_days_early", "Số ngày nộp sớm trung bình (âm = nộp muộn)", "num")],
        "scores": [("mean_score", "Điểm trung bình các bài đã nộp (thang 100)", "num")],
        "study_history": [("num_of_prev_attempts", "Số lần đã học học phần này trước đây", "int")],
        "study_load": [("studied_credits", "Số tín chỉ đang đăng ký", "int")]},
    "uci": {
        "results": [("enrolled_1", "Số học phần đăng ký học kỳ 1", "int"), ("approved_1", "Số học phần đạt học kỳ 1", "int"),
                    ("grade_1", "Điểm trung bình học phần đạt (thang 20; 0 = không có học phần đạt)", "num")],
        "assessment": [("eval_per_unit_1", "Số lần dự đánh giá trên mỗi học phần", "num"),
                       ("no_eval_ratio_1", "Tỷ lệ học phần không dự đánh giá", "pct")],
        "study_load": [("enrolled_1", "Số học phần đăng ký học kỳ 1", "int")],
        "finance": [("Tuition fees up to date", "Đã đóng học phí đúng hạn", "bool"), ("Debtor", "Đang có khoản nợ với trường", "bool"),
                    ("Scholarship holder", "Đang nhận học bổng", "bool")]},
}
PROFILE = {"oulad": ["active_pct_in_course", "days_since_last_active", "n_missed"],
           "uci": ["pass_ratio_1", "grade_1", "Tuition fees up to date"]}
LABEL = {"active_pct_in_course": "Tỷ lệ sinh viên cùng học phần có số ngày hoạt động thấp hơn hoặc bằng", "days_since_last_active": "Số ngày kể từ lần hoạt động gần nhất",
         "n_missed": "Số bài đến hạn chưa nộp", "pass_ratio_1": "Tỷ lệ học phần đạt học kỳ 1", "grade_1": "Điểm trung bình học phần đạt (thang 20)",
         "Tuition fees up to date": "Tỷ lệ sinh viên đóng học phí đúng hạn"}

# Hướng bất lợi của từng số đo so với giá trị thường gặp: +1 cao là bất lợi, -1 thấp là bất lợi, 0 không xét, 2 lệch hướng nào cũng tính.
# Dùng để loại các yếu tố mà mô hình cho là làm tăng nguy cơ nhưng số đo của sinh viên không có gì bất lợi (cố vấn và LLM sẽ hiểu sai).
SIGN = {"active_pct_in_course": -1, "active_days_last14": -1, "days_since_last_active": 1, "weeks_inactive": 1, "clicks_week_slope": -1,
        "engagement_cv": 1, "clicks_prestart": -1, "activity_diversity": -1, "forum_share": -1, "quiz_share": -1, "n_due": 0, "n_missed": 1,
        "n_submitted": 0, "mean_days_early": -1, "mean_score": -1, "num_of_prev_attempts": 1, "studied_credits": 2,
        "approved_1": -1, "grade_1": -1, "eval_per_unit_1": 2, "no_eval_ratio_1": 1, "enrolled_1": 2,
        "Tuition fees up to date": -1, "Debtor": 1, "Scholarship holder": 0}


def adverse(f, kind, v, ref):
    """1 = bất lợi rõ, 0 = không bất lợi. Chênh lệch nhỏ hơn mức làm tròn được coi là bằng nhau."""
    s = SIGN[f]
    if s == 0 or v is None or v != v: return 0
    if kind == "bool": return int((v > .5) == (s > 0))
    if ref is None or ref != ref: return 0
    d = float(v) - float(ref); tol = 1 if kind == "int" else .05 if kind == "pct" else max(.05, .1 * abs(float(ref)))
    return int(abs(d) >= tol) if s == 2 else int(s * d >= tol)


def group_of(ds):
    """đặc trưng -> mã nhóm yếu tố"""
    return {f: g for g, (_, _, fs) in GROUPS[ds].items() for f in fs}
