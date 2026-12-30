"""A1 trong đề cương: gợi ý theo mẫu cố định, không dùng LLM. Dùng làm mốc so sánh.

Cùng gói bằng chứng, cùng luật xác định tình huống (retrieve.needs) và cùng định dạng đầu ra với các cách dùng LLM.
Câu chữ viết sẵn cho từng tình huống; chỉ số liệu được điền từ gói bằng chứng."""
from decision_support.retrieve import needs

FACTORS = {"finance": {"finance"}, "failed": {"results"}, "exam": {"assessment"}, "submission": {"submission"}, "repeat": {"study_history"},
           "online": {"activity", "activity_trend", "resource_use", "pre_course"}, "load_zero": {"study_load"}, "load_high": {"study_load"}, "load_low": {"study_load"}}
PLAIN = {"activity_trend": "Hoạt động theo tuần giảm dần hoặc không đều."}      # nhóm có số đo khó đọc: dùng câu cố định
SHORT = {"Điểm trung bình học phần đạt (thang 20; 0 = không có học phần đạt)": "điểm trung bình các học phần đạt (thang 20)", "Số tuần không có hoạt động (trên 4 tuần)": "số tuần không có hoạt động trong 4 tuần",
         "Số ngày nộp sớm trung bình (âm = nộp muộn)": "số ngày nộp sớm trung bình", "Đã đóng học phí đúng hạn": "đóng học phí đúng hạn", "Đang có khoản nợ với trường": "còn nợ học phí", "Đang nhận học bổng": None,
         "Số ngày hoạt động cao hơn hoặc bằng bao nhiêu % sinh viên cùng học phần": None}      # None: không hiển thị
CV, QL, GV = "co_van_hoc_tap", "can_bo_quan_ly_lop", "giang_vien"
# tình huống: [(loại, mô tả, người thực hiện, mã tài liệu, điều kiện cần kiểm tra, số ngày theo dõi)], câu hỏi, thông tin còn thiếu
T = {
    "finance": ([("finance_referral", "Hướng dẫn sinh viên liên hệ Ban Tài chính - Kế toán để kiểm tra khoản nợ và cách nộp. Lưu ý: không nộp đúng hạn và không được xét gia hạn thì không đủ điều kiện dự thi, không được công nhận điểm học phần.", CV, ["PKA-26", "PKA-40"], ["Số tiền còn nợ và hạn nộp"], 7),
                 ("finance_referral", "Nếu sinh viên cần gia hạn nộp học phí: liên hệ cán bộ quản lý lớp trước, sau đó mang đơn lên văn phòng trường/khoa.", QL, ["PKA-24"], ["Điều kiện và thời hạn xin gia hạn"], 7)],
                "Em đã nắm được khoản học phí còn thiếu và hạn nộp chưa?", "Số tiền còn nợ và hạn nộp"),
    "failed": ([("study_support", "Rà soát các học phần chưa đạt và lập kế hoạch đăng ký học lại, hoặc chọn học phần khác cùng nhóm nếu là học phần tự chọn.", CV, ["PKA-03"], ["Danh sách học phần chưa đạt, bắt buộc hay tự chọn"], 14),
                ("study_support", "Hướng dẫn sinh viên liên hệ giảng viên học phần để được hướng dẫn tự học và giải đáp thắc mắc.", GV, ["PKA-39"], [], 14)],
               "Em gặp khó khăn ở những học phần nào và ở phần nội dung nào?", "Danh sách học phần chưa đạt"),
    "load_zero": ([("contact_student", "Kiểm tra lại dữ liệu đăng ký học phần, vì số liệu bằng 0 có thể là lỗi dữ liệu hoặc trường hợp đặc biệt.", CV, [], ["Tình trạng đăng ký trên hệ thống quản lý đào tạo"], 7),
                   ("course_registration", "Nếu đúng là chưa đăng ký: tư vấn số tín chỉ tối thiểu của học kỳ và việc đăng ký bổ sung.", CV, ["PKA-35", "PKA-30"], ["Còn trong thời gian nhận đơn đăng ký bổ sung hay không"], 7)],
                  "Em có gặp vướng mắc gì khi đăng ký học phần không?", "Tình trạng đăng ký học phần thực tế"),
    "load_high": ([("course_registration", "Trao đổi về khối lượng đăng ký, đối chiếu với số tín chỉ tối đa của học kỳ, cân nhắc giảm số học phần ở kỳ tới.", CV, ["PKA-35", "PKA-36"], ["Tổng số tín chỉ đang đăng ký"], 14)],
                  "Em thấy khối lượng học hiện tại có phù hợp với thời gian của mình không?", "Tổng số tín chỉ đang đăng ký"),
    "load_low": ([("course_registration", "Trao đổi về khối lượng đăng ký, đối chiếu với số tín chỉ tối thiểu của học kỳ và kế hoạch học tập.", CV, ["PKA-35"], ["Tổng số tín chỉ đang đăng ký"], 14)],
                 "Em có kế hoạch gì cho số học phần của các học kỳ tới?", "Tổng số tín chỉ đang đăng ký"),
    "exam": ([("academic_regulation", "Hỏi lý do chưa dự đánh giá; nếu vắng thi có lý do chính đáng, nhắc nộp đơn trong 10 ngày làm việc kể từ ngày thi để được xét thi bổ sung.", CV, ["PKA-41"], ["Có minh chứng cho lý do vắng thi hay không"], 7)],
             "Có buổi thi hoặc bài đánh giá nào em chưa tham dự được không?", "Lý do chưa dự đánh giá"),
    "submission": ([("submission_followup", "Trao đổi về các bài chưa nộp hoặc nộp sát hạn, cùng sinh viên lập lịch hoàn thành và gợi ý hỏi giảng viên học phần khi vướng.", CV, ["PKA-39", "PKA-23"], [], 7)],
                   "Em gặp khó khăn gì khi hoàn thành và nộp các bài đánh giá?", "Lịch nộp bài sắp tới của học phần"),
    "online": ([("contact_student", "Liên hệ để tìm hiểu lý do ít hoạt động trên hệ thống học trực tuyến và hỏi xem sinh viên có đang học bằng cách khác không.", CV, ["PKA-21"], [], 7),
                ("study_support", "Cùng sinh viên lập lịch học hằng tuần và hướng dẫn cách hỏi giảng viên học phần.", CV, ["PKA-23", "PKA-39"], [], 14)],
               "Thời gian qua em học và xem tài liệu của học phần bằng cách nào?", "Tình hình học ngoài hệ thống trực tuyến"),
    "repeat": ([("study_support", "Trao đổi về khó khăn ở những lần học trước và lập kế hoạch học cho lần này cùng giảng viên học phần.", CV, ["PKA-39", "PKA-03"], [], 14)],
               "Ở lần học trước, phần nào của học phần làm em thấy khó nhất?", "Kết quả của các lần học trước"),
    "unclear": ([("contact_student", "Hẹn một buổi trao đổi để tìm hiểu tình hình học tập, vì dữ liệu chưa cho thấy yếu tố rõ ràng.", CV, ["PKA-07"], [], 14)],
                "Việc học của em trong thời gian qua thế nào?", "Tình hình học tập hiện tại")}


def _v(x): return "có" if x is True else "không" if x is False else str(x).replace(".", ",")


def _reason(e):
    if e["factor"] in PLAIN: return PLAIN[e["factor"]]
    s = [(SHORT.get(o["label"], o["label"][0].lower() + o["label"][1:]), o) for o in e["observations"]]
    return e["label"] + ". " + "; ".join(f"{l}: {_v(o['value'])}" + (f" (thường gặp {_v(o['typical'])})" if o.get("typical") is not None else "") for l, o in s if l).capitalize() + "."


def build(pack):
    """Bản nháp theo mẫu, cùng cấu trúc với đầu ra của LLM; tối đa 4 lý do và 4 hành động."""
    ev = pack["evidence"]; up = [e for e in ev if e["type"] == "model_factor" and e["direction"] == "raises"]; ns = needs(pack)
    top = next((e["top_percent"] for e in ev if e["type"] == "priority"), None)
    acts, qs, miss = [], [], []
    for j in range(2):                       # lấy xen kẽ để tình huống nào cũng có hành động
        for n in ns:
            if j < len(T[n][0]) and len(acts) < 4:
                a, d, w, kb, cond, day = T[n][0][j]; ids = [e["id"] for e in up if e["factor"] in FACTORS.get(n, ())] or ["E1"]
                acts.append(dict(action_type=a, description=d, who=w, evidence_ids=ids, kb_ids=list(kb), conditions_to_check=list(cond), follow_up_days=day))
    for n in ns: qs.append(T[n][1]); miss.append(T[n][2])
    return dict(summary=(f"Sinh viên thuộc top {top}% cần ưu tiên. " if top is not None else "") + ("Yếu tố đáng chú ý: " + "; ".join(e["label"][0].lower() + e["label"][1:] for e in up) + "." if up else "Chưa có yếu tố rõ ràng, cần trao đổi để tìm hiểu."),
                reasons=[dict(text=_reason(e), evidence_ids=[e["id"]]) for e in up[:4]] or [dict(text="Mức ưu tiên cao trong danh sách của SAGE.", evidence_ids=["E1"])],
                actions=sorted(acts, key=lambda a: a["follow_up_days"]), questions_for_student=qs[:4], missing_info=list(dict.fromkeys(miss)))
