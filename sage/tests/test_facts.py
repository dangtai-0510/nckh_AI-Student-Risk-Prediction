"""Số đo diễn đạt bằng lời và luật bắt lỗi xu hướng, so sánh, nói điều hồ sơ không nêu (không gọi mạng)."""
import copy
from decision_support import facts as f, validate as v
from tests.test_generate import GOOD


def pack(factor, *obs, extra=()):
    ev = [dict(id="E1", type="priority", top_percent=9, cohort_size=885), dict(id="E3", type="group_profile", items=[dict(label="Số ngày kể từ lần hoạt động gần nhất", group=10.0, all_students=2.0)]),
          dict(id="E5", type="model_factor", factor=factor, label="L", direction="raises", strength=.4, observations=[dict(label=l, value=a, typical=b) for l, a, b in obs])]
    return dict(case_id="OU-1", cutoff="ngày 28 của học phần", evidence=ev, limitations=[])


def kinds(t, p, where="summary"):
    o = dict(copy.deepcopy(GOOD), summary="Cần trao đổi.", actions=[dict(GOOD["actions"][0], kb_ids=[])]); o["reasons"] = [dict(text=t, evidence_ids=["E5"])]; return {k for k, _ in v.check(o, p, "nokb", {})}


LAST, D14, RES = "Số ngày kể từ lần hoạt động gần nhất", "Số ngày có hoạt động trong 14 ngày gần nhất", "Số loại tài nguyên đã dùng"
UP, DOWN = pack("activity_trend", (f.SLOPE, .8, -.04), (f.CV, 1.5, 1.0)), pack("activity_trend", (f.SLOPE, -.8, -.04), (f.CV, 1.5, 1.0))


def test_say():
    s = lambda l, a, b=None: f.say(dict(label=l, value=a, typical=b))
    assert s(f.SLOPE, .8, 0)[1] == "tăng dần" and s(f.SLOPE, -.8, 0)[1] == "giảm dần" and s(f.SLOPE, .05, 0)[1] == "gần như không đổi"
    assert s(f.EARLY, -7.0, 1.0)[1:] == ("nộp muộn 7 ngày", "nộp sớm 1 ngày", "muộn hơn mức thường gặp") and s(f.EARLY, 0.0, 2.0)[1].startswith("đúng hạn") and s(f.EARLY, "không có dữ liệu", 2.0)[1] == "chưa nộp bài nào"
    assert s(f.GRADE, 0.0, 12.27)[1].startswith("không có") and s(f.GRADE, 12.2, 12.27)[3] == "ngang mức thường gặp" and s("Đã đóng học phí đúng hạn", False)[1:] == ("không", None, None)


def test_lines_show_only_adverse_numbers():
    e = pack("activity", (D14, 3, 6), (LAST, 1, 2))["evidence"][2]; assert f.lines(e) == [f"{D14}: 3 (thường gặp 6)"] and f.lines(dict(id="E1")) == []


def test_trend_rule():
    assert kinds("Hoạt động trên hệ thống giảm dần qua các tuần.", UP) == {"xu_huong"} and kinds("Hoạt động trên hệ thống giảm dần qua các tuần.", DOWN) == set()
    assert kinds("Mức độ hoạt động trên hệ thống giảm.", pack("activity", (D14, 3, 6))) == {"xu_huong"} and kinds("Hoạt động tăng dần.", DOWN) == {"xu_huong"}
    assert kinds("Trao đổi việc giảm khối lượng học tập.", UP) == set()


def test_group_data_and_comparison_rules():
    miss = pack("submission", ("Số bài đến hạn chưa nộp", 1, 0))
    assert kinds("Số ngày kể từ lần hoạt động gần nhất cao hơn mức thường gặp.", miss) == {"khong_co"} and kinds("Có bài đến hạn chưa nộp.", miss) == set()
    assert kinds("Mức đa dạng khi dùng tài nguyên thấp hơn mức phổ biến.", pack("resource_use", (RES, 7, 6))) == {"so_sanh"} and kinds("Số loại tài nguyên thấp hơn mức phổ biến.", pack("resource_use", (RES, 4, 6))) == set()
    a = pack("activity", (D14, 3, 6), ("Số tuần không có hoạt động (trên 4 tuần)", 2, 0)); assert kinds("Số ngày có hoạt động trong 2 tuần gần nhất ít hơn mức thường gặp.", a) == set()
    assert kinds("Điểm trung bình các học phần đạt thấp hơn mức thường gặp.", pack("results", (f.PASSED, 0, 5), (f.GRADE, 0.0, 12.27))) == {"so_sanh"}


def test_condition_agreement_and_due_count_rules():
    p = pack("submission", ("Số bài đánh giá đã đến hạn", 1, 1), ("Số bài đến hạn chưa nộp", 1, 0))
    assert kinds("Số bài đánh giá đến hạn cao hơn mức thường gặp.", p) == {"so_sanh"} and kinds("Số bài đánh giá đến hạn chưa nộp cao hơn mức thường gặp.", p) == set() and kinds("Mức độ tin cậy dự báo cao.", p) == {"e4"}
    o = dict(copy.deepcopy(GOOD), summary="Cần trao đổi.", reasons=[dict(text="Có bài chưa nộp.", evidence_ids=["E5"])]); a = o["actions"][0]; a["kb_ids"] = []
    for t, k in (("Không được dự thi nếu không nộp đúng hạn hoặc không được xét gia hạn.", {"dieu_kien"}), ("Không được dự thi nếu không nộp đúng hạn và không được xét gia hạn.", set())):
        a["description"] = t; assert {x for x, _ in v.check(o, p, "nokb", {})} == k
    assert [i for i, _ in v.notes(dict(o, actions=[dict(a, description="Trao đổi.")]), pack("finance", ("Đã đóng học phí đúng hạn", False, None), ("Đang có khoản nợ với trường", False, None)), "a4")] == ["PKA-40", "PKA-24"]


def test_llm_input_has_no_comparison_for_plain_counts():
    e = f.for_llm(dict(evidence=[dict(id="E4", type="agreement", level="low", range=.4)] + pack("submission", ("Số bài đánh giá đã đến hạn", 1, 1))["evidence"][2:]))
    assert e[0] == dict(id="E4", type="agreement", muc_thong_nhat="thấp") and "so_sanh" not in e[1]["observations"][0]
