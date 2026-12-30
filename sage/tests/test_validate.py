"""Bước 4: luật kiểm tra dự thảo (không gọi mạng)."""
import copy
from decision_support import validate as v
from tests.test_generate import GOOD, PACK

KB = v.load_docs()
OK = dict(copy.deepcopy(GOOD), summary="Sinh viên thuộc top 9%, nhóm tương tự có tỷ lệ 87,3%.", reasons=[dict(text="Đạt 2 học phần, mức thường gặp là 5, trong học kỳ 1.", evidence_ids=["E5"])])
def kinds(o, arm="fullkb", pack=PACK): return {k for k, _ in v.check(o, pack, arm, KB)}


def test_clean_draft_passes(): assert kinds(OK) == set()


def test_each_rule():
    def ch(**k): return dict(copy.deepcopy(OK), **k)
    assert kinds(ch(summary="Còn 7 học phần chưa đạt.")) == {"so"}
    assert kinds(ch(summary="Mức phổ biến là 5 phần trăm.")) == {"don_vi"}
    assert kinds(ch(summary="Đạt ít, mức thường gặp là 2.")) == {"thuong_gap"}
    assert kinds(ch(missing_info=["Tình hình sức khỏe"])) == {"cam"} and kinds(ch(summary="Độ dốc giảm.")) == {"thuat_ngu"}
    a = copy.deepcopy(OK["actions"]); a[0]["kb_ids"] = ["E5"]; assert kinds(ch(actions=a)) == {"ma"} and kinds(OK, "nokb") == {"ma"}
    a = copy.deepcopy(OK["actions"]); a[0]["description"] = "Đề nghị trừ điểm rèn luyện."; assert kinds(ch(actions=a)) == {"phat"}
    p = copy.deepcopy(PACK); p["evidence"][4]["direction"] = "lowers"; assert kinds(OK, pack=p) == {"ly_do"}


def test_no_false_alarm():
    s = "Thấp hơn mức thông thường (sử dụng 2 loại). Thấp hơn mức thường gặp với 2 học phần."
    assert kinds(dict(OK, summary=s)) == set()
    a = copy.deepcopy(OK["actions"]); a[0].update(description="Hủy học phần mất 50% hoặc 100% học phí.", kb_ids=["PKA-29"]); assert kinds(dict(OK, actions=a)) == set()


def test_notes():
    p = copy.deepcopy(PACK); p["evidence"][4]["observations"][0]["label"] = "Đang có khoản nợ với trường"
    assert [i for i, _ in v.notes(OK, p, "fullkb")] == ["PKA-40", "PKA-24"] and v.notes(OK, p, "nokb") == [] and v.notes(OK, PACK, "fullkb") == []
    a = copy.deepcopy(OK["actions"]); a[0]["description"] = "Hướng dẫn hủy học phần."; assert [i for i, _ in v.notes(dict(OK, actions=a), PACK, "fullkb")] == ["PKA-36"]
    assert all(i in KB for i in ("PKA-01", "PKA-24", "PKA-30", "PKA-36", "PKA-40"))


def test_wrong_direction_and_pronoun():
    p = copy.deepcopy(PACK); p["evidence"][4]["observations"].append(dict(label="Số ngày kể từ lần hoạt động gần nhất", value=21, typical=2)); k = lambda s: kinds(dict(OK, summary=s), pack=p)
    assert k("Đã 21 ngày, thấp hơn đáng kể so với mức thông thường.") == {"so_sanh"} and k("Đã 21 ngày, cao hơn mức thường gặp là 2 ngày.") == set()
    assert k("Đạt 2 học phần trên tổng số 21, thấp hơn mức thường gặp.") == set()
    assert kinds(dict(OK, questions_for_student=["Bạn gặp khó khăn gì?"])) == {"xung_ho"} and kinds(dict(OK, questions_for_student=["Em có hỏi bạn bè không?"])) == set()


def test_odd_characters_and_group_only_reason():
    assert kinds(dict(OK, summary="Không được côngنام điểm.")) == {"ky_tu"} and kinds(dict(OK, summary="Nghỉ học tạm thời – “đủ điều kiện” ở Đại học, từ 90% trở lên.".replace("90%", "9%"))) == set()
    g = [e["id"] for e in PACK["evidence"] if e["type"] == "group_risk"][:1]; assert kinds(dict(OK, reasons=[dict(text="Nhóm có tỷ lệ cao.", evidence_ids=g)])) == {"ly_do"}


def test_debt_note_not_repeated_when_draft_already_says_it():
    p = dict(evidence=[dict(id="E5", type="model_factor", observations=[dict(label="Đang có khoản nợ với trường", value=True)])])
    t = "Hỏi cán bộ quản lý lớp về gia hạn, nếu không được gia hạn thì không đủ điều kiện tham gia nhóm học, dự thi các học phần."
    a = dict(description=t, conditions_to_check=[], kb_ids=["PKA-40"])
    assert v.notes(dict(summary="", actions=[a]), p, "a4") == [] and len(v.notes(dict(summary="", actions=[dict(a, description="Hỏi về học phí.")]), p, "a4")) == 2


def test_low_pass_rate_reminds_to_check_academic_warning():
    f = lambda reg, ok: dict(evidence=[dict(id="E5", type="model_factor", observations=[dict(label="Số học phần đăng ký học kỳ 1", value=reg), dict(label="Số học phần đạt học kỳ 1", value=ok)])])
    o = lambda t: dict(summary=t, actions=[]); ids = lambda *a: [i for i, _ in v.notes(*a)]
    assert ids(o("Học lại."), f(6, 0), "a4") == ["PKA-01"] and ids(o("Học lại."), f(6, 2), "a4") == ["PKA-01"]
    assert ids(o("Học lại."), f(6, 3), "a4") == [] and ids(o("Học lại."), f(0, 0), "a4") == [] and ids(o("Kiểm tra diện cảnh báo học tập."), f(6, 0), "a4") == [] and ids(o("Học lại."), f(6, 0), "nokb") == []
