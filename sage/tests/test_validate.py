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
