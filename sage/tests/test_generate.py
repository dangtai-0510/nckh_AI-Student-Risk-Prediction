"""Bước 2: prompt không lộ thông tin nội bộ, đọc được trả lời, xử lý lỗi API (không gọi mạng)."""
import json
import pytest
from decision_support import generate as g, validate, view

PACK = dict(case_id="UC-00001", dataset="uci", cutoff="sau học kỳ 1", tier="top10", alert=True, alert_rate=.49, uses_scores=True, schema_version="1.0", limitations=["giới hạn"], evidence=[
    dict(id="E1", type="priority", top_percent=9, cohort_size=885), dict(id="E2", type="group_risk", colour="red", value=.873, group_size_train=393, note="n"),
    dict(id="E3", type="group_profile", items=[dict(label="a", group=.4, all_students=.8)]), dict(id="E4", type="agreement", level="medium", range=.2),
    dict(id="E5", type="model_factor", factor="finance", label="Học phí", direction="raises", strength=.35, observations=[dict(label="Đang nợ", value=True), dict(label="Số học phần đạt", value=2, typical=5)])])
GOOD = dict(summary="s", reasons=[dict(text="<b>r</b>", evidence_ids=["E5"])], actions=[dict(action_type="finance_referral", description="d", who="co_van_hoc_tap", evidence_ids=["E5"], kb_ids=["PKA-24"], conditions_to_check=["c"], follow_up_days=7)],
            questions_for_student=["q"], missing_info=[])


def test_prompt_hides_internal_fields():
    for arm in ("nokb", "fullkb"):
        s, u = g.build_prompt(PACK, arm); case = u.split("GÓI BẰNG CHỨNG:\n")[1]
        assert not any(w in case for w in ("dataset", "uci", "UC-", "alert_rate", "tier")) and "SV-00001" in case
        assert ("PKA-29" in u) == (arm == "fullkb")


def test_parse_and_id_check():
    ok = dict(candidates=[dict(finishReason="STOP", content=dict(parts=[dict(text="nghĩ", thought=True), dict(text=json.dumps(GOOD))]))])
    d, _, fin = g.parse(ok); assert d == GOOD and fin == "STOP" and g.parse(dict(candidates=[]))[0] is None
    assert g.id_problems(d, PACK, "fullkb", {"PKA-24"}) == []
    assert len(g.id_problems(d, PACK, "nokb", {"PKA-24"})) == 1 and len(g.id_problems(d, PACK, "fullkb", set())) == 1


def test_retry_and_fallback(monkeypatch):
    seen = []; seq = [g.ApiError(429, "quota"), g.ApiError(400, "Unknown name responseFormat"), {"ok": 1}]
    def fake(model, data, key, timeout=0):
        seen.append(data["generationConfig"]); r = seq.pop(0)
        if isinstance(r, Exception): raise r
        return r
    monkeypatch.setattr(g, "post", fake); assert g.call("m", "s", "u", "k", sleep=lambda t: None) == {"ok": 1}
    assert "responseFormat" in seen[1] and "responseJsonSchema" in seen[2]
    monkeypatch.setattr(g, "post", lambda *a, **k: (_ for _ in ()).throw(g.ApiError(403, "x")))
    with pytest.raises(g.ApiError): g.call("m", "s", "u", "k", sleep=lambda t: None)


def test_view_escapes(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "OUT", tmp_path); monkeypatch.setattr(validate, "OUT", tmp_path); d = tmp_path / "m" / "v9" / "nokb"; d.mkdir(parents=True)
    (d / "UC-00001.json").write_text(json.dumps(dict(output=GOOD, id_problems=["p"], review_flags=["f"])), encoding="utf-8")
    t = view.render([PACK], "m", "v9").read_text(encoding="utf-8"); assert "&lt;b&gt;r" in t and "Chưa có kết quả" in t and "Top 9%" in t


def test_review_flags():
    f = g.review_flags(GOOD, PACK); assert f == ["còn 1 điều kiện phải xác minh"]
    low = json.loads(json.dumps(PACK)); low["evidence"][3]["level"] = "low"; low["evidence"].pop(); assert len(g.review_flags(GOOD, low)) == 3


def test_readable_labels_and_fix_prompt():
    s, u = g.build_prompt(PACK, "nokb"); assert "raises" not in u and "làm tăng nguy cơ" in u and PACK["evidence"][4]["direction"] == "raises"
    ev = g.readable([dict(type="model_factor", direction="lowers", observations=[dict(label="Độ dốc hoạt động theo tuần (âm = giảm dần)", value=-1.7, typical=-.1)])])
    assert ev[0]["direction"].startswith("yếu tố tốt") and "Độ dốc" not in ev[0]["observations"][0]["label"] and ev[0]["observations"][0]["value"] == -1.7
    f = g.fix_prompt("U", GOOD, [("thuat_ngu", "Lý do 1: độ dốc")]); assert f.startswith("U") and "Lý do 1: độ dốc" in f and "Viết lại toàn bộ JSON" in f
