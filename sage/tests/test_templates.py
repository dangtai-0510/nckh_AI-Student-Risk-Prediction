"""A1: mẫu cố định (không gọi mạng, không dùng LLM)."""
from decision_support import templates as t
from decision_support.generate import SCHEMA, WHO, ACTIONS
from decision_support.retrieve import NEEDS
from decision_support.validate import check, load_docs
from tests.test_retrieve import pack

KB = load_docs()


def full(*f):
    p = pack(*f); p["evidence"] = [dict(id="E1", type="priority", top_percent=9, cohort_size=885)] + p["evidence"]
    for e in p["evidence"][1:]: e["label"] = "Kết quả học kỳ 1"; e["observations"][0]["label"] = "Số đo"
    return p


def test_every_need_has_valid_template():
    assert set(t.T) == set(NEEDS)
    for acts, q, m in t.T.values():
        assert q.endswith("?") and m and all(a[0] in ACTIONS and a[2] in WHO and set(a[3]) <= set(KB) and 1 <= a[5] <= 60 for a in acts)


def test_build_matches_llm_schema_and_passes_rules():
    for f in ([], [("finance", True, None), ("results", 0, 5)], [("activity", 0, 3), ("submission", 1, 0), ("study_load", 8, 6)], [("study_load", 0, 6)]):
        p = full(*f); o = t.build(p); assert set(o) == set(SCHEMA["properties"]) and 1 <= len(o["actions"]) <= 4 and 1 <= len(o["reasons"]) <= 4
        assert set(o["actions"][0]) == set(SCHEMA["properties"]["actions"]["items"]["properties"]) and check(o, p, "a1", KB) == [] and o == t.build(p)
