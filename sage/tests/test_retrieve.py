"""Bước 3: truy xuất tài liệu theo tình huống (không gọi mạng)."""
import json
from decision_support import generate as g
from decision_support.retrieve import K_MAX, needs, retrieve, tokens
from decision_support.validate import load_docs

DOCS = list(load_docs().values())


def pack(*factors):
    """factors: (mã yếu tố, giá trị, thường gặp)"""
    ev = [dict(id=f"E{5 + i}", type="model_factor", factor=f, direction="raises", strength=.5 - i / 10, observations=[dict(label="x", value=v, typical=t)]) for i, (f, v, t) in enumerate(factors)]
    return dict(case_id="UC-1", cutoff="sau học kỳ 1", evidence=ev, limitations=[])


def test_needs():
    assert needs(pack(("finance", True, None), ("results", 2, 5))) == ["finance", "failed"] and needs(pack(("activity", 0, 3), ("activity_trend", -1, 0))) == ["online"]
    assert needs(pack(("study_load", 0, 6))) == ["load_zero"] and needs(pack(("study_load", 8, 6))) == ["load_high"] and needs(pack(("study_load", 4, 6))) == ["load_low"]
    assert needs(pack(("results", 0, 5), ("study_load", 0, 6))) == ["load_zero"] and needs(pack()) == ["unclear"]


def test_expected_documents():
    r = lambda *f: set(retrieve(pack(*f), DOCS))
    assert {"PKA-40", "PKA-24", "PKA-26"} <= r(("finance", True, None)) and {"PKA-03", "PKA-39", "PKA-28"} <= r(("results", 1, 5))
    assert {"PKA-35", "PKA-36"} <= r(("study_load", 8, 6)) and {"PKA-35", "PKA-30"} <= r(("study_load", 0, 6)) and {"PKA-39", "PKA-21"} <= r(("activity", 0, 3))
    both = retrieve(pack(("finance", True, None), ("results", 0, 5)), DOCS); assert {"PKA-40", "PKA-03"} <= set(both[:2]) and len(both) <= K_MAX == 8


def test_never_retrieved():
    for f in ([], [("results", 0, 5)], [("finance", True, None)], [("activity", 0, 3)], [("study_load", 8, 6)]):
        x = retrieve(pack(*f), DOCS); assert "PKA-17" not in x and (f == [] or not {"PKA-10", "PKA-12"} & set(x)); assert x == retrieve(pack(*f), DOCS[::-1]) and x
    assert "PKA-02" not in retrieve(pack(("study_load", 8, 6)), DOCS)


def test_tokens_and_arm_docs():
    assert tokens("Học lại, gia hạn") == ["học", "lại", "học_lại", "gia", "hạn", "gia_hạn"]
    kb = g.load_kb(); p = pack(("finance", True, None)); d = g.docs_for(p, "rag", kb)
    assert g.docs_for(p, "nokb", kb) == [] and g.docs_for(p, "fullkb", kb) is kb and [x["doc_id"] for x in d] == retrieve(p, DOCS) and "support_types" not in d[0]
