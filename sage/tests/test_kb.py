"""Kho tri thức: mã không trùng, có nguồn, và các điều kiện quan trọng có trong đoạn trích."""
import json
from decision_support.build_kb import KB, clean, sections

D = {d["doc_id"]: d for d in json.loads(KB.read_text(encoding="utf-8"))["documents"]}


def test_ids_and_sources():
    assert len(D) == 31 and all(d["verified_against_original"] for d in D.values()) and all(d["url"].startswith(("https://sotaysv.phenikaa-uni.edu.vn/", "https://qldtbeta.phenikaa-uni.edu.vn/")) and d["text"] and d["support_types"] for d in D.values())


def test_key_conditions_are_verbatim():
    assert "dưới 0,80 đối với học kỳ đầu" in D["PKA-01"]["text"] and "lớn hơn 24 tín chỉ" in D["PKA-01"]["text"]
    assert "(GPA) > 3.2" in D["PKA-10"]["text"] and "không có học phần nào bị điểm F" in D["PKA-12"]["text"]
    assert "2,50 – 3,19 | 3,2 – 3,59" in D["PKA-12"]["text"] and "bảo lưu" in D["PKA-08"]["text"]


def test_routing():
    assert "quản lý lớp" in D["PKA-24"]["text"] and "gia hạn nộp học phí" in D["PKA-24"]["text"]
    assert "hoàn toàn tự nguyện" in D["PKA-17"]["text"] and "pucs@phenikaa-uni.edu.vn" in D["PKA-17"]["text"]


def test_procedures():
    a, b, c = (D[f"PKA-{i}"] for i in (29, 30, 31))
    assert "50% học phí" in a["text"] and "100% học phí" in a["text"] and "50%" in a["must_mention"] and "không mất phí" not in a["text"]
    assert "không mất phí hỗ trợ" in b["text"] and "50%" not in b["text"] and "tầng 5" in c["text"]


def test_sections_and_clean():
    s = sections("# A\n\n\\-   x **y**&#x20;\n\n# B\n<table><tr><td>1<br>2</td><td>3</td></tr></table>")
    assert s["A"] == ["- x y"] and s["B"] == ["1 2 | 3"] and clean("{% endcode %}") == ""
