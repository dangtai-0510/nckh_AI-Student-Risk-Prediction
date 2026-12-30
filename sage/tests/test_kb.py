"""Kho tri thức: mã không trùng, có nguồn, và các điều kiện quan trọng có trong đoạn trích."""
import json
from decision_support.build_kb import KB, clean, sections

D = {d["doc_id"]: d for d in json.loads(KB.read_text(encoding="utf-8"))["documents"]}


def test_ids_and_sources():
    assert len(D) == 41 and all(d["verified_against_original"] for d in D.values()) and all((d["url"] or "").startswith(("https://sotaysv.phenikaa-uni.edu.vn/", "https://qldtbeta.phenikaa-uni.edu.vn/", "https://phenikaa-uni.edu.vn/")) or d.get("source_file") for d in D.values()) and all( d["text"] and d["support_types"] for d in D.values())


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


def test_training_regulation_1528():
    ids = ["PKA-01", "PKA-02", "PKA-03"] + [f"PKA-{i}" for i in range(35, 42)]; T = {i: D[i]["text"] for i in ids}
    assert all("1528/QĐ-ĐHP-ĐT" in D[i]["legal_basis"] and "Nguồn:" not in T[i] for i in ids)
    assert "Lần thứ 2 liên tiếp" in T["PKA-02"] and "vượt quá 2 lần" not in T["PKA-02"] and "không giới hạn số lần đăng ký học lại" in T["PKA-03"]
    assert all(s in T["PKA-35"] for s in ("tối thiểu 12 tín chỉ", "tối đa 24 tín chỉ", "tối thiểu 08", "tối đa 16")) and "hết tuần thứ 02" in T["PKA-36"] and "50% học phí" in T["PKA-36"]
    assert "tối thiểu 01 học kỳ" in T["PKA-37"] and "tối đa là 01 năm học" in T["PKA-37"] and "100% các hoạt động" in T["PKA-38"] and "không được xét gia hạn" in T["PKA-40"] and "10 ngày làm việc" in T["PKA-41"]
    assert all(x in D for d in D.values() for x in d.get("see_also", []))


def test_student_affairs_regulation():
    a, b, c = (D[f"PKA-{i}"] for i in (32, 33, 34)); assert all("4705/QĐ-ĐHP-CTSV&KN" in d["legal_basis"] and "Nguồn:" not in d["text"] for d in (a, b, c))
    assert "chậm tiến độ" in a["text"] and "vay vốn ưu đãi" in b["text"] and "Khởi nghiệp" in b["text"] and "Nghỉ học tạm thời" in c["text"]
    assert not any("buộc thôi học" in d["text"].lower() for d in (a, b, c))      # không đưa khung kỷ luật vào kho


def test_sections_and_clean():
    s = sections("# A\n\n\\-   x **y**&#x20;\n\n# B\n<table><tr><td>1<br>2</td><td>3</td></tr></table>")
    assert s["A"] == ["- x y"] and s["B"] == ["1 2 | 3"] and clean("{% endcode %}") == ""
