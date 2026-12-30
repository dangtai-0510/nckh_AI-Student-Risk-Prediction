"""Bước 3 của hướng A: chọn vài mục trong kho tri thức đúng với tình huống của từng sinh viên (phần truy xuất của RAG).

Cách làm: gói bằng chứng -> tình huống cần hỗ trợ (luật) -> câu truy vấn + loại hỗ trợ -> lọc theo support_types -> xếp hạng BM25 -> lấy K mục mỗi tình huống.
Chạy trên máy, không gọi mạng, cùng đầu vào luôn ra cùng kết quả.

Dùng (từ thư mục sage/): python -m decision_support.retrieve            # xem mục được chọn cho 10 hồ sơ thử"""
import json, math, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
K, K_MAX = 4, 8                      # số mục mỗi tình huống, số mục tối đa cho một sinh viên
K1, B, TITLE_WEIGHT = 1.5, .75, 3

SUP, REG, FIN = "academic_support", "academic_regulation", "finance"
NEEDS = {   # tình huống: (tên, câu truy vấn, loại hỗ trợ được phép)
    "finance": ("chưa đóng học phí hoặc đang nợ học phí", "nợ học phí, chưa nộp học phí đúng hạn, thủ tục gia hạn nộp học phí, thắc mắc về học phí, vay vốn", {FIN}),
    "failed": ("có học phần không đạt", "học phần không đạt, đăng ký học lại, học cải thiện điểm, cảnh báo học tập, giảng viên hướng dẫn tự học và phương pháp học tập", {SUP, REG}),
    "load_zero": ("số học phần đăng ký bằng 0", "không đăng ký học phần, khối lượng học tập tối thiểu, đăng ký bổ sung học phần, nghỉ học tạm thời", {SUP, REG}),
    "load_high": ("đăng ký nhiều hơn mức thường gặp", "khối lượng học tập tối đa mỗi học kỳ, rút bớt học phần đã đăng ký, tư vấn lộ trình đăng ký học phần", {SUP}),
    "load_low": ("đăng ký ít hơn mức thường gặp", "khối lượng học tập tối thiểu mỗi học kỳ, đăng ký bổ sung học phần, tư vấn lộ trình đăng ký học phần", {SUP}),
    "exam": ("ít dự hoặc bỏ đánh giá", "vắng thi, hoãn thi, thi bổ sung, điều kiện dự thi kết thúc học phần", {SUP, REG}),
    "submission": ("thiếu bài hoặc nộp sát hạn", "nộp bài tập, bài kiểm tra, hoàn thành nhiệm vụ học tập đúng tiến độ, quản lý thời gian, giảng viên giải đáp thắc mắc khi làm bài tập", {SUP}),
    "online": ("ít hoạt động trên hệ thống học trực tuyến", "hệ thống học tập trực tuyến, truy cập hệ thống, hoạt động học tập bắt buộc, giảng viên hướng dẫn tự học, quản lý thời gian", {SUP}),
    "repeat": ("đã học học phần này trước đây", "học lại nhiều lần, học phần không đạt, học phần tương đương hoặc thay thế, giảng viên hướng dẫn phương pháp học tập", {SUP, REG}),
    "unclear": ("không có yếu tố rõ ràng", "cố vấn học tập tư vấn, trao đổi về kế hoạch và phương pháp học tập", {SUP, "contact_advisor"})}
ONLINE = {"activity", "activity_trend", "resource_use", "pre_course"}


def needs(pack):
    """Tình huống cần hỗ trợ, xếp theo mức đóng góp của yếu tố TreeSHAP làm tăng nguy cơ."""
    out = []
    for e in sorted((e for e in pack["evidence"] if e["type"] == "model_factor" and e["direction"] == "raises"), key=lambda e: -e["strength"]):
        f = e["factor"]; o = {x["label"]: x for x in e["observations"]}
        if f in ("finance", "submission"): n = f
        elif f in ONLINE: n = "online"
        elif f == "results": n = "failed"
        elif f == "assessment": n = "exam"
        elif f == "study_history": n = "repeat"
        elif f == "study_load":
            x = next(iter(o.values())); n = "load_zero" if x["value"] == 0 else "load_high" if x["value"] > x["typical"] else "load_low"
        else: continue
        if n not in out: out.append(n)
    if "load_zero" in out and "failed" in out: out.remove("failed")      # không đăng ký thì chưa có học phần để học lại
    return out or ["unclear"]


def tokens(s):
    """Âm tiết và cặp âm tiết liền nhau (phần lớn từ tiếng Việt có hai âm tiết, ví dụ 'học lại', 'gia hạn')."""
    out = []
    for part in re.split(r"[^\w\s]+", s.lower()):
        w = re.findall(r"\w+", part); out += w + [f"{a}_{b}" for a, b in zip(w, w[1:])]
    return out


class Index:
    def __init__(self, docs):
        self.docs = docs; self.tf = [Counter(tokens(" . ".join([d["title"]] * TITLE_WEIGHT + [d.get("applies_only_if") or "", d.get("must_mention") or "", d["text"]]))) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]; self.avg = sum(self.len) / len(docs); df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (len(docs) - n + .5) / (n + .5)) for w, n in df.items()}

    def score(self, q):
        q = set(tokens(q))
        return [sum(self.idf[w] * t[w] * (K1 + 1) / (t[w] + K1 * (1 - B + B * n / self.avg)) for w in q if w in t) for t, n in zip(self.tf, self.len)]


def blocked(pack):
    """Mục không bao giờ đưa vào, hoặc dữ liệu cho thấy sinh viên không đủ điều kiện."""
    out = {"PKA-17"}                                  # tham vấn tâm lý: chỉ cố vấn quyết định sau khi trao đổi
    if {"failed", "finance", "load_zero"} & set(needs(pack)): out |= {"PKA-10", "PKA-12"}      # miễn giảm theo kết quả học, học bổng: cần kết quả tốt và nộp học phí đúng hạn
    return out


def retrieve(pack, docs, k=K, k_max=K_MAX, use_types=True):
    """Danh sách mã tài liệu, lấy xen kẽ giữa các tình huống để tình huống nào cũng có tài liệu."""
    ix = Index(docs); no = blocked(pack); lists = []
    for n in needs(pack):
        _, q, types = NEEDS[n]; s = ix.score(q)
        r = sorted((i for i, d in enumerate(docs) if s[i] > 0 and d["doc_id"] not in no and (not use_types or types & set(d["support_types"]))), key=lambda i: (-s[i], docs[i]["doc_id"]))
        lists.append([docs[i]["doc_id"] for i in r[:k]])
    out = []
    for j in range(k):
        for l in lists:
            if j < len(l) and l[j] not in out and len(out) < k_max: out.append(l[j])
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from decision_support.generate import dev_cases
    docs = json.loads((HERE / "kb" / "phenikaa_kb.json").read_text(encoding="utf-8"))["documents"]; T = {d["doc_id"]: d["title"] for d in docs}
    cases = json.loads((HERE.parent / "results" / "evidence" / "pilot_cases.json").read_text(encoding="utf-8"))
    for c in dev_cases(cases, 10):
        print(f"\n{c['case_id']}: " + "; ".join(NEEDS[n][0] for n in needs(c)))
        for i in retrieve(c, docs): print(f"   {i}  {T[i]}")


if __name__ == "__main__": main()
