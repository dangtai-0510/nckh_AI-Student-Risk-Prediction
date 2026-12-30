"""Dựng kho tri thức Phenikaa: lấy đoạn trích NGUYÊN VĂN từ sổ tay sinh viên (file llms-full.txt tải từ sotaysv.phenikaa-uni.edu.vn).
Sổ tay chia làm 2 phần: .../home/llms-full.txt và .../home/llms-full.txt/1; đưa cả hai vào theo thứ tự.
Dùng: python -m decision_support.build_kb <phần 1> <phần 2>   -> decision_support/kb/phenikaa_kb.json
Văn bản ngoài sổ tay (quy chế đào tạo, thủ tục của Ban Đào tạo, quy chế công tác sinh viên) chép nguyên văn trong kb/sources/*.md và được đọc tự động.
File sổ tay gốc không đưa vào repo; mã sha256 của nó được ghi lại để biết kho dựng từ bản nào."""
import hashlib, html, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARDS = HERE / "kb" / "cards.json"; KB = HERE / "kb" / "phenikaa_kb.json"


def clean(t):
    """Chỉ bỏ ký hiệu định dạng của GitBook/markdown, không đổi chữ."""
    t = re.sub(r"<figure>.*?</figure>", "", t, flags=re.S); t = re.sub(r"\{%.*?%\}", "", t)
    cell = lambda m: re.sub(r"(<br>|</p>\s*(?=<p>))", " ", m.group(0)).replace("</p>", "")       # ô bảng: giữ trên một dòng
    t = re.sub(r"<td[^>]*>.*?</td>", cell, t, flags=re.S); t = re.sub(r"(?m)^\|.*$", cell, t)
    t = re.sub(r"</t[dh]><t[dh][^>]*>", " | ", t); t = re.sub(r"</tr>|<br>|</p>", "\n", t); t = re.sub(r"<(https?://[^>]+|[^>\s]+@[^>\s]+)>", r"\1", t)
    t = re.sub(r"</?[a-zA-Z][^>]*>", "", t); t = html.unescape(t); t = re.sub(r"\[\*?([^\]]*?)\*?\]\([^)]*\)", r"\1", t)
    t = re.sub(r"\\([-+.&*#_])", r"\1", t).replace("**", "").replace("*", "").replace("🡪", "->").replace("\xa0", " ")
    return "\n".join(x for x in (re.sub(r"[ \t]+", " ", l).strip() for l in t.splitlines()) if x and not re.fullmatch(r"[|\-: ]+", x))


def sections(raw):
    """tiêu đề -> nội dung; mỗi trang trong file bắt đầu bằng một dòng '# ...'"""
    out = {}
    for part in re.split(r"(?m)^# ", raw)[1:]:
        h, _, body = part.partition("\n"); h = re.sub(r"\s+", " ", html.unescape(h)).strip(); out.setdefault(h, []).append(clean(body))
    return out


def excerpt(sec, c):
    body = sec[c["heading"]]; assert len(body) == 1, f"{c['doc_id']}: tiêu đề bị trùng"
    lines = [l for l in body[0].splitlines() if not l.startswith("Nguồn: ")]; keep = c.get("lines_containing")
    if keep:
        got = []
        for k in keep:
            m = [l for l in lines if k in l]; assert m, f"{c['doc_id']}: không thấy '{k}'"; got += [l for l in m if l not in got]
        lines = [l for l in lines if l in got]
    return "\n".join(lines)


def nums(t): return set(re.findall(r"\d+(?:[.,]\d+)?", t))


def main(*paths):
    raw = "\n".join(Path(p).read_text(encoding="utf-8") for p in [*paths, *sorted((HERE / "kb" / "sources").glob("*.md"))]); sec = sections(raw); docs = []
    for c in json.loads(CARDS.read_text(encoding="utf-8")):
        d = {k: v for k, v in c.items() if k not in ("heading", "lines_containing", "extra")}
        if c["heading"]:
            t = "\n".join([excerpt(sec, c)] + [excerpt(sec, dict(c, **x)) for x in c.get("extra", [])]); d["text"] = t; d["verified_against_original"] = True
            full = "\n".join(sec[c["heading"]]) + "\n" + c["title"]
            bad = {n for n in nums((c.get("applies_only_if") or "") + " " + (c.get("legal_basis") or "")) if n not in nums(full) and n.replace(",", ".") not in nums(full)
                   and n.lstrip("0") not in {x.lstrip("0") for x in nums(full)}}
            assert not bad, f"{c['doc_id']}: số không có trong bản gốc {bad}"
        else: d["verified_against_original"] = False
        docs.append(d)
    KB.write_text(json.dumps(dict(source="Sổ tay sinh viên Đại học Phenikaa (https://sotaysv.phenikaa-uni.edu.vn/home, lấy 2026-12-26), Quy chế đào tạo trình độ đại học số 1528/QĐ-ĐHP-ĐT ngày 20/04/2026, Thủ tục 1, 3 của Ban Đào tạo và Quy chế công tác sinh viên số 4705/QĐ-ĐHP-CTSV&KN ngày 27/11/2026 (lấy 2026-12-30)", retrieved="2026-12-30",
                                  source_sha256=hashlib.sha256(raw.encode()).hexdigest(), documents=docs), ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(docs), "mục;", sum(d["verified_against_original"] for d in docs), "mục trích nguyên văn;", "chưa đối chiếu:", [d["doc_id"] for d in docs if not d["verified_against_original"]])


if __name__ == "__main__": main(*sys.argv[1:])
