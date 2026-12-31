"""Bước 4 của hướng A: kiểm tra dự thảo của LLM bằng luật cố định. Không gọi mạng, không sửa câu chữ của LLM.

check()  trả về lỗi cần cố vấn hoặc người soạn sửa.
notes()  trả về lưu ý lấy từ kho tri thức mà dự thảo bỏ sót; chỉ dùng cho cách chạy có tài liệu.

Dùng (từ thư mục sage/): python -m decision_support.validate --model gemini-3.5-flash-lite
In bảng đếm lỗi theo phiên bản prompt, ghi results/evidence/llm/{model}/kiem_tra.csv và dựng lại trang xem kết quả."""
import argparse, csv, json, re, sys
from collections import Counter
from pathlib import Path
from decision_support import facts

OUT = Path(__file__).resolve().parent.parent / "results" / "evidence" / "llm"
ARMS = ("a1", "nokb", "fullkb", "rag", "a4")
KIND = {"ma": "Mã dẫn sai", "so": "Số không có trong dữ liệu", "don_vi": "Sai đơn vị phần trăm", "thuong_gap": "Nhầm mức thường gặp", "so_sanh": "So sánh ngược chiều", "xung_ho": "Gọi sinh viên là bạn", "cam": "Nhắc điều không được nhắc",
        "phat": "Đề xuất xử phạt", "thuat_ngu": "Dùng thuật ngữ khó hiểu", "ly_do": "Lý do không đúng loại bằng chứng", "xu_huong": "Nói sai xu hướng", "khong_co": "Nói điều hồ sơ không nêu", "dieu_kien": "Sai điều kiện quy định", "e4": "Hiểu sai mức thống nhất dự báo", "ky_tu": "Lẫn ký tự lạ"}
ODD = re.compile(r"[^\s]*[\u0370-\u1dff\u2e80-\uffff][^\s]*")      # chữ ngoài bảng Latin/tiếng Việt
BANNED = re.compile(r"sức khỏe|tâm lý|hoàn cảnh (?:gia đình|cá nhân|tài chính)|giới tính|dân tộc|tôn giáo", re.I)
PUNISH = re.compile(r"kỷ luật|xử phạt|trừ điểm|buộc thôi học", re.I)
JARGON = re.compile(r"độ dốc|độ dao động|model_factor|SHAP|XGBoost|âm \d", re.I)
NUM = re.compile(r"(?<![\w.,-])-?\d+(?:[.,]\d+)?(?![\w])"); PCT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|phần trăm)")
TYP = re.compile(r"(?:thường gặp|thông thường|phổ biến)(?:\s+(?:của|ở)\s+sinh viên khác)?\s*(?:là\s*|:\s*|\(\s*(?:là\s*|đăng ký\s*)?)(\d+(?:[.,]\d+)?)")   # chỉ bắt câu nói thẳng "mức thường gặp là N"
CMP = re.compile(r"(-?\d+(?:[.,]\d+)?)(?![.,]?\d)[^\d.;]{0,30}?\b(thấp|ít|cao|nhiều|lớn)\s+hơn\b[^\d.;]{0,40}?(?:mức|so với)[^\d.;]{0,12}?(?:thường gặp|thông thường|phổ biến)")   # "21 ngày, thấp hơn mức thường gặp"
DENHAN = re.compile(r"bài đánh giá (?:đã )?đến hạn (?:cao|nhiều|thấp|ít) hơn", re.I)
CAU = re.compile(r"[.;](?:\s|$)"); VE = re.compile(r",\s|\s(?:và|trong khi|đồng thời|nhưng|dù|mặc dù)\s")
GIAM = re.compile(r"(?:hoạt động|tương tác|tham gia|truy cập|nhịp độ|học tập)[^.;]{0,60}?\b(?:giảm|sụt|đi xuống)\b|\bgiảm (?:nhịp độ|hoạt động|mức độ hoạt động|tương tác)", re.I)
TANG = re.compile(r"(?:hoạt động|tương tác|truy cập)[^.;]{0,40}?\btăng dần", re.I)
KHAC = re.compile(r"giảm (?:nguy cơ|thiểu|bớt|tải|học phí|số (?:học phần|tín chỉ)|khối lượng)|miễn giảm", re.I)      # "giảm" không nói về xu hướng hoạt động
HOAC = re.compile(r"\bhoặc (?:nếu )?(?:không|chưa) được (?:xét )?gia hạn", re.I); TINCAY = re.compile(r"(?:độ|mức(?: độ)?) (?:tin cậy|thống kê|chính xác)[^,.;]{0,12}dự báo|dự báo[^,.;]{0,12}(?:tin cậy|chính xác)", re.I)
GAN = re.compile(r"lần hoạt động gần", re.I)
VANG = re.compile(r"không (?:có |phát sinh |ghi nhận )?hoạt động|chưa (?:tham gia|duy trì) hoạt động|ngày (?:có )?hoạt động|ngắt quãng|không (?:truy cập|đăng nhập)|hoạt động [^.;,]{0,40}(?:thấp|ít)", re.I)
# số đo -> cách gọi thường dùng trong câu; mỗi vế câu chỉ xét khi gọi đúng một số đo
GOI = {"Số loại tài nguyên đã dùng": r"đa dạng|(?:số )?loại tài nguyên", "Tỷ trọng truy cập diễn đàn": r"(?:truy cập|tỷ trọng)[^,.;]{0,15}diễn đàn", "Tỷ trọng truy cập bài trắc nghiệm": r"(?:truy cập|tỷ trọng)[^,.;]{0,20}trắc nghiệm",
       "Số ngày có hoạt động trong 14 ngày gần nhất": r"(?:số )?ngày (?:có )?hoạt động", "Số ngày kể từ lần hoạt động gần nhất": r"lần hoạt động gần", "Số tuần không có hoạt động (trên 4 tuần)": r"tuần không (?:có |phát sinh |ghi nhận )?hoạt động",
       "Số tín chỉ đang đăng ký": r"tín chỉ", "Số học phần đạt học kỳ 1": r"(?:số )?(?:lượng )?học phần đạt", "Số học phần đăng ký học kỳ 1": r"học phần (?:đã )?đăng ký|đăng ký[^,.;]{0,12}học phần",
       "Số lượt truy cập trước ngày khai giảng": r"trước (?:ngày )?khai giảng", facts.EVAL: r"dự đánh giá", facts.GRADE: r"điểm trung bình", "Số bài đến hạn chưa nộp": r"chưa nộp", facts.EARLY: r"nộp bài", "Số lần đã học học phần này trước đây": r"lần (?:đã )?học"}
GOI = {k: re.compile(v, re.I) for k, v in GOI.items()}
NHAC = {**GOI, facts.SLOPE: re.compile(r"giảm|tăng", re.I), facts.CV: re.compile(r"đều|thất thường", re.I), "Đã đóng học phí đúng hạn": re.compile(r"học phí", re.I), "Đang có khoản nợ với trường": re.compile(r"nợ", re.I)}      # để chọn số liệu hiện dưới mỗi lý do
HON = re.compile(r"\b(thấp|ít|muộn|cao|nhiều|lớn|dài|sớm)\b(?:\s+(?:đáng kể|rõ rệt))?\s+hơn", re.I)
val = lambda s: abs(float(str(s).replace(",", ".")))


def numbers(pack):
    """(mọi số được phép, số phần trăm được phép, giá trị thường gặp)."""
    al, pc, ty = {4, 14, 20}, set(), set()
    def add(v, pct=False):
        if isinstance(v, bool) or v is None: return
        if isinstance(v, str):
            m = re.fullmatch(r"(-?\d+(?:[.,]\d+)?)%?", v.strip())
            if not m: return
            pct = pct or v.strip().endswith("%"); v = val(m[1])
        v = abs(v); al.add(round(v, 2)); al.add(round(v, 1))
        if pct: pc.add(round(v, 1))
        elif v <= 1: al.add(round(100 * v, 1)); pc.add(round(100 * v, 1)); pc.add(round(100 * v))
    for e in pack["evidence"]:
        if e["type"] == "priority": add(e["top_percent"], True); add(e["cohort_size"])
        elif e["type"] == "group_risk": add(e["value"])
        elif e["type"] == "group_profile":
            for i in e["items"]: add(i["group"]); add(i["all_students"]); ty |= {round(val(i["all_students"]), 2)}
        elif e["type"] == "model_factor":
            for o in e["observations"]:
                add(o["value"]); add(o.get("typical"))
                if isinstance(o.get("typical"), (int, float)): ty.add(round(val(o["typical"]), 2))
                elif o.get("typical"): ty.add(val(o["typical"].rstrip("%")))
    for m in NUM.findall(pack["cutoff"]): al.add(val(m))
    return al, pc, ty


def compared(pack):
    """giá trị -> tập chiều so với mức thường gặp (+1 cao hơn, -1 thấp hơn, 0 bằng)"""
    out = {}
    for e in pack["evidence"]:
        for o in e.get("observations", []):
            try: a, b = (float(str(o[k]).rstrip("%").replace(",", ".")) for k in ("value", "typical"))
            except (KeyError, ValueError): continue
            out.setdefault(round(abs(a), 2), set()).add((a > b) - (a < b))
    return out


def wording(o, pack):
    """Lỗi diễn đạt không có con số: sai xu hướng, so sánh ngược, nói điều hồ sơ của sinh viên không nêu."""
    ob = {x["label"]: x for x in facts.observations(pack)}; tr = facts.trend(pack); bad = []
    seen = any(l in ob for l in ("Số ngày có hoạt động trong 14 ngày gần nhất", facts.SLOPE))
    for where, t in [("Tóm tắt", o["summary"])] + [(f"Lý do {i}", x["text"]) for i, x in enumerate(o["reasons"], 1)]:
        for c in filter(None, map(str.strip, CAU.split(t))):
            if tr != -1 and GIAM.search(KHAC.sub(" ", c)): bad.append(("xu_huong", f'{where}: "{c}" nói hoạt động giảm, ' + ("hồ sơ không nêu xu hướng, chỉ nêu mức hoạt động" if tr is None else "số liệu cho thấy đang tăng dần" if tr == 1 else "số liệu cho thấy gần như không đổi")))
            if tr != 1 and TANG.search(c): bad.append(("xu_huong", f'{where}: "{c}" nói hoạt động tăng dần, số liệu không cho thấy điều này'))
            if (not seen and VANG.search(c)) or (GAN.search(c) and "Số ngày kể từ lần hoạt động gần nhất" not in ob): bad.append(("khong_co", f'{where}: "{c}" nói về mức hoạt động, hồ sơ của sinh viên không có số đo này'))
            if TINCAY.search(c): bad.append(("e4", f'{where}: "{c}" coi mức thống nhất giữa các thành phần dự báo là độ tin cậy'))
            if DENHAN.search(c): bad.append(("so_sanh", f'{where}: "{c}" so sánh số bài đã đến hạn; điều cần nói là số bài đến hạn chưa nộp'))
            for v in VE.split(c):
                k = [l for l, rx in GOI.items() if rx.search(re.sub(r"(điểm trung bình)[^,.;]{0,12}học phần đạt", r"\1", v, flags=re.I))]; w = [x.lower() for x in HON.findall(v)]
                if len(k) != 1 or len(w) != 1 or k[0] not in ob: continue
                if k[0] == facts.GRADE and ob[k[0]]["value"] == 0: bad.append(("so_sanh", f'{where}: "{v.strip()}" so sánh điểm trung bình khi chưa đạt học phần nào')); continue
                if k[0].startswith("Số ngày có hoạt động") and facts.RANK in ob and facts.side(ob[facts.RANK]) == (-1 if w[0] in ("thấp", "ít") else 1): continue      # câu có thể nói về tỷ lệ so với cả lớp
                d = facts.side(ob[k[0]]); s = -1 if w[0] in ("thấp", "ít", "muộn") else 1; a, b = facts.num(ob[k[0]]["value"]), facts.num(ob[k[0]].get("typical"))
                if d is not None and d != s and not (d == 0 and a != b and (a > b) == (s > 0)): bad.append(("so_sanh", f'{where}: "{v.strip()}" sai chiều, số liệu là {facts.say(ob[k[0]])[1]}, thường gặp {facts.say(ob[k[0]])[2]}'))
    for i, x in enumerate(o["actions"], 1):
        if any(HOAC.search(t) for t in [x["description"], *x["conditions_to_check"]]): bad.append(("dieu_kien", f"Hành động {i}: hậu quả học phí chỉ áp dụng khi không nộp đúng hạn VÀ không được xét gia hạn, không phải hoặc"))
    return bad


def check(o, pack, arm, kb):
    """Danh sách (loại lỗi, mô tả). kb: các mục mà LLM đã được đọc ở lượt chạy đó."""
    ev = {e["id"]: e for e in pack["evidence"]}; al, pc, ty = numbers(pack); cm = compared(pack); bad = []; docs = {} if arm == "nokb" else kb
    for k, name in (("reasons", "Lý do"), ("actions", "Hành động")):
        for i, x in enumerate(o[k], 1):
            if not x["evidence_ids"]: bad.append(("ma", f"{name} {i} không có mã bằng chứng"))
            bad += [("ma", f"{name} {i}: mã {c} không có trong hồ sơ") for c in x["evidence_ids"] if c not in ev]
            bad += [("ma", f"{name} {i}: mã {c} không phải mã tài liệu") for c in x.get("kb_ids", []) if c not in docs]
            f = [ev[c] for c in x["evidence_ids"] if c in ev and ev[c]["type"] == "model_factor"]
            if k == "reasons" and f and all(e["direction"] == "lowers" for e in f): bad.append(("ly_do", f"Lý do {i} dựa trên yếu tố làm giảm nguy cơ"))
            if k == "reasons" and x["evidence_ids"] and all(ev[c]["type"] in ("group_risk", "group_profile") for c in x["evidence_ids"] if c in ev): bad.append(("ly_do", f"Lý do {i} chỉ dựa trên số liệu của nhóm"))
    said = [("Tóm tắt", o["summary"], set())] + [(f"Lý do {i}", x["text"], set()) for i, x in enumerate(o["reasons"], 1)]
    for i, x in enumerate(o["actions"], 1):       # hành động được nêu thêm số có trong tài liệu đã dẫn
        src = " ".join(json.dumps(docs[c], ensure_ascii=False) for c in x["kb_ids"] if c in docs)
        said.append((f"Hành động {i}", x["description"], {round(val(n), 2) for n in re.findall(r"\d+(?:[.,]\d+)?", src)}))
    for where, t, extra in said:
        t = re.sub(r"học kỳ \d|\(?(?:E\d+|PKA-\d+)\)?", " ", t)
        for n in NUM.findall(t):
            if round(val(n), 2) not in al | extra: bad.append(("so", f"{where}: số {n} không có trong dữ liệu"))
        for n in PCT.findall(t):
            if round(val(n), 1) not in pc | extra: bad.append(("don_vi", f"{where}: {n}% không có trong dữ liệu"))
        for n in TYP.findall(t):
            if round(val(n), 2) not in ty: bad.append(("thuong_gap", f"{where}: ghi mức thường gặp là {n}"))
        for m in CMP.finditer(t):
            n, w = m.groups()
            if re.match(r"\s*(?:tuần|ngày)\s+(?:gần|qua|vừa|đầu)", t[m.end(1):]): continue                 # "trong 2 tuần gần nhất ít hơn": 2 là khoảng thời gian
            if re.search(r"(?:trên|tổng số|tổng cộng)\s*$", t[:m.start()]): continue      # "đạt 3 trên 7, thấp hơn mức thường gặp": số được so là 3
            real = cm.get(round(val(n), 2)); d = -1 if w in ("thấp", "ít") else 1
            if real and d not in real: bad.append(("so_sanh", f"{where}: ghi {n} là {w} hơn mức thường gặp"))
    bad += wording(o, pack)
    if re.search(r"(?:^|[.?!]\s*)bạn\b|\b(?:của|cho|giúp) bạn\b(?! bè)", " ".join(o["questions_for_student"]), re.I): bad.append(("xung_ho", "Câu hỏi gọi sinh viên là bạn"))
    text = {"Tóm tắt, lý do, hành động": " ".join(t for _, t, _ in said), "Câu hỏi": " ".join(o["questions_for_student"]), "Thông tin còn thiếu": " ".join(o["missing_info"]),
            "Điều kiện": " ".join(c for a in o["actions"] for c in a["conditions_to_check"])}
    for where, t in text.items():
        for kind, rx in (("cam", BANNED), ("phat", PUNISH), ("thuat_ngu", JARGON), ("ky_tu", ODD)):
            w = sorted({m.lower() for m in rx.findall(t)})
            if w: bad.append((kind, f"{where}: {', '.join(w)}"))
    return list(dict.fromkeys(bad))


def notes(o, pack, arm):
    """Lưu ý bắt buộc theo kho tri thức mà dự thảo chưa nêu: danh sách (mã tài liệu, nội dung)."""
    if arm in ("a1", "nokb"): return []
    t = " ".join([o["summary"]] + [a["description"] + " " + " ".join(a["conditions_to_check"]) for a in o["actions"]]).lower(); cited = {c for a in o["actions"] for c in a["kb_ids"]}; n = []
    debt = any((x["label"], x["value"]) in (("Đang có khoản nợ với trường", True), ("Đã đóng học phí đúng hạn", False)) for e in pack["evidence"] if e["type"] == "model_factor" for x in e["observations"])
    if debt and not re.search(r"xóa tên|không được đăng ký|không đủ điều kiện[^.]{0,40}dự thi|không được dự thi", t): n.append(("PKA-40", "Không nộp học phí đúng hạn và không được xét gia hạn thì không đủ điều kiện dự thi, không được công nhận điểm học phần. Nên hỏi về gia hạn sớm."))
    if debt and "quản lý lớp" not in t: n.append(("PKA-24", "Nếu sinh viên cần gia hạn nộp học phí: liên hệ cán bộ quản lý lớp trước, sau đó mang đơn lên văn phòng trường/khoa."))
    if re.search(r"(?:hủy|rút) (?:bớt )?(?:đăng ký )?học phần", t) and "50%" not in t: n.append(("PKA-36", "Rút học phần sau thời hạn điều chỉnh có phí: 50% học phí học phần đến hết tuần thứ 02, 100% từ tuần thứ 03. Xác nhận mốc ngày với Ban Đào tạo."))
    if "đăng ký bổ sung" in t and "tuần học đầu tiên" not in t: n.append(("PKA-30", "Đơn đăng ký bổ sung chỉ nhận trước tuần học đầu tiên của học kỳ."))
    ob = {x["label"]: x["value"] for e in pack["evidence"] if e["type"] == "model_factor" for x in e["observations"]}; reg, ok = ob.get("Số học phần đăng ký học kỳ 1"), ob.get("Số học phần đạt học kỳ 1")
    if reg and ok is not None and 2 * ok < reg and "cảnh báo học tập" not in t:      # ngưỡng "dưới một nửa" do nhóm chọn để nhắc tra cứu, không phải điều kiện cảnh báo của trường
        n.append(("PKA-01", f"Sinh viên đạt {ok}/{reg} học phần. Cần tra điểm trung bình chính thức của trường để xem có thuộc diện cảnh báo học tập không, không suy ra từ điểm trong hồ sơ này."))
    elif "PKA-01" in cited and not re.search(r"thang điểm", t): n.append(("PKA-01", "Cảnh báo học tập xét theo điểm trung bình của trường; cần tra điểm chính thức, không suy ra từ điểm trong hồ sơ này."))
    return n


def load_docs(): return {d["doc_id"]: d for d in json.loads((Path(__file__).resolve().parent / "kb" / "phenikaa_kb.json").read_text(encoding="utf-8"))["documents"]}
def given(r, kb):
    """Các mục LLM đã đọc (lượt chạy cũ không lưu danh sách thì coi như cả kho)."""
    return {i: kb[i] for i in r["docs"] if i in kb} if r.get("docs") else kb
def folder(model, version, arm): return OUT / model / arm if version == "v1" else OUT / model / version / arm      # v1 lưu trước khi tách thư mục theo phiên bản


def main():
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
    packs = {c["case_id"]: c for n in ("pilot_cases.json", "eval_cases.json") if (OUT.parent / n).exists() for c in json.loads((OUT.parent / n).read_text(encoding="utf-8"))}; kb = load_docs()
    vers = ["v1"] + sorted(p.name for p in (OUT / a.model).glob("v[0-9]*") if p.is_dir()); cols = {}; rows = []
    for v in vers:
        for arm in ARMS:
            fs = sorted(folder(a.model, v, arm).glob("*.json"))
            if not fs: continue
            c = Counter()
            for f in fs:
                r = json.loads(f.read_text(encoding="utf-8")); p = packs[r["case_id"]]; bad = check(r["output"], p, arm, given(r, kb)); ns = notes(r["output"], p, arm)
                c.update({k for k, _ in bad}); c["any"] += bool(bad); c["note"] += bool(ns)
                rows += [[v, arm, r["case_id"], KIND[k], t] for k, t in bad] + [[v, arm, r["case_id"], "Lưu ý bổ sung", f"{i}: {t}"] for i, t in ns]
            cols[f"{v} {arm}"] = (c, len(fs))
    if not cols: sys.exit(f"Chưa có kết quả của {a.model}.")
    print("Số hồ sơ có lỗi, theo phiên bản prompt và cách chạy\n" + " " * 34 + "".join(f"{k:>12}" for k in cols))
    for k, name in [*KIND.items(), ("any", "CÓ ÍT NHẤT MỘT LỖI"), ("note", "Được code bổ sung lưu ý")]: print(f"{name:<34}" + "".join(f"{c[k]}/{n}".rjust(12) for c, n in cols.values()))
    with open(OUT / a.model / "kiem_tra.csv", "w", newline="", encoding="utf-8-sig") as f: csv.writer(f).writerows([["prompt", "cach_chay", "ho_so", "loai", "chi_tiet"], *rows])
    from decision_support.generate import dev_cases
    from decision_support.view import render
    print("Chi tiết:", OUT / a.model / "kiem_tra.csv"); print("Mở file này để đọc:", render(dev_cases(list(packs.values()), 10), a.model, vers[-1]))


if __name__ == "__main__": main()
