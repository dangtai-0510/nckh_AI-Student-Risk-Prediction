"""Bước 2 của hướng A: gọi Gemini để soạn dự thảo gợi ý từ gói bằng chứng.

Năm cách chạy (arm):
    a1     SAGE + mẫu cố định, không dùng LLM                  (A1 trong đề cương; xem templates.py)
    nokb   SAGE + Gemini, không có tài liệu quy định            (A2 trong đề cương)
    fullkb SAGE + Gemini, đưa toàn bộ kho tri thức vào prompt   (mốc so sánh cho RAG)
    rag    SAGE + Gemini, chỉ đưa các mục do retrieve.py chọn    (A3 trong đề cương; cùng prompt với fullkb)
    a4     lấy bản nháp của rag, kiểm tra bằng validate.py; có lỗi thì cho Gemini viết lại một lần, rồi code bổ sung lưu ý còn thiếu (A4)

Dùng (từ thư mục sage/, cần biến môi trường GEMINI_API_KEY; chỉ dùng thư viện chuẩn của Python):
    python -m decision_support.generate --check                 # thử key và tên mô hình bằng một câu ngắn
    python -m decision_support.generate --dry-run               # xem prompt, không gọi API
    python -m decision_support.generate                         # 10 hồ sơ thử, cả năm cách
    python -m decision_support.generate --eval                  # 40 hồ sơ chính thức; chỉ chạy sau khi đã chốt prompt và kho
Kết quả: results/evidence/llm/{model}/{phiên bản prompt}/{arm}/{case_id}.json
và results/evidence/llm/{model}/xem_ket_qua_{phiên bản}.html. Chạy lại sẽ bỏ qua hồ sơ đã có;
nếu prompt hoặc kho tri thức đã đổi thì gọi lại, kết quả cũ chuyển sang thư mục {arm}_cu."""
import argparse, hashlib, json, os, socket, sys, time, urllib.error, urllib.request
from pathlib import Path
from decision_support import templates, validate
from decision_support.retrieve import retrieve

HERE = Path(__file__).resolve().parent; EVID = HERE.parent / "results" / "evidence"; OUT = EVID / "llm"
PROMPT_VERSION = "v4"; MODEL = "gemini-3.8-flash"; ARMS = ("a1", "nokb", "fullkb", "rag", "a4")
API = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
ACTIONS = ["contact_student", "study_support", "submission_followup", "course_registration", "finance_referral", "academic_regulation", "it_support", "monitoring"]
WHO = ["co_van_hoc_tap", "can_bo_quan_ly_lop", "giang_vien", "phong_ban", "sinh_vien"]

_S = {"type": "string"}; _L = {"type": "array", "items": _S}
def _obj(**p): return {"type": "object", "properties": p, "required": list(p)}
SCHEMA = _obj(
    summary={**_S, "description": "Tối đa 3 câu: vì sao cần ưu tiên"},
    reasons={"type": "array", "minItems": 1, "maxItems": 4, "items": _obj(text=_S, evidence_ids=_L)},
    actions={"type": "array", "minItems": 1, "maxItems": 4, "items": _obj(
        action_type={**_S, "enum": ACTIONS}, description=_S, who={**_S, "enum": WHO}, evidence_ids=_L, kb_ids=_L, conditions_to_check=_L,
        follow_up_days={"type": "integer", "minimum": 1, "maximum": 60})},
    questions_for_student={"type": "array", "minItems": 1, "maxItems": 4, "items": _S},
    missing_info=_L)


def read(n): return (HERE / "prompts" / n).read_text(encoding="utf-8").strip()


def load_kb():
    keep = ("doc_id", "title", "text", "applies_only_if", "must_mention", "not_stated", "note", "see_also")
    return [{k: d[k] for k in keep if d.get(k)} for d in json.loads((HERE / "kb" / "phenikaa_kb.json").read_text(encoding="utf-8"))["documents"]]


# Nhãn khó đọc trong gói bằng chứng được đổi sang lời thường trước khi đưa cho LLM; số liệu giữ nguyên.
RELABEL = {"Độ dốc hoạt động theo tuần (âm = giảm dần)": "Thay đổi hoạt động qua các tuần (số âm là giảm dần)",
           "Độ dao động hoạt động giữa các tuần (cao = thất thường)": "Mức không đều giữa các tuần (càng cao càng thất thường)",
           "Số ngày hoạt động cao hơn hoặc bằng bao nhiêu % sinh viên cùng học phần": "Tỷ lệ sinh viên cùng học phần có số ngày hoạt động bằng hoặc ít hơn sinh viên này",
           "Tỷ lệ sinh viên cùng học phần có số ngày hoạt động thấp hơn hoặc bằng": "Tỷ lệ sinh viên cùng học phần có số ngày hoạt động bằng hoặc ít hơn (số liệu của nhóm)"}
DIRECTION = {"raises": "làm tăng nguy cơ", "lowers": "yếu tố tốt, không dùng làm lý do"}


def readable(ev):
    out = []
    for e in ev:
        e = dict(e)
        if "direction" in e: e["direction"] = DIRECTION[e["direction"]]
        for k in ("observations", "items"):
            if k in e: e[k] = [{**o, "label": RELABEL.get(o["label"], o["label"])} for o in e[k]]
        out.append(e)
    return out


def docs_for(pack, arm, kb):
    """Các mục tài liệu LLM được đọc ở từng cách chạy."""
    if arm == "nokb": return []
    if arm in ("a1", "fullkb"): return kb
    full = json.loads((HERE / "kb" / "phenikaa_kb.json").read_text(encoding="utf-8"))["documents"]; by = {d["doc_id"]: d for d in kb}
    return [by[i] for i in retrieve(pack, full) if i in by]


def build_prompt(pack, arm, kb=None):
    """Trả về (system, user). Bỏ tên bộ dữ liệu và thông tin nội bộ để LLM không dựa vào dữ liệu công khai đã biết."""
    case = {k: pack[k] for k in ("case_id", "cutoff", "evidence", "limitations")}
    case["evidence"] = readable(case["evidence"]); case["case_id"] = "SV-" + pack["case_id"].split("-")[1]
    system = read(f"{PROMPT_VERSION}.md") + "\n\n" + read(f"{PROMPT_VERSION}_{'nokb' if arm == 'nokb' else 'kb'}.md")
    user = "" if arm == "nokb" else "TÀI LIỆU CỦA TRƯỜNG:\n" + json.dumps(kb if kb is not None else docs_for(pack, arm, load_kb()), ensure_ascii=False) + "\n\n"
    return system, user + "GÓI BẰNG CHỨNG:\n" + json.dumps(case, ensure_ascii=False)


def fix_prompt(user, draft, bad):
    """Yêu cầu viết lại một lần khi bản nháp của rag có lỗi (dùng cho a4)."""
    return (user + "\n\nBẢN NHÁP TRƯỚC:\n" + json.dumps(draft, ensure_ascii=False) + "\n\nBẢN NHÁP CÓ CÁC LỖI SAU:\n" + "\n".join(f"- {validate.KIND[k]}: {t}" for k, t in bad)
            + "\n\nViết lại toàn bộ JSON. Chỉ sửa các lỗi trên, giữ nguyên các phần khác.")


def body(system, user, legacy=False):
    g = {"responseMimeType": "application/json", "responseJsonSchema": SCHEMA} if legacy else {"responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": SCHEMA}}}
    return {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": g}


_gai = socket.getaddrinfo
def ipv4_first(*a, **k): return sorted(_gai(*a, **k), key=lambda x: x[0] != socket.AF_INET)


class ApiError(Exception):
    def __init__(self, code, msg): super().__init__(f"HTTP {code}: {msg}"); self.code, self.msg = code, msg


def post(model, data, key, timeout=180):
    r = urllib.request.Request(API.format(model), data=json.dumps(data).encode("utf-8"), headers={"x-goog-api-key": key, "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f: return json.loads(f.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        t = e.read().decode("utf-8", "replace")
        try: t = json.loads(t)["error"]["message"]
        except Exception: pass
        raise ApiError(e.code, t.replace(key, "***")[:600]) from None
    except (urllib.error.URLError, TimeoutError) as e: raise ApiError(0, f"không kết nối được: {e}") from None


def call(model, system, user, key, tries=5, sleep=time.sleep):
    legacy = False
    for i in range(tries):
        try: return post(model, body(system, user, legacy), key)
        except ApiError as e:
            if e.code == 400 and not legacy and ("responseFormat" in e.msg or "response_format" in e.msg): legacy = True; continue
            if e.code in (0, 429, 500, 502, 503, 504) and i < tries - 1:
                w = 15 * 2 ** i; print(f"   tạm lỗi {e.code} ({e.msg[:120]}), chờ {w} giây rồi thử lại", flush=True); sleep(w); continue
            raise


def parse(resp):
    c = (resp.get("candidates") or [{}])[0]; t = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
    try: d = json.loads(t)
    except json.JSONDecodeError: return None, t, c.get("finishReason") or resp.get("promptFeedback")
    return d, t, c.get("finishReason")


def id_problems(d, pack, arm, kb_ids):
    """Kiểm tra tối thiểu: mã dẫn có tồn tại không. Bộ kiểm tra đầy đủ nằm ở validate.py."""
    ev = {e["id"] for e in pack["evidence"]}; bad = []
    for k in ("reasons", "actions"):
        for i, x in enumerate(d.get(k, []), 1):
            if not x.get("evidence_ids"): bad.append(f"{k} {i}: không có mã bằng chứng")
            bad += [f"{k} {i}: mã {e} không có trong hồ sơ" for e in x.get("evidence_ids", []) if e not in ev]
            bad += [f"{k} {i}: mã {q} không có trong kho" for q in x.get("kb_ids", []) if q not in (kb_ids if arm != "nokb" else ())]
    return bad


def review_flags(d, pack):
    """Lý do cần cố vấn xem lại, tính bằng luật từ gói bằng chứng (LLM ở v1 đặt cờ này không nhất quán)."""
    ev = pack["evidence"]; f = []
    if any(e["type"] == "agreement" and e["level"] == "low" for e in ev): f.append("các thành phần dự báo không thống nhất")
    if not any(e.get("direction") == "raises" for e in ev): f.append("không có yếu tố rõ ràng làm tăng nguy cơ")
    if any("thông tin nền" in l for l in pack["limitations"]): f.append("dự báo dựa nhiều vào thông tin nền")
    if any("0 học phần" in l for l in pack["limitations"]): f.append("số học phần đăng ký bằng 0, cần kiểm tra dữ liệu")
    n = sum(len(a.get("conditions_to_check", [])) for a in d.get("actions", []))
    if n: f.append(f"còn {n} điều kiện phải xác minh")
    return f


def dev_cases(cases, n):
    """n hồ sơ để chỉnh prompt, chia đều hai bộ dữ liệu và ba mức ưu tiên. Các hồ sơ này KHÔNG dùng để đánh giá cuối."""
    cells = {}
    for c in sorted(cases, key=lambda c: c["case_id"]): cells.setdefault((c["tier"], c["dataset"]), []).append(c)
    out = []; order = sorted(cells, key=lambda k: (["top10", "top10_25", "top25_q"].index(k[0]), k[1]))
    while len(out) < min(n, len(cases)):
        for k in order:
            if cells[k] and len(out) < n: out.append(cells[k].pop(0))
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default=MODEL); ap.add_argument("--n", type=int, default=10); ap.add_argument("--arm", choices=ARMS, nargs="+")
    ap.add_argument("--check", action="store_true"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--eval", action="store_true"); ap.add_argument("--wait", type=float, default=5); a = ap.parse_args()
    socket.getaddrinfo = ipv4_first      # mạng có IPv6 trục trặc làm mỗi lần gọi phải chờ rất lâu
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and not a.dry_run and a.arm != ["a1"]: sys.exit("Chưa có GEMINI_API_KEY. Trong cmd chạy: setx GEMINI_API_KEY \"key_cua_ban\" rồi đóng và mở lại cmd.")
    if a.check:
        print(f"Đang hỏi {a.model}, chờ tối đa 60 giây...", flush=True); t0 = time.time()
        try: r = post(a.model, {"contents": [{"parts": [{"text": "Trả lời đúng một từ: OK"}]}]}, key, timeout=60)
        except ApiError as e: sys.exit(f"Chưa được sau {time.time() - t0:.0f} giây. {e}")
        print(f"Key và mô hình dùng được: {r.get('modelVersion', a.model)}, trả lời sau {time.time() - t0:.1f} giây"); return
    cases = json.loads((EVID / "pilot_cases.json").read_text(encoding="utf-8")); kb = load_kb(); sel = dev_cases(cases, a.n)
    if a.eval and not a.dry_run:
        from decision_support.freeze import problems
        if (e := problems(a.model)): sys.exit("Chưa chạy 40 hồ sơ chính thức được: " + "; ".join(e))
    if a.eval: dev = {c["case_id"] for c in dev_cases(cases, 10)}; sel = [c for c in cases if c["case_id"] not in dev]
    arms = [x for x in ARMS if not a.arm or x in a.arm]
    if a.dry_run:
        for arm in (x for x in arms if x not in ("a1", "a4")): s, u = build_prompt(sel[0], arm, docs_for(sel[0], arm, kb)); print(f"===== {arm}: {len(s) + len(u)} ký tự =====\n{s}\n-----\n{u if arm == 'nokb' else u[:1500] + ' ...'}\n")
        print("Hồ sơ sẽ chạy:", ", ".join(c["case_id"] for c in sel)); return
    tok = [0, 0]; fail = 0; kbd = validate.load_docs()
    if "a1" in arms:
        d = OUT / a.model / PROMPT_VERSION / "a1"; d.mkdir(parents=True, exist_ok=True); arms = [x for x in arms if x != "a1"]
        for c in sel:
            out = templates.build(c)
            (d / f"{c['case_id']}.json").write_text(json.dumps(dict(case_id=c["case_id"], arm="a1", model="mau_co_dinh", prompt_version=PROMPT_VERSION, id_problems=[], review_flags=review_flags(out, c), output=out), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[a1] xong {len(sel)} hồ sơ (mẫu cố định, không gọi API)")
    for arm in arms:
        d = OUT / a.model / PROMPT_VERSION / arm; d.mkdir(parents=True, exist_ok=True)
        for i, c in enumerate(sel, 1):
            f = d / f"{c['case_id']}.json"
            tag = f"[{arm} {i}/{len(sel)}] {c['case_id']}"
            if arm == "a4":
                rf = OUT / a.model / PROMPT_VERSION / "rag" / f.name
                if not rf.exists(): print(f"{tag}: chưa có bản rag, bỏ qua"); fail += 1; continue
                r0 = json.loads(rf.read_text(encoding="utf-8")); o0 = r0["output"]; given = {x: kbd[x] for x in r0["docs"]}; bad0 = validate.check(o0, c, "rag", given)
                sha = hashlib.sha256((json.dumps(o0, ensure_ascii=False, sort_keys=True) + repr(bad0)).encode()).hexdigest()
                if f.exists() and json.loads(f.read_text(encoding="utf-8")).get("prompt_sha256") == sha: print(f"{tag}: đã có, bỏ qua"); continue
                out, m, bad1 = o0, {}, bad0
                if bad0:
                    print(f"{tag}: bản rag có {len(bad0)} lỗi, đang gọi để viết lại...", flush=True); s, u = build_prompt(c, "rag", [d0 for d0 in kb if d0["doc_id"] in given])
                    try: r = call(a.model, s, fix_prompt(u, o0, bad0), key)
                    except ApiError as e: print(f"{tag}: LỖI {e}"); fail += 1; continue
                    o1, _, _ = parse(r); m = r.get("usageMetadata", {}); tok[0] += m.get("promptTokenCount", 0); tok[1] += m.get("candidatesTokenCount", 0) + m.get("thoughtsTokenCount", 0)
                    if o1 is not None:
                        b1 = validate.check(o1, c, "rag", given)
                        if len(b1) < len(bad0): out, bad1 = o1, b1
                    time.sleep(a.wait)
                f.write_text(json.dumps(dict(case_id=c["case_id"], arm=arm, model=a.model, prompt_version=PROMPT_VERSION, prompt_sha256=sha, docs=r0["docs"], errors_before=bad0, errors_after=bad1, usage=m,
                    notes=validate.notes(out, c, "a4"), review_flags=review_flags(out, c) + [f"còn {len(bad1)} lỗi code bắt được"] * bool(bad1), output=out), ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"{tag}: " + ("bản rag đã sạch, giữ nguyên" if not bad0 else f"lỗi {len(bad0)} -> {len(bad1)}")); continue
            docs = docs_for(c, arm, kb); ids = [d["doc_id"] for d in docs]; s, u = build_prompt(c, arm, docs); sha = hashlib.sha256((s + u).encode()).hexdigest()
            old = json.loads(f.read_text(encoding="utf-8")).get("prompt_sha256") if f.exists() else None
            if old == sha: print(f"[{arm} {i}/{len(sel)}] {c['case_id']}: đã có, bỏ qua"); continue
            t0 = time.time(); print(f"[{arm} {i}/{len(sel)}] {c['case_id']}: đang gọi...", flush=True)
            try: r = call(a.model, s, u, key)
            except ApiError as e:
                print(f"[{arm} {i}/{len(sel)}] {c['case_id']}: LỖI {e}"); fail += 1
                if e.code in (400, 401, 403, 404): sys.exit("Dừng lại vì lỗi này sẽ lặp lại ở mọi hồ sơ. Chép dòng lỗi gửi lại để kiểm tra.")
                continue
            out, text, fin = parse(r); m = r.get("usageMetadata", {}); tok[0] += m.get("promptTokenCount", 0); tok[1] += m.get("candidatesTokenCount", 0) + m.get("thoughtsTokenCount", 0)
            if out is None: print(f"[{arm} {i}/{len(sel)}] {c['case_id']}: trả lời không phải JSON hợp lệ ({fin})"); fail += 1; continue
            bad = id_problems(out, c, arm, ids)
            if old: g = d.with_name(arm + "_cu") / f"{c['case_id']}_{old[:8]}.json"; g.parent.mkdir(exist_ok=True); f.replace(g)
            f.write_text(json.dumps(dict(case_id=c["case_id"], arm=arm, model=a.model, model_version=r.get("modelVersion"), prompt_version=PROMPT_VERSION,
                prompt_sha256=sha, docs=ids, seconds=round(time.time() - t0, 1), usage=m, finish_reason=fin, id_problems=bad, review_flags=review_flags(out, c), output=out), ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{arm} {i}/{len(sel)}] {c['case_id']}: xong sau {time.time() - t0:.0f} giây, {len(out['actions'])} hành động" + (f", CẦN XEM: {'; '.join(bad)}" if bad else "")); time.sleep(a.wait)
    print(f"Token vào {tok[0]:,}, token ra {tok[1]:,}, lỗi {fail}")
    from decision_support.view import render
    print("Mở file này để đọc:", render(sel, a.model, PROMPT_VERSION, "_40" if a.eval else ""))


if __name__ == "__main__": main()
