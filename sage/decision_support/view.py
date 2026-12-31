"""Trang HTML để đọc và so sánh gợi ý của Gemini với gói bằng chứng. Không gọi mạng."""
import html, json
from pathlib import Path
from decision_support import facts
from decision_support.validate import NHAC, check, folder, given, load_docs, notes

OUT = Path(__file__).resolve().parent.parent / "results" / "evidence" / "llm"
WHO = {"co_van_hoc_tap": "Cố vấn học tập", "can_bo_quan_ly_lop": "Cán bộ quản lý lớp", "giang_vien": "Giảng viên", "phong_ban": "Phòng ban", "sinh_vien": "Sinh viên"}
COL = {"green": "Xanh", "yellow": "Vàng", "orange": "Cam", "red": "Đỏ"}; LV = {"high": "cao", "medium": "trung bình", "low": "thấp"}
ARM = {"a1": "Mẫu cố định, không dùng LLM (A1)", "nokb": "Không có tài liệu (A2)", "fullkb": "Có toàn bộ kho tri thức", "rag": "RAG: chỉ các mục được chọn (A3)", "a4": "RAG + kiểm tra (A4)"}
e = lambda x: html.escape(str(x)); num = lambda v: "Có" if v is True else "Không" if v is False else str(v).replace(".", ",")
CSS = """body{font:15px/1.5 system-ui,Segoe UI,sans-serif;margin:0 auto;max-width:1840px;padding:20px;color:#222;background:#fff}h1{font-size:22px}h2{font-size:18px;margin:36px 0 8px;border-top:2px solid #1f5a85;padding-top:12px}
h3{font-size:15px;margin:0 0 6px;color:#1f5a85}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:14px}.b{border:1px solid #d5dbe1;border-radius:6px;padding:12px}.ev{background:#f5f8fa}
ul,ol{margin:4px 0 10px;padding-left:20px}li{margin:4px 0}.id{color:#1f5a85;font-weight:600;font-size:13px}.w{color:#b3470b;font-weight:600}small{color:#555}.ok,.see{border-radius:4px;padding:6px 10px;margin:0 0 10px;font-weight:600}.ok{background:#e8f1f7;color:#1f5a85}.see{background:#fdf0e6;color:#b3470b}.f{display:block;color:#555;font-size:13px}"""


def ids(x): return " ".join(f'<span class="id">[{e(i)}]</span>' for i in x)


def evidence(p):
    h = []
    for v in p["evidence"]:
        k = v["type"]
        if k == "priority": t = f"Top {v['top_percent']}% ưu tiên trong {v['cohort_size']} sinh viên"
        elif k == "group_risk": t = f"Nhóm {COL[v['colour']]}, tỷ lệ của nhóm {num(round(100 * v['value'], 1))}%"
        elif k == "group_profile": t = "Hồ sơ nhóm: " + "; ".join(f"{i['label']}: {num(i['group'])} (chung {num(i['all_students'])})" for i in v["items"])
        elif k == "agreement": t = f"Mức đồng thuận {LV[v['level']]}"
        else: t = f"<b>{e(v['label'])}</b> ({'tăng' if v['direction'] == 'raises' else 'giảm'} nguy cơ, {round(100 * v['strength'])}%)<ul>" + "".join(
            f"<li>{e(n)}: <b>{e(a)}</b>" + (f" (thường gặp {e(b)})" if b is not None else "") + "</li>" for n, a, b, _ in map(facts.say, v["observations"])) + "</ul>"
        h.append(f"<li>{ids([v['id']])} {t if k == 'model_factor' else e(t)}</li>")
    return "<ul>" + "".join(h) + "</ul><small>" + "<br>".join(map(e, p["limitations"])) + "</small>"


def suggestion(r, pack, arm, kb):
    o = r["output"]; bad = check(o, pack, arm, given(r, kb)); ns = notes(o, pack, arm); by = {v["id"]: v for v in pack["evidence"]}; h = ""
    def num_of(x):      # code chèn số thật mà câu nhắc tới, để cố vấn đối chiếu ngay
        if arm != "a4": return ""
        hit = lambda l: l in NHAC and bool(NHAC[l].search(x["text"])); ev = [by[i] for i in x["evidence_ids"] if i in by]
        s = [l for v in ev for l in facts.lines(v, hit)] or [l for v in ev for l in facts.lines(v)]
        return f'<span class="f">Số liệu: {e("; ".join(s))}</span>' if s else ""
    if arm == "a4": h = '<div class="ok">Đã đối chiếu tự động, không thấy lỗi số liệu</div>' if not bad else '<div class="see">Cần xem kỹ<ul>' + "".join(f"<li>{e(t)}</li>" for _, t in bad) + "</ul></div>"
    h += f"<p>{e(o['summary'])}</p><b>Lý do</b><ul>" + "".join(f"<li>{e(x['text'])} {ids(x['evidence_ids'])}{num_of(x)}</li>" for x in o["reasons"]) + "</ul><b>Hành động</b><ol>"
    for x in o["actions"]:
        h += f"<li>{e(x['description'])} {ids(x['evidence_ids'] + x['kb_ids'])}<br><small>{e(WHO.get(x['who'], x['who']))}, theo dõi sau {x['follow_up_days']} ngày</small>"
        h += "".join(f"<br><small>Cần kiểm tra: {e(c)}</small>" for c in x["conditions_to_check"]) + "</li>"
    h += "</ol><b>Hỏi sinh viên</b><ul>" + "".join(f"<li>{e(q)}</li>" for q in o["questions_for_student"]) + "</ul>"
    if r.get("review_flags"): h += f'<p class="w">Cần xem lại: {e("; ".join(r["review_flags"]))}</p>'
    if arm == "rag": h += "<details><summary><small>Các mục RAG đã chọn</small></summary><ul>" + "".join(f"<li><small>{e(kb[i]['title'])} {ids([i])}</small></li>" for i in r.get("docs", []) if i in kb) + "</ul></details>"
    if r.get("errors_before"): h += f"<p><small>Bản RAG có {len(r['errors_before'])} lỗi, sau khi viết lại còn {len(r['errors_after'])}.</small></p>"
    if ns and arm == "a4": h += "<b>Lưu ý code tự bổ sung từ tài liệu</b><ul>" + "".join(f"<li>{e(t)} {ids([i])}</li>" for i, t in ns) + "</ul>"
    if bad and arm != "a4": h += '<p class="w">Code bắt lỗi:</p><ul class="w">' + "".join(f"<li>{e(t)}</li>" for _, t in bad) + "</ul>"
    return h


def render(cases, model, version, suffix=""):
    b = []; kb = load_docs()
    for c in cases:
        cols = f'<div class="b ev"><h3>Bằng chứng từ SAGE</h3>{evidence(c)}</div>'
        for arm, name in ARM.items():
            f = folder(model, version, arm) / f"{c['case_id']}.json"
            cols += f'<div class="b"><h3>{name}</h3>' + (suggestion(json.loads(f.read_text(encoding="utf-8")), c, arm, kb) if f.exists() else "Chưa có kết quả") + "</div>"
        b.append(f'<h2>{e(c["case_id"])} <small>({e(c["cutoff"])})</small></h2><div class="g">{cols}</div>')
    (OUT / model).mkdir(parents=True, exist_ok=True); p = OUT / model / f"xem_ket_qua_{version}{suffix}.html"
    p.write_text(f'<!DOCTYPE html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Gợi ý của Gemini</title><style>{CSS}</style><h1>Dự thảo gợi ý của Gemini, {len(cases)} hồ sơ</h1><p>Mô hình {e(model)}, prompt {e(version)}. Đây là dự thảo để kiểm tra, chưa dùng cho sinh viên thật.</p>' + "".join(b), encoding="utf-8")
    return p
