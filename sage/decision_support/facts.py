"""Diễn đạt số đo của sinh viên bằng lời, tính bằng code để LLM không phải tự so sánh hoặc tự đoán xu hướng.

Dùng chung cho dữ liệu đưa vào LLM (generate.py), số liệu hiện cạnh từng lý do (view.py) và luật kiểm tra (validate.py)."""
from decision_support.factors import SHOW, SIGN

SLOPE, CV = "Độ dốc hoạt động theo tuần (âm = giảm dần)", "Độ dao động hoạt động giữa các tuần (cao = thất thường)"
RANK, EARLY = "Số ngày hoạt động cao hơn hoặc bằng bao nhiêu % sinh viên cùng học phần", "Số ngày nộp sớm trung bình (âm = nộp muộn)"
GRADE, EVAL, ENROLLED, PASSED = "Điểm trung bình học phần đạt (thang 20; 0 = không có học phần đạt)", "Số lần dự đánh giá trên mỗi học phần", "Số học phần đăng ký học kỳ 1", "Số học phần đạt học kỳ 1"
SHORT = {SLOPE: "Hoạt động qua các tuần", CV: "Độ đều giữa các tuần", RANK: "Mức hoạt động so với sinh viên cùng học phần", EARLY: "Thời điểm nộp bài",
         GRADE: "Điểm trung bình các học phần đạt (thang 20)"}
DEM = ("Số bài đánh giá đã đến hạn", "Số bài đã nộp")      # chỉ là số đếm, không so với mức thường gặp để khỏi hiểu lầm là bất lợi
SIGN_OF = {l: (SIGN.get(f, 0), k) for s in SHOW.values() for xs in s.values() for f, l, k in xs}
FLAT = .1      # hệ số của log(1 + lượt truy cập) theo tuần; nhỏ hơn mức này coi như không đổi (ngưỡng do nhóm chọn)


def num(x):
    try: return float(str(x).rstrip("%").replace(",", ".")) if not isinstance(x, bool) and x is not None else None
    except ValueError: return None
def text(x): return "có" if x is True else "không" if x is False else f"{x:g}".replace(".", ",") if isinstance(x, float) else str(x)


def side(o):
    """+1 cao hơn, -1 thấp hơn, 0 bằng hoặc gần bằng mức thường gặp; None nếu không so được."""
    a, b = num(o["value"]), num(o.get("typical"))
    return None if a is None or b is None else 0 if abs(a - b) <= .03 * abs(b) else 1 if a > b else -1


def trend(pack):
    """Xu hướng hoạt động theo tuần: 1 tăng dần, -1 giảm dần, 0 gần như không đổi, None nếu hồ sơ không có số đo này."""
    for o in observations(pack):
        if o["label"] == SLOPE: return 0 if abs(o["value"]) < FLAT else 1 if o["value"] > 0 else -1
    return None


def observations(pack): return [o for e in pack["evidence"] if e["type"] == "model_factor" for o in e["observations"]]


def say(o, passed=None):
    """(nhãn, giá trị, mức thường gặp, so sánh) bằng lời; ba mục sau có thể là None."""
    l, v, t, s = o["label"], o["value"], o.get("typical"), side(o); name = SHORT.get(l, l)
    word = {1: "cao hơn mức thường gặp", -1: "thấp hơn mức thường gặp", 0: "ngang mức thường gặp", None: None}[s]
    if l == SLOPE: return name, "gần như không đổi" if abs(v) < FLAT else "tăng dần" if v > 0 else "giảm dần", None, None
    if l == CV: return name, {1: "thất thường hơn mức thường gặp", -1: "đều hơn mức thường gặp"}.get(s, "ngang mức thường gặp"), None, None
    if l == RANK: return name, f"bằng hoặc hơn {text(v)} sinh viên", text(t) if t is not None else None, word
    if l in DEM: return name, text(v), None, None
    if l == EARLY:
        f = lambda x: "đúng hạn, không nộp sớm" if x == 0 else f"nộp {'sớm' if x > 0 else 'muộn'} {text(abs(x))} ngày"
        return (name, f(v) if num(v) is not None else "chưa nộp bài nào", f(t) if num(t) is not None else None, {1: "sớm hơn mức thường gặp", -1: "muộn hơn mức thường gặp", 0: word}.get(s) if num(v) is not None else None)
    if l == GRADE and v == 0: return name, "không có, vì chưa đạt học phần nào", None, None
    if l == EVAL and v == 0: return name, "0, chưa dự lần đánh giá nào", text(t), word
    return name, text(v), text(t) if t is not None else None, word


def adverse(o):
    s, k = SIGN_OF.get(o["label"], (0, "num")); d = side(o)
    if o["label"] == GRADE and o["value"] == 0: return False      # đã thể hiện ở số học phần đạt
    if k == "bool": return s != 0 and o["value"] is (s > 0)
    return bool(d and (s == 2 or s == d)) if o["label"] != SLOPE else o["value"] <= -FLAT


def lines(e, hit=None):
    """Số đo bất lợi của một yếu tố, để cố vấn đối chiếu ngay dưới câu của LLM. hit(nhãn): chỉ lấy số đo được câu nhắc tới."""
    out = []
    for o in e.get("observations", []):
        if adverse(o) and o["label"] != RANK and (hit is None or hit(o["label"])):
            n, v, t, c = say(o); out.append(f"{n}: {v}" + (f" (thường gặp {t})" if t else ""))
    return out if out or hit else [f"{say(o)[0]}: {say(o)[1]} (thường gặp {say(o)[2]})" for o in e.get("observations", []) if o["label"] == RANK and adverse(o)]


def for_llm(pack):
    """Gói bằng chứng đưa cho LLM: bỏ số liệu của nhóm (E2, E3), đổi số đo khó đọc sang lời và ghi sẵn kết quả so sánh."""
    out = []
    for e in pack["evidence"]:
        if e["type"] in ("group_risk", "group_profile"): continue
        e = dict(e)
        if e["type"] == "agreement": e = dict(id=e["id"], type="agreement", muc_thong_nhat={"high": "cao", "medium": "trung bình", "low": "thấp"}[e["level"]])
        if e["type"] == "model_factor":
            e["direction"] = {"raises": "làm tăng nguy cơ", "lowers": "yếu tố tốt, không dùng làm lý do"}[e["direction"]]
            e["observations"] = [{k: v for k, v in zip(("label", "value", "typical", "so_sanh"), say(o)) if v is not None} for o in e["observations"]]
        out.append(e)
    return out
