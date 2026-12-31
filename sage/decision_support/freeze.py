"""Khóa phiên bản trước khi chạy 40 hồ sơ chính thức: ghi mã băm của prompt, kho tri thức, code và danh sách hồ sơ vào frozen.json.
    python -m decision_support.freeze gemini-3.5-flash-lite     # chỉ chạy khi chốt
generate --eval dừng lại nếu có tệp nào khác bản đã chốt."""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("prompts/v5.md", "prompts/v5_kb.md", "prompts/v5_nokb.md", "kb/phenikaa_kb.json", "generate.py", "retrieve.py", "templates.py", "validate.py", "facts.py", "../results/evidence/eval_cases.json")


def digest(p): return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()      # Windows và Linux xuống dòng khác nhau
def current(): return {f: digest(HERE / f) if (HERE / f).exists() else "không có tệp" for f in FILES}


def problems(model, path=None):
    p = path or HERE / "frozen.json"
    if not p.exists(): return ["chưa có frozen.json, tức là chưa chốt phiên bản"]
    z = json.loads(p.read_text(encoding="utf-8")); now = current()
    return ([f"mô hình là {model}, bản đã chốt dùng {z['model']}"] if model != z["model"] else []) + [f"{f} khác bản đã chốt" for f in FILES if now[f] != z["files"].get(f)]


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    (HERE / "frozen.json").write_text(json.dumps(dict(model=sys.argv[1], files=current()), indent=1) + "\n", encoding="utf-8"); print("Đã khóa", len(FILES), "tệp, mô hình", sys.argv[1])
