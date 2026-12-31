"""Chọn hồ sơ cho pilot (mặc định 30 OULAD + 20 UCI) từ các sinh viên được cảnh báo, chia đều theo mức ưu tiên × mức đồng thuận.
Không dùng nhãn kết quả khi chọn. Dùng: python -m decision_support.select_pilot [n_oulad n_uci]
      python -m decision_support.select_pilot --eval          # 25 OULAD + 15 UCI mới cho đánh giá chính thức, bỏ các hồ sơ đã dùng"""
import json, sys
import numpy as np
from decision_support.evidence_pack import OUT

TIERS, LEVELS = ("top10", "top10_25", "top25_q"), ("high", "medium", "low")


def pick(packs, n, seed=2026):
    rng = np.random.default_rng(seed); al = [p for p in packs if p["alert"]]; cells = {(t, l): [] for t in TIERS for l in LEVELS}
    for p in al: cells[p["tier"], next(e["level"] for e in p["evidence"] if e["type"] == "agreement")].append(p)
    for c in cells.values(): rng.shuffle(c)
    out = []
    while len(out) < min(n, len(al)):                       # vòng tròn qua các ô, ô nào hết thì bỏ qua
        for c in cells.values():
            if c and len(out) < n: out.append(c.pop())
    return sorted(out, key=lambda p: p["case_id"])


if __name__ == "__main__":
    ev = "--eval" in sys.argv; n = [int(x) for x in sys.argv[1:] if x.isdigit()][:2] or ([25, 15] if ev else [30, 20]); sel = []; out = OUT / ("eval_cases.json" if ev else "pilot_cases.json")
    used = {c["case_id"] for c in json.load(open(OUT / "pilot_cases.json", encoding="utf-8"))} if ev else set()
    for ds, k in zip(("oulad", "uci"), n): sel += pick([p for p in map(json.loads, open(OUT / ds / "packs.jsonl", encoding="utf-8")) if p["case_id"] not in used], k, 2027 if ev else 2026)
    json.dump(sel, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(len(sel), "hồ sơ ->", out)
