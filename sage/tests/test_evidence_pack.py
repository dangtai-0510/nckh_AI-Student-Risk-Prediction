"""Kiểm tra gói bằng chứng: phân nhóm đặc trưng đầy đủ và không lộ nhãn, mã gốc, thông tin nhạy cảm."""
import json
import pytest
from data_preprocessing.config import OULAD_GROUPS, UCI_GROUPS
from decision_support.evidence_pack import OUT
from decision_support.factors import GROUPS, SHOW, SIGN, adverse, group_of


def test_every_feature_has_a_group():
    skip = {"min_score", "weighted_score", "clicks_total", "active_days", "clicks_pct_in_course", "submit_rate", "clicks_last14"}  # bị bộ lọc tương quan loại
    assert set(sum(OULAD_GROUPS.values(), [])) - skip <= set(group_of("oulad"))
    hk1 = {f for f in sum(UCI_GROUPS.values(), []) if not f.endswith("_2") and "delta" not in f}
    assert hk1 <= set(group_of("uci"))


def test_sensitive_features_are_never_shown():
    for ds in GROUPS:
        hidden = {f for lab, role, fs in GROUPS[ds].values() if role != "actionable" for f in fs}
        assert not hidden & {f for obs in SHOW[ds].values() for f, _, _ in obs}
        assert all(f in SIGN for obs in SHOW[ds].values() for f, _, _ in obs)


def test_adverse_direction():
    assert adverse("n_missed", "int", 1, 0) and not adverse("n_missed", "int", 0, 0)
    assert adverse("active_pct_in_course", "pct", .2, .5) and not adverse("active_pct_in_course", "pct", .8, .5)
    assert adverse("Tuition fees up to date", "bool", 0, None) and not adverse("Tuition fees up to date", "bool", 1, None)


@pytest.mark.parametrize("ds", ["oulad", "uci"])
def test_no_leak_in_packs(ds):
    f = OUT / ds / "packs.jsonl"
    if not f.exists(): pytest.skip("chưa tạo gói bằng chứng")
    txt = f.read_text(encoding="utf-8")
    for w in ("at_risk", "final_result", "Dropout", "Withdrawn", "id_student", "source_id", "gender", "Gender", "disability", "imd_"): assert w not in txt
    for l in txt.splitlines():
        p = json.loads(l); ids = [e["id"] for e in p["evidence"]]
        assert ids == [f"E{i + 1}" for i in range(len(ids))]
        assert all(e["factor"] not in ("context", "sensitive") for e in p["evidence"] if e["type"] == "model_factor")
