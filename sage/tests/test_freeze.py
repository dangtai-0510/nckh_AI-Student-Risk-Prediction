import json
import pytest
from decision_support import freeze


def test_freeze_detects_changes(tmp_path):
    p = tmp_path / "frozen.json"; assert freeze.problems("m", p)
    p.write_text(json.dumps(dict(model="m", files=freeze.current()))); assert freeze.problems("m", p) == [] and freeze.problems("x", p)
    p.write_text(json.dumps(dict(model="m", files=dict(freeze.current(), **{"retrieve.py": "0"})))); assert freeze.problems("m", p) == ["retrieve.py khác bản đã chốt"]


def test_digest_ignores_windows_line_endings(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"; a.write_bytes(b"x\ny\n"); b.write_bytes(b"x\r\ny\r\n"); assert freeze.digest(a) == freeze.digest(b)


@pytest.mark.skipif(not (freeze.HERE.parent / "results" / "evidence" / "eval_cases.json").exists(), reason="hồ sơ chính thức không đưa lên GitHub")
def test_repo_is_frozen(): assert freeze.problems("gemini-3.5-flash-lite") == []
