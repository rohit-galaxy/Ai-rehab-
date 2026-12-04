from ml.eval.gates import check, dig


def test_dig_nested():
    assert dig({"a": {"b": 2}}, "a.b") == 2


def test_gate_detects_violation_and_missing(tmp_path):
    f = tmp_path / "m.json"
    f.write_text('{"acc": 0.5, "lat": {"p95": 20}}')
    g = {"x": {"file": str(f), "min": {"acc": 0.9}, "max": {"lat.p95": 15, "nope": 1}}}
    out = check(g)
    assert len(out) == 3 and any("metric missing" in o for o in out)
    assert check({"x": {"file": str(f), "min": {"acc": 0.4}}}) == []
    assert check({"x": {"file": str(tmp_path / "none.json"), "optional": True}}) == []
