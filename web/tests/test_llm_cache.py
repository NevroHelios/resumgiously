"""The Claude call cache: a repeated request is served from SQLite, not the API; failures are not cached."""
from web import claude_llm as C


def test_repeat_call_served_from_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CACHE_DB", str(tmp_path / "llm.sqlite"))
    monkeypatch.setitem(C._STATE, "client", object())
    monkeypatch.setitem(C._STATE, "model", "claude-test")
    calls = []
    monkeypatch.setattr(C, "_call_api", lambda *a: calls.append(a) or {"ok": len(calls)})
    a = C._call("sys", "resume text", {"type": "object"}, kind="resume")
    b = C._call("sys", "resume text", {"type": "object"}, kind="resume")
    assert a == b == {"ok": 1} and len(calls) == 1
    C._call("sys", "other resume", {"type": "object"})           # different input: a real call
    assert len(calls) == 2
    monkeypatch.setitem(C._STATE, "model", "claude-other")       # different model: a real call
    C._call("sys", "resume text", {"type": "object"})
    assert len(calls) == 3
    assert C.cache_stats() == {"entries": 3, "hits": 1}


def test_failures_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CACHE_DB", str(tmp_path / "llm.sqlite"))
    monkeypatch.setitem(C._STATE, "client", object())
    monkeypatch.setitem(C._STATE, "model", "claude-test")
    calls = []
    monkeypatch.setattr(C, "_call_api", lambda *a: calls.append(a) and None)
    assert C._call("s", "u", {}) is None and C._call("s", "u", {}) is None
    assert len(calls) == 2
