"""Feedback endpoints (save / not for me / apply tracking) and refilling picks after a dismissal."""
from fastapi.testclient import TestClient

from web import server
from web.onboarding import Session


def _card(i, co, explore=False):
    return {"uid": f"u{i}", "company": co, "title": f"T{i}", "url": f"https://x/{i}", "explore": explore, "rank": i}


def test_drop_dismissed_refills_one_per_company_and_keeps_wildcard_last():
    res = {"picks": [_card(1, "A"), _card(2, "B"), _card(3, "W", explore=True)],
           "more": [_card(4, "A"), _card(5, "C"), _card(6, "D")], "programs": []}
    out = server._drop_dismissed(res, {"u2": "role"})
    assert [c["uid"] for c in out["picks"]] == ["u1", "u5", "u3"]     # u4 skipped: company A already picked
    assert [c["rank"] for c in out["picks"]] == [1, 2, 3]
    assert out["picks"][-1]["explore"]


class _Onb:
    def __init__(self):
        self.sessions = {"s1": Session(id="s1")}

    def rebuild(self, s):
        pass


def test_feedback_flow():
    server.STATE["onb"] = _Onb()
    c = TestClient(server.app)
    card = {"title": "Data Engineer", "company": "HyPlus", "url": "https://e/1"}
    assert c.post("/api/session/s1/feedback", json={"uid": "j1", "action": "save", "card": card}).status_code == 200
    assert c.get("/api/session/s1/tracker").json()["items"][0]["status"] == "saved"
    c.post("/api/session/s1/feedback", json={"uid": "j1", "action": "applied", "card": card})
    items = c.get("/api/session/s1/tracker").json()["items"]
    assert len(items) == 1 and items[0]["status"] == "applied" and items[0]["source"] == "portal"
    c.post("/api/session/s1/feedback", json={"uid": "j1", "action": "heard", "answer": "interview"})
    assert c.get("/api/session/s1/tracker").json()["items"][0]["status"] == "interviewing"
    r = c.post("/api/session/s1/feedback", json={"uid": "j2", "action": "not_for_me", "reason": "company", "card": card})
    s = server.STATE["onb"].sessions["s1"]
    assert r.status_code == 200 and s.dismissed == {"j2": "company"} and s.answers["avoid"] == ["HyPlus"]
    assert c.post("/api/session/s1/feedback", json={"uid": "j3", "action": "not_for_me", "reason": "x"}).status_code == 400
    assert c.post("/api/session/s1/feedback", json={"uid": "j3", "action": "nope"}).status_code == 400
    assert c.post("/api/session/zz/feedback", json={"uid": "j3", "action": "save"}).status_code == 404
