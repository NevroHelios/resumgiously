from datetime import datetime

import polars as pl
import pytest

from ml.core import contracts
from ml.slices.reply import parse as P
from ml.slices.reply import run as R


@pytest.mark.parametrize("text,ctx,intent,reason", [
    ("Looks great, thanks!", None, "like", None),
    ("Sehr interessant", None, "like", None),              # 'interessant' must not read as a negation (…nt)
    ("mast hai, apply kar diya", None, "apply", None),
    ("never TCS again", {"company": "TCS"}, "not_interested", "company"),
    ("Infosys mat bhejo yaar", {"company": "Infosys"}, "not_interested", "company"),   # 'mat bhejo' + name != stop
    ("kuch din mat bhejo", None, "stop", None),
    ("15k stipend? no way", None, "not_interested", "pay"),   # '?' mid-text is not a question
    ("is this remote?", None, "question", None),               # location word in a question is not a rejection
    ("Kannst du mir ähnliche Stellen schicken?", None, "more_like_this", None),
    ("Zu weit weg, ich will nicht umziehen", None, "not_interested", "location"),
    ("too senior for me, I'm still in college", None, "not_interested", "level"),
    ("not interested", None, "not_interested", "other"),
])
def test_cases(text, ctx, intent, reason):
    p = P.parse_reply(text, ctx)
    assert (p["intent"], p["reason"]) == (intent, reason)
    assert set(p["targets"]) == {"company", "archetype", "level", "location", "pay"}
    assert -1 <= p["sentiment"] <= 1


def test_targets():
    p = P.parse_reply("too junior", None)
    assert p["targets"]["level"] == {"direction": "too_junior"}
    p = P.parse_reply("sirf remote chahiye bhai")
    assert p["reason"] == "location" and p["targets"]["location"]["remote_only"]
    p = P.parse_reply("3 LPA is way below what I make")
    assert p["targets"]["pay"] == {"amount": 3.0, "unit": "lpa"}
    p = P.parse_reply("heard the culture at Accenture is toxic, skip", {"company": "Accenture"})
    assert p["targets"]["company"] == "Accenture"


def test_eval_sets():
    dev = R.evaluate(R.load_jsonl("eval/replies/replies_eval.jsonl"))
    assert dev["n"] >= 80 and dev["intent_reason_acc"] >= 0.95
    ho = R.evaluate(R.load_jsonl("eval/replies/replies_holdout.jsonl"))
    assert ho["acc_when_answered"] >= 0.8                     # abstentions go to the (future) LLM fallback


def test_llm_hook_only_on_low_confidence():
    calls = []

    def fake(text, ctx, rules):
        calls.append(text)
        return {"intent": "not_interested", "reason": "bogus", "sentiment": -3}
    P.set_llm_fallback(fake)
    try:
        assert P.parse_reply("Looks great")["source"] == "rules" and not calls
        p = P.parse_reply("meh")
        assert calls == ["meh"] and p["source"] == "llm" and p["reason"] == "other" and p["sentiment"] == -1
        P.set_llm_fallback(lambda *a: {"intent": "dance"})        # invalid answer -> rules result kept
        assert P.parse_reply("meh")["intent"] == "other"
    finally:
        P.set_llm_fallback(None)
    assert "JSON" in P.llm_prompt("meh", {"company": "X", "title": "Y"})


def test_inbox_to_replies(tmp_path):
    imp = pl.DataFrame({"user_id": ["u1", "u1"], "uid": ["j1", "j2"], "position": [1, 2],
                        "shown_at": [datetime(2026, 12, 8, 9), datetime(2026, 12, 8, 9)],
                        "opened_at": [None, None], "reply": [None, None]})
    imp = contracts.validate(imp, "impressions")
    inbox = pl.DataFrame({"user_id": ["u1", "u1", "u1"], "date": ["2026-12-08"] * 3, "position": [2, None, None],
                          "text": ["too far, can't relocate", "never Acme again", "stop"]})
    inbox = R.resolve_uids(inbox, imp)
    assert inbox["uid"].to_list() == ["j2", None, None]
    ctx = {"j1": {"company": "Acme", "title": "Dev"}, "j2": {"company": "Beta", "title": "Dev"}}
    rep = R.parse_inbox(inbox, ctx, {"u1": ["j1", "j2"]})
    contracts.validate(rep, "replies")
    assert rep["uid"].to_list() == ["j2", "j1", None]
    assert rep["reason"].to_list() == ["location", "company", None]
    assert rep["company"].to_list() == [None, "Acme", None]
