"""Persona simulation (real-matcher mode): the hidden-truth, behaviour and parse wiring, without loading the matcher."""
import numpy as np

from ml.slices.evaluate import simulate_real as S
from ml.slices.reply.parse import parse_reply

U = {"user_id": "syn:1", "level": 1, "level_lo": -1, "level_hi": 1, "arch_ids": [5, 7], "arch_w": [0.6, 0.4],
     "remote_only": False, "hide_no_salary": False}


def _job(uid, company="Acme", arch=5, level=1, remote=False, salary=True):
    return {"uid": uid, "company": company, "company_key": company.lower(), "title": "Engineer", "arch_ids": [arch],
            "arch_w": [0.9], "level": level, "level_conf": 0.8, "remote": remote, "has_salary": salary}


def test_failing_factors():
    t = S.Truth("mixed", {7}, -1, 0, True, True, {"beta": "Beta"})
    assert S.failing(t, U, _job("a", arch=7, remote=True)) == []
    assert S.failing(t, U, _job("b", arch=5, level=2, salary=False)) == ["archetype", "level", "location", "pay"]
    assert S.failing(t, U, _job("c", company="Beta", arch=7, remote=True)) == ["company"]


def test_behaviour_replies_parse_to_the_intended_reason():
    rng = np.random.default_rng(0)
    t = S.Truth("company_only", {5}, -1, 1, False, False, {"acme": "Acme"})
    got = [S.behave(t, U, _job("x"), rng) for _ in range(200)]
    assert not any(o for o, _, _ in got)                      # disliked company: never opened
    texts = [x for _, x, _ in got if x]
    assert 60 < len(texts) < 140
    reasons = [parse_reply(x, {"company": "Acme"})["reason"] for x in texts]
    assert reasons.count("company") / len(reasons) > 0.6       # one template is phrased so C13 misses it


def test_oracle_profile_and_text():
    t = S.Truth("mixed", {7, 9}, -1, 0, True, False, {"acme": "Acme"})
    o = S.oracle_profile(U, t)
    assert o["arch_ids"] == [7, 9] and o["level_hi"] == 0 and o["remote_only"] and o["never_companies"] == ["Acme"]
    assert S.onboarding_text([5, 7], [0.9, 0.1], {5: (["ml engineer"], ["python"])}) == "ml engineer python"
    assert S.mix_l1([1], [1.0], [1, 2], [0.5, 0.5]) == 1.0
