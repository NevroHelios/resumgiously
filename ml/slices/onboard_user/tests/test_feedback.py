"""C7 feedback + attribution on a tiny in-memory world."""
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ml.core import contracts
from ml.slices.onboard_user import feedback as F


def _jobs():
    rows = []
    for i in range(40):
        rows.append({"uid": f"j{i}", "company": ["Acme", "Beta", "Gamma", "Delta"][i % 4], "arch_ids": [i % 2],
                     "arch_w": [1.0], "level": [1, 1, 2, 3][i % 4] if i < 20 else 1, "level_conf": 0.8,
                     "remote": i % 3 == 0, "countries": ["IN"], "has_salary": i % 5 != 0})
    df = pl.DataFrame(rows).with_columns(pl.col("company").map_elements(F.company_key, return_dtype=pl.String)
                                         .alias("company_key"))
    return df, F.factor_map(df)


PROF = {"user_id": "u", "level": 1, "level_lo": -1, "level_hi": 1, "arch_ids": [0, 1], "arch_w": [0.6, 0.4],
        "country": "IN", "remote_only": False, "hide_no_salary": False, "min_pay_pctile": None, "never_companies": []}


def _sig(uid, y, kind="explicit", reason=None, w=None):
    return {"uid": uid, "y": y, "kind": kind, "reason": reason, "company": None,
            "w": w if w is not None else (1.0 if kind == "explicit" else (0.5 if y else 0.15))}


def test_company_rejection_never_moves_user_mix():
    _, jf = _jobs()
    sig = [_sig("j0", 0, reason="company")]          # j0: Acme, archetype 0
    p, attr, log = F.feedback_user(PROF, sig, jf)
    assert attr == ["company"] and p["never_companies"] == ["Acme"]
    assert (p["arch_ids"], p["arch_w"]) == (PROF["arch_ids"], PROF["arch_w"])
    q, _, log2 = F.feedback_user(PROF, sig, jf, attribution=False)      # naive baseline: it does move
    assert q["arch_w"] != PROF["arch_w"] and log2["company_rejected_in_mix"] == 1
    assert q["never_companies"] == ["Acme"]


def test_role_rejection_and_likes_move_mix():
    _, jf = _jobs()
    sig = [_sig("j0", 0, reason="role"), _sig("j2", 0, reason="role"), _sig("j1", 1)]   # reject arch 0, like arch 1
    p, attr, _ = F.feedback_user(PROF, sig, jf)
    assert attr[:2] == ["archetype", "archetype"]
    assert p["arch_ids"][0] == 1 and abs(sum(p["arch_w"]) - 1) < 1e-3


def test_level_window_narrows_after_two_level_rejections():
    _, jf = _jobs()
    sig = [_sig("j2", 0, reason="level"), _sig("j6", 0, reason="level")]   # level 2 jobs, user level 1 -> gap 1
    p, _, log = F.feedback_user(PROF, sig, jf)
    assert (p["level_lo"], p["level_hi"]) == (-1, 0) and p["arch_w"] == PROF["arch_w"]
    p1, _, _ = F.feedback_user(PROF, sig[:1], jf)                           # one is not enough
    assert p1["level_hi"] == 1


def test_implicit_skips_attributed_to_location_by_per_user_model():
    _, jf = _jobs()
    # opens every remote job, ignores every onsite one; archetypes and companies mixed -> location explains it
    sig = [_sig(f"j{i}", int(jf[f"j{i}"]["remote"]), kind="implicit") for i in range(20, 40)]
    p, attr, log = F.feedback_user(PROF, sig, jf)
    assert log["model"] == "fitted"
    neg = [a for s, a in zip(sig, attr) if s["y"] == 0]
    assert neg.count("location") >= 0.8 * len(neg)
    assert not p["remote_only"]              # C15: a hard filter needs at least one explicit reply ...
    assert p["never_companies"] == [] and p["arch_w"] != PROF["arch_w"]   # opens are likes (beta term)
    q, _, _ = F.feedback_user(PROF, sig + [_sig("j1", 0, reason="location")], jf)   # ... then it is set
    assert q["remote_only"]
    _, attr_prior, log_p = F.feedback_user(PROF, sig[:5], jf)
    assert log_p["model"] == "prior"


def test_repeated_skips_of_one_company_block_it():
    _, jf = _jobs()
    # skips every Acme job (j0, j4, ...), opens the rest; archetypes, levels, location balanced across companies
    sig = [_sig(f"j{i}", int(jf[f"j{i}"]["company"] != "Acme"), kind="implicit") for i in range(40)]
    p, attr, _ = F.feedback_user(PROF, sig, jf)
    assert "Acme" in p["never_companies"] and len(p["never_companies"]) == 1


def test_pay_rejections_set_hide_no_salary():
    _, jf = _jobs()
    sig = [_sig("j0", 0, reason="pay"), _sig("j5", 0, reason="pay")]          # both without salary
    p, _, _ = F.feedback_user(PROF, sig, jf)
    assert p["hide_no_salary"] and p["arch_w"] == PROF["arch_w"]


def test_update_mix_is_pure_and_normalised():
    assert F.update_mix([0], [1.0], [], []) == ([0], [1.0])
    ids, ws = F.update_mix([0, 1], [0.5, 0.5], [({2: 1.0}, 1.0)], [({0: 1.0}, 1.0)])
    assert abs(sum(ws) - 1) < 1e-3 and 2 in ids and ws[ids.index(1)] > ws[ids.index(0)] if 0 in ids else True


def test_build_signals_and_apply_feedback():
    jobs, _ = _jobs()
    t = datetime(2026, 12, 8, 9)
    imp = contracts.validate(pl.DataFrame({
        "user_id": ["u"] * 4, "uid": ["j0", "j1", "j2", "j3"], "position": [1, 2, 3, 4], "shown_at": [t] * 4,
        "opened_at": [None, t + timedelta(hours=1), None, None], "reply": [None] * 4}), "impressions")
    rep = contracts.validate(pl.DataFrame({
        "user_id": ["u", "u", "u"], "uid": ["j0", "j3", None], "date": ["2026-12-08"] * 3,
        "intent": ["not_interested", "like", "stop"], "reason": ["company", None, None],
        "company": ["Acme", None, None], "raw": ["never Acme", "nice", "stop"]}), "replies")
    s = F.build_signals(imp, rep).sort("uid")
    assert s["y"].to_list() == [0, 1, 0, 1] and s["kind"].to_list() == ["explicit", "implicit", "implicit", "explicit"]
    prof = pl.DataFrame([{**PROF, "user_id": "u"}]).pipe(lambda d: d)
    prof = contracts.validate(prof.with_columns(
        **{c: pl.lit(None) for c in contracts.SCHEMAS["user_profiles"] if c not in prof.columns}), "user_profiles")
    upd, att = F.apply_feedback(prof, imp, rep, jobs)
    contracts.validate(upd, "user_profiles")
    assert upd["never_companies"].to_list() == [["Acme"]]
    assert att.filter(pl.col("uid") == "j0")["factor"].item() == "company"
