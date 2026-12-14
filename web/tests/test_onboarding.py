"""Onboarding rules without the assistant model (llm not loaded) and without the matcher."""
import pytest

from web import llm
from web.onboarding import Onboarder, _home_cities
from web.resume_text import ResumeError, clean, extract
from web.engine import _split_reasons

RESUME = open("eval/users/hypo/hypo_us_backend_go.txt", encoding="utf-8").read().split("\n\n", 1)[1]


@pytest.fixture(scope="module")
def onb():
    assert not llm.ready()
    return Onboarder()


def _session(onb, modes=("remote", "hybrid"), resume=None):
    s = onb.new()
    s.setup = {"modes": {m: {"on": m in modes, "min": 100000 if m == "hybrid" else None, "max": None}
                         for m in ("remote", "hybrid", "onsite")},
               "currency": "USD", "period": "year", "country": "US", "city": "Austin"}
    s.resume_text = extract("r.txt", (resume or RESUME).encode())
    onb.rebuild(s)
    onb.start_chat(s)
    return s


def test_resume_text():
    assert clean("● Built X\n■ Did Y").splitlines()[1:] == ["- Built X", "- Did Y"]
    with pytest.raises(ResumeError):
        extract("cv.txt", b"too short")
    with pytest.raises(ResumeError):
        extract("cv.png", b"x" * 500)


def test_full_chat_and_matcher_user(onb):
    s = _session(onb)
    assert s.pending == "target"
    onb.answer(s, "", "Backend engineer")
    assert s.pending == "relocate"
    out = onb.answer(s, "I'd stay in Austin, but not abroad")
    assert s.answers["relocate"] in ("no", "cities") and "abroad" not in out[0]["text"]
    onb.answer(s, "", "1")                                      # more senior
    onb.answer(s, "German fluent and Spanish B1")
    onb.answer(s, "Acme Corp, Initech")
    onb.answer(s, "more fintech, no crypto")
    assert s.done
    u = onb.matcher_user(s)
    assert not onb.summary(s)["strict"] and (u["level_lo"], u["level_hi"]) == (0, 1)   # level confirmed: floor; experienced: +1 kept
    assert u["level"] == 3 and u["work_modes"] == ["remote", "hybrid"] and not u["remote_only"]
    assert u["city_strict"] and u["cities"] == ["Austin"] and u["open_to_relocate"] is False
    assert "de" in u["languages"] and "es" not in u["languages"]
    assert u["never_companies"] == ["Acme Corp", "Initech"] and u["avoid_keywords"] == ["crypto"]
    assert u["pay_floor_usd"] == {"hybrid": 100000.0}


def test_remote_only_skips_relocation(onb):
    s = _session(onb, modes=("remote",))
    onb.answer(s, "", "Backend engineer")
    assert s.pending == "level"
    assert onb.matcher_user(s)["remote_only"]


def test_relocation_rules(onb):
    s = _session(onb)
    onb.answer(s, "", "Backend engineer")
    onb.answer(s, "Happy to relocate to Germany or the Netherlands")
    assert s.answers["relocate"] == "abroad" and set(s.answers["reloc_countries"]) == {"DE", "NL"}
    assert _home_cities("Hyderabad or Pune", "IN") == ["Hyderabad", "Pune"]


def test_split_reasons():
    assert _split_reasons("A (x · y) · B · C") == ["A (x · y)", "B", "C"]


SEP = chr(10) * 2
STUDENT = open("eval/users/real_demo.txt", encoding="utf-8").read().split(SEP, 1)[1] if __import__("os").path.exists("eval/users/real_demo.txt") else ""


def test_stretch_choice(onb):
    s = _session(onb, resume=STUDENT)
    assert onb.summary(s)["stage"] == "exp_0_2" and not onb.summary(s)["strict"]   # students: 0-2 years, no hard band
    onb.answer(s, "", "Backend engineer")
    onb.answer(s, "", "no")
    assert s.pending == "level"
    out = onb.answer(s, "", "stretch")
    assert s.answers["stretch"] and "stretch" in out[0]["text"]
    u = onb.matcher_user(s)
    assert u["stretch"] and (u["level_lo"], u["level_hi"]) == (-1, 1)
    s2 = _session(onb, resume=STUDENT)
    onb.answer(s2, "", "Backend engineer"); onb.answer(s2, "", "no"); onb.answer(s2, "Just my level", "0")
    u2 = onb.matcher_user(s2)
    assert not u2["stretch"] and (u2["level_lo"], u2["level_hi"]) == (0, 1)   # level confirmed: floor, one step up
    s3 = _session(onb, resume=STUDENT)
    onb.answer(s3, "", "Backend engineer"); onb.answer(s3, "", "no")
    onb.answer(s3, "sure, show me a few reach roles too")
    assert s3.answers["stretch"]


@pytest.mark.parametrize("value,text,want", [
    ("within_country", "", "within_country"), ("abroad", "", "abroad"), ("abroad_only", "", "abroad_only"),
    (None, "both, here and abroad", "abroad"), (None, "India or abroad, either works", "abroad"),
    (None, "only abroad please", "abroad_only"), (None, "I don't want to move abroad", "within_country"),
])
def test_home_abroad_both(onb, value, text, want):
    s = _session(onb)
    onb.answer(s, "", "Backend engineer")
    assert s.pending == "relocate"
    onb.answer(s, text, value)
    assert s.answers["relocate"] == want
    u = onb.matcher_user(s)
    assert u["abroad_only"] == (want == "abroad_only")
    assert u["open_to_relocate"] == (want in ("abroad", "abroad_only"))
    assert "US" in u["countries_ok"]


def test_claude_resume_partial_dates(onb):
    """Claude may give a start without an end (or the reverse): the profile must still build (was a 500)."""
    from unittest import mock
    from web import claude_llm
    fake = {"education": [{"institution": "X Univ, Pune", "degree": "BTech", "start": None, "end": "2027",
                           "ongoing": True, "details": []}],
            "experience": [{"organization": "A", "title": "ML Intern", "kind": "internship", "start": "2026-05",
                            "end": None, "ongoing": False, "bullets": ["Built a RAG service in Python"]}],
            "projects": [{"name": "P", "stack": ["Python"], "start": "2025", "end": None, "bullets": []},
                         {"name": "Q", "stack": [], "start": None, "end": "2024-03", "bullets": []}],
            "skills": [{"category": "Skills", "items": ["Python", "Docker"]}], "achievements": [], "languages": []}
    with mock.patch.object(claude_llm, "_call", return_value=fake), \
            mock.patch.object(claude_llm, "ready", return_value=True):
        r = claude_llm.parse_resume("x", {})
        assert all((e.start is None) == (e.end is None) for es in r.sections.values() for e in es)
        s = _session(onb)
        assert onb.summary(s)["stage"]


def _edit(onb, s, text, calls, reply=""):
    """One typed message with Claude's edit tools mocked to return these tool calls."""
    from unittest import mock
    from web import claude_llm
    with mock.patch.object(claude_llm, "ready", return_value=True), \
            mock.patch.object(claude_llm, "parse_resume", return_value=None),             mock.patch.object(claude_llm, "edit_turn", return_value={"calls": calls, "text": reply}):
        return onb.answer(s, text)


def test_chat_edit_tools(onb):
    """Typed instructions go through Claude's edit tools: roles, level, window, location and filters change, a
    question the edit settled is not asked again, and a typed question keeps the pending one open."""
    s = _session(onb)
    assert s.pending == "target"
    out = _edit(onb, s, "switch my roles to AI safety and generalist",
                [{"name": "set_roles", "input": {"roles": ["AI Safety", "Operations Generalist"], "mode": "replace",
                                                 "title_must_match": None}}])
    assert onb.roles(s) == (["AI Safety", "Operations Generalist"], "you")
    assert out[0]["edited"] and "AI Safety" in out[0]["text"] and s.pending == "relocate"
    _edit(onb, s, "also mid-level, any time, and I'd move to the UK",
          [{"name": "set_level", "input": {"level": None, "include_stretch": True}},
           {"name": "set_posting_window", "input": {"days": 0, "include_undated": None}},
           {"name": "set_location", "input": {"country": None, "city": None, "relocate": None,
                                              "add_countries": ["GB"], "remove_countries": [],
                                              "remote_jobs_abroad_only": None}},
           {"name": "set_roles", "input": {"roles": ["Program Manager"], "mode": "add", "title_must_match": None}}])
    assert s.answers["stretch"] and s.setup["max_age_days"] == 0
    assert s.answers["reloc_countries"] == ["GB"] and s.answers["relocate"] == "abroad"
    assert onb.roles(s)[0] == ["AI Safety", "Operations Generalist", "Program Manager"]
    assert "level" in s.asked and "relocate" in s.asked and s.pending == "languages"    # settled: not asked again
    out = _edit(onb, s, "what roles am I matched for?", [], reply="AI Safety, Operations Generalist, Program Manager.")
    assert out[0]["text"].startswith("AI Safety") and s.pending == "languages"
    _edit(onb, s, "turn off hybrid, remote pay at least 90000, and hide Acme",
          [{"name": "set_work_mode", "input": {"mode": "hybrid", "on": False, "min_pay": None, "max_pay": None}},
           {"name": "set_work_mode", "input": {"mode": "remote", "on": None, "min_pay": 90000, "max_pay": None}},
           {"name": "set_preferences", "input": {"more_of_add": [], "more_of_remove": [], "less_of_add": [],
                                                 "less_of_remove": [], "hide_companies_add": ["Acme"],
                                                 "hide_companies_remove": [], "visa_needed": None}}])
    u = onb.matcher_user(s)
    assert u["work_modes"] == ["remote"] and u["never_companies"] == ["Acme"] and u["pay_floor_usd"] == {"remote": 90000.0}
    bad = _edit(onb, s, "turn everything off", [{"name": "set_work_mode", "input": {"mode": m, "on": False,
                                                                                  "min_pay": None, "max_pay": None}}
                                                for m in ("remote", "hybrid", "onsite")])
    assert "couldn't apply" in bad[0]["text"] and u["work_modes"] == onb.matcher_user(s)["work_modes"]


def test_matches_page_filters(onb):
    """The matches page's filters (way of working, level one up, job types, pay listed) reach the matcher's user."""
    s = _session(onb)
    u = onb.matcher_user(s)
    assert not u["hide_no_salary"] and not u["stretch"]
    onb.apply_filters(s, {"modes": {"remote": {"on": True, "min": None, "max": None},
                                    "hybrid": {"on": False, "min": 100000, "max": None}},
                          "stretch": True, "job_types": ["full_time", "contract"], "hide_no_salary": True})
    u = onb.matcher_user(s)
    assert u["work_modes"] == ["remote"] and u["stretch"] and u["hide_no_salary"]
    assert u["job_types"] == ["full_time", "contract"] and s.setup["modes"]["hybrid"]["min"] == 100000
    with pytest.raises(ValueError):
        onb.apply_filters(s, {"job_types": []})
    with pytest.raises(ValueError):
        onb.apply_filters(s, {"modes": {m: {"on": False} for m in ("remote", "hybrid", "onsite")}})
    assert onb.matcher_user(s)["work_modes"] == ["remote"]


def test_new_grad_and_experience_range(onb):
    """2026-12-10: "Student / new grad" is a choice again (a range of new-grad levels only, tight years gate), and a
    user can span stages (new grad -> 2-5 years) and see every level in between; a picked level clears the range."""
    s = _session(onb, resume=STUDENT)
    onb.correct(s, "stage", "new_grad")
    sm, u = onb.summary(s), onb.matcher_user(s)
    assert sm["stage"] == "new_grad" and sm["stage_label"] == "Student / new grad"
    assert u["stage"] == "exp_0_2" and u["exp_range"] == ["new_grad", "new_grad"] and u["level_span"] == (0, 1)
    assert (u["level"] + u["level_lo"], u["level"] + u["level_hi"]) == (0, 1)
    onb.apply_filters(s, {"exp_range": ["exp_2_5", "new_grad"]})          # either order
    u = onb.matcher_user(s)
    assert u["exp_range"] == ["new_grad", "exp_2_5"] and u["level_span"] == (0, 2)
    assert onb.summary(s)["exp_range_label"] == "Student / new grad to 2-5 years"
    onb.apply_filters(s, {"stretch": True})
    assert onb.matcher_user(s)["level_span"] == (0, 3)                   # stretch: one more on top
    onb.apply_filters(s, {"stretch": False, "exp_range": []})             # cleared: the profile's own band again
    assert "level_span" not in onb.matcher_user(s)
    onb.apply_filters(s, {"exp_range": ["exp_0_2", "exp_0_2"]})
    onb.correct(s, "level", 3)
    assert onb.matcher_user(s).get("exp_range") is None
    onb.correct(s, "stage", "new_grad")
    onb.correct(s, "stage", "exp_5_10")
    assert onb.summary(s)["exp_range"] is None
    with pytest.raises(ValueError):
        onb.apply_filters(s, {"exp_range": ["new_grad"]})
    with pytest.raises(ValueError):
        onb.apply_filters(s, {"exp_range": ["phd", "exp_0_2"]})


def test_company_type_filters(onb):
    s = _session(onb, resume=STUDENT)
    assert onb.matcher_user(s)["company_groups"] == [] and not onb.matcher_user(s)["hide_staffing"]
    onb.apply_filters(s, {"company_groups": ["early_startup"], "hide_staffing": True})
    u = onb.matcher_user(s)
    assert u["company_groups"] == ["early_startup"] and u["hide_staffing"]
    with pytest.raises(ValueError):
        onb.apply_filters(s, {"company_groups": ["unicorns"]})
    said, bad = onb.apply_edits(s, [{"name": "set_company_types", "input": {"groups": ["scaleup", "big_tech"],
                                                                            "hide_recruiters": None}},
                                    {"name": "set_experience_range", "input": {"from_stage": "new_grad",
                                                                               "to_stage": "exp_0_2", "clear": None}}])
    u = onb.matcher_user(s)
    assert not bad and u["company_groups"] == ["scaleup", "big_tech"] and u["hide_staffing"]
    assert u["exp_range"] == ["new_grad", "exp_0_2"] and u["level_span"] == (0, 1)


def test_stage_and_years_stay_one_fact(onb):
    """A stage or years fixed in the profile panel rebuilds the level band and years gate, not only the label (a new
    grad corrected to 0-2 years kept the new-grad hard band and lost one-level-up roles)."""
    s = _session(onb, resume=STUDENT)
    onb.correct(s, "stage", "exp_0_2")
    sm, u = onb.summary(s), onb.matcher_user(s)
    assert sm["stage"] == "exp_0_2" and (u["level_lo"], u["level_hi"]) == (-1, 0)   # resume roles: no step up
    onb.apply_filters(s, {"roles": ["Backend engineer"]})
    assert onb.matcher_user(s)["level_hi"] == 1                                     # picked roles: one level up
    onb.correct(s, "stage", "exp_2_5")
    assert onb.summary(s)["stage"] == "exp_2_5" and 2 <= onb.summary(s)["exp_years"] <= 5   # years moved into range
    s2 = _session(onb, resume=STUDENT)
    onb.correct(s2, "exp_years", 6)
    assert onb.summary(s2)["stage"] == "exp_5_10" and onb.summary(s2)["exp_years"] == 6


def test_new_grad_step_up_only_for_picked_roles(onb):
    """0-2 years: own level and below for roles read from the resume; one level up once roles are picked or with
    stretch (blind A/B, eval/ab_1209)."""
    s = _session(onb, resume=open("eval/users/real_demo.txt", encoding="utf-8").read())
    if onb.matcher_user(s)["stage"] != "exp_0_2":
        pytest.skip("resume no longer reads as 0-2 years")
    assert onb.matcher_user(s)["level_hi"] == 0
    s.answers["stretch"] = True
    assert onb.matcher_user(s)["level_hi"] >= 1
    s.answers["stretch"] = False
    onb.apply_filters(s, {"roles": ["AI Engineer"]})
    assert onb.matcher_user(s)["level_hi"] == 1


def test_resume_roles_are_short_titles():
    """A resume's target line becomes short role titles: objective sentences, run-ons and bare nouns are dropped,
    graph names come first and stay whole, commas inside brackets stay."""
    from web.onboarding import clean_roles
    got = clean_roles("AI engineer / LLM evaluation / AI safety engineering roles; open to agentic and RAG "
                      "engineering / AI Engineer / GenAI Engineer")
    assert "AI engineer" not in got and not any(" and " in x or len(x) > 60 for x in got)
    assert {"GenAI Engineer", "AI safety engineering"} <= set(got) and len(got) <= 5
    assert clean_roles("To obtain a rewarding position in a growing company") == []
    assert clean_roles("data scientist starting January 2024 / Recruiter") == ["Recruiter"]
    assert clean_roles("System Administrator (Linux, Windows) / Engineer") == ["System Administrator (Linux, Windows)"]


def test_resume_roles_keep_graph_names_with_separators():
    """Graph names that contain ' / ' or a comma are matched whole before the split (about 1 in 3 has one)."""
    from unittest import mock
    from web import claude_llm
    from web.onboarding import clean_roles
    names = ["Business Analyst (IT / Functional)", "AI / ML Engineering", "Recruiting, Talent & People", "Data Analyst"]
    with mock.patch.object(claude_llm, "graph_role_names", return_value=names):
        assert clean_roles("Business Analyst (IT / Functional) / Data Analyst") ==             ["Business Analyst (IT / Functional)", "Data Analyst"]
        assert clean_roles("open to AI / ML Engineering roles; recruiting, talent & people") ==             ["AI / ML Engineering", "Recruiting, Talent & People"]
        assert clean_roles("Senior AI / ML Engineering Lead") == ["Senior AI / ML Engineering Lead"]   # inside a phrase


def test_unknown_country_is_kept_strict_and_said(onb):
    """A country the app can't read is never dropped (that switched the location filter off): it stays, the matcher
    finds no jobs in it (only worldwide ones), and the chat says so. Any ISO country is read."""
    from web.onboarding import home_country
    assert home_country({"country": "Serbia"}) == ("RS", True) and home_country({"country": "rs"}) == ("RS", True)
    s = _session(onb)
    s.setup["country"] = "Narnia"
    onb.rebuild(s)
    out = onb.start_chat(s)
    assert "NARNIA" in s.chat[0]["text"] and out
    u = onb.matcher_user(s)
    assert u["country"] == "NARNIA" and u["countries_ok"] == ["NARNIA"]
    s.setup["country"] = "RS"
    assert onb.matcher_user(s)["country"] == "RS"
