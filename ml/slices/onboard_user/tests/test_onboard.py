import math
import os
import re
import time

import numpy as np
import polars as pl
import pytest

from ml.core import contracts
from ml.slices.onboard_user import parse, profile, skills, synthetic

DEMO = "eval/users/real_demo.txt"
SYN = "users/synthetic_load_users_1000000.parquet"


@pytest.fixture(scope="module")
def matcher():
    return skills.get_matcher(dev=True)          # core matcher if present, else fallback


@pytest.fixture(scope="module")
def demo(matcher):
    r = parse.load(DEMO)
    row, dbg = profile.build_profile(r, matcher)
    return r, row, dbg


def _names(row, matcher, k):
    return [f"{s} {matcher.name(s)}".lower() for s in row["skill_ids"][:k]]


# ---------- real user: real:demo ----------
def test_demo_header_and_stage(demo):
    r, row, _ = demo
    assert row["user_id"] == "real:demo"
    assert row["country"] == "IN"
    assert row["stage"] == "exp_0_2"                       # header says year_3_4: students are part of 0-2 years
    assert row["level"] in (0, 1)
    assert row["engineering"] is True
    assert (row["level_lo"], row["level_hi"]) == (-1, 1) and row["stretch"] is False   # 0-2 years: one step up
    from ml.slices.daily_match.config import CFG
    from ml.slices.onboard_user.profile import STRICT_STAGES
    assert tuple(CFG["strict_stages"]) == STRICT_STAGES
    assert row["remote_only"] is False and row["min_pay_pctile"] is None and row["never_companies"] == []


def test_demo_sections(demo):
    r, _, _ = demo
    exp = r.sections["experience"]
    assert [e.org for e in exp][:1] == ["Syngenta"] and len(exp) == 4
    assert all(e.start is not None for e in exp)
    assert len(r.sections["projects"]) == 2 and len(r.sections["education"]) == 2
    assert r.sections["skills"] and r.sections["achievements"]
    syn = exp[0]
    assert syn.ongoing and math.isclose(syn.end, parse.TODAY_Y)


def test_demo_top_skills(demo, matcher):
    _, row, _ = demo
    top = _names(row, matcher, 20)
    for pat in [r"\brag\b|retrieval.augmented", r"llm.?eval|evaluation", r"\bmcp\b|model context protocol"]:
        assert any(re.search(pat, t) for t in top), (pat, top)
    allnames = _names(row, matcher, len(row["skill_ids"]))
    i = next(i for i, t in enumerate(allnames) if "fastapi" in t)
    assert row["skill_w"][i] > 0.3 + 1e-6, "FastAPI has project evidence, so it must beat a skills-list-only weight"


def test_demo_recent_roles_outweigh_older(demo):
    _, _, dbg = demo
    rec = {e["header"]: e["recency"] for e in dbg["entries"] if e["section"] == "experience"}
    get = lambda key: next(v for h, v in rec.items() if key in h)
    assert get("Syngenta") > get("Suav Tech")
    assert get("WebOps") > get("Suav Tech")
    assert get("Syngenta") > 0.9 and get("Suav Tech") < 0.6


def test_demo_query_text(demo):
    _, row, _ = demo
    assert row["target_text"].startswith("AI engineer")
    assert row["query_text"].startswith(row["target_text"])
    assert "agentic layer" in row["query_text"]          # most recent bullet is included


def test_contract_validates(demo):
    _, row, _ = demo
    df = pl.DataFrame([row], schema=contracts.SCHEMAS["user_profiles"])
    assert contracts.validate(df, "user_profiles").height == 1


# ---------- rules on small fixtures (fallback matcher so the numbers are exact) ----------
FB = skills.FallbackMatcher()


def _resume(edu, exp, skills_line="Skills\nPython, Kubernetes", header="user_id: real:t\n"):
    return parse.parse_resume(f"{header}\nEducation\n{edu}\n\n{skills_line}\n\nExperience\n{exp}\n")


def test_evidence_weights():
    r = _resume("Some University 2019 – 2023", "Acme, Engineer, Oct 2026 – Present\n- Built services in Python")
    row, _ = profile.build_profile(r, FB)
    w = dict(zip(row["skill_ids"], row["skill_w"]))
    assert math.isclose(w["fb:kubernetes"], 0.3, abs_tol=1e-6)      # skills list only
    assert w["fb:python"] > 0.9                                         # recent bullet (+ list)


def test_recency_tau_by_stage():
    exp = "Old Co, Engineer, Jan 2024 – Dec 2024\n- Wrote Python"
    work = _resume("Uni 2019 – 2023", exp)
    early = _resume("Uni 2026 – 2030", exp)
    _, d_work = profile.build_profile(work, FB)
    _, d_early = profile.build_profile(early, FB)
    assert profile.infer_stage(early) == "exp_0_2" and profile.infer_level(early, "exp_0_2") == 0
    r_work, r_early = d_work["entries"][0]["recency"], d_early["entries"][0]["recency"]
    assert r_work < 0.25 < 0.7 < r_early                               # ~2.4 y old: focused vs blended
    assert math.isclose(math.exp(-2 / profile.TAU_FOCUSED), 0.2)


@pytest.mark.parametrize("edu,exp,stage", [
    ("Uni 2023 – 2027", "", "exp_0_2"),               # students and new grads: 0-2 years
    ("Uni 2026 – 2030", "", "exp_0_2"),
    ("Uni 2022 – May 2026", "", "exp_0_2"),
    ("Uni 2014 – 2018", "Big Co, Senior Engineer, Jan 2019 – Present\n- Python", "exp_5_10"),
    ("Uni 2020 – 2024", "Co, Analyst, Jul 2024 – Present\n- Excel", "exp_2_5"),
])
def test_stage_inference(edu, exp, stage):
    assert profile.infer_stage(_resume(edu, exp)) == stage


def test_level_from_latest_title():
    r = _resume("Uni 2014 – 2018", "Big Co, Senior Engineer, Jan 2019 – Present\n- Python")
    assert profile.infer_level(r, profile.infer_stage(r)) == 3
    r = _resume("Uni 2014 – 2018", "Big Co, Engineering Manager, Jan 2019 – Present\n- Python")
    assert profile.infer_level(r, profile.infer_stage(r)) == 5


def test_target_anchors_query():
    r = _resume("Uni 2019 – 2023", "Acme, Marketing Lead, 2024 – Present\n- Ran SEO campaigns",
                header="user_id: real:t\ntarget: AI safety roles\n")
    row, _ = profile.build_profile(r, FB)
    assert row["query_text"].startswith("AI safety roles")
    assert "fb:ai_safety" in row["skill_ids"]                          # target adds an anchor weight


def test_date_parsing():
    assert parse.parse_dates("X, Oct 2026 – Present")[2] is True
    a, b, _, _ = parse.parse_dates("2025 – May 2026")
    assert math.isclose(a, 2025.5) and math.isclose(b, 2026 + 5 / 12)


# ---------- synthetic load users ----------
def _syn_frame():
    return pl.DataFrame({
        "user_id": pl.Series([0, 1, 2], dtype=pl.UInt32), "stage": ["year_1", "exp_2_5", "new_grad"],
        "engineering": [True, False, True], "country": ["IN", "US", "DE"], "level": pl.Series([0, 2, 1], dtype=pl.Int8),
        "arch1": pl.Series([5, 7, 9], dtype=pl.UInt16), "arch2": pl.Series([6, None, 10], dtype=pl.UInt16),
        "arch3": pl.Series([None, None, 11], dtype=pl.UInt16),
        "w1": pl.Series([0.6, 1.0, 0.5], dtype=pl.Float32), "w2": pl.Series([0.4, 0.0, 0.3], dtype=pl.Float32),
        "w3": pl.Series([0.0, 0.0, 0.2], dtype=pl.Float32),
        "target_arch": pl.Series([None, 99, 10], dtype=pl.UInt16),
        "remote_only": [False, True, False], "min_pay_pctile": pl.Series([None, 0.4, None], dtype=pl.Float32),
        "hide_unpaid_trial": [False, False, True], "hide_no_salary": [True, False, False],
        "level_lo": pl.Series([-1, -2, 0], dtype=pl.Int8), "level_hi": pl.Series([1, 1, 0], dtype=pl.Int8),
        "group_key": ["a", "b", "c"],
    })


def test_synthetic_convert():
    out = contracts.validate(synthetic.convert(_syn_frame()), "user_profiles")
    rows = out.to_dicts()
    assert [r["user_id"] for r in rows] == ["syn:0", "syn:1", "syn:2"]
    assert rows[0]["arch_ids"] == [5, 6] and np.allclose(rows[0]["arch_w"], [0.6, 0.4])
    assert rows[0]["target_text"] is None
    assert rows[1]["arch_ids"] == [99, 7] and np.allclose(rows[1]["arch_w"], [0.5, 0.5])   # pivot target anchored
    assert rows[2]["arch_ids"] == [10, 9, 11] and np.allclose(rows[2]["arch_w"], [0.65, 0.25, 0.1])  # merged dup
    assert rows[2]["target_text"] == "arch:10"
    assert all(r["skill_ids"] == [] and r["query_text"] == "" for r in rows)
    assert rows[1]["level_lo"] == -2 and rows[1]["remote_only"] is True
    assert np.allclose(out["arch_w"].list.sum().to_numpy(), 1.0)


@pytest.mark.skipif(not os.path.exists(SYN), reason="1M synthetic file not generated")
def test_synthetic_1m_fast():
    t0 = time.time()
    out = contracts.validate(synthetic.convert(pl.read_parquet(SYN)), "user_profiles")
    assert time.time() - t0 < 15
    assert out.height == 1_000_000 and out["user_id"].n_unique() == 1_000_000
    assert out["arch_ids"].list.len().min() >= 1


# ---------- round-1 fields: exp_years, languages, stated location preferences ----------
from ml.slices.onboard_user import prefs  # noqa: E402

_RESUME = """user_id: t:1
stage: exp_2_5   (3 years of work)
country: DE   (based in Berlin; German B1, English fluent)
target: Data engineer roles (Python, Spark); Berlin or remote Germany

Education
TU Dresden, 2017 – 2021, Master of Science in Computer Science
Languages: English (fluent), German (B1), Portuguese (native)

Technical Skills
Languages: Python, SQL, Scala (basic)

Experience
Acme GmbH, Data Engineer, Berlin, Jan 2024 – Dec 2024
- Built pipelines
Beta GmbH, Data Engineer (part-time, overlapping), Berlin, Jul 2024 – Dec 2024
- Built more pipelines
Gamma AG, Data Engineering Intern, Berlin, Jan 2023 – Dec 2023
- Helped
"""


def test_exp_years_evidence_weighted_without_double_counting():
    r = parse.parse_resume(_RESUME)
    # 12 job months (the overlap counts once) + 12 internship months at 0.5
    assert profile.exp_years(r) == pytest.approx(1.5, abs=0.02)
    # no dated entries: the stated "N years" in the stage note
    r2 = parse.parse_resume("stage: exp_2_5   (4 years of full-time work)\n\nExperience\nAcme, Engineer\n")
    assert profile.exp_years(r2) == 4.0


def test_languages_from_resume_line_and_header():
    r = parse.parse_resume(_RESUME)
    # "Languages: Python, SQL" names no human language and is skipped; German B1 is below working level
    assert prefs.languages(r, prefs.header_lang_text(r.header)) == ["en", "pt"]
    r = parse.parse_resume("user_id: t\ncountry: DE\n\nSkills\nLanguages spoken: German (native), English (C1)\n")
    assert prefs.languages(r, prefs.header_lang_text(r.header)) == ["de", "en"]
    r = parse.parse_resume("user_id: t\ncountry: NL\n\nSkills\nPython\n")
    assert prefs.languages(r, prefs.header_lang_text(r.header)) == ["en"]     # default en; Dutch not assumed
    r = parse.parse_resume("user_id: t\n\nSkills\nLanguages: Spanish (native), English (A2)\n")
    assert prefs.languages(r, "") == ["es"]                                   # stated low English drops the default


@pytest.mark.parametrize("header,want", [
    ({"target": "Senior frontend engineer roles (React); remote US only", "c": "US"}, (True, ["US"], None)),
    ({"target": "Frontend roles", "country_note": "based in Ohio; wants fully remote within the US", "c": "US"},
     (True, ["US"], None)),
    ({"target": "SRE roles; Amsterdam or remote EU", "c": "NL"}, (False, ["NL"], None)),
    ({"target": "Data engineer roles; mid level, Berlin or remote Germany"}, (False, ["DE"], None)),
    ({"target": "ML engineer; open to relocation within the EU"}, (False, ["DE"] + [c for c in prefs.EU_EEA if c != "DE"], True)),
    ({"target": "Backend roles; willing to relocate to the Netherlands or Germany"}, (False, ["DE", "NL"], True)),
    ({"target": "Backend roles in Munich; not open to relocation"}, (False, ["DE"], False)),
    ({"target": "Fully remote or hybrid in Berlin"}, (False, ["DE"], None)),
])
def test_location_prefs(header, want):
    p = prefs.location_prefs(header, header.get("c", "DE"))
    assert (p["remote_only"], sorted(p["countries_ok"]), p["open_to_relocate"]) == (want[0], sorted(want[1]), want[2])


def test_profile_row_has_round1_columns(matcher):
    row, _ = profile.build_profile(parse.parse_resume(_RESUME), matcher)
    df = contracts.validate(pl.DataFrame([row], schema=contracts.SCHEMAS["user_profiles"]), "user_profiles")
    r = df.row(0, named=True)
    assert r["languages"] == ["en", "pt"] and r["countries_ok"] == ["DE"] and r["remote_only"] is False
    assert r["exp_years"] == pytest.approx(1.5, abs=0.02) and r["open_to_relocate"] is None


def test_stage_merge_legacy_ids():
    from ml.core import contracts
    assert [contracts.canon_stage(s) for s in ("year_1", "year_3_4", "new_grad", "exp_2_5")] == ["exp_0_2"] * 3 + ["exp_2_5"]
    assert [contracts.stage_for_years(y) for y in (0, 1.9, 2, 7, 12)] == ["exp_0_2", "exp_0_2", "exp_2_5", "exp_5_10",
                                                                         "exp_10_plus"]
    r = _resume("Uni 2022 – May 2026", "", header="user_id: real:t\nstage: new_grad\n")
    row, _ = profile.build_profile(r, FB)
    assert row["stage"] == "exp_0_2" and (row["level_lo"], row["level_hi"]) == (-1, 1)


def test_stage_and_years_one_count():
    """The stage comes from the exp_years count: a career before a recent degree counts in full (it used to count
    only work after the latest degree: a 20-year career read as 0-2 years), a job held while studying counts half,
    and "International" in a company name is not an internship."""
    career = _resume("Business School 2019 – 2021\nState College 1990 – 1994",
                     "Acme, Operations Manager, Jan 2000 – Dec 2018\n- Ran operations")
    assert profile.infer_stage(career) == "exp_10_plus" and profile.exp_years(career) > 15
    intl = _resume("", "Ginyard International Co, Business Analyst, Jan 2020 – Present\n- Analysis")
    assert profile.infer_stage(intl) in ("exp_5_10", "exp_2_5") and profile.infer_stage(intl) == \
        contracts.stage_for_years(profile.exp_years(intl))
    during = _resume("Uni Jan 2023 – Dec 2026", "Startup, Founder, Jan 2024 – Dec 2025\n- Built product")
    assert profile.exp_years(during) == pytest.approx(1.0, abs=0.05) and profile.infer_stage(during) == "exp_0_2"


def test_title_level_reads_the_title_and_needs_years():
    """The title's words set the level, not the company's ("Principal Financial Group"), and a title above what the
    years support drops to the highest level they meet (TITLE_LEVEL_MIN_YEARS)."""
    r = _resume("Uni 2018 – 2022", "Principal Financial Group, Senior Python Developer, Jan 2023 – Present\n- APIs")
    assert profile.infer_level(r, profile.infer_stage(r)) == 3           # senior (not 'principal' from the company)
    r = _resume("Uni 2018 – 2022", "Acme, Senior Python Developer, Jan 2024 – Present\n- APIs")
    assert profile.infer_level(r, profile.infer_stage(r)) == 2           # ~2.9 years: senior asks 3+, mid 2+
    r = _resume("Uni 2018 – 2022", "Acme, Senior Python Developer, Jan 2025 – Present\n- APIs")
    assert profile.infer_level(r, profile.infer_stage(r)) == 1           # ~1.9 years: under mid's 2 (2026-12-10)
    r = _resume("Uni 2020 – 2024", "EnlightED, Product Manager, Mar 2026 – Sep 2026\n- shipped the web app")
    assert profile.infer_level(r, profile.infer_stage(r)) == 1           # 6 months as "Product Manager": entry
    r = _resume("Uni 2018 – 2022", "Tesla, Information Technology Director, Jul 2024 – Present\n- IT")
    assert profile.infer_level(r, profile.infer_stage(r)) == 5           # ~2.4 years: director asks 3+, manager 2+
    r = _resume("Uni 2018 – 2022", "Tesla, Information Technology Director, Jul 2022 – Present\n- IT")
    assert profile.infer_level(r, profile.infer_stage(r)) == 6
    r = _resume("", "Acme, Business Analyst, Jan 2019 – Present\n- SQL")
    assert profile.infer_level(r, profile.infer_stage(r)) == 3           # 'analyst' after 5+ years is not entry
