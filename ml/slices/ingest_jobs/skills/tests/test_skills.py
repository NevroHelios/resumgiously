"""C1 tests on a small fixture dictionary (manual skills only: no ESCO cache, no corpus needed)."""
import polars as pl
import pytest

from ml.core import contracts
from ml.core.skill_matcher import SkillMatcher, normalize
from ml.slices.ingest_jobs.skills import build_dict
from ml.slices.ingest_jobs.skills.run import extract_job
from ml.slices.ingest_jobs.skills.sections import section_at, split_sections


@pytest.fixture(scope="module")
def m():
    rows = [{"skill_id": sid, "name": name, "aliases": al, "source": "manual"}
            for sid, name, al in build_dict._manual_entries()]
    rows.append({"skill_id": "esco:fixture-ml", "name": "manage staff", "aliases": ["manage staff", "=FIXTUREX"],
                 "source": "esco"})
    df = pl.DataFrame(rows).with_columns(pl.lit(None, dtype=pl.String).alias("family"))
    contracts.validate(df, "skills_dict")  # fixture has the contract shape
    return SkillMatcher(df)


def ids(m, text):
    return [sid for sid, _, _ in m.extract(text)]


def test_surface_and_pos_are_exact(m):
    text = "Wir suchen: Python-Kenntnisse,\nReact.js und Node.js; SQL."
    hits = m.extract(text)
    assert hits
    for sid, surf, pos in hits:
        assert text[pos:pos + len(surf)] == surf
    assert [s for _, s, _ in hits] == ["Python", "React.js", "Node.js", "SQL"]


@pytest.mark.parametrize("text,expected", [
    ("Strong C++ skills", ["m:cpp"]),
    ("C# and .NET Core developer", ["m:csharp", "m:dotnet"]),
    ("ASP.NET MVC", ["m:dotnet"]),
    ("Experience with Node.js and nodejs", ["m:nodejs", "m:nodejs"]),
    ("JavaScript, not Java", ["m:javascript", "m:java"]),
    ("javascripting", []),
    ("C/C++ or Rust", ["m:c_lang", "m:cpp", "m:rust"]),
])
def test_tech_punctuation(m, text, expected):
    assert ids(m, text) == expected


@pytest.mark.parametrize("text,has_r", [
    ("Python or R for statistics", True),
    ("Python, R, SQL", True),
    ("Work in our R&D department with Python", False),  # R glued to '&'
    ("R&D", False),
    ("Grade R required", False),                        # no programming language nearby
])
def test_r_context(m, text, has_r):
    assert ("m:r_lang" in ids(m, text)) == has_r


def test_go_and_c_need_context(m):
    assert "m:golang" in ids(m, "Backend in Go and Python")
    assert "m:golang" not in ids(m, "Go to market with our sales team")
    assert "m:golang" not in ids(m, "Go-live planning with Python")  # glued '-'
    assert "m:c_lang" not in ids(m, "C-level stakeholders, Python welcome")
    assert "m:c_lang" not in ids(m, "Vitamin C")


def test_case_sensitive_aliases(m):
    assert "m:excel" in ids(m, "Advanced Excel skills")
    assert "m:excel" not in ids(m, "you will excel at this")
    assert "m:react" in ids(m, "React developer")
    assert "m:react" not in ids(m, "react to customer requests")
    assert "esco:fixture-ml" in ids(m, "FIXTUREX certificate")
    assert "esco:fixture-ml" not in ids(m, "fixturex")  # =FIXTUREX is case-sensitive in the fixture


def test_word_boundaries_and_longest_match(m):
    assert ids(m, "machine learning engineer") == ["m:machine_learning"]
    assert ids(m, "pythonic code") == []
    assert ids(m, "manage staffing") == []        # boundary at the end
    assert ids(m, "Manage staff daily") == ["esco:fixture-ml"]


def test_german_compounds_partial(m):
    assert ids(m, "Python-Kenntnisse") == ["m:python"]   # hyphenated compound: found
    assert ids(m, "Javakenntnisse") == []                 # closed compound: acceptable miss (documented)


def test_multilingual_and_whitespace(m):
    assert "m:forklift" in ids(m, "Staplerschein erforderlich")
    assert "m:ru_med_book" in ids(m, "Наличие медицинской книжки")
    assert ids(m, "machine\nlearning") == ["m:machine_learning"]  # newline folds to space


def test_normalize_keeps_length():
    for s in ["İstanbul ﬁle", "Straße", "ÅÄÖ", "x y"]:
        assert len(normalize(s)) == len(s)


def test_empty(m):
    assert m.extract("") == [] and m.extract(None) == []


def test_sections():
    text = ("About us\nWe build things.\n\n**Requirements:**\n- Python\n\nNice to have:\n- Rust\n"
            "Ihre Aufgaben: Kafka betreiben. Wir bieten: Gehalt")
    starts, labels = split_sections(text)
    at = lambda w: section_at(starts, labels, text.index(w))
    assert at("We build") == "about"
    assert at("Python") == "requirements"
    assert at("Rust") == "nice_to_have"
    assert at("Kafka") == "responsibilities"
    assert at("Gehalt") == "benefits"
    assert section_at(*split_sections("plain text only"), 3) == "other"


def test_extract_job_dedups_per_section(m):
    rows = extract_job(m, "u1", "Python Developer", "Requirements:\nPython, Python and SQL")
    assert ("u1", "m:python", "Python", "title", 0) in rows
    req = [r for r in rows if r[3] == "requirements"]
    assert [r[1] for r in req] == ["m:python", "m:sql"]
    out = contracts.validate(pl.DataFrame(rows, schema=["uid", "skill_id", "surface", "section", "char_pos"],
                                          orient="row"), "job_skills")
    assert set(out["section"]) <= set(contracts.SECTIONS)


def test_esco_alias_rules():
    stop = {"pregnancy"}
    assert not build_dict._esco_alias_ok("ab", stop)
    assert not build_dict._esco_alias_ok("pregnancy", stop)
    assert not build_dict._esco_alias_ok("and procedures", stop)
    assert not build_dict._esco_alias_ok("Python (computer programming)", stop)
    assert build_dict._esco_alias_ok("manage staff", stop)
    assert build_dict._esco_form("ABAP") == "=ABAP" and build_dict._esco_form("abap") == "abap"
    rec = {"pref": {"nl": "lassen", "de": "schweißen"}}
    lang_df = {"de": (1000, {"lassen": 50}), "nl": (1000, {"lassen": 40})}
    assert not build_dict._single_ok("lassen", "nl", True, True, rec, lang_df)   # common German word
    assert build_dict._single_ok("schweißen", "de", True, True, rec, lang_df)
    assert not build_dict._single_ok("design", "en", False, True, rec, lang_df)  # alt label
    assert not build_dict._single_ok("source", "en", True, False, rec, lang_df)  # en pref is multi-word


@pytest.mark.parametrize("text,expected", [   # round-1 dictionary additions
    ("AUTOSAR Classic, ISO 26262, ASPICE", ["m:autosar", "m:functional_safety", "m:aspice"]),
    ("Vehicle networks: CAN, LIN, Automotive Ethernet", ["m:can_bus", "m:can_bus"]),
    ("Tools: Vector CANoe, CANalyzer, Lauterbach TRACE32", ["m:vector_tools", "m:vector_tools", "m:vector_tools"]),
    ("MISRA C and UDS diagnostics", ["m:misra", "m:uds_diagnostics"]),
    ("Playwright and Cypress end-to-end tests", ["m:test_automation", "m:frontend_testing", "m:integration_testing"]),
    ("Postman, REST Assured, Gatling", ["m:api_testing", "m:api_testing", "m:performance_testing"]),
    ("dbt, Airflow, Spark, Great Expectations", ["m:dbt", "m:airflow", "m:spark", "m:data_quality"]),
    ("DeepSpeed and FSDP for distributed training", ["m:distributed_training", "m:distributed_training",
                                                     "m:distributed_training"]),
    ("Storybook design system, Vite, Core Web Vitals", ["m:design_systems", "m:design_systems", "m:frontend_build",
                                                         "m:web_performance"]),
    ("Helm, Istio and Kibana", ["m:kubernetes", "m:service_mesh", "m:observability"]),
])
def test_round1_additions(m, text, expected):
    assert ids(m, text) == expected


@pytest.mark.parametrize("text", [
    "WHAT YOU CAN EXPECT", "Spark joy in hiring", "Make an impact", "Keeper Web Vault team"])
def test_round1_no_false_hits(m, text):
    assert not [s for s in ids(m, text) if s in ("m:can_bus", "m:build_tools", "m:secrets_management")]
