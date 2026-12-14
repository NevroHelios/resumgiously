"""Profile-panel corrections (Onboarder.correct): each fact lands in the summary and the matcher input; bad values raise."""
import pytest

from web.onboarding import Onboarder

RESUME = """Jane Doe
Experience
Data Scientist, Acme Corp, 2021 - present
Built models in Python, SQL, PyTorch, scikit-learn, Spark. Dashboards in Tableau.
Education
B.Tech Computer Science, IIT, 2021
Skills: Python, SQL, PyTorch, Spark, Tableau, Docker"""


@pytest.fixture(scope="module")
def onb():
    return Onboarder()           # loads the skill matcher once (slow)


@pytest.fixture
def s(onb):
    s = onb.new()
    s.setup = {"country": "IN", "city": "Bangalore", "modes": {"remote": {"on": True}}}
    s.resume_text = RESUME
    onb.rebuild(s)
    return s


def test_corrections_apply(onb, s):
    for f, v in [("target", "ML Engineer"), ("level", 1), ("exp_years", 7), ("stage", "exp_5_10"),
                 ("languages", ["English", "German"]), ("skills_removed", ["Tableau"]), ("avoid", ["Acme Corp"]),
                 ("reloc_countries", ["Germany", "NL"])]:
        onb.correct(s, f, v)
    a = onb.summary(s)
    assert (a["target"], a["level_label"], a["exp_years"], a["stage"]) == ("ML Engineer", "Entry level", 7, "exp_5_10")
    assert sorted(a["languages"]) == ["English", "German"]
    assert "Tableau" not in [x["name"] for x in a["skills"]]
    assert a["avoid"] == ["Acme Corp"] and a["reloc_countries"] == ["DE", "NL"] and s.answers["relocate"] == "abroad"
    u = onb.matcher_user(s)
    assert u["level"] == 1 and sorted(u["languages"]) == ["de", "en"] and u["never_companies"] == ["Acme Corp"]


@pytest.mark.parametrize("f,v", [("level", 9), ("stage", "astronaut"), ("languages", ["Klingon"]),
                                 ("reloc_countries", ["Narnia"]), ("exp_years", -1), ("nope", 1)])
def test_bad_values_rejected(onb, s, f, v):
    with pytest.raises(ValueError):
        onb.correct(s, f, v)
