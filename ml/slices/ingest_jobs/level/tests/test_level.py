import os
import re

import polars as pl
import pytest

from ml.slices.ingest_jobs.level import overrides, rules
from ml.slices.ingest_jobs.level.run import fill_model, label_rules, prepare

TABLE = overrides.load()


def level(title, domain="other", company=""):
    t = rules.norm_title(title)
    ov = overrides.apply(t, domain, company, TABLE)
    return ov[0] if ov else rules.combine(rules.title_cues(t))[0]


# ---------------- C16 known failure cases ----------------
@pytest.mark.parametrize("title", ["SDE3", "SDE-3 Backend", "SDE III", "SDE 3, Payments", "Software Development Engineer III"])
def test_sde3_is_senior_not_junior(title):
    assert level(title, "software_it") == 3


def test_first_number_is_not_years():
    d = ("Founded in 1998, Acme has 250 employees in 12 countries and 3 offices. "
         "Requirements: at least 4 years of professional experience with Java.")
    assert rules.years_required(d) == 4
    assert rules.years_required("Since 2005 we serve 1200 clients. Great team, 30 days of holiday.") is None
    assert rules.years_required("We have over 25 years of experience in logistics.") is None   # company boast
    assert rules.years_required("Minimum 5 years of proven experience in Sales. Age: 30 years or above.") == 5


def test_batch_title_with_other_year_in_body():
    title = "Software Engineer - 2027 Batch"
    body = "Eligibility: B.Tech 2026 graduates only. Freshers can apply. CTC 6 LPA."
    assert level(title, "software_it") == 1
    assert rules.years_required(body) == 0      # 2026 / 2027 are cohorts, never years of experience
    df = label_rules(prepare(pl.DataFrame({"uid": ["a"], "title": [title], "description": [body]})))
    assert df["level"][0] == 1 and df["level_source"][0] == "rule"


# ---------------- layer 1: multilingual title words ----------------
@pytest.mark.parametrize("title,lv", [
    ("Software Engineering Intern", 0), ("Werkstudent Data Analytics (m/w/d)", 0), ("Stagiaire Marketing (H/F)", 0),
    ("Praktikant Controlling", 0), ("Estagiário de TI", 0), ("Стажер-аналитик", 0), ("Apprenti(e) Plombier (H/F)", 0),
    ("Duales Studium Wirtschaftsinformatik (m/w/d)", 0),
    ("Junior Environmental Engineer", 1), ("Graduate Software Engineer", 1), ("New Grad Software Engineer", 1),
    ("Trainee Store Manager", 1), ("Berufseinsteiger Vertrieb", 1), ("Младший научный сотрудник", 1), ("(Junior) Projektmanager", 1),
    ("Desenvolvedor Pleno", 2), ("Mid-level Backend Developer", 2), ("Medior Developer", 2),
    ("Senior Data Engineer", 3), ("Sr. Accountant", 3), ("Desenvolvedor .NET/C# Sênior", 3), ("Старший бухгалтер", 3),
    ("Lead Engineer", 4), ("Staff Software Engineer", 4), ("Principal Scientist", 4), ("Warehouse Supervisor", 4),
    ("Engineering Manager", 5), ("Senior Manager, Finance", 5), ("Abteilungsleiter Einkauf", 5), ("Начальник отдела", 5),
    ("Responsable logistique", 5), ("Director of Engineering", 6), ("Head of Data", 6), ("VP Sales", 6), ("CTO", 6),
    ("Директор по развитию", 6), ("Senior Director Innovation Engineering", 6),
])
def test_title_rules(title, lv):
    assert level(title) == lv


def test_subject_words_are_not_levels():
    assert level("Manager, Graduate Recruitment") == 5
    assert level("Intern Program Coordinator") is None or level("Intern Program Coordinator") != 0
    assert level("Senior Living Activities Assistant") != 3
    assert level("Begleiter im Schulalltag") is None             # 'leiter' inside 'Begleiter'
    assert level("Lead Generation Specialist") is None


# ---------------- layer 2: overrides ----------------
def test_associate_depends_on_domain():
    assert level("Associate", "finance", "Goldman Sachs") == 2        # banking
    assert level("Associate Attorney", "legal", "Smith & Jones LLP") == 2  # law firm: mid
    assert level("Associate", "consulting_strategy", "McKinsey & Company") == 2
    assert level("Sales Associate", "sales") == 1                    # retail: entry
    assert level("Associate Product Manager", "product_design") == 1
    assert level("Associate Director, Clinical Operations", "healthcare") == 5


def test_consulting_ladder():
    co = "Deloitte"
    assert level("Business Analyst", "other", co) == 1
    assert level("Senior Analyst", "other", co) == 2                 # not 'senior' = 3 here
    assert level("Associate Consultant", "consulting_strategy", co) == 2
    assert level("Consultant", "consulting_strategy", co) == 2
    assert level("Senior Consultant", "consulting_strategy", co) == 3
    assert level("Consultant Psychiatrist", "healthcare") == 4       # UK doctor: top of the ladder


def test_banking_vp_is_mid():
    assert level("Vice President, Credit Risk", "finance", "JPMorgan Chase & Co.") == 3
    assert level("Vice President of Engineering", "software_it", "Acme Robotics") == 6


@pytest.mark.parametrize("title,lv", [("Software Engineer II", 2), ("Engineer II", 2), ("Research Engineer I (Computer Science)", 1),
                                      ("Mechanical Engineer 4 (NSSS Component Analysis)", 3), ("Senior Underground Transmission Line Engineer 2", 3),
                                      ("Bilingual Pharmacy Assistant I", 1), ("Software Engineer, L5", 3)])
def test_numbered_ladders(title, lv):
    assert level(title, "software_it" if "Software" in title else "other") == lv


def test_nursing_ladder():
    assert level("Certified Nursing Assistant", "healthcare") == 1
    assert level("Registered Nurse - ICU", "healthcare") == 2
    assert level("Gesundheits- und Krankenpfleger (w/m/d) für unsere Kardiologie", "healthcare") == 2
    assert level("Charge Nurse", "healthcare") == 3
    assert level("Nurse Practitioner (NP)", "healthcare") == 3
    assert level("Nurse Manager, Med-Surg", "healthcare") == 5
    assert level("Staff Nurse", "healthcare") == 2                    # 'staff' is not staff-engineer level


def test_retail_and_kitchen_ladders():
    assert level("Cashier") == 1
    assert level("Shift Manager") == 2
    assert level("Assistant Store Manager", "hospitality_retail") == 3
    assert level("Store Manager", "hospitality_retail") == 5
    assert level("Sous Chef", "hospitality_retail") == 3
    assert level("Head Chef", "hospitality_retail") == 5


def test_ic_manager_titles():
    assert level("Account Manager", "sales") == 2
    assert level("Senior Account Manager", "sales") == 3
    assert level("Social Media Manager", "marketing_growth") == 2
    assert level("Senior Silicon Technical Program Manager") == 3
    assert level("Менеджер по продажам", "sales") == 2


def test_override_table_is_valid():
    ids = [r.id for r in TABLE]
    assert len(ids) == len(set(ids))
    assert all(0 <= r.level <= 6 and 0 < r.conf <= 1 for r in TABLE)


# ---------------- years and ATS ----------------
@pytest.mark.parametrize("text,y", [
    ("5+ years of experience in backend development", 5), ("3-5 years' experience", 3),
    ("Experience: 2–4 years", 2), ("mindestens 3 Jahre Berufserfahrung", 3), ("mehrjährige Berufserfahrung", 3),
    ("au moins 2 ans d'expérience", 2), ("experiencia mínima de 4 años", 4), ("опыт работы от 1 года", 1),
    ("実務経験3年以上", 3), ("3年以上の実務経験", 3), ("No experience required, we train you", 0),
    ("Kein Abschluss? Keine Erfahrung? Kein Problem!", 0),
])
def test_years(text, y):
    assert rules.years_required(text) == y


def test_ats_fields():
    assert rules.ats_level("himalayas", '["Senior"]', None) == (3, 0.8)
    assert rules.ats_level("himalayas", '["Entry-level", "Mid-level"]', None)[0] == 1
    assert rules.ats_level("trudvsem", None, "3")[0] == 2
    assert rules.ats_level("naukri", None, "5-10 Yrs")[0] == 3
    assert rules.ats_level("indeed", '["Senior"]', None)[0] is None


# ---------------- end to end on a fixture ----------------
def test_pipeline_fixture():
    rows = [("Senior Data Engineer", "Build pipelines."), ("Junior Developer", "Learn fast."),
            ("Engineering Manager", "Lead a team."), ("Data Engineer", "You bring 6+ years of experience with Spark."),
            ("Warehouse Operative", "Pick and pack orders.")] * 20
    df = pl.DataFrame({"uid": [str(i) for i in range(len(rows))], "title": [r[0] for r in rows],
                       "description": [r[1] for r in rows], "source": ["x"] * len(rows)})
    out = fill_model(label_rules(prepare(df)), log=lambda *_: None)
    assert out["level"].null_count() == 0
    assert set(out["level_source"].unique()) <= {"rule", "override", "model"}
    by = dict(zip(out["title"], out["level"]))
    assert by["Senior Data Engineer"] == 3 and by["Junior Developer"] == 1 and by["Engineering Manager"] == 5
    assert by["Data Engineer"] == 3                                   # from description years
    assert out.filter(pl.col("title") == "Warehouse Operative")["level_source"][0] == "model"
    from ml.core import contracts
    contracts.validate(out, "job_level")


def test_domains_match_source():
    """domains.py is a copy of code/gen_synthetic_users.py DOMAINS (+ tech_share regexes); fail if they drift."""
    from ml.slices.ingest_jobs.level import domains
    root = os.path.join(os.path.dirname(__file__), *[".."] * 5)
    src = os.path.join(root, "code", "gen_synthetic_users.py")
    if not os.path.exists(src):
        pytest.skip("code/ not present")
    ns = {}
    ts = open(os.path.join(root, "code", "tech_share.py"), encoding="utf-8").read()
    for var in ("IT_RE", "TECH_RE"):
        exec(re.search(rf"^{var} = \(.*?\)\n", ts, re.S | re.M).group(0), ns)
    exec(re.search(r"^DOMAINS = \[.*?^\]", open(src, encoding="utf-8").read(), re.S | re.M).group(0), ns)
    assert ns["DOMAINS"] == domains.DOMAINS
