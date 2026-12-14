"""C2 structure slice tests: uv run pytest ml/slices/ingest_jobs/structure/tests -q"""
import polars as pl
import pytest

from ml.core import contracts
from ml.slices.ingest_jobs.structure.experience import extract_experience
from ml.slices.ingest_jobs.structure.extract import structure_one
from ml.slices.ingest_jobs.structure.prefilter import flags, rust_superset
from ml.slices.ingest_jobs.structure.qualification import extract_qualification
from ml.slices.ingest_jobs.structure.run import process
from ml.slices.ingest_jobs.structure.sections import find_headers, find_headers_slow, sections_found, split_sections


def exp(text, title=None):
    r = structure_one("u", title, text)
    return r["exp_min"], r["exp_max"]


# ---------------------------------------------------------------- experience: positives (multilingual)
@pytest.mark.parametrize("text,lo,hi", [
    ("Requirements\n- 3+ years of experience with Python", 3, None),
    ("You have 2-4 years experience in sales.", 2, 4),
    ("Requirements:\n- 5+ years in software engineering\n- 2+ years with Go", 5, None),
    ("At least five years of professional experience.", 5, None),
    ("Ihr Profil\n- mindestens 3 Jahre Berufserfahrung im Vertrieb", 3, None),
    ("Berufserfahrung: 2 Jahre", 2, None),
    ("Profil recherché\nVous avez 5 ans d'expérience dans le domaine.", 5, None),
    ("Requisitos:\n- Experiencia mínima de 2 años en ventas", 2, None),
    ("Wat vragen wij\n- Minimaal 3 jaar werkervaring", 3, None),
    ("Requisiti\n- Esperienza pregressa di almeno 2–4 anni in ambito Qualità", 2, 4),
    ("Требования\nОпыт работы от 1 года до 3 лет", 1, 3),
    ("Требования: опыт работы не менее 3 лет", 3, None),
    ("Wymagania:\n- minimum 2 lata doświadczenia", 2, None),
    ("Qualifications\n- 6 months of experience in retail", 0.5, None),
    ("Experience:\n* Sales: 1 year (Preferred)", 1, None),
    ("Requires 5+ years leading operations teams.", 5, None),
    ("Five (5) or more years of increasingly responsible clerical experience preferred.", 5, None),
    ("必要な条件/経験:\n- データエンジニアリングにおける5年以上の経験", 5, None),
    ("Ihr Profil:\n- 24-monatige Erfahrung in der Patientenversorgung", 2, None),
    # "advantage" must not trigger the age negative cue
    ("Certification is an added advantage.\n\nProfessional Experience\n- Minimum 3 years of relevant experience", 3, None),
    # degree paths: a plain requirement wins, else the easiest path
    ("- 9 years experience with Bachelors; or High School Diploma and 13 years experience.\n- 10+ years of relevant "
     "experience in DoD", 10, None),
    ("Bachelor's degree and 5 years of experience, or Master's degree and 3 years of experience", 3, None),
])
def test_experience_positive(text, lo, hi):
    got_lo, got_hi = exp(text)
    assert got_lo == pytest.approx(lo)
    assert (got_hi is None) if hi is None else got_hi == pytest.approx(hi)


@pytest.mark.parametrize("text", [
    "No experience required, we train you.",
    "Graduates welcome! Join our team.",
    "This is an entry-level position.",
    "Berufseinsteiger sind herzlich willkommen.",
    "Keine Berufserfahrung erforderlich.",
    "Débutants acceptés, formation assurée.",
    "Geen ervaring nodig, wij leiden je op.",
    "Sin experiencia, te formamos.",
    "Опыт работы не требуется.",
    "Requirements\n- 0-2 years of experience in marketing",
])
def test_experience_zero(text):
    assert exp(text)[0] == 0


# ---------------------------------------------------------------- experience: company-age / other false positives
@pytest.mark.parametrize("text", [
    "Founded 20 years ago, Acme is a leader in logistics.",
    "For over 10 years we have been building great products.",
    "With 25 years of experience in the market, Acme is the leader.",
    "We have 30 years of experience in the industry.",
    "Wir sind seit über 30 Jahren erfolgreich am Markt.",
    "Seit mehr als 50 Jahren steht unser Unternehmen für Qualität.",
    "Depuis plus de 20 ans, notre entreprise accompagne ses clients.",
    "Desde hace 15 años nuestra empresa lidera el sector.",
    "Al meer dan 25 jaar is ons bedrijf actief.",
    "Наша компания более 20 лет на рынке.",
    "We offer a 2-year contract with option to extend.",
    "Candidates must be 18 years of age or older.",
    "401(k) match after 1 year of service.",
    "Betreuung von Kindern im Alter von 3 bis 6 Jahren.",
    "The position is initially limited to 4 years.",
    "Certification within 2 years of hire.",
    "About us\nOur team has 40 years of combined experience.",
])
def test_experience_false_positive(text):
    assert exp(text) == (None, None)


def test_required_beats_nice_to_have():
    t = "Requirements\n- 3 years of experience\n\nNice to have\n- 7+ years of experience in fintech"
    assert exp(t) == (3, None)


def test_largest_required_minimum_wins():
    t = "Requirements\n- 5+ years of engineering experience\n- 2+ years of experience with Go"
    assert exp(t)[0] == 5


def test_vague_several_years():
    lo, _hi, kind = extract_experience("Sie haben mehrjährige Berufserfahrung im Vertrieb.")
    assert (lo, kind) == (2, "vague")


def test_title_experience():
    assert exp("Join us.", title="Backend Engineer (5+ years experience)")[0] == 5


# ---------------------------------------------------------------- qualification
@pytest.mark.parametrize("text,level", [
    ("Requirements\n- Bachelor's degree in Computer Science", "bachelor"),
    ("Requirements\n- Bachelor's degree required; Master's degree preferred", "bachelor"),
    ("Qualifications\n- PhD or Master's in Physics", "master"),
    ("Requirements\n- PhD in Machine Learning", "phd"),
    ("Requirements\n- High school diploma or GED", "highschool"),
    ("Ihr Profil\n- Abgeschlossene kaufmännische Ausbildung", "diploma"),
    ("Ihr Profil\n- Abgeschlossenes Studium der Informatik", "bachelor"),
    ("Profil recherché\n- Formation Bac+5, diplôme d'ingénieur", "master"),
    ("Requisitos\n- Licenciatura en Administración", "bachelor"),
    ("Требования\n- Высшее образование", "bachelor"),
    ("Требования\n- Среднее профессиональное образование", "diploma"),
    ("Functie-eisen\n- HBO werk- en denkniveau", "bachelor"),
    ("No degree required - we value skills.", "none"),
])
def test_qualification(text, level):
    assert structure_one("u", None, text)["qual_level"] == level


@pytest.mark.parametrize("text", [
    "Scrum Master wanted for agile teams.",
    "Maîtrise des outils informatiques.",
    "Valid driver's licence required.",
    "We work with a high degree of autonomy.",
    "About us\nFounded by a team of PhDs.",
])
def test_qualification_false_positive(text):
    assert extract_qualification(text) is None or structure_one("u", None, text)["qual_level"] is None


# ---------------------------------------------------------------- sections
JD_EN = """Acme builds rockets.

About the role
You will design engines.

Responsibilities
- Build pipelines
- Review code

Requirements
- Must have strong SQL skills
- 3+ years of experience with Spark

Nice to have
- Kafka is a plus

Benefits
- 30 days holiday
"""


def test_sections_en():
    found = sections_found(split_sections(JD_EN))
    assert found == ["responsibilities", "requirements", "nice_to_have", "benefits"]
    assert set(found) <= set(contracts.SECTIONS)


@pytest.mark.parametrize("text,expected", [
    ("Ihre Aufgaben\n- Entwickeln\n\nIhr Profil\n- Erfahrung\n\nWir bieten\n- Homeoffice", ["responsibilities", "requirements", "benefits"]),
    ("Vos missions\n- Gérer\n\nProfil recherché\n- Rigueur\n\nAvantages\n- Tickets resto", ["responsibilities", "requirements", "benefits"]),
    ("Wat ga je doen\n- Plannen\n\nWat vragen wij\n- Rijbewijs\n\nWat bieden wij\n- Salaris", ["responsibilities", "requirements", "benefits"]),
    ("Funciones:\n- Planificar\n\nRequisitos:\n- Capacidad\n\nOfrecemos:\n- Contrato", ["responsibilities", "requirements", "benefits"]),
    ("Обязанности\nЛечение\n\nТребования\nСертификат\n\nУсловия\nГрафик", ["responsibilities", "requirements", "benefits"]),
    # EURES-style glued text: headers end in '?' or ':' glued to the previous word
    ("Teilzeit mit 25 WochenstundenWas sind Ihre Aufgabenschwerpunkte?- Pflege von Grünflächen", ["responsibilities"]),
    ("Opis firmy. **Wymagania:** znajomość Excel. **Oferujemy:** umowę", ["requirements", "benefits"]),
])
def test_sections_multilingual(text, expected):
    assert sections_found(split_sections(text)) == expected


def test_preferred_qualifications_is_nice_to_have():
    assert sections_found(split_sections("Preferred Qualifications\n- Go")) == ["nice_to_have"]


def test_fast_header_scan_matches_reference():
    for t in [JD_EN, "Ihre Aufgaben:\n- a\nIhr Profil:\n- b", "Requirements: Python. Benefits: lunch."]:
        assert find_headers(t) == find_headers_slow(t)


def test_spans_cover_text():
    spans = split_sections(JD_EN)
    assert spans[0][0] == 0 and spans[-1][1] == len(JD_EN)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


# ---------------------------------------------------------------- must-haves
def test_must_haves_weights():
    r = structure_one("u", "Data Engineer", JD_EN)
    mh = dict(zip(r["must_haves"], r["must_have_w"]))
    assert mh["Must have strong SQL skills"] == 3.0          # requirements 2 x emphasis 1.5
    assert mh["3+ years of experience with Spark"] == 2.0    # requirements 2 x 1
    assert mh["Kafka is a plus"] == 0.25                     # nice_to_have 0.5 x weak 0.5
    assert "Build pipelines" not in mh                       # responsibilities are not must-haves
    assert r["must_have_w"] == sorted(r["must_have_w"], reverse=True)


# ---------------------------------------------------------------- end to end + contract
def test_empty_and_null_descriptions():
    r = structure_one("u", "Nurse", None)
    assert r["exp_min"] is None and r["sections_found"] == [] and r["confidence"] == 0.0


def test_process_contract_and_prefilter_agree():
    df = pl.DataFrame({
        "uid": ["a", "b", "c", "d"],
        "title": ["Senior Engineer", "Kellner", None, "Analyst"],
        "description": [JD_EN, "Ihr Profil\n- mindestens 3 Jahre Berufserfahrung\n- Abitur", None,
                        "Graduates welcome. Bachelor's degree in economics."],
    })
    out = process(df)
    v = contracts.validate(out, "job_structure")
    assert v.columns == list(contracts.SCHEMAS["job_structure"])
    assert out["exp_min"].to_list() == [3.0, 3.0, None, 0.0]
    assert out["qual_level"].to_list() == [None, "highschool", None, "bachelor"]
    # the vectorised pre-screen never hides a hit the full scan would find
    full = [structure_one(u, t, d) for u, t, d in df.iter_rows()]
    assert [r["exp_min"] for r in full] == out["exp_min"].to_list()
    f = flags(df)
    assert f["pre_mention"][0] and f["pre_qual"][1]


def test_rust_superset_strips_lookarounds():
    assert rust_superset(r"(?<!\w)ab(?=c)d(?!e)") == "abd"
    assert rust_superset(r"[\w-]x\b") == r"[\S-]x"


# ---------------------------------------------------------------- langs_required (C2 step 5)
@pytest.mark.parametrize("text,want", [
    ("Requirements:\n- Fluent German and English", ["de", "en"]),
    ("Requirements:\n- Deutsch C1", ["de"]),
    ("Ihr Profil:\n- verhandlungssicheres Deutsch in Wort und Schrift", ["de"]),
    ("What we need:\n- Dutch is a must", ["nl"]),
    ("Requirements\n- Nederlands vereist", ["nl"]),
    ("Requirements\n- French native speaker", ["fr"]),
    ("Qualifications\n- Fluent in Polish", ["pl"]),
    ("Requirements\n- Sehr gute Deutsch- und gute Englischkenntnisse", ["de", "en"]),
    ("Requirements\n- Deutsch mindestens auf Niveau B2, Englisch mindestens B2", ["de", "en"]),
    ("Requirements:\n* **Fluency in English and Portuguese required**; additional languages (Spanish, French etc.) are a plus.",
     ["en", "pt"]),
    ("Requirements\n- English required", ["en"]),
    ("Requirements\n- No German required, English is our working language", ["en"]),
    # nice-to-have, below working level, alternatives, negation, non-language uses
    ("Requirements\n- Fluent English, German is a plus", ["en"]),
    ("Requirements\n- English or German", None),
    ("Profil\n- Fließende Deutsch- oder Englischkenntnisse", None),
    ("Requirements\n- German B1", None),
    ("Requirements\n- Bilingual (Spanish/Portuguese) is a plus", None),
    ("Nice to have\n- Fluent German", None),
    ("We offer free German classes.", None),
    ("Requirements\n- Experience with German customers", None),
    ("Requirements\n- 3 years of Python. Polish your skills with us.", None),
    ("Requirements\n- Experience with non-English patent data", None),
])
def test_langs_explicit(text, want):
    assert structure_one("u", "Engineer", text)["langs_required"] == want


def test_langs_implied_by_jd_language():
    de = ("Wir suchen eine Pflegekraft für unser Team. Sie arbeiten mit uns in der Pflege und sind für die Betreuung "
          "der Bewohner zuständig. Wir bieten Ihnen eine unbefristete Stelle mit einer guten Bezahlung und sind ein "
          "tolles Team, das auf Sie wartet. Die Arbeit ist im Schichtdienst und Sie haben bei uns viele Vorteile.")
    assert structure_one("u", "Pflegekraft", de)["langs_required"] == ["de"]
    nl = ("Wij zoeken een collega voor ons team in Utrecht. Je werkt samen met het team aan de planning van de "
          "productie en je bent het aanspreekpunt voor onze klanten. Wij bieden je een goed salaris en ook een "
          "opleiding bij ons bedrijf. Ben jij de collega die wij zoeken? Solliciteer dan naar deze functie bij ons.")
    assert structure_one("u", "Planner", nl)["langs_required"] == ["nl"]
    en = ("We are looking for an engineer to join our team. You will work with the team on our platform and you "
          "will be responsible for the backend. We offer a good salary and you will have the chance to grow with us.")
    assert structure_one("u", "Engineer", en)["langs_required"] is None
    # bilingual JD (German with a long English part) implies nothing on its own
    assert structure_one("u", "x", de + " " + en + " " + en)["langs_required"] is None


def test_langs_in_contract_output():
    df = pl.DataFrame({"uid": ["a", "b"], "title": ["x", "y"],
                       "description": ["Requirements:\n- Fluent German", "Requirements:\n- Python"]})
    out = contracts.validate(process(df), "job_structure")
    assert out["langs_required"].to_list() == [["de"], None]
