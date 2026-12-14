import polars as pl
import pytest

from ml.core import contracts
from ml.slices.ingest_jobs.location.geo import norm_country_field, parse_location
from ml.slices.ingest_jobs.location.rules import desc_flags, desc_location, scope_from_text
from ml.slices.ingest_jobs.location.run import COLS, process


# ------------------------------------------------------------------ geo
@pytest.mark.parametrize("text,cc", [
    ("Pune", ["IN"]), ("Bengaluru, Karnataka, India", ["IN"]), ("Bangalore, KA", ["IN"]), ("Gurugram, Haryana", ["IN"]),
    ("Chennai, TN", ["IN"]), ("Indore, MP", ["IN"]), ("Hyderabad, IN", ["IN"]), ("KA, India", ["IN"]),
    ("Memphis, TN", ["US"]), ("Paris, TX", ["US"]), ("Oxford, NC", ["US"]), ("New York, NY", ["US"]),
    ("San Francisco", ["US"]), ("London, ON", ["CA"]), ("London, Greater London, England, United Kingdom", ["GB"]),
    ("Hamburg, DE", ["DE"]), ("Bretten, BW, Germany", ["DE"]), ("Graz (AT)", ["AT"]), ("Recife, PE", ["BR"]),
    ("DE:DE244", ["DE"]), ("München, Bayern, Deutschland", ["DE"]), ("İstanbul, Türkiye", ["TR"]),
    ("Томская область", ["RU"]), ("新宿区, 東京都", ["JP"]), ("Remote (US only)", ["US"]),
])
def test_countries(text, cc):
    assert parse_location(text)["countries"] == cc


def test_regions_and_modes():
    assert parse_location("Remote - EMEA")["regions"] == ["EMEA"]
    assert parse_location("Remote within EU")["regions"] == ["EU"]
    p = parse_location("Anywhere in France")
    assert p["countries"] == ["FR"] and "GLOBAL" not in p["regions"] and "remote" in p["modes"]
    assert "GLOBAL" in parse_location("Remote, Global")["regions"]
    assert parse_location("Anywhere in Latin America")["regions"] == ["LATAM"]
    assert parse_location("Austin, TX | Lisbon, Portugal | London, UK")["countries"] == ["US", "PT", "GB"]
    assert parse_location("Abu Dhabi, AZ, United Arab Emirates")["countries"] == ["AE"]
    assert parse_location("Homeoffice")["modes"] == {"remote"}
    assert parse_location("Hybrid - Austin, Texas")["modes"] == {"hybrid"}


def test_country_field():
    assert norm_country_field("usa") == ["US"]
    assert norm_country_field("IND") == ["IN"]
    assert norm_country_field("CH,US") == ["CH", "US"]
    assert norm_country_field("united arab emirates") == ["AE"]


# ------------------------------------------------------------------ description cues
def _flags(desc, title="Engineer", location=""):
    df = pl.DataFrame({"description": [desc], "title": [title], "location": [location]})
    return desc_flags(df.lazy()).collect().row(0, named=True)


@pytest.mark.parametrize("desc,col", [
    ("This is a fully remote role.", "d_remote"),
    ("100% Homeoffice möglich", "d_remote"),
    ("Poste en full télétravail", "d_remote"),
    ("Trabajo 100% remoto desde casa", "d_remote"),
    ("Volledig thuis werken", "d_remote"),
    ("Hybrid working: 3 days a week in the office", "d_hybrid"),
    ("2 jours de télétravail par semaine", "d_hybrid"),
    ("Thuiswerken mogelijk", "d_hybrid"),
    ("This role is on-site in Austin", "d_onsite"),
    ("You can work from anywhere in the world", "d_global"),
    ("We are unable to sponsor visas for this role", "visa_neg"),
    ("Candidates must have the right to work in the UK", "visa_weak"),
    ("Visa sponsorship is available", "visa_pos"),
    ("Visa sponsorship: Yes Work location: Boston, MA", "visa_pos"),
    ("Visa sponsorship: No", "visa_neg"),
    ("Visa sponsorship available: No", "visa_neg"),
    ("No immigration support/sponsorship offered for this role.", "visa_neg"),
    ("There is no visa or relocation support for this position", "visa_neg"),
    ("Bis zu 2 Tage Homeoffice möglich", "d_hybrid"),
    ("This role is full-time and hybrid at our London office", "d_hybrid"),
    ("candidates near our NYC office are expected to be onsite 3 days a week", "d_hybrid"),
    ("We are not currently sponsoring applicants for work visas.", "visa_neg"),
    ("We offer hybrid NY-based positions (four days/ week in-office)", "d_hybrid"),
])
def test_desc_flags(desc, col):
    f = _flags(desc)
    if col:
        assert f[col], (desc, col)


@pytest.mark.parametrize("desc,neg,pos", [
    # negatives that also contain a positive phrase ("immigration support", "sponsorship available"): neg must fire
    ("Work in the United States is required. No immigration support/sponsorship offered for this role.", True, True),
    ("Starting compensation: $195,000. Visa sponsorship available: No. Work location: Cambridge, MA", True, True),
    ("Relocation assistance is provided including visa sponsorship where applicable", False, True),
    ("Visa sponsorship is available for this role.", False, True),
])
def test_visa_negatives_win(desc, neg, pos):
    f = _flags(desc)
    assert bool(f["visa_neg"]) == neg and bool(f["visa_pos"]) == pos, desc


def test_scope_and_desc_location():
    c, r, tz = scope_from_text("Remote role. Candidates must be based in the United States or Canada.")
    assert c == ["US", "CA"] and not tz
    assert desc_location("About us...\nLocation: Pune, Maharashtra\nWhat you'll do") == (["IN"], [])


KAIROS = ("About Kairos...\nLocation: This is a remote role. We provide access to office space in San Francisco, Berkeley, "
          "London, or Boston.\n- We prefer candidates who can attend meetings in the ET time zone (though our team "
          "currently spans GMT-8 to GMT+1).\n- Kairos is happy to sponsor visas.")


@pytest.mark.parametrize("desc", [
    KAIROS,
    "Fully remote. Some overlap with Pacific time is nice to have.",
    "Ideally based in the Eastern or Central time zone.",
    "Comfortable working across US and European time zones.",
    "This role requires a work schedule that sufficiently overlaps with EST business hours.",
    "Comfortable working night shifts aligned to US time zones (EST/CST/PST).",
    "Remote, with a preference for PST.",
])
def test_time_zone_preference_does_not_restrict(desc):
    assert scope_from_text(desc) == ([], [], False), desc


@pytest.mark.parametrize("desc,cc,reg", [
    ("Candidates must be located in a US time zone.", ["US"], []),         # the "located in X" scope phrase
    ("Candidates must work PST hours.", ["US"], []),
    ("Remote, but within +/-2 hours of CET required.", [], ["EUROPE"]),
    ("- Able to work remotely from the Eastern, Central, or Mountain time zones", [], ["NA"]),
    ("Availability to work during European business hours is required.", [], ["EUROPE"]),
    ("Must be available to work in IST (Indian Standard Time) timezone.", ["IN"], []),
    ("We're hiring remotely across the UK, Ireland, and European time zones.", [], ["EUROPE"]),
    ("Fully remote, preference for PST. 401(k) match.", ["US"], []),          # 401(k) still says US payroll
])
def test_time_zone_requirement_restricts(desc, cc, reg):
    c, r, tz = scope_from_text(desc)
    assert (c, r) == (cc, reg), desc


def test_remote_location_line_offices_and_preferences():
    # office access and time-zone wishes on a remote job's Location line are not eligibility
    assert desc_location(KAIROS, remote=True) == ([], [])
    assert desc_location("Location: Global and remote. Proximity to US time zones would be ideal.", remote=True) == ([], [])
    assert desc_location("Location: Remote (US). You'll work US hours, Pacific time preferred.", remote=True) == (["US"], [])
    assert desc_location("Location: Remote, with potential travel to the Bristol office.", remote=True) == (["GB"], [])
    # onsite/hybrid: the office is where the job is
    assert desc_location("Location: Hybrid, at our Santa Clara, CA headquarters 3 days a week.") == (["US"], [])


# ------------------------------------------------------------------ end to end
def _row(**kw):
    base = {c: None for c in COLS}
    base.update(uid="u", source="greenhouse", title="Engineer", description="")
    base.update(kw)
    return base


def _run(rows):
    df = pl.DataFrame(rows, schema={c: (pl.Binary if c == "extra" else pl.String) for c in COLS})
    return process(df).rows_by_key("uid", named=True, unique=True)


def test_process_end_to_end():
    out = _run([
        _row(uid="a", location="Remote (US only)"),
        _row(uid="b", location="Remote, Global"),
        _row(uid="c", location="Pune, Maharashtra, India", description="Hybrid working, 3 days in office."),
        _row(uid="d", location="Berlin", description="Wir bieten 100% Homeoffice."),
        _row(uid="e", location="London, UK", description="We do not offer visa sponsorship."),
        _row(uid="f", location="Austin, TX", description="Visa sponsorship is available for this role."),
        _row(uid="g", location="", description="Great job."),
        _row(uid="h", location="Remote", description="Must be located in the EU. No sponsorship needed."),
        _row(uid="i", source="eures", location="DE:DE244", country="DE"),
        _row(uid="j", location="Remote within EU"),
        _row(uid="k", location="Leeds", description="Applicants must have the right to work in the UK."),
        _row(uid="l", location="Remote", title="AI Trainer (Freelance - Edinburgh)"),
        _row(uid="m", source="hrmos", location="", title="Head of IT"),
        _row(uid="n", location="Remote", description="Fully remote, preference for PST. 401(k) match."),
        _row(uid="o", location="Austin, TX", description="Access to technology controlled under U.S. export laws "
             "without sponsorship for an export license."),
        _row(uid="p", source="ashby", location="Remote", title="Generalist (SPAR)", description=KAIROS),
        _row(uid="q", location="Remote", description="This is a remote role. Candidates must work PST hours."),
    ])
    assert out["p"]["mode"] == "remote_region" and out["p"]["countries"] == [] and out["p"]["regions"] == []
    assert out["q"]["mode"] == "remote_region" and out["q"]["countries"] == ["US"]
    assert out["a"]["mode"] == "remote_region" and out["a"]["countries"] == ["US"]
    assert out["b"]["mode"] == "remote_global" and out["b"]["regions"] == ["GLOBAL"]
    assert out["c"]["mode"] == "hybrid" and out["c"]["countries"] == ["IN"] and "APAC" in out["c"]["regions"]
    assert out["d"]["mode"] == "remote_region" and out["d"]["countries"] == ["DE"]
    assert out["e"]["mode"] == "onsite" and out["e"]["sponsors_visa"] is False
    assert out["f"]["sponsors_visa"] is True and out["f"]["countries"] == ["US"]
    assert out["g"]["mode"] == "unknown" and out["g"]["countries"] == [] and out["g"]["sponsors_visa"] is None
    assert out["h"]["mode"] == "remote_region" and out["h"]["regions"] == ["EU"]
    assert out["i"]["mode"] == "onsite" and out["i"]["countries"] == ["DE"]
    assert out["j"]["mode"] == "remote_region" and out["j"]["regions"] == ["EU"]
    assert out["k"]["sponsors_visa"] is False
    assert out["l"]["mode"] == "remote_region" and out["l"]["countries"] == ["GB"]
    assert out["n"]["mode"] == "remote_region" and out["n"]["countries"] == ["US"]
    assert out["o"]["sponsors_visa"] is None
    assert out["m"]["countries"] == ["JP"]          # source default; "IT" in a title is not Italy


def test_contract_schema():
    df = process(pl.DataFrame([_row(uid="x", location="Paris, France")],
                              schema={c: (pl.Binary if c == "extra" else pl.String) for c in COLS}))
    v = contracts.validate(df, "job_location")
    assert v.schema == pl.Schema(contracts.SCHEMAS["job_location"])
    assert set(df["mode"]) <= set(contracts.LOC_MODES)


def test_long_country_list_without_us_is_not_global():
    """Board exports list ~200 countries but leave out the US: remote_region with those countries, not remote_global."""
    import os
    txt = open(os.path.join(os.path.dirname(__file__), "long_list_no_us.txt"), encoding="utf-8").read()
    out = _run([_row(uid="a", location=txt, remote="true"),
                _row(uid="b", location=txt + ", United States, United Kingdom, India, Germany, Canada, France",
                     remote="true")])
    assert out["a"]["mode"] == "remote_region" and "US" not in out["a"]["countries"]
    assert len(out["a"]["countries"]) >= 150
    assert out["b"]["mode"] == "remote_global"
