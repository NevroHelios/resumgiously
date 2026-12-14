import polars as pl
import pytest

from ml.slices.ingest_jobs.company import rules
from ml.slices.ingest_jobs.company.rules import classify, classify_one


@pytest.mark.parametrize("company,desc,want", [
    ("Google", "", "faang"),
    ("Amazon.com Services LLC", "please contact your Recruiting Partner.", "faang"),   # not a staffing agency
    ("anthropic", "Anthropic is a public benefit corporation.", "frontier_ai_lab"),
    ("Infosys", "", "it_services"),
    ("Deloitte GmbH", "für nahezu 90 % der Fortune Global 500", "big4_strategy"),
    ("ScaleJet", "Our client, an international e-commerce company with a strong presence", "staffing"),
    ("Jobgether", "This position is listed on behalf of a partner company", "staffing"),
    ("Secure Steps", "Secure Steps is a young, growing startup, still early in its journey.", "early_startup"),
    ("nahc", "We are an early-stage (Seed), venture-backed neobank", "early_startup"),
    ("insiderone", "a $500M Series E led by General Atlantic.", "scaleup"),
    ("samsara", "Samsara (NYSE: IOT) is the pioneer of the Connected Operations", "enterprise"),
    ("Bader GmbH", "bei einem marktführenden, innovativen Familienunternehmen", "family_sme"),
    ("Kenneth Young Center", "Kenneth Young Center is a non-profit agency", "nonprofit"),
    ("Technische Hochschule", "Vergütung nach EG 13 TV-L", "government"),
    ("City of Austin", "", "government"),
])
def test_types(company, desc, want):
    assert classify_one(company, desc) == want


@pytest.mark.parametrize("desc", [
    "Trusted globally by Fortune 500 companies and high-growth AI leaders",      # customers, not the employer
    "SME & Growth at Airwallex is about more than closing deals",                # SME customers
    "Our data is the foundation for every intelligence experience",              # not a nonprofit foundation
    "Experience in an early-stage environment is a plus",                        # no self-description
    "Experience supporting NIH, HHS, another federal agency",                    # government as a client
])
def test_customer_mentions_are_not_the_employer(desc):
    assert classify_one("acme", desc) == "unknown"


def test_company_vote_and_tags():
    df = pl.DataFrame({"uid": ["a", "b", "c", "d", "e"], "company": ["Acme", "Acme", "Acme", "Solo", "Def"],
                       "description": ["We are a seed-stage startup.", "", "", "", "Requires an active TS/SCI clearance"],
                       "source_type": [None, None, None, "impact_job_board", None]})
    out = {r["uid"]: r for r in classify(df).iter_rows(named=True)}
    assert out["b"]["company_type"] == "early_startup"            # 1 of 3 Acme postings says so: >= 25%
    assert out["d"]["company_group"] == "public_nonprofit"        # impact job board
    assert out["e"]["company_type"] == "unknown" and out["e"]["company_tags"] == ["clearance"]


def test_every_type_has_a_group():
    assert set(rules.TYPES) <= set(rules.GROUPS)
    assert set(rules.GROUPS.values()) - {"unknown"} == set(rules.GROUP_LABEL)
