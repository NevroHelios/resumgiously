"""Stated pay in job descriptions: what counts as pay, and what does not."""
import math

import pytest

from ml.slices.ingest_jobs.salary.extract import extract
from ml.slices.ingest_jobs.salary.run import to_usd

PAY = [
    ("Base Salary Range: $117,000 — $157,000 USD", "US", (117000, 157000, "USD")),
    ("The base pay for this role is: $158,400 - $207,900 per year", "US", (158400, 207900, "USD", "year")),
    ("Compensation: The salary range is $200-235K, with flexibility", "US", (200000, 235000, "USD")),
    ("We offer competitive hourly rates, ranging from $30.00 – $45.00 per hour", "US", (30, 45, "USD", "hour")),
    ("Gehalt: 55.000 - 65.000 € brutto/Jahr", "DE", (55000, 65000, "EUR", "year")),
    ("Attraktive Vergütung zwischen 3.800 € und 3.950 € brutto proMonat", "DE", (3800, 3950, "EUR", "month")),
    ("Annual CTC - ₹ 6 to 9 LPA", "IN", (600000, 900000, "INR", "year")),
    ("Salaris: €2.500 - €3.700 (afhankelijk van ervaring)", "NL", (2500, 3700, "EUR")),
    ("A reasonable estimate of the salary range for this role is CAD $94,500.00", "CA", (94500, 94500, "CAD")),
    ("the estimated base salary range is between $43,500 - $45,000 PLN gross per month", "PL", (43500, 45000, "PLN", "month")),
    ("The salary range for this position is $160,000 – $180,000 CAD", "CA", (160000, 180000, "CAD")),
    ("Compensation: Up to ₹25,000 per month, based on performance", "IN", (None, 25000, "INR", "month")),
]
NOT_PAY = [
    "With over $50M USD invested and a global team of over 200+ employees",
    "realizing an average of $14.2 million in annual benefits, according to IDC",
    "Managed $1M or more in annual paid media budgets",
    "high replacement costs (average of $3,200 per employee in retail). Salary is competitive",
    "clearance will receive a 10% differential, up to an additional $20,000 annually",
    "Company HSA Contribution: $100-$200 per month based on tier",
    "Monthly Stipend: USD $150 per month via a Brex Card",
    "$100/month utility stipend.",
    "We raised $50M from investors. Salary: competitive",
    "$500 per month credit for waiving medical benefits",
]


@pytest.mark.parametrize("text,country,want", PAY)
def test_stated_pay(text, country, want):
    r = extract(text, country)
    assert r is not None, text
    assert (r["lo"], r["hi"], r["currency"]) == want[:3]
    if len(want) > 3:
        assert r["period"] == want[3]


@pytest.mark.parametrize("text", NOT_PAY)
def test_not_pay(text):
    assert extract(text, "US") is None


def test_base_wins_over_ote_and_zones_span():
    t = ("OTE: $225,000 to $295,000. Base salary range: $150,000 - $180,000. "
         "\nZone B base salary range: $135,000 - $170,000")
    r = extract(t, "US")
    assert r["kind"] == "base" and (r["lo"], r["hi"]) == (135000, 180000)


def test_to_usd():
    assert to_usd(30, "USD", "hour") == 30 * 2080
    assert to_usd(3800, "EUR", "month") == pytest.approx(3800 * 12 * 1.08)
    assert to_usd(117000, "USD", "auto") == 117000
    assert math.isnan(to_usd(None, "USD", "year"))
