"""Round-4 additions: years in brackets on a role line, and degree-tiered years."""
import pytest

from ml.slices.ingest_jobs.structure.extract import structure_one


@pytest.mark.parametrize("text,lo,hi", [
    ("Requirements\nAI/ML Engineer (about 3–6 years)\n* Strong Python", 3.0, 6.0),
    ("Requirements\nBachelor's in CS • 6+ [4+ / 2+] years of work-related experience", 6.0, None),
    ("About us\nWe have served clients (for over 20 years) worldwide.\nRequirements\nPython", None, None),
    ("Requirements\nMust be 18 (years) or older", None, None),
    ("Requirements\nWarranty (2 years)", None, None),
])
def test_bracketed_and_tiered_years(text, lo, hi):
    r = structure_one("x", "AI Engineer", text)
    assert (r["exp_min"], r["exp_max"]) == (lo, hi)
