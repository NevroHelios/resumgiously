import numpy as np
import polars as pl

from ml.slices.daily_match import pay


def test_period_inference():
    assert pay.annual_usd(25, "USD") == 25 * 2080            # hourly
    assert pay.annual_usd(2750, "EUR") == 2750 * 12 * 1.08   # monthly
    assert pay.annual_usd(120000, "USD") == 120000           # annual
    assert abs(pay.annual_usd(15000, "INR") - 15000 * 12 * 0.0118) < 1e-6    # INR monthly
    assert abs(pay.annual_usd(1_200_000, "INR") - 1_200_000 * 0.0118) < 1e-6  # INR annual (12 LPA)
    assert pay.annual_usd(50000, "RUB") == 50000 * 12 * 0.011                # trudvsem: monthly
    assert pay.annual_usd(3000, "IDR") is None                               # implausible -> dropped
    assert pay.annual_usd(100, "XXX") is None and pay.annual_usd(None, "USD") is None


def test_columns_one_sided_and_swapped():
    lo, hi = pay.annual_usd_cols(pl.Series(["100000", None, "90000", "x"]), pl.Series([None, "80000", "70000", None]),
                                 pl.Series(["USD", "USD", "USD", "USD"]))
    assert lo[0] == hi[0] == 100000 and lo[1] == hi[1] == 80000
    assert lo[2] == 70000 and hi[2] == 90000
    assert np.isnan(lo[3]) and np.isnan(hi[3])


def test_user_amount_roundtrip():
    usd = pay.to_annual_usd(8000, "EUR", "month")
    assert abs(usd - 8000 * 12 * 1.08) < 1e-6
    assert abs(pay.from_annual_usd(usd, "EUR", "month") - 8000) < 1e-6
