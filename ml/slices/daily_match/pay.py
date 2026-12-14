"""Job pay normalised to annual USD, for the user's per-work-mode salary floor (C15 user-owned filter) and for display.

The corpus gives salary_min / salary_max / salary_currency but no period. The period is inferred from the amount:
  - hourly   when the amount is at most HOURLY_MAX[currency] (only currencies where hourly pay is posted);
  - monthly  when it is at most MONTHLY_MAX[currency] (RUB: always, trudvsem posts monthly pay);
  - annual   otherwise.
Hourly x 2080, monthly x 12, then x FX_USD[currency]. Results under SANE_MIN_USD a year are dropped as noise.
FX rates are fixed approximations (Dec 2026), good enough for a floor filter, not for payroll.
"""
import math

import numpy as np
import polars as pl

FX_USD = {  # 1 unit of currency in USD (approximate)
    "USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.0118, "RUB": 0.011, "SGD": 0.74, "PHP": 0.0172, "CAD": 0.72,
    "AED": 0.2723, "MYR": 0.22, "MXN": 0.054, "ZAR": 0.055, "JPY": 0.0066, "IDR": 0.000062, "AUD": 0.65,
    "CHF": 1.13, "NZD": 0.59, "PLN": 0.25, "SEK": 0.094, "NOK": 0.091, "DKK": 0.145, "BRL": 0.18, "CNY": 0.138,
    "HKD": 0.128, "KRW": 0.00071, "TRY": 0.028, "CZK": 0.043, "HUF": 0.0027, "ILS": 0.27, "SAR": 0.2666,
    "QAR": 0.2747, "KES": 0.0077, "NGN": 0.00065, "PKR": 0.0036, "BDT": 0.0083, "LKR": 0.0033, "VND": 0.00004,
    "THB": 0.029, "TWD": 0.031, "ARS": 0.001, "CLP": 0.00105, "COP": 0.00025, "PEN": 0.27, "EGP": 0.02,
    "UAH": 0.024, "RON": 0.22, "BGN": 0.55, "KWD": 3.25, "BHD": 2.65, "OMR": 2.6,
}
HOURLY_MAX = {"USD": 300, "EUR": 300, "GBP": 300, "CAD": 400, "AUD": 400, "SGD": 400, "CHF": 300, "NZD": 400,
              "JPY": 15000}
MONTHLY_MAX = {"INR": 250_000, "PHP": 400_000, "MYR": 40_000, "MXN": 200_000, "ZAR": 150_000, "JPY": 2_000_000,
               "IDR": 80_000_000, "AED": 80_000, "SAR": 80_000, "QAR": 80_000, "SGD": 20_000, "RUB": math.inf,
               "BRL": 60_000, "PKR": 1_000_000, "EGP": 300_000, "TRY": 300_000, "VND": 150_000_000,
               "THB": 300_000, "KRW": 20_000_000, "PLN": 40_000, "CZK": 200_000, "HUF": 4_000_000,
               "UAH": 300_000, "RON": 40_000}
MONTHLY_MAX_DEFAULT = 15_000
SANE_MIN_USD = 500.0


def annual_usd(amount, currency) -> float | None:
    """One posted amount -> annual USD (None when unknown currency, missing or implausible)."""
    try:
        v = float(amount)
    except (TypeError, ValueError):
        return None
    cur = (currency or "").strip().upper()
    if not (v > 0) or cur not in FX_USD:
        return None
    if v <= HOURLY_MAX.get(cur, 0):
        v *= 2080
    elif v <= MONTHLY_MAX.get(cur, MONTHLY_MAX_DEFAULT):
        v *= 12
    usd = v * FX_USD[cur]
    return usd if usd >= SANE_MIN_USD else None


def annual_usd_cols(smin: pl.Series, smax: pl.Series, cur: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised over the corpus: (pay_lo_usd, pay_hi_usd) float32, NaN when unknown. A one-sided range fills both."""
    cur_u = cur.fill_null("").str.strip_chars().str.to_uppercase()

    def conv(s: pl.Series) -> np.ndarray:
        v = s.cast(pl.Float64, strict=False).to_numpy().astype(np.float64)
        c = cur_u.to_numpy()
        fx = np.array([FX_USD.get(x, np.nan) for x in c])
        hmax = np.array([HOURLY_MAX.get(x, 0) for x in c], np.float64)
        mmax = np.array([MONTHLY_MAX.get(x, MONTHLY_MAX_DEFAULT) for x in c], np.float64)
        with np.errstate(invalid="ignore"):
            mult = np.where(v <= hmax, 2080.0, np.where(v <= mmax, 12.0, 1.0))
            out = np.where(v > 0, v * mult * fx, np.nan)
            out = np.where(out >= SANE_MIN_USD, out, np.nan)
        return out

    lo, hi = conv(smin), conv(smax)
    lo2 = np.where(np.isnan(lo), hi, lo)
    hi2 = np.where(np.isnan(hi), lo, hi)
    swap = lo2 > hi2
    lo2[swap], hi2[swap] = hi2[swap], lo2[swap]
    return lo2.astype(np.float32), hi2.astype(np.float32)


def to_annual_usd(amount: float, currency: str, period: str = "year") -> float | None:
    """A user's stated amount (with an explicit period) -> annual USD."""
    cur = (currency or "USD").upper()
    if cur not in FX_USD or amount is None:
        return None
    mult = {"year": 1, "month": 12, "hour": 2080}[period]
    return float(amount) * mult * FX_USD[cur]


def from_annual_usd(usd: float, currency: str, period: str = "year") -> float:
    mult = {"year": 1, "month": 12, "hour": 2080}[period]
    return usd / FX_USD.get((currency or "USD").upper(), 1.0) / mult
