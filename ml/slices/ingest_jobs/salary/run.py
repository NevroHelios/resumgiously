"""Stated pay from job descriptions -> features/job_pay_text_<day>.parquet (scope-only: job_emb_index uids that have
no structured salary).

uv run python -m ml.slices.ingest_jobs.salary.run [--day 2026-12-07] [--procs 8]

Columns: uid, pay_lo, pay_hi (posted unit), currency, period (hour | day | week | month | year | auto), kind (base |
ote), lo_usd, hi_usd (annual USD; NaN when one end is not stated), snippet. Rows whose annual USD is outside
[MIN_USD, MAX_USD] are dropped (perk stipends, budgets that slipped through).
"""
from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool

import polars as pl

from ml.slices.daily_match import pay
from ml.slices.daily_match.jobs import normalize_country
from .extract import extract

MULT = {"hour": 2080, "day": 230, "week": 52, "month": 12, "year": 1}
MIN_USD, MAX_USD = 2400.0, 1_500_000.0


def to_usd(v: float | None, cur: str, period: str) -> float:
    if v is None:
        return math.nan
    if period == "auto":
        u = pay.annual_usd(v, cur)
        return u if u is not None else math.nan
    fx = pay.FX_USD.get(cur)
    return v * MULT[period] * fx if fx else math.nan


def _one(args):
    uid, desc, country = args
    r = extract(desc or "", normalize_country(country))
    if not r:
        return None
    lo, hi = to_usd(r["lo"], r["currency"], r["period"]), to_usd(r["hi"], r["currency"], r["period"])
    ref = hi if not math.isnan(hi) else lo
    if math.isnan(ref) or not MIN_USD <= ref <= MAX_USD or (not math.isnan(lo) and lo < MIN_USD / 2):
        return None
    return {"uid": uid, "pay_lo": r["lo"], "pay_hi": r["hi"], "currency": r["currency"], "period": r["period"],
            "kind": r["kind"], "lo_usd": lo, "hi_usd": hi, "snippet": r["snippet"][:240]}


SCHEMA = {"uid": pl.String, "pay_lo": pl.Float64, "pay_hi": pl.Float64, "currency": pl.String, "period": pl.String,
          "kind": pl.String, "lo_usd": pl.Float64, "hi_usd": pl.Float64, "snippet": pl.String}


def run(day: str, procs: int) -> pl.DataFrame:
    t0 = time.time()
    idx = pl.read_parquet(f"features/job_emb_index_{day}.parquet", columns=["uid"])
    c = (pl.scan_parquet(f"corpus/jobs_corpus_{day}.parquet")
         .filter(pl.col("salary_min").is_null() & pl.col("salary_max").is_null())
         .select("uid", "description", "country").collect().join(idx, on="uid"))
    print(f"{c.height} in-scope jobs without a structured salary ({time.time() - t0:.0f}s)")
    with Pool(procs) as p:
        rows = [r for r in p.imap(_one, c.iter_rows(), chunksize=500) if r]
    out = pl.DataFrame(rows, schema=SCHEMA)
    path = f"features/job_pay_text_{day}.parquet"
    out.write_parquet(path)
    print(f"{out.height} with stated pay -> {path} ({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-12-07")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    run(a.day, a.procs)
