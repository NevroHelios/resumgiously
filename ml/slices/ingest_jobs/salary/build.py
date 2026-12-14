"""Combine stated and estimated pay -> features/job_salary_est_<day>.parquet (scope-only: job_emb_index uids).

uv run python -m ml.slices.ingest_jobs.salary.build [--day 2026-12-07]

Per job (annual USD):
  src      field (corpus salary fields) | description (pay stated in the JD text, job_pay_text) | estimate
  text_lo, text_hi   the description's stated pay (src = description; NaN otherwise)
  est_lo   conservative estimate for floors: model q05 x company factor (precision rule, see README)
  est_mid, est_p30, est_p70   for display ("Estimated pay ~p30-p70")
Company factor: the job's company's other priced jobs say how far its pay sits from the model (mean log residual
vs q50, shrunk: sum / (n + 3)); it shifts every quantile.
"""
from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from ml.slices.daily_match import pay

SHRINK = 3.0


def build(day: str) -> pl.DataFrame:
    idx = pl.read_parquet(f"features/job_emb_index_{day}.parquet", columns=["uid"])
    c = (pl.scan_parquet(f"corpus/jobs_corpus_{day}.parquet")
         .select("uid", "company", "salary_min", "salary_max", "salary_currency").collect().join(idx, on="uid"))
    lo, hi = pay.annual_usd_cols(c["salary_min"], c["salary_max"], c["salary_currency"])
    c = c.with_columns(pl.Series("f_hi", hi, pl.Float64))
    t = pl.read_parquet(f"features/job_pay_text_{day}.parquet", columns=["uid", "lo_usd", "hi_usd"])
    e = pl.read_parquet(f"features/job_pay_est_{day}.parquet")
    ev = pl.read_parquet(f"cache/pay_est_eval_{day}.parquet", columns=["uid", "y"])   # training target (priced jobs)
    d = (c.join(t.rename({"lo_usd": "text_lo", "hi_usd": "text_hi"}), on="uid", how="left")
         .join(e, on="uid", how="left").join(ev, on="uid", how="left"))
    d = d.with_columns(ck=pl.col("company").fill_null("").str.to_lowercase().str.replace_all(r"[^a-z0-9]", ""),
                       r=pl.when(pl.col("y").is_not_nan()).then((pl.col("y") / pl.col("q50")).log()).otherwise(None))
    g = d.group_by("ck").agg(S=pl.col("r").sum(), N=pl.col("r").count())
    d = d.join(g, on="ck", how="left").with_columns(
        off=pl.when((pl.col("N") >= 1) & (pl.col("ck") != "")).then(pl.col("S") / (pl.col("N") + SHRINK)).otherwise(0.0))
    f = pl.col("off").exp()
    d = d.with_columns(
        src=pl.when(pl.col("f_hi").is_not_nan()).then(pl.lit("field"))
        .when(pl.col("text_hi").is_not_null() | pl.col("text_lo").is_not_null()).then(pl.lit("description"))
        .otherwise(pl.lit("estimate")),
        est_lo=(pl.col("q05") * f).cast(pl.Float32), est_p30=(pl.col("q30") * f).cast(pl.Float32),
        est_mid=(pl.col("q50") * f).cast(pl.Float32), est_p70=(pl.col("q70") * f).cast(pl.Float32),
        company_jobs_priced=pl.col("N").fill_null(0).cast(pl.Int32))
    out = d.select("uid", "src", pl.col("text_lo").cast(pl.Float32), pl.col("text_hi").cast(pl.Float32),
                   "est_lo", "est_p30", "est_mid", "est_p70", "company_jobs_priced")
    path = f"features/job_salary_est_{day}.parquet"
    out.write_parquet(path)
    print(out.group_by("src").len().rows(), "->", path)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-12-07")
    build(ap.parse_args().day)
