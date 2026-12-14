"""Precision of the floor rule on held-out companies.

For every country with enough labelled jobs, floors are set at that country's P25 / P50 / P75 posted top (from the
train split). A job "should pass" a floor when its true posted top reaches it. Rule: an estimated job passes when
its quantile q_k reaches the floor. Reported per quantile: violation = share of admitted jobs that truly pay below
the floor (precision error), recall = share of truly-passing jobs admitted. Baseline = today's matcher, where a job
with no stated pay passes every floor.

uv run python -m ml.slices.ingest_jobs.salary.evaluate [--day 2026-12-07] [--split calib|test]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

QCOLS = ["q05", "q10", "q15", "q20", "q30", "q50"]


def floors(d: pl.DataFrame, min_n: int = 150) -> pl.DataFrame:
    tr = d.filter((pl.col("split") == "train") & pl.col("y").is_not_nan() & pl.col("cc").is_not_null())
    f = tr.group_by("cc").agg(pl.len().alias("n"), *[pl.col("y").quantile(p).alias(f"F{int(p * 100)}")
                                                     for p in (0.25, 0.5, 0.75)])
    return f.filter(pl.col("n") >= min_n)


def table(d: pl.DataFrame, split: str, by: str | None = None) -> pl.DataFrame:
    f = floors(d)
    e = d.filter((pl.col("split") == split) & pl.col("y").is_not_nan()).join(f.drop("n"), on="cc")
    rows = []
    for fc in ("F25", "F50", "F75"):
        x = e.with_columns(pl.col(fc).alias("F"), pl.lit(fc).alias("floor"))
        rows.append(x)
    x = pl.concat(rows)
    x = x.with_columns((pl.col("y") >= pl.col("F")).alias("ok"))
    keys = ["floor"] + ([by] if by else [])
    aggs = [pl.len().alias("n"), (1 - pl.col("ok").mean()).round(3).alias("baseline_viol")]
    for q in QCOLS:
        adm = pl.col(q) >= pl.col("F")
        aggs += [((adm & ~pl.col("ok")).sum() / adm.sum().clip(1)).round(3).alias(f"viol_{q}"),
                 ((adm & pl.col("ok")).sum() / pl.col("ok").sum().clip(1)).round(3).alias(f"rec_{q}")]
    return x.group_by(keys).agg(aggs).sort(keys)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-12-07")
    ap.add_argument("--split", default="calib")
    a = ap.parse_args()
    d = pl.read_parquet(f"cache/pay_est_eval_{a.day}.parquet")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_width_chars(250)
    print(table(d, a.split))
    print(table(d, a.split, "src_kind"))
