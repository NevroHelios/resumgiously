"""Company type -> job_company (uid, company_type, company_group, headcount, company_tags).

uv run python -m ml.slices.ingest_jobs.company.run [--dev]

Full runs cover only the serving scope (job_emb_index uids); jobs outside it have no row, which the matcher reads as
"unknown". The dev run covers the whole dev sample.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time

import polars as pl

from ml.core import contracts
from . import rules

YC_LIST = "raw/boards_yc_2026-12-07_clean.jsonl.gz"     # YC company names (fetch_yc.py), when present


def yc_names(path=YC_LIST) -> set[str]:
    if not os.path.exists(path):
        return set()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {r["company"].lower().strip() for r in map(json.loads, f) if r.get("company")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--day", default=contracts.DAY)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    jobs = pl.scan_parquet(contracts.corpus_path(a.dev)).select("uid", "company", "description", "source_type")
    if not a.dev:
        scope = pl.scan_parquet(contracts.path("job_emb_index", a.day, False)).select("uid")
        jobs = jobs.join(scope, on="uid")
    df = jobs.collect().unique("uid", keep="first")
    out = contracts.validate(rules.classify(df, yc_names()), "job_company")
    p = contracts.path("job_company", a.day, a.dev)
    out.write_parquet(p)
    print(f"{out.height:,} jobs -> {p} in {time.perf_counter() - t0:.0f}s")
    print(out.group_by("company_group").len().sort("len", descending=True))


if __name__ == "__main__":
    main()
