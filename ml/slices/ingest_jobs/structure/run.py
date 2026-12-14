"""C2 JD structuring -> job_structure.

uv run python -m ml.slices.ingest_jobs.structure.run [--dev] [--workers 12] [--chunk 4000] [--limit N]

Each worker reads its own row range of the corpus parquet (no text is pickled between processes), runs the
per-job rules (sections, experience, qualification, must-haves) and returns a small frame.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import get_context

import polars as pl

from ml.core import contracts
from .extract import structure_one
from .prefilter import flags

COLS = ["uid", "title", "description"]
OUT_SCHEMA = {**contracts.SCHEMAS["job_structure"], "exp_kind": pl.String}


def process(df: pl.DataFrame) -> pl.DataFrame:
    f = flags(df)
    pre = zip(f["pre_mention"], f["pre_qual"], f["pre_zero"], f["pre_vague"])
    rows = [structure_one(u, t, d, p) for u, t, d, p in zip(df["uid"], df["title"], df["description"], pre)]
    return pl.DataFrame(rows, schema=OUT_SCHEMA, orient="row") if rows else pl.DataFrame(schema=OUT_SCHEMA)


def _work(args):
    path, off, n = args
    df = pl.scan_parquet(path).select(COLS).slice(off, n).collect()
    return process(df)


def run(dev: bool, workers: int, chunk: int, limit: int | None = None):
    path = contracts.corpus_path(dev)
    n = pl.scan_parquet(path).select(pl.len()).collect().item()
    if limit:
        n = min(n, limit)
    tasks = [(path, off, min(chunk, n - off)) for off in range(0, n, chunk)]
    t0 = time.time()
    if workers <= 1:
        parts = [_work(t) for t in tasks]
    else:
        os.environ["POLARS_MAX_THREADS"] = "1"     # inherited by spawned workers: one core each, no oversubscription
        with get_context("spawn").Pool(workers) as pool:
            parts = []
            for i, p in enumerate(pool.imap(_work, tasks)):
                parts.append(p)
                if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                    done = sum(len(x) for x in parts)
                    print(f"  {done:,}/{n:,} jobs  {time.time() - t0:.0f}s", flush=True)
    out = pl.concat(parts)
    secs = time.time() - t0
    out_path = contracts.write(out, "job_structure", dev=dev) if not limit else "(--limit: not written)"
    _report(out, secs, workers)
    print(f"wrote {out_path}")
    return out


def _report(out: pl.DataFrame, secs: float, workers: int):
    n = len(out)
    print(f"{n:,} jobs in {secs:.1f}s with {workers} workers "
          f"({secs / max(n, 1) * 1000 * max(workers, 1):.2f} ms/job/core)")
    s = out.select(
        pl.col("exp_min").is_not_null().mean().alias("has_exp"),
        (pl.col("exp_min") == 0).mean().alias("exp_zero"),
        pl.col("qual_level").is_not_null().mean().alias("has_qual"),
        (pl.col("must_haves").list.len() > 0).mean().alias("has_must"),
        pl.col("sections_found").list.contains("requirements").mean().alias("has_req_sec"),
        (pl.col("sections_found").list.len() > 0).mean().alias("any_sec"),
        (pl.col("confidence") < 0.4).mean().alias("low_conf_fallback"),
    )
    print(s)
    print(out["exp_kind"].value_counts().sort("count", descending=True))
    print(out["qual_level"].value_counts().sort("count", descending=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(a.dev, a.workers, a.chunk, a.limit)


if __name__ == "__main__":
    main()
