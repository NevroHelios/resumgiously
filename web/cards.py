"""Display data for job cards (link, posted date, employment type, description snippet), one row per corpus row in
corpus order, written with small row groups so a card is read by row index without touching the 7 GB description
column again.

  uv run python -m web.cards [--dev]          # builds cache/web/job_cards[_dev]_<day>.parquet once (~minutes on full)
"""
import argparse
import os
import time

import polars as pl
import pyarrow.parquet as pq

from ml.core import contracts

RG = 10_000
SNIPPET = 1800


def path(dev: bool, day=contracts.DAY) -> str:
    return os.path.join("cache", "web", f"job_cards{'_dev' if dev else ''}_{day}.parquet")


def build(dev: bool, day=contracts.DAY) -> str:
    src = contracts.corpus_path(dev)
    out = path(dev, day)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    have = set(pl.read_parquet_schema(src))
    opt = [c for c in ("url", "apply_url", "posted", "employment_type", "source", "salary_min", "salary_max",
                       "salary_currency") if c in have]
    desc = (pl.col("description").cast(pl.String).str.slice(0, 6000)
            .str.replace_all(r"(?i)<br\s*/?>|</p>|</li>|</h\d>", "\n")
            .str.replace_all(r"<[^>]{0,400}>", " ")
            .str.replace_all(r"&nbsp;|&#160;", " ").str.replace_all("&amp;", "&")
            .str.replace_all(r"[ \t\r\f\v]+", " ").str.replace_all(r"\n\s*\n+", "\n\n")
            .str.strip_chars().str.slice(0, SNIPPET).alias("snippet"))
    t0 = time.time()
    df = pl.scan_parquet(src).select("uid", *opt, desc).collect(engine="streaming")
    df.write_parquet(out, row_group_size=RG, compression="zstd")
    print(f"[cards] {df.height:,} rows -> {out} in {time.time() - t0:.0f}s")
    return out


class Cards:
    def __init__(self, dev: bool, day=contracts.DAY):
        p = path(dev, day)
        if not os.path.exists(p):
            build(dev, day)
        self.pf = pq.ParquetFile(p)
        self._cache: dict[int, pl.DataFrame] = {}

    def get(self, idx: list[int]) -> dict[int, dict]:
        out = {}
        for i in idx:
            g, off = divmod(int(i), RG)
            if g not in self._cache:
                if len(self._cache) > 64:
                    self._cache.clear()
                self._cache[g] = pl.from_arrow(self.pf.read_row_group(g))
            out[int(i)] = self._cache[g].row(off, named=True)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    build(ap.parse_args().dev)
