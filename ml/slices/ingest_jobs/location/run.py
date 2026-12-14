"""C3 location mode -> job_location.

uv run python -m ml.slices.ingest_jobs.location.run [--dev] [--chunk 200000]
"""
from __future__ import annotations

import argparse
import time

import orjson
import polars as pl

from ml.core import contracts
from .geo import norm_country_field, parse_location, regions_of
from .rules import decide, desc_flags, scope_from_text

COLS = ["uid", "source", "title", "location", "country", "remote", "description", "salary_currency", "extra"]


def _extra(b):
    if b is None:
        return None, None
    try:
        d = orjson.loads(b)
    except Exception:
        return None, None
    if not isinstance(d, dict):
        return None, None
    w = d.get("workplace")
    h = d.get("hybrid")
    return (str(w) if w is not None else None), (h if isinstance(h, bool) else None)


class _Cache:
    def __init__(self):
        self.loc, self.cc = {}, {}

    def loc_parse(self, s, src):
        k = (s, src)
        v = self.loc.get(k)
        if v is None:
            v = self.loc[k] = parse_location(s, src)
        return v

    def country(self, s):
        v = self.cc.get(s)
        if v is None:
            v = self.cc[s] = norm_country_field(s)
        return v


def process(df: pl.DataFrame, cache: _Cache | None = None) -> pl.DataFrame:
    """Raw corpus rows (COLS) -> job_location rows."""
    cache = cache or _Cache()
    f = desc_flags(df.lazy()).collect()
    out = {k: [] for k in ("uid", "mode", "countries", "regions", "sponsors_visa", "confidence")}
    flag_cols = ["d_remote", "d_hybrid", "d_onsite", "d_global", "visa_neg", "visa_pos", "visa_weak", "t_remote", "t_hybrid", "t_onsite"]
    cols = [f[c].to_list() for c in ["uid", "source", "title", "location", "country", "remote", "salary_currency", "extra"]]
    flags = [f[c].to_list() for c in flag_cols]
    desc = f["description"]
    for i, (uid, src, title, loc, cc, rem, cur, ex) in enumerate(zip(*cols)):
        w, h = _extra(ex)
        r = {"source": src, "title": title, "remote": rem, "workplace": w, "hybrid": h,
             "loc": cache.loc_parse(loc, src), "country_col": cache.country(cc) if cc else [],
             "currency": (cur or "").upper()[:3], "scope": (lambda i=i: scope_from_text(desc[i])), "desc": (lambda i=i: desc[i])}
        for c, v in zip(flag_cols, flags):
            r[c] = v[i]
        mode, countries, regions, visa, conf = decide(r)
        if mode in ("onsite", "hybrid", "unknown"):
            for c in countries:
                for g in regions_of(c):
                    if g not in regions:
                        regions.append(g)
        out["uid"].append(uid)
        out["mode"].append(mode)
        out["countries"].append(countries)
        out["regions"].append(regions)
        out["sponsors_visa"].append(visa)
        out["confidence"].append(conf)
    sch = contracts.SCHEMAS["job_location"]
    return pl.DataFrame([pl.Series(k, v, dtype=sch[k]) for k, v in out.items()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--chunk", type=int, default=200_000)
    a = ap.parse_args()
    t0 = time.time()
    src = contracts.corpus_path(a.dev)
    n = pl.scan_parquet(src).select(pl.len()).collect().item()
    cache, parts = _Cache(), []
    for off in range(0, n, a.chunk):
        df = pl.scan_parquet(src).select(COLS).slice(off, a.chunk).collect()
        parts.append(process(df, cache))
        print(f"  {off + df.height:,}/{n:,} rows  {time.time() - t0:.0f}s", flush=True)
        del df
    res = pl.concat(parts)
    p = contracts.write(res, "job_location", dev=a.dev)
    print(f"wrote {p}: {res.height:,} rows in {time.time() - t0:.0f}s")
    print(res["mode"].value_counts(sort=True))


if __name__ == "__main__":
    main()
