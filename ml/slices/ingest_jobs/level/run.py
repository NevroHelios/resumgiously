"""C16 career level -> job_level (uid, level, level_source rule|override|model, domain, confidence).

uv run python -m ml.slices.ingest_jobs.level.run [--dev] [--no-model] [--no-eval]

Layer 2 (overrides.tsv) runs first because it holds the exceptions to the generic words; layer 1 (rules.py: title
words, then ATS fields, then description years); layer 3 (model.py) labels what is left.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import polars as pl

from ml.core import contracts
from . import overrides, rules
from .domains import domain_expr
from .model import LevelModel

HERE = os.path.dirname(__file__)
EVAL = os.path.join(HERE, "eval_titles.csv")
COLS = ["uid", "source", "company", "title", "description", "department", "language", "extra"]
TRAIN_MIN_CONF = 0.65
TRAIN_MAX = 300_000      # model is fit on at most this many labelled rows (dev has ~71k, so dev uses all of them)
PREDICT_CHUNK = 100_000  # silent rows are featurised + scored in chunks (row-wise, so results do not depend on it)
RULE_CHUNK = 50_000      # rows per worker task in the parallel rules pass
DESC_KEEP = 1500         # the model only reads the first 1500 description chars


def prepare(df: pl.DataFrame) -> pl.DataFrame:
    for c in COLS:
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, pl.Binary if c == "extra" else pl.String).alias(c))
    extra = pl.col("extra").cast(pl.String, strict=False)
    return df.select(COLS).with_columns(
        domain=domain_expr("title", "department"),
        seniority=extra.str.json_path_match("$.seniority"),
        experience=extra.str.json_path_match("$.experience"),
    )


def label_rules(df: pl.DataFrame, table=None) -> pl.DataFrame:
    """Layers 1+2 for every row. Rows the rules leave silent get level null (the model fills them)."""
    table = table if table is not None else overrides.load()
    out_lv, out_src, out_conf, out_mask, out_why, out_ats = [], [], [], [], [], []
    cols = [df[c].to_list() for c in ("title", "description", "domain", "company", "source", "seniority", "experience")]
    for title, desc, dom, comp, src, sen, exp in zip(*cols):
        t = rules.norm_title(title)
        lv = None; conf = 0.0; source = None; why = None; masked = t
        ov = overrides.apply(t, dom, comp, table)
        if ov is not None:
            lv, conf, why, masked = ov
            source = "override"
        else:
            hits = rules.title_cues(t)
            lv, conf = rules.combine(hits)
            if lv is not None:
                source, why = "rule", "title"
                for _, _, _, (s, e) in sorted(hits, key=lambda h: -h[3][0]):
                    masked = masked[:s] + " " + masked[e:]
        dy = rules.years_to_level(rules.years_required(desc))
        al_, ac_ = rules.ats_level(src, sen, exp)
        if lv is None:
            ty = rules.years_to_level(rules.years_required(t, window=40))
            al, ac = al_, ac_
            if ty is not None:
                lv, conf, why = ty, 0.85, "title_years"
            elif al is not None and ac >= 0.7:
                lv, conf, why = al, ac + (0.05 if dy == al else 0.0), "ats"
            elif dy is not None:
                lv, conf, why = dy, 0.65 + (0.05 if al == dy else 0.0), "desc_years"
            if lv is not None:
                source = "rule"
        elif dy is not None and lv in (1, 2, 3) and abs(dy - lv) >= 2:
            conf = max(0.4, conf - 0.2)     # title says junior, body asks 8 years (or the reverse): keep, trust less
        out_ats.append(None if al_ is None else str(al_))
        out_lv.append(lv); out_src.append(source); out_conf.append(conf); out_mask.append(masked); out_why.append(why)
    return df.with_columns(level=pl.Series(out_lv, dtype=pl.Int8), level_source=pl.Series(out_src, dtype=pl.String),
                           confidence=pl.Series(out_conf, dtype=pl.Float32), masked_title=pl.Series(out_mask),
                           why=pl.Series(out_why, dtype=pl.String), ats_level=pl.Series(out_ats, dtype=pl.String))


_TABLE = None


def _rules_init():
    global _TABLE
    _TABLE = overrides.load()


def _rules_chunk(args):
    """Worker: read its own row range of the corpus, run layers 1+2, return rows with the description cut to what the
    model reads (DESC_KEEP chars), so the parent never holds full descriptions."""
    path, off, n = args
    df = prepare(pl.scan_parquet(path).select(COLS).slice(off, n).collect())
    df = label_rules(df, _TABLE)
    return df.with_columns(pl.col("description").str.slice(0, DESC_KEEP))


def label_rules_parallel(path: str, workers: int) -> pl.DataFrame:
    n = pl.scan_parquet(path).select(pl.len()).collect().item()
    tasks = [(path, off, RULE_CHUNK) for off in range(0, n, RULE_CHUNK)]
    with Pool(workers, initializer=_rules_init) as pool:
        parts = []
        for i, part in enumerate(pool.imap(_rules_chunk, tasks)):
            parts.append(part)
            if i % 5 == 0:
                print(f"  rules chunk {i + 1}/{len(tasks)}", flush=True)
    return pl.concat(parts)


def fill_model(df: pl.DataFrame, use_model: bool = True, min_conf: float = TRAIN_MIN_CONF, log=print) -> pl.DataFrame:
    silent = df["level"].is_null()
    train = df.filter(~silent & (pl.col("confidence") >= min_conf))
    if train.height > TRAIN_MAX:       # full corpus: fit once on a fixed random sample of the rule/override labels
        train = train.sample(TRAIN_MAX, seed=0)
    n_cls = train["level"].n_unique()
    if not use_model or silent.sum() == 0 or train.height < 50 or n_cls < 2:
        log(f"model skipped (silent={silent.sum()}, train={train.height}, classes={n_cls}); silent rows -> mid @0.2")
        return df.with_columns(level=pl.col("level").fill_null(2),
                               level_source=pl.col("level_source").fill_null("model"),
                               confidence=pl.when(silent).then(pl.lit(0.2, pl.Float32)).otherwise(pl.col("confidence")))
    t0 = time.time()
    m = LevelModel().fit(train, train["level"].to_numpy().astype(int))
    rest = df.filter(silent)
    p = m.predict_proba(rest, chunk=PREDICT_CHUNK)
    log(f"model: trained on {train.height:,} rule/override labels, predicted {rest.height:,} silent rows "
        f"in {time.time() - t0:.0f}s; EM target prior = {np.round(m.prior, 3).tolist() if m.prior is not None else None}")
    pred = rest.select("uid").with_columns(m_level=pl.Series(p.argmax(1), dtype=pl.Int8),
                                           m_conf=pl.Series(p.max(1), dtype=pl.Float32))
    df = df.join(pred, on="uid", how="left")
    return df.with_columns(level=pl.coalesce("level", "m_level"),
                           level_source=pl.when(silent).then(pl.lit("model")).otherwise(pl.col("level_source")),
                           confidence=pl.when(silent).then(pl.col("m_conf")).otherwise(pl.col("confidence")),
                           ).drop("m_level", "m_conf")


def evaluate(out: pl.DataFrame, path: str = EVAL) -> pl.DataFrame | None:
    """Accuracy / within-1 accuracy on the hand-labelled titles, overall and per level_source."""
    if not os.path.exists(path):
        return None
    gold = pl.read_csv(path, schema_overrides={"gold_level": pl.Int8})
    j = gold.join(out.select("uid", "level", "level_source"), on="uid", how="inner")
    d = (pl.col("level").cast(pl.Int16) - pl.col("gold_level").cast(pl.Int16)).abs()
    j = j.with_columns(exact=d == 0, within1=d <= 1)
    agg = [pl.len().alias("n"), pl.col("exact").mean().round(3).alias("acc"), pl.col("within1").mean().round(3).alias("within1")]
    return pl.concat([j.group_by("level_source").agg(agg).sort("level_source"),
                      j.select(pl.lit("ALL").alias("level_source"), *agg)])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.workers > 1:
        df = label_rules_parallel(contracts.corpus_path(a.dev), a.workers)
    else:
        df = label_rules(prepare(pl.read_parquet(contracts.corpus_path(a.dev), columns=COLS)))
    print(f"read + rules+overrides ({a.workers} workers) on {df.height:,} jobs in {time.time() - t0:.1f}s; "
          f"silent {df['level'].null_count():,}")
    print(df.group_by("level_source", "why").len().sort("len", descending=True))
    df = fill_model(df, use_model=not a.no_model)
    p = contracts.write(df, "job_level", dev=a.dev)
    total = time.time() - t0
    print(f"wrote {p} ({df.height:,} rows) total {total:.0f}s")
    dist = df.group_by("level").len().sort("level").with_columns(
        name=pl.col("level").replace_strict(contracts.LEVELS, return_dtype=pl.String),
        share=(pl.col("len") / df.height).round(3))
    print(dist)
    print(df.group_by("level_source").agg(pl.len(), pl.col("confidence").mean().round(3)).sort("level_source"))
    if not a.no_eval:
        r = evaluate(df)
        if r is not None:
            print("eval on", EVAL); print(r)


if __name__ == "__main__":
    main()
