"""C7 impression log (P0 from day 1): one row per job shown, append-only.

`opened_at` and `reply` are null at show time; filling them is the chat/reply side's job (C13), not this slice's.
Existing rows are never changed or dropped: the file is re-written as old rows + new rows. A re-run of the same day
does not log the same (user, job) twice for that day, so dev re-runs do not inflate the log.

Also here:
- `recent_shown`: the "already shown" set the matcher excludes: every impression with shown_at in
  [day - shown_window_days, day) (the match day itself is not included, so re-running a day is idempotent).
- the exploration marker: the `impressions` contract has no slot column, so explore picks are logged in a slice-owned
  sidecar `features[/dev]/_daily_match/impressions_explore_<day>.parquet` with the same (user_id, uid, shown_at) key
  (`explore_log()` reads it back joined to impressions for feedback). The reasons text of the match also starts with
  "Something a bit different:".
"""
import glob
import os
from datetime import date, datetime, timedelta

import polars as pl

from ml.core import contracts

EXPLORE_SCHEMA = {"user_id": pl.String, "uid": pl.String, "position": pl.Int8, "shown_at": pl.Datetime("us"),
                  "kind": pl.String,        # arch | level
                  "arch_id": pl.Int32,      # the archetype explored (kind arch), else null
                  "level_gap": pl.Int8}     # job level - user level of the explore pick


def to_impressions(matches: pl.DataFrame, shown_at: datetime) -> pl.DataFrame:
    return matches.select(
        "user_id", "uid", pl.col("rank").cast(pl.Int8).alias("position"),
        pl.lit(shown_at).cast(pl.Datetime("us")).alias("shown_at"),
        pl.lit(None, pl.Datetime("us")).alias("opened_at"), pl.lit(None, pl.String).alias("reply"),
    )


def append(matches: pl.DataFrame, day=contracts.DAY, dev=False, shown_at: datetime | None = None) -> tuple[str, int]:
    """-> (path, rows added)."""
    new = contracts.validate(to_impressions(matches, shown_at or datetime.now()), "impressions")
    p = contracts.path("impressions", day, dev)
    if os.path.exists(p):
        old = contracts.validate(pl.read_parquet(p), "impressions")
        seen = old.select("user_id", "uid", pl.col("shown_at").dt.date().alias("d")).unique()
        new = (new.with_columns(pl.col("shown_at").dt.date().alias("d"))
               .join(seen, on=["user_id", "uid", "d"], how="anti").drop("d"))
        out = pl.concat([old, new])
    else:
        out = new
    contracts.write(out, "impressions", day, dev)
    return p, new.height


# ---------------------------------------------------------------- already shown
def log_paths(dev=False) -> list[str]:
    """Every day's impressions file (the log is written per match day)."""
    return sorted(glob.glob(contracts.path("impressions", "*", dev)))


def in_window(imp: pl.LazyFrame | pl.DataFrame, day: str | date, days: int):
    """Rows with shown_at in [day - days, day)."""
    d = date.fromisoformat(day) if isinstance(day, str) else day
    sd = pl.col("shown_at").dt.date()
    return imp.filter((sd >= d - timedelta(days=days)) & (sd < d))


def recent_shown(day=contracts.DAY, dev=False, days: int | None = None, users=None) -> pl.DataFrame:
    """(user_id, uid) shown in the window before `day`, from all impressions files. users: restrict to these ids."""
    from ml.slices.daily_match.config import CFG
    days = CFG["shown_window_days"] if days is None else days
    paths = log_paths(dev)
    if not days or not paths:
        return pl.DataFrame(schema={"user_id": pl.String, "uid": pl.String})
    lf = pl.concat([pl.scan_parquet(p).select("user_id", "uid", "shown_at") for p in paths])
    if users is not None:
        lf = lf.filter(pl.col("user_id").is_in(list(users)))
    return in_window(lf, day, days).select("user_id", "uid").unique().collect()


# ---------------------------------------------------------------- exploration marker (sidecar)
def explore_path(day=contracts.DAY, dev=False) -> str:
    return os.path.join("features", "dev" if dev else "", "_daily_match", f"impressions_explore_{day}.parquet")


def append_explore(explore: pl.DataFrame, day=contracts.DAY, dev=False, shown_at: datetime | None = None) -> int:
    """explore: (user_id, uid, position, kind, arch_id, level_gap) of the explore picks that were shown."""
    if explore.height == 0:
        return 0
    new = explore.with_columns(pl.lit(shown_at or datetime.now()).cast(pl.Datetime("us")).alias("shown_at")).select(
        [pl.col(c).cast(t) for c, t in EXPLORE_SCHEMA.items()])
    p = explore_path(day, dev)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        old = pl.read_parquet(p)
        seen = old.select("user_id", "uid", pl.col("shown_at").dt.date().alias("d")).unique()
        new = (new.with_columns(pl.col("shown_at").dt.date().alias("d"))
               .join(seen, on=["user_id", "uid", "d"], how="anti").drop("d"))
        out = pl.concat([old, new])
    else:
        out = new
    out.write_parquet(p, compression="zstd")
    return new.height


def explore_log(day=contracts.DAY, dev=False) -> pl.DataFrame:
    """Impressions of `day` with the explore marker: is_explore, kind, arch_id, level_gap (null for normal picks)."""
    imp = contracts.read("impressions", day, dev, lazy=False)
    p = explore_path(day, dev)
    ex = pl.read_parquet(p) if os.path.exists(p) else pl.DataFrame(schema=EXPLORE_SCHEMA)
    ex = ex.select("user_id", "uid", pl.col("shown_at").dt.date().alias("d"), "kind", "arch_id", "level_gap")
    return (imp.with_columns(pl.col("shown_at").dt.date().alias("d")).join(ex, on=["user_id", "uid", "d"], how="left")
            .drop("d").with_columns(pl.col("kind").is_not_null().alias("is_explore")))
