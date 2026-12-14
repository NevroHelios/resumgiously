"""Per-persona sanity report on a `matches` table (no labels needed; meant for synthetic users).

For each persona group (stage|eng / stage|non_eng) and ALL, over each user's top k (default 10) picks:
  n_users, share_full@k    users with matches; share of them with k distinct jobs
  gap_<=-2 .. gap_>=+2     level gap (job level - user level) distribution over picks; gap_unknown = no job level
  outside_window           share of picks outside the user's [level+level_lo, level+level_hi] window
  loc_violation            share of picks that break the user's location filter (see `location_status`)
  loc_unknown              share of picks whose location could not be checked
  never_company            share of picks from a company on the user's never list
  users_dup_company        share of users with at least one repeated company in their top k
  dup_company_mean         mean repeated picks per user (k - distinct companies)

Job facts come from contract tables when present (job_level, job_location); otherwise from cheap fallbacks on the
corpus (title regex for level, corpus country/remote columns for location). The report states which one was used.
User facts come from user_profiles (level, level_lo/hi offsets, country, remote_only, never_companies).
"""
import os

import polars as pl

from ml.core import contracts as C

GAP_BINS = ["gap_<=-2", "gap_-1", "gap_0", "gap_+1", "gap_>=+2", "gap_unknown"]
COUNTRY_ALIASES = {"UK": "GB", "USA": "US", "UNITED STATES": "US", "INDIA": "IN", "UNITED KINGDOM": "GB",
                   "SINGAPORE": "SG", "CANADA": "CA", "GERMANY": "DE", "FRANCE": "FR", "NETHERLANDS": "NL",
                   "AUSTRALIA": "AU", "SPAIN": "ES", "IRELAND": "IE", "POLAND": "PL", "BRAZIL": "BR"}
# title -> C16 level fallback, first match wins (evaluate's own, deliberately independent of daily_match's rules)
LEVEL_RULES = [
    (r"(?i)\b(intern|internship|trainee|werkstudent|praktikant|apprentice)\b", 0),
    (r"(?i)\b(director|vp|vice president|head of|chief|cto|ceo)\b", 6),
    (r"(?i)\b(manager|managing)\b", 5),
    (r"(?i)\b(staff|principal|lead|architect)\b", 4),
    (r"(?i)\b(senior|sr\.?)\b", 3),
    (r"(?i)\b(junior|jr\.?|graduate|entry[- ]level|new grad|associate)\b", 1),
]
REMOTE_TRUE = ["true", "1", "remote", "yes"]


def norm_country(e: pl.Expr) -> pl.Expr:
    e = e.str.strip_chars().str.to_uppercase()
    return e.replace(COUNTRY_ALIASES)


def level_from_title_expr(col="title") -> pl.Expr:
    t = pl.col(col).fill_null("")
    expr = pl.lit(2, pl.Int8)
    for pat, lvl in reversed(LEVEL_RULES):
        expr = pl.when(t.str.contains(pat)).then(pl.lit(lvl, pl.Int8)).otherwise(expr)
    return expr


def _contract_paths(table, day, dev):
    """Existing contract files, preferred first. Dev runs may also use full-corpus tables (dev jobs are a subset);
    full runs never fall back to dev tables."""
    return [C.path(table, day, d) for d in ([True, False] if dev else [False]) if os.path.exists(C.path(table, day, d))]


def _contract(table, day, dev, cols):
    ps = _contract_paths(table, day, dev)
    return (pl.scan_parquet(ps[0]).select(cols), ps[0]) if ps else (None, None)


def job_facts(uids: pl.Series, day=C.DAY, dev=False, corpus_paths=None) -> tuple[pl.DataFrame, dict]:
    """uid -> company, level, loc_mode, countries. Returns (table, provenance)."""
    want = uids.unique().cast(pl.String).implode()
    paths = corpus_paths if corpus_paths is not None else [C.DEV_CORPUS, C.CORPUS]
    found, left = [], pl.DataFrame({"uid": uids.unique().cast(pl.String)})
    for p in paths:
        if left.height == 0 or not os.path.exists(p):
            continue
        hit = (pl.scan_parquet(p).select("uid", "company", "title", "country", "remote")
               .filter(pl.col("uid").is_in(left["uid"].implode())).unique("uid").collect())
        found.append(hit)
        left = left.join(hit, on="uid", how="anti")
    corp = pl.concat(found) if found else pl.DataFrame(
        schema={"uid": pl.String, "company": pl.String, "title": pl.String, "country": pl.String, "remote": pl.String})
    out = pl.DataFrame({"uid": uids.unique().cast(pl.String)}).join(corp, on="uid", how="left")
    prov = {"jobs": out.height, "jobs_found_in_corpus": int(out.join(corp, on="uid", how="semi").height)}

    lv, lp = _contract("job_level", day, dev, ["uid", "level"])
    if lv is not None:
        out = out.join(lv.filter(pl.col("uid").is_in(want)).collect().unique("uid"), on="uid", how="left")
        prov["level"] = f"contract {lp}"
    else:
        out = out.with_columns(pl.when(pl.col("title").is_not_null()).then(level_from_title_expr()).alias("level"))
        prov["level"] = "fallback: title regex (job_level table missing)"

    lc, cp = _contract("job_location", day, dev, ["uid", "mode", "countries"])
    if lc is not None:
        loc = lc.filter(pl.col("uid").is_in(want)).collect().unique("uid").rename({"mode": "loc_mode"})
        out = out.join(loc, on="uid", how="left").with_columns(
            pl.col("countries").list.eval(norm_country(pl.element())))
        prov["location"] = f"contract {cp}"
    else:
        remote = pl.col("remote").str.to_lowercase().str.strip_chars().is_in(REMOTE_TRUE)
        ctry = norm_country(pl.col("country"))
        out = out.with_columns(
            pl.when(remote).then(pl.lit("remote_unknown_scope"))
            .when(ctry.str.contains(r"^[A-Z]{2}$")).then(pl.lit("onsite")).otherwise(pl.lit("unknown")).alias("loc_mode"),
            pl.when(ctry.str.contains(r"^[A-Z]{2}$")).then(pl.concat_list(ctry)).otherwise(pl.lit([], pl.List(pl.String)))
            .alias("countries"))
        prov["location"] = ("fallback: corpus country/remote columns (job_location table missing); remote jobs have "
                            "unknown scope and count as eligible; onsite/hybrid not separable")
    return out.select("uid", "company", pl.col("level").cast(pl.Int8), "loc_mode", "countries"), prov


def location_status(user_country: pl.Expr, remote_only: pl.Expr, mode: pl.Expr, countries: pl.Expr) -> pl.Expr:
    """'ok' | 'violation' | 'unknown' for one pick.
    remote_global: ok.  remote_only user + onsite/hybrid: violation.  onsite/hybrid/remote_region with a country list
    that excludes the user's country: violation.  remote_region without countries, unknown mode, no countries: unknown.
    remote_unknown_scope (corpus fallback only): ok."""
    in_list = countries.list.contains(user_country)
    has = countries.list.len() > 0
    return (pl.when(mode.is_in(["remote_global", "remote_unknown_scope"])).then(pl.lit("ok"))
            .when(remote_only.fill_null(False) & mode.is_in(["onsite", "hybrid"])).then(pl.lit("violation"))
            .when(mode.is_in(["onsite", "hybrid", "remote_region"]) & has & user_country.is_not_null())
            .then(pl.when(in_list).then(pl.lit("ok")).otherwise(pl.lit("violation")))
            .otherwise(pl.lit("unknown")))


def user_facts(user_ids: pl.Series, day=C.DAY, dev=False) -> pl.DataFrame | None:
    cols = ["user_id", "stage", "engineering", "country", "level", "level_lo", "level_hi", "remote_only",
            "never_companies"]
    ps = _contract_paths("user_profiles", day, dev)
    if not ps:
        return None
    want = user_ids.unique().cast(pl.String).implode()
    frames = [pl.scan_parquet(p).select(cols).filter(pl.col("user_id").is_in(want)).collect() for p in ps]
    return pl.concat(frames, how="vertical_relaxed").unique("user_id", keep="first", maintain_order=True)


def _picks(matches, users, jobs, k):
    last = matches.group_by("user_id").agg(pl.col("date").max())
    m = (matches.join(last, on=["user_id", "date"], how="semi").sort("user_id", "rank")
         .unique(["user_id", "uid"], keep="first", maintain_order=True)
         .group_by("user_id", maintain_order=True).head(k).select("user_id", "rank", "uid"))
    u = users.rename({"level": "u_level", "country": "u_country"})
    j = jobs.rename({"level": "j_level"})
    t = m.join(u, on="user_id", how="left").join(j, on="uid", how="left")
    gap = pl.col("j_level").cast(pl.Int16) - pl.col("u_level").cast(pl.Int16)
    comp = pl.col("company").str.to_lowercase().str.strip_chars()
    return t.with_columns(
        gap.alias("gap"),
        pl.when(gap.is_null()).then(None).otherwise(
            (gap < pl.col("level_lo").fill_null(-1)) | (gap > pl.col("level_hi").fill_null(1))).alias("outside_window"),
        location_status(norm_country(pl.col("u_country")), pl.col("remote_only"), pl.col("loc_mode"),
                        pl.col("countries").fill_null(pl.lit([], pl.List(pl.String)))).alias("loc"),
        pl.when(comp.is_null() | pl.col("never_companies").is_null()).then(False)
        .otherwise(pl.col("never_companies").list.eval(pl.element().str.to_lowercase().str.strip_chars())
                   .list.contains(comp)).alias("never_hit"),
        comp.fill_null(pl.col("uid")).alias("company_key"),
    )


def report(matches: pl.DataFrame, users: pl.DataFrame, jobs: pl.DataFrame, k: int = 10) -> pl.DataFrame:
    """Per-persona sanity table (rows: persona groups + ALL). `users` must carry stage/engineering for personas."""
    t = _picks(matches, users, jobs, k)
    per_user = t.group_by("user_id").agg(
        n=pl.len(), n_comp=pl.col("company_key").n_unique(),
        stage=pl.col("stage").first(), engineering=pl.col("engineering").first())
    per_user = per_user.with_columns(
        (pl.col("n") >= k).alias("full"), (pl.col("n") - pl.col("n_comp")).alias("dups"),
        (pl.coalesce(pl.col("stage"), pl.lit("unknown")) + "|" +
         pl.when(pl.col("engineering").is_null()).then(pl.lit("unknown"))
         .when(pl.col("engineering")).then(pl.lit("eng")).otherwise(pl.lit("non_eng"))).alias("persona"))
    t = t.join(per_user.select("user_id", "persona"), on="user_id", how="left")
    g = pl.col("gap")
    pick_aggs = [
        (g.is_not_null() & (g <= -2)).mean().alias("gap_<=-2"), (g == -1).fill_null(False).mean().alias("gap_-1"),
        (g == 0).fill_null(False).mean().alias("gap_0"), (g == 1).fill_null(False).mean().alias("gap_+1"),
        (g.is_not_null() & (g >= 2)).mean().alias("gap_>=+2"), g.is_null().mean().alias("gap_unknown"),
        pl.col("outside_window").drop_nulls().mean().alias("outside_window"),
        (pl.col("loc") == "violation").mean().alias("loc_violation"),
        (pl.col("loc") == "unknown").mean().alias("loc_unknown"),
        pl.col("never_hit").mean().alias("never_company"),
        pl.len().alias("n_picks"),
    ]
    user_aggs = [pl.len().alias("n_users"), pl.col("full").mean().alias(f"share_full@{k}"),
                 pl.col("n").mean().alias("picks_mean"), (pl.col("dups") > 0).mean().alias("users_dup_company"),
                 pl.col("dups").mean().alias("dup_company_mean")]
    by_p = per_user.group_by("persona").agg(user_aggs).join(t.group_by("persona").agg(pick_aggs), on="persona")
    all_ = pl.concat([per_user.select(pl.lit("ALL").alias("persona"), *user_aggs),
                      t.select(pick_aggs)], how="horizontal")
    return pl.concat([by_p.sort("persona"), all_.select(by_p.columns)], how="vertical_relaxed")
