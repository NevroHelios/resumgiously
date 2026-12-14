"""Ranking metrics over a `matches` table, broken down per persona group (stage x engineering).

matches (contract): user_id, date, rank, uid, score, reasons. A ranked list is one (user_id, date); per-list values are
averaged per user over dates, then per persona group, plus an ALL row.

Metrics (k defaults to 3):
  ndcg@k_unl0   NDCG with unlabeled pairs graded 0. Gain 2^g - 1, discount log2(pos + 1). The ideal DCG uses the user's
                own gold labels, so only users with at least one grade >= 1 label count.
  ndcg@k_lab    "condensed list": unlabeled pairs are dropped, the labeled ones keep their order, then the top k.
  p@k_unl0      share of the top k with grade >= 2 (unlabeled = not relevant), denominator k.
  p@k_lab       same over the condensed list, denominator = number of labeled items taken (<= k).
  judged@k      share of top-k pairs that carry a gold label (how much to trust the two variants above).
  coverage@k    share of users (in matches, gold, or --universe) whose list has >= k distinct jobs.
  div_arch@k    mean distinct dominant archetypes (job_archetypes.arch_ids[0]) in the top k; null if C6 not built.
  div_company@k mean distinct companies in the top k.
  diversity@k   div_arch@k if job_archetypes exists, else div_company@k.

CLI:  uv run python -m ml.slices.evaluate.metrics --matches features/dev/matches_bm25_2026-12-07.parquet [--k 3]
"""
import argparse
import os

import polars as pl

from ml.core import contracts as C
from ml.slices.evaluate.gold import load_labels
from ml.slices.evaluate.personas import load_personas

REL = 2  # grade >= REL is relevant


def read_matches(path_or_df) -> pl.DataFrame:
    df = pl.read_parquet(path_or_df) if isinstance(path_or_df, str) else path_or_df
    keep = [c for c in df.columns if c not in C.SCHEMAS["matches"]]  # keep extras such as latency_ms
    base = C.validate(df, "matches")
    return pl.concat([base, df.select(keep)], how="horizontal") if keep else base


def job_info(uids: pl.Series, day=C.DAY, jobs_paths=None, archetypes_df: pl.DataFrame | None = None) -> pl.DataFrame:
    """uid -> company, arch (dominant archetype, null if C6 not built). Looks in the dev sample, then the full corpus."""
    want = pl.DataFrame({"uid": uids.unique().cast(pl.String)})
    paths = jobs_paths or [C.DEV_CORPUS, C.CORPUS]
    found = []
    left = want
    for p in paths:
        if left.height == 0 or not os.path.exists(p):
            continue
        hit = (pl.scan_parquet(p).select("uid", "company").filter(pl.col("uid").is_in(left["uid"].implode()))
               .unique("uid").collect())
        found.append(hit)
        left = left.join(hit, on="uid", how="anti")
    comp = pl.concat(found) if found else pl.DataFrame(schema={"uid": pl.String, "company": pl.String})
    out = want.join(comp, on="uid", how="left")
    if archetypes_df is None:
        for dev in (False, True):
            p = C.path("job_archetypes", day, dev)
            if os.path.exists(p):
                archetypes_df = pl.read_parquet(p, columns=["uid", "arch_ids"])
                break
    if archetypes_df is not None:
        arch = archetypes_df.select("uid", pl.col("arch_ids").list.first().cast(pl.Int64).alias("arch"))
        out = out.join(arch, on="uid", how="left")
    else:
        out = out.with_columns(pl.lit(None, pl.Int64).alias("arch"))
    return out


def _ideal(labels: pl.DataFrame, k: int) -> pl.DataFrame:
    top = (labels.sort("user_id", "grade", descending=[False, True]).group_by("user_id", maintain_order=True).head(k)
           .with_columns(pos=pl.int_range(1, pl.len() + 1).over("user_id")))
    return top.group_by("user_id").agg(idcg=((2.0 ** pl.col("grade") - 1) / (pl.col("pos") + 1).log(2)).sum())


def _dcg(lists: pl.DataFrame, k: int) -> pl.DataFrame:
    """lists: user_id, date, rank, grade(nullable). Returns per-list dcg, p, n, judged over the top k after ordering."""
    top = (lists.sort("user_id", "date", "rank").group_by("user_id", "date", maintain_order=True).head(k)
           .with_columns(pos=pl.int_range(1, pl.len() + 1).over("user_id", "date")))
    g = pl.col("grade").fill_null(0)
    return top.group_by("user_id", "date").agg(
        dcg=((2.0 ** g - 1) / (pl.col("pos") + 1).log(2)).sum(),
        rel=(g >= REL).sum(), n=pl.len(), judged=pl.col("grade").is_not_null().sum())


def per_list(matches: pl.DataFrame, labels: pl.DataFrame, info: pl.DataFrame, k: int = 3) -> pl.DataFrame:
    m = matches.select("user_id", "date", "rank", "uid").unique(["user_id", "date", "uid"], keep="first")
    lab = labels.select("user_id", "uid", pl.col("grade").cast(pl.Int32))
    joined = m.join(lab, on=["user_id", "uid"], how="left")
    ideal = _ideal(lab, k)
    labeled_users = lab["user_id"].unique()

    unl = _dcg(joined, k).join(ideal, on="user_id", how="left").select(
        "user_id", "date",
        pl.when(pl.col("idcg") > 0).then(pl.col("dcg") / pl.col("idcg")).alias(f"ndcg@{k}_unl0"),
        pl.when(pl.col("user_id").is_in(labeled_users.implode())).then(pl.col("rel") / k).alias(f"p@{k}_unl0"),
        pl.when(pl.col("user_id").is_in(labeled_users.implode())).then(pl.col("judged") / pl.col("n")).alias(f"judged@{k}"),
        (pl.col("n") >= k).cast(pl.Float64).alias(f"coverage@{k}"))
    lab_only = _dcg(joined.filter(pl.col("grade").is_not_null()), k).join(ideal, on="user_id", how="left").select(
        "user_id", "date",
        pl.when(pl.col("idcg") > 0).then(pl.col("dcg") / pl.col("idcg")).alias(f"ndcg@{k}_lab"),
        (pl.col("rel") / pl.col("n")).alias(f"p@{k}_lab"))
    top = (m.sort("user_id", "date", "rank").group_by("user_id", "date", maintain_order=True).head(k)
           .join(info, on="uid", how="left"))
    div = top.group_by("user_id", "date").agg(
        pl.when(pl.col("arch").is_not_null().any()).then(pl.col("arch").drop_nulls().n_unique()).alias(f"div_arch@{k}"),
        pl.col("company").fill_null(pl.col("uid")).str.to_lowercase().n_unique().cast(pl.Float64).alias(f"div_company@{k}"))
    return unl.join(lab_only, on=["user_id", "date"], how="left").join(div, on=["user_id", "date"], how="left")


def evaluate(matches: pl.DataFrame, labels: pl.DataFrame, personas: pl.DataFrame | None = None,
             info: pl.DataFrame | None = None, k: int = 3, universe: pl.Series | None = None) -> pl.DataFrame:
    """Per-persona metric table (one row per persona + ALL)."""
    if info is None:
        info = job_info(matches["uid"])
    pl_ = per_list(matches, labels, info, k)
    per_user = pl_.drop("date").group_by("user_id").mean()
    users = pl.concat([matches.select("user_id"), labels.select("user_id")] +
                      ([pl.DataFrame({"user_id": universe.cast(pl.String)})] if universe is not None else [])).unique()
    per_user = users.join(per_user, on="user_id", how="left").with_columns(pl.col(f"coverage@{k}").fill_null(0.0))
    per_user = per_user.with_columns(pl.col("user_id").is_in(labels["user_id"].unique().implode()).alias("labeled"))
    if personas is not None and personas.height:
        per_user = per_user.join(personas.select("user_id", "persona"), on="user_id", how="left")
    else:
        per_user = per_user.with_columns(pl.lit(None, pl.String).alias("persona"))
    per_user = per_user.with_columns(pl.col("persona").fill_null("unknown"))
    has_arch = info["arch"].drop_nulls().len() > 0
    metric_cols = [f"ndcg@{k}_unl0", f"ndcg@{k}_lab", f"p@{k}_unl0", f"p@{k}_lab", f"judged@{k}", f"coverage@{k}",
                   f"div_arch@{k}", f"div_company@{k}"]
    aggs = [pl.len().alias("n_users"), pl.col("labeled").sum().alias("n_labeled")] + [pl.col(c).mean() for c in metric_cols]
    out = pl.concat([per_user.group_by("persona").agg(aggs).sort("persona"),
                     per_user.select(pl.lit("ALL").alias("persona"), *aggs)], how="vertical_relaxed")
    return out.with_columns(pl.col(f"div_arch@{k}" if has_arch else f"div_company@{k}").alias(f"diversity@{k}"))


def recall_at(ranked: pl.DataFrame, labels: pl.DataFrame, ks=(10, 50, 200), min_grade: int = 1) -> pl.DataFrame:
    """Recall@k per user against gold uids with grade >= min_grade (runners-up included when graded >= 1).

    ranked: user_id, rank, uid (one ranked list per user; duplicates keep their best rank).
    Returns user_id, n_relevant, recall@k for each k. Users with no relevant label are dropped."""
    rel = labels.filter(pl.col("grade") >= min_grade).select("user_id", "uid").unique()
    n_rel = rel.group_by("user_id").agg(n_relevant=pl.len())
    r = (ranked.select("user_id", pl.col("rank").cast(pl.Int64), pl.col("uid").cast(pl.String))
         .group_by("user_id", "uid").agg(pl.col("rank").min())
         .sort("user_id", "rank").with_columns(pos=pl.int_range(1, pl.len() + 1).over("user_id")))
    hits = r.join(rel, on=["user_id", "uid"], how="inner")
    agg = hits.group_by("user_id").agg([(pl.col("pos") <= k).sum().alias(f"hits@{k}") for k in ks])
    out = n_rel.join(agg, on="user_id", how="left").with_columns(pl.col(f"hits@{k}").fill_null(0) for k in ks)
    return out.select("user_id", "n_relevant",
                      *[(pl.col(f"hits@{k}") / pl.col("n_relevant")).alias(f"recall@{k}") for k in ks])


def fmt(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col(pl.Float64, pl.Float32).round(3))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", required=True, help="matches parquet (contract schema)")
    ap.add_argument("--golden", default="eval/golden")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--no-synthetic", action="store_true", help="do not read synthetic users for persona lookup")
    ap.add_argument("--out", default=None, help="optional .json/.parquet/.csv for the per-persona table")
    a = ap.parse_args(argv)
    m = read_matches(a.matches)
    res = evaluate(m, load_labels(a.golden), load_personas(synthetic=not a.no_synthetic), k=a.k)
    with pl.Config(tbl_rows=100, tbl_cols=30, tbl_width_chars=250):
        print(fmt(res))
    if a.out:
        {".json": res.write_json, ".csv": res.write_csv}.get(os.path.splitext(a.out)[1], res.write_parquet)(a.out)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
