"""Coverage of job_skills on the dev corpus: % jobs with >= 1 / >= 3 distinct skills, by language.

    uv run python -m ml.slices.ingest_jobs.skills.eval.coverage

Language: the corpus `language` column; when null, Trudvsem rows are bucketed as "ru (trudvsem)" and the rest as
"null" (mostly English: Indeed, Greenhouse, Lever, ...).
"""
import polars as pl

from ml.core import contracts


def coverage(dev=True):
    jobs = pl.read_parquet(contracts.corpus_path(dev), columns=["uid", "language", "source", "description"])
    js = contracts.read("job_skills", dev=dev, lazy=False)
    per = js.group_by("uid").agg(pl.col("skill_id").n_unique().alias("n"))
    df = (jobs.join(per, on="uid", how="left").with_columns(pl.col("n").fill_null(0))
          .with_columns(pl.when(pl.col("language").is_not_null()).then(pl.col("language"))
                        .when(pl.col("source") == "trudvsem").then(pl.lit("ru (trudvsem)"))
                        .otherwise(pl.lit("null")).alias("lang")))
    agg = lambda g: g.agg(pl.len().alias("jobs"), (pl.col("n") >= 1).mean().alias("ge1"),
                          (pl.col("n") >= 3).mean().alias("ge3"), pl.col("n").median().alias("median_skills"),
                          (pl.col("description").is_null()).mean().alias("no_desc"))
    by = agg(df.group_by("lang")).sort("jobs", descending=True)
    tot = agg(df.select(pl.lit("ALL").alias("lang"), "n", "description").group_by("lang"))
    return pl.concat([tot, by])


if __name__ == "__main__":
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_formatting("MARKDOWN")
    pl.Config.set_float_precision(3)
    print(coverage())
    js = contracts.read("job_skills", dev=True, lazy=False)
    print(js.group_by("section").len().sort("len", descending=True))
    d = contracts.read("skills_dict", dev=True, lazy=False)
    print(js.join(d.select("skill_id", "source"), on="skill_id").group_by("source").len())
