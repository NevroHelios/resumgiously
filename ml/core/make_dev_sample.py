"""Build the dev sample all slices develop on: ~120k jobs with the corpus's columns.
100k random + 15k India/remote-worldwide + every golden-set and AI-safety-slice job, so evals have their targets.
Usage: uv run python -m ml.core.make_dev_sample"""
import json, polars as pl
from ml.core.contracts import CORPUS, DEV_CORPUS, DAY
import os
df = pl.scan_parquet(CORPUS)
gold = json.load(open(f"eval/golden/demo_top10_{DAY}.json", encoding="utf-8"))
keep = [r["uid"] for r in gold["top10"] + gold["runners_up"]]
safety = pl.scan_parquet(f"corpus/ai_safety_jobs_{DAY}.parquet").select("uid")
ind = pl.col("location").fill_null("").str.contains(r"(?i)india|bengaluru|bangalore|hyderabad|pune|mumbai|gurugram|noida|chennai|kolkata|worldwide|anywhere")
parts = [df.filter(pl.col("uid").is_in(keep)), df.join(safety, on="uid", how="semi"),
         df.filter(ind).collect().sample(15000, seed=1).lazy(), df.collect().sample(100000, seed=2).lazy()]
out = pl.concat([p.collect() for p in parts]).unique("uid")
os.makedirs("features/dev", exist_ok=True)
out.write_parquet(DEV_CORPUS, compression="zstd")
print(out.height, "rows ->", DEV_CORPUS, "| golden present:", out.filter(pl.col("uid").is_in(keep)).height, "/", len(keep))
