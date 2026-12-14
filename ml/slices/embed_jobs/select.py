"""Pick the technical jobs to embed. bucket 'it' = ISCO code (EURES) or IT title keywords; 'tech_sw' = generic engineer/technical
title whose description reads like software work (>= 3 distinct software terms). Everything else is skipped (resumes are technical)."""
import json, sys, polars as pl
sys.path.insert(0, "code")
from tech_share import IT_RE, TECH_RE, isco_bucket, CACHE

SW_TERMS = [r"\bpython\b", r"\bjava\b", r"\bsql\b", r"\bkubernetes\b", r"\bdocker\b", r"\baws\b", r"\bazure\b", r"\bgcp\b", r"\bapis?\b",
            r"\breact\b", r"typescript", r"javascript", r"\bc\+\+", r"\bgo(lang)?\b", r"\brust\b", r"\bllms?\b", r"machine learning",
            r"pytorch", r"tensorflow", r"\bgit\b", r"ci/cd", r"microservices", r"\blinux\b", r"backend", r"frontend", r"software", r"\bai\b", r"\bml\b", r"benchmarks?", r"\bevals?\b", r"training data", r"data pipelines?", r"\bcloud\b"]

def select(corpus_path):
    isco = json.load(open(CACHE, encoding="utf-8"))
    m = pl.DataFrame({"occ": list(isco), "code": [isco_bucket(v[0]) for v in isco.values()]})
    lf = pl.scan_parquet(corpus_path).select(
        "uid", "title", "company", "description", "restricted",
        occ=pl.col("extra").cast(pl.String).str.extract(r"(http://data\.europa\.eu/esco/occupation/[0-9a-f-]+)", 1),
        isco=pl.col("extra").cast(pl.String).str.extract(r"esco/isco/C(\d+)", 1))   # EURES 12-08 rows carry ISCO codes
    isco = pl.col("isco").fill_null("")
    isco_code = (pl.when(pl.col("isco").is_null()).then(None)
                 .when(isco.str.starts_with("25") | isco.str.starts_with("35") | isco.str.starts_with("2120")).then(pl.lit("it"))
                 .when(pl.any_horizontal([isco.str.starts_with(x) for x in ("214", "215", "211", "213", "31")])).then(pl.lit("technical"))
                 .otherwise(pl.lit("non_tech")))
    lf = lf.join(m.lazy(), on="occ", how="left").with_columns(code=pl.coalesce("code", isco_code))
    desc = pl.col("description").fill_null("").str.slice(0, 6000).str.to_lowercase()
    n_sw = pl.sum_horizontal([desc.str.contains(p).cast(pl.Int8) for p in SW_TERMS])
    t = pl.col("title").fill_null("")
    bucket = (pl.when(pl.col("code") == "it").then(pl.lit("it"))
              .when(pl.col("code").is_null() & t.str.contains(IT_RE)).then(pl.lit("it"))
              .when(((pl.col("code") == "technical") | t.str.contains(TECH_RE) | t.str.contains(r"(?i)\b(analyst|scientist|research|architect|product manager|founding|intern)")) & (n_sw >= 3)).then(pl.lit("tech_sw"))
              .when(pl.col("code").is_null() & (n_sw >= 6)).then(pl.lit("tech_sw"))
              .otherwise(None))
    return lf.with_columns(bucket=bucket).filter(pl.col("bucket").is_not_null()).drop("occ", "code", "isco").collect()

if __name__ == "__main__":
    df = select(sys.argv[1] if len(sys.argv) > 1 else "corpus/jobs_corpus_2026-12-07.parquet")
    print(df.group_by("bucket").len(), df.height)
    g = json.load(open("eval/golden/demo_top10_2026-12-07.json", encoding="utf-8"))
    print(type(g), list(g)[:5] if isinstance(g, dict) else g[:1])
