"""Add newly fetched jobs to the corpus without re-running anything on the 2.2M existing rows.

  uv run python code/append_corpus.py [--tech-only] <tag> raw/feeds_unstop_2026-12-07.jsonl.gz raw/ats_jobs_2026-12-07_india.jsonl.gz ...

1. delta   normalise the raw rows (combine_jobs.normalize), drop rows already in the corpus (same uid, or same
           company + title + location) -> corpus/delta/jobs_delta_<tag>.parquet; its technical jobs (the same
           selection the embeddings use) -> jobs_delta_<tag>_tech.parquet
2. stages  location, level, skills, structure, archetypes run on the technical delta only, writing to
           features/delta_<tag>/ (contracts.ML_CORPUS / ML_FEATURES_DIR)
3. merge   each feature table = old rows (minus the delta uids) + delta rows; delta embeddings (GPU) are appended to
           job_emb.npy and job_emb_index; the delta rows are appended to the END of the corpus parquet and jsonl.gz,
           so every existing corpus row keeps its position. The web job-cards cache is removed (rebuilt on start);
           the BM25 index sees the new row count and rebuilds when the matcher loads.
Old feature tables are copied to cache/before_delta_<tag>/ first. Non-technical delta rows are in the corpus but get
no features (the matcher's left joins leave them unscored), per the tech-only rule.
"""
import gzip, json, os, shutil, subprocess, sys, time
import polars as pl

sys.path[:0] = ["code", "."]
from combine_jobs import normalize, norm, opener  # noqa: E402

DAY = "2026-12-07"
CORPUS = f"corpus/jobs_corpus_{DAY}.parquet"
CORPUS_JSONL = f"corpus/jobs_corpus_{DAY}.jsonl.gz"
TABLES = ["job_location", "job_level", "job_skills", "job_structure", "job_archetypes"]
STAGES = [["ml.slices.ingest_jobs.location.run"], ["ml.slices.ingest_jobs.level.run", "--no-eval", "--workers", "4"],
          ["ml.slices.ingest_jobs.skills.run", "--workers", "6"], ["ml.slices.ingest_jobs.structure.run", "--workers", "8"],
          ["ml.slices.archetypes.run"]]
KEY = lambda c: pl.col(c).fill_null("").str.to_lowercase().str.replace_all(r"[\W_]+", "")


def delta(tag, files, tech_only=False, chunk=50_000):
    """Streams the raw files in chunks (a 3.5 GB EURES dump never sits in memory). tech_only: rows the technical-job
    selection rejects are dropped here and never reach the corpus."""
    from ml.slices.embed_jobs.select import select
    old = pl.scan_parquet(CORPUS).select("uid", k=pl.concat_str([KEY("company"), KEY("title"), KEY("location")],
                                                                    separator="|")).collect()
    seen_uid, seen_key = set(old["uid"].to_list()), set(old["k"].to_list())
    del old
    schema = pl.read_parquet_schema(CORPUS)
    tmp = f"corpus/delta/tmp_{tag}"
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    rows, parts, techs, dup, seen_n, t0 = [], [], [], 0, 0, time.time()

    def flush():
        if not rows:
            return
        k = len(parts)
        df = pl.DataFrame(rows, schema={c: (pl.Boolean if c == "restricted" else pl.String) for c in schema},
                          strict=False).cast(dict(schema), strict=False)
        fp = f"{tmp}/part_{k:04d}.parquet"
        df.write_parquet(fp)
        t = select(fp)["uid"]
        techs.append(t)
        if tech_only:
            df.filter(pl.col("uid").is_in(t.implode())).write_parquet(fp)
        parts.append(fp)
        rows.clear()
        print(f"  {seen_n:,} read, {sum(len(x) for x in techs):,} technical so far, {time.time() - t0:.0f}s", flush=True)

    for fn in files:
        for line in opener(fn):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            seen_n += 1
            n = normalize(r)
            key = "|".join(norm(n[c]) for c in ("company", "title", "location"))
            if n["uid"] in seen_uid or (norm(n["title"]) and key in seen_key):
                dup += 1
                continue
            seen_uid.add(n["uid"]); seen_key.add(key)
            n["extra"] = json.dumps(n["extra"], ensure_ascii=False, default=str) if n["extra"] else None
            for c, v in n.items():
                if c in ("restricted", "extra") or v is None:
                    continue
                n[c] = (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else
                        str(v).lower() if isinstance(v, bool) else str(v))
            rows.append(n)
            if len(rows) >= chunk:
                flush()
    flush()
    out = f"corpus/delta/jobs_delta_{tag}.parquet"
    pl.concat([pl.scan_parquet(x) for x in parts]).sink_parquet(out, compression="zstd")
    tech = pl.concat(techs) if techs else pl.Series([], dtype=pl.String)
    pl.scan_parquet(out).filter(pl.col("uid").is_in(tech.implode())).sink_parquet(out.replace(".parquet", "_tech.parquet"))
    shutil.rmtree(tmp, ignore_errors=True)
    n_new = pl.scan_parquet(out).select(pl.len()).collect().item()
    print(f"delta {tag}: read {seen_n:,}, {dup:,} already in the corpus, {len(tech):,} technical; appending {n_new:,}"
          f"{' (tech only)' if tech_only else ''}")
    print(pl.scan_parquet(out).group_by("source").len().collect().sort("len", descending=True))


def stages(tag):
    env = {**os.environ, "ML_CORPUS": f"corpus/delta/jobs_delta_{tag}_tech.parquet", "ML_FEATURES_DIR": f"features/delta_{tag}",
           "PYTHONUTF8": "1"}
    os.makedirs(env["ML_FEATURES_DIR"], exist_ok=True)
    shutil.copy(f"features/skills_dict_{DAY}.parquet", f"{env['ML_FEATURES_DIR']}/skills_dict_{DAY}.parquet")
    for st in STAGES:
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", *st], env=env, capture_output=True, text=True, encoding="utf-8")
        print(f"  {st[0]}: exit {r.returncode} in {time.time() - t0:.0f}s", flush=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-4000:]); sys.exit(1)


def embed(tag):
    import numpy as np, torch
    from sentence_transformers import SentenceTransformer
    from ml.slices.embed_jobs.run import MODELS
    from ml.slices.embed_jobs.select import select
    if not torch.cuda.is_available():
        sys.exit("CUDA not available: refusing to embed on CPU")
    npy, meta_p, idx_p = f"features/job_emb_{DAY}.npy", f"features/job_emb_{DAY}_meta.json", f"features/job_emb_index_{DAY}.parquet"
    meta, idx = json.load(open(meta_p)), pl.read_parquet(idx_p)
    cfg = next(v for k, v in MODELS.items() if v["path"] == meta["model"])
    df = select(f"corpus/delta/jobs_delta_{tag}_tech.parquet").filter(~pl.col("uid").is_in(idx["uid"].implode())).sort("uid")
    texts = (cfg["dp"] + df["title"].fill_null("") + " | " + df["company"].fill_null("") + "\n"
             + df["description"].fill_null("").str.slice(0, 8000)).to_list()
    m = SentenceTransformer(cfg["path"], device="cuda"); m.half(); m.max_seq_length = meta["max_len"]
    E = m.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float16)
    old = np.load(npy)
    assert old.shape[0] == idx.height
    np.save(npy, np.concatenate([old, E]))
    add = df.select("uid", "bucket", "restricted").with_row_index("row", offset=idx.height).with_columns(pl.col("row").cast(pl.Int32))
    pl.concat([idx, add.select(idx.columns).cast(idx.schema)]).write_parquet(idx_p, compression="zstd")
    meta.update(n=int(old.shape[0] + len(E)), bytes=os.path.getsize(npy))
    json.dump(meta, open(meta_p, "w"), indent=1)
    print(f"  embeddings: +{len(E):,} rows -> {meta['n']:,}")


def merge(tag):
    bk = f"cache/before_delta_{tag}"
    os.makedirs(bk, exist_ok=True)
    for t in TABLES:
        full, d = f"features/{t}_{DAY}.parquet", f"features/delta_{tag}/{t}_{DAY}.parquet"
        shutil.copy(full, bk)
        new = pl.read_parquet(d)
        old = pl.read_parquet(full)
        out = pl.concat([old.filter(~pl.col("uid").is_in(new["uid"].unique().implode())),
                         new.select([c for c in old.columns if c in new.columns])], how="diagonal_relaxed")
        out = out.cast({c: old.schema[c] for c in old.columns}, strict=False)
        out.write_parquet(full, compression="zstd")
        print(f"  {t}: {old.height:,} -> {out.height:,}")
    for f in (f"features/job_emb_{DAY}.npy", f"features/job_emb_{DAY}_meta.json", f"features/job_emb_index_{DAY}.parquet"):
        shutil.copy(f, bk)
    embed(tag)
    # corpus: append at the end (existing row positions == BM25 doc ids / card rows stay valid)
    dp = f"corpus/delta/jobs_delta_{tag}.parquet"
    n_old = pl.scan_parquet(CORPUS).select(pl.len()).collect().item()
    tmp = CORPUS + ".tmp"      # polars, not duckdb: duckdb re-encodes the binary `extra` JSON as an escaped string
    schema = pl.read_parquet_schema(CORPUS)
    pl.concat([pl.scan_parquet(CORPUS), pl.scan_parquet(dp).select(list(schema)).cast(dict(schema))]).sink_parquet(
        tmp, compression="zstd", row_group_size=100_000)
    head = pl.scan_parquet(tmp).select("uid").slice(0, n_old).collect()["uid"]
    assert head.equals(pl.scan_parquet(CORPUS).select("uid").collect()["uid"]), "row order changed"
    os.replace(tmp, CORPUS)
    with gzip.open(CORPUS_JSONL, "at", encoding="utf-8") as f:
        for r in pl.read_parquet(dp).iter_rows(named=True):
            r["extra"] = json.loads(r["extra"]) if r["extra"] else None
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    n_new = pl.scan_parquet(CORPUS).select(pl.len()).collect().item()
    for p in (f"cache/web/job_cards_{DAY}.parquet",):
        if os.path.exists(p):
            os.remove(p)
    log = "corpus/delta/appended.jsonl"
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"tag": tag, "rows_before": n_old, "rows_after": n_new, "at": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    print(f"corpus: {n_old:,} -> {n_new:,} rows")


if __name__ == "__main__":
    args = sys.argv[1:]
    tech_only = "--tech-only" in args
    args = [x for x in args if x != "--tech-only"]
    tag, files = args[0], args[1:]
    t0 = time.time()
    delta(tag, files, tech_only)
    stages(tag)
    merge(tag)
    print(f"done in {time.time() - t0:.0f}s")
