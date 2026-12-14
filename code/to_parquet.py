"""Convert the corpus JSONL.gz to Parquet (zstd) with DuckDB, for fast columnar queries (Polars/DuckDB).
Usage:  python code/to_parquet.py [corpus/jobs_corpus_<date>.jsonl.gz]   -> same name, .parquet"""
import sys, time, duckdb
src = sys.argv[1] if len(sys.argv) > 1 else "corpus/jobs_corpus_2026-12-07.jsonl.gz"
dst = src.replace(".jsonl.gz", ".parquet")
COLS = dict(uid="VARCHAR", source="VARCHAR", source_type="VARCHAR", company="VARCHAR", title="VARCHAR", location="VARCHAR",
            country="VARCHAR", remote="VARCHAR", posted="VARCHAR", updated="VARCHAR", valid_through="VARCHAR", url="VARCHAR",
            apply_url="VARCHAR", description="VARCHAR", employment_type="VARCHAR", department="VARCHAR", salary_min="VARCHAR",
            salary_max="VARCHAR", salary_currency="VARCHAR", language="VARCHAR", restricted="BOOLEAN", extra="JSON")
t = time.time()
con = duckdb.connect()
con.execute("SET preserve_insertion_order=false")
con.execute(f"""COPY (SELECT * FROM read_json('{src}', format='newline_delimited', columns={COLS}, maximum_object_size=200000000))
               TO '{dst}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 100000)""")
n = con.execute(f"SELECT count(*) FROM '{dst}'").fetchone()[0]
print(dst, n, "rows", round(time.time() - t, 1), "s")
