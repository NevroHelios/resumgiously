"""Draw a seeded random sample of job_skills hits with context, for hand-checking precision.

    uv run python -m ml.slices.ingest_jobs.skills.eval.precision_sample [--n 50] [--seed 7]

Writes eval/precision_sample.tsv (hit, skill name, context). Hand-labelled rounds are kept as
eval/precision_sample_round{1,2,3}.tsv (columns correct, note), see README.
"""
import argparse
import os

import polars as pl

from ml.core import contracts

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    js = contracts.read("job_skills", dev=True, lazy=False).sample(a.n, seed=a.seed)
    d = contracts.read("skills_dict", dev=True, lazy=False).select("skill_id", "name", "source")
    jobs = pl.read_parquet(contracts.DEV_CORPUS, columns=["uid", "title", "description", "language"])
    s = js.join(d, on="skill_id", how="left").join(jobs, on="uid", how="left")
    rows = []
    for r in s.iter_rows(named=True):
        txt = r["title"] if r["section"] == "title" else r["description"]
        p = r["char_pos"]
        ctx = txt[max(0, p - 70): p + len(r["surface"]) + 70].replace("\n", " ").replace("\t", " ")
        rows.append({"uid": r["uid"], "lang": r["language"], "skill_id": r["skill_id"], "name": r["name"],
                     "source": r["source"], "surface": r["surface"], "section": r["section"], "context": ctx})
    out = os.path.join(HERE, "precision_sample.tsv")
    pl.DataFrame(rows).write_csv(out, separator="\t")
    for i, r in enumerate(rows):
        print(f"{i:02d} [{r['source']}] {r['surface']!r} -> {r['name']} ({r['section']}, {r['lang']})\n    ...{r['context']}...")


if __name__ == "__main__":
    main()
