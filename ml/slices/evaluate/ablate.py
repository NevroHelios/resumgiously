"""Ablation runner: several matches tables -> one comparison table.

  uv run python -m ml.slices.evaluate.ablate "features/dev/matches_*_2026-12-07.parquet" [more paths/globs] [--k 3]
         [--by-persona] [--out ml/slices/evaluate/results/ablation]

Variant name = file stem with the leading "matches_" and trailing "_<day>" removed (matches_bm25_2026-12-07 -> bm25).
Latency, if logged, comes from (first found):
  - a `latency_ms` column in the matches parquet (mean over rows = ms per user if logged per user);
  - a sidecar JSON next to the parquet (<stem>.timing.json or <stem>.meta.json) with `ms_per_user` or `total_s`.
"""
import argparse
import glob
import json
import os
import re

import polars as pl

from ml.slices.evaluate.gold import load_labels
from ml.slices.evaluate.metrics import evaluate, fmt, job_info, read_matches
from ml.slices.evaluate.personas import load_personas


def variant_name(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"^matches_?", "", stem)
    return re.sub(r"_\d{4}-\d{2}-\d{2}$", "", stem) or stem


def latency(path: str, df: pl.DataFrame) -> dict:
    if "latency_ms" in df.columns:
        return {"ms_per_user": float(df.group_by("user_id").agg(pl.col("latency_ms").first())["latency_ms"].mean())}
    stem = os.path.splitext(path)[0]
    for side in (stem + ".timing.json", stem + ".meta.json"):
        if os.path.exists(side):
            with open(side, encoding="utf-8") as fh:
                meta = json.load(fh)
            return {k: meta[k] for k in ("ms_per_user", "total_s") if k in meta}
    return {}


def run(paths, golden="eval/golden", k=3, by_persona=False, synthetic=True) -> pl.DataFrame:
    labels, personas = load_labels(golden), load_personas(synthetic=synthetic)
    tables = [(p, read_matches(p)) for p in paths]
    info = job_info(pl.concat([t["uid"] for _, t in tables])) if tables else None
    rows = []
    for p, m in tables:
        res = evaluate(m, labels, personas, info=info, k=k)
        if not by_persona:
            res = res.filter(pl.col("persona") == "ALL")
        lat = latency(p, m)
        rows.append(res.with_columns(pl.lit(variant_name(p)).alias("variant"),
                                     pl.lit(lat.get("ms_per_user"), pl.Float64).alias("ms_per_user"),
                                     pl.lit(lat.get("total_s"), pl.Float64).alias("total_s")))
    if not rows:
        return pl.DataFrame()
    out = pl.concat(rows, how="vertical_relaxed")
    lead = ["variant", "persona", "n_users", "n_labeled", f"ndcg@{k}_unl0", f"ndcg@{k}_lab", f"p@{k}_unl0", f"p@{k}_lab",
            f"judged@{k}", f"coverage@{k}", f"diversity@{k}", f"div_arch@{k}", f"div_company@{k}", "ms_per_user", "total_s"]
    return out.select(lead)


def to_markdown(df: pl.DataFrame) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows():
        lines.append("| " + " | ".join("" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="matches parquet paths or globs")
    ap.add_argument("--golden", default="eval/golden")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--by-persona", action="store_true")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--out", default=None, help="path prefix; writes <out>.json and <out>.md")
    a = ap.parse_args(argv)
    paths = sorted({f for p in a.paths for f in (glob.glob(p) or [p]) if os.path.exists(f)})
    if not paths:
        raise SystemExit(f"no matches tables found for {a.paths}")
    df = run(paths, a.golden, a.k, a.by_persona, not a.no_synthetic)
    with pl.Config(tbl_rows=200, tbl_cols=30, tbl_width_chars=300):
        print(fmt(df))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        df.write_json(a.out + ".json")
        with open(a.out + ".md", "w", encoding="utf-8") as fh:
            fh.write(to_markdown(df) + "\n")
        print("wrote", a.out + ".json", a.out + ".md")


if __name__ == "__main__":
    main()
