"""Persona groups (career stage x engineering) for every user id the harness may see.

Sources, highest priority first (all available ones are unioned, first source wins per user_id):
  1. user_profiles contract table (features/user_profiles_<day>.parquet, then features/dev/...)
  2. eval/users/*.txt headers ("user_id:", "stage:", optional "engineering: yes|no"; if absent, engineering is
     inferred from the "target:" line mentioning engineer/developer/ML/data -- a heuristic, override in the header)
  3. users/synthetic_load_users_*.parquet (user_id uint32 -> "syn:<n>", as in onboard_user/synthetic.py)
persona = "<stage>|eng" or "<stage>|non_eng"; users found nowhere get "unknown".
"""
import glob
import os
import re

import polars as pl

from ml.core import contracts as C

SCHEMA = {"user_id": pl.String, "stage": pl.String, "engineering": pl.Boolean}
ENG_RE = re.compile(r"engineer|developer|software|machine learning|\bml\b|\bai\b|data scien|devops|sre\b", re.I)


def persona_expr():
    return (pl.coalesce(pl.col("stage"), pl.lit("unknown")) + "|" +
            pl.when(pl.col("engineering").is_null()).then(pl.lit("unknown"))
            .when(pl.col("engineering")).then(pl.lit("eng")).otherwise(pl.lit("non_eng"))).alias("persona")


def parse_user_txt(text: str, fallback_id: str) -> dict:
    head = {}
    for line in text.splitlines():
        if not line.strip():
            break  # header ends at the first blank line
        m = re.match(r"\s*([A-Za-z_]+)\s*:\s*(.*)", line)
        if m:
            head[m.group(1).lower()] = m.group(2).strip()
    stage = head.get("stage", "").split()[0] if head.get("stage") else None
    if "engineering" in head:
        eng = head["engineering"].split()[0].lower() in ("yes", "true", "1", "eng", "engineering")
    elif "target" in head:
        eng = bool(ENG_RE.search(head["target"]))
    else:
        eng = None
    return {"user_id": head.get("user_id", fallback_id), "stage": stage, "engineering": eng}


def from_user_txt(pattern="eval/users/*.txt") -> pl.DataFrame:
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f, encoding="utf-8") as fh:
            rows.append(parse_user_txt(fh.read(), "real:" + os.path.splitext(os.path.basename(f))[0].split("_")[-1]))
    return pl.DataFrame(rows, schema=SCHEMA)


def from_user_profiles(day=C.DAY) -> pl.DataFrame | None:
    for dev in (False, True):
        p = C.path("user_profiles", day, dev)
        if os.path.exists(p):
            return pl.read_parquet(p, columns=["user_id", "stage", "engineering"]).cast(SCHEMA)
    return None


def from_synthetic(pattern="users/synthetic_load_users_*.parquet") -> pl.DataFrame | None:
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    # same id scheme as onboard_user/synthetic.py ("syn:<n>"), so lookups agree with user_profiles and matches
    return (pl.scan_parquet(files).select(("syn:" + pl.col("user_id").cast(pl.String)).alias("user_id"), "stage",
                                          "engineering")
            .collect().cast(SCHEMA))


def load_personas(day=C.DAY, synthetic=True, extra: pl.DataFrame | None = None) -> pl.DataFrame:
    frames = [f for f in (extra, from_user_profiles(day), from_user_txt(),
                          from_synthetic() if synthetic else None) if f is not None and f.height]
    if not frames:
        return pl.DataFrame(schema={**SCHEMA, "persona": pl.String})
    df = pl.concat([f.select(list(SCHEMA)).cast(SCHEMA) for f in frames]).unique("user_id", keep="first",
                                                                                     maintain_order=True)
    return df.with_columns(persona_expr())
