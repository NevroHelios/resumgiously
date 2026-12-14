"""Gold labels: eval/golden/*.json -> one labels table (user_id, uid, grade 0-3, band).

A golden file holds lists of judged jobs. Every list-valued key whose items are dicts with `uid` and `grade` is read.
Band (ML_COMPONENTS "Evaluation harness"): 1 hand-picked best fits, 2 random from filtered candidates,
3 passed hard gates but scored low, 4 random from the whole corpus. An item's own `band` field wins; otherwise the
list key decides (top10 / runners_up are band 1, `band2`..`band4` or `bandN_*` keys map by number).
User id: the file's `user_id` field if present, else USER_IDS[user], else "real:<first token of user>".
A file may also be a top-level list of judged items (pooled judgments, e.g. `demo_pool_<day>.json`); its user is
taken from the file name's first token and its band stays null (pooled from system outputs, not a sampled band).
Pool files (`*_pool_*.json`) are skipped when a DIRECTORY is given, unless include_pool=True / GOLD_INCLUDE_POOL=1 /
`--pool`; an explicit glob or list reads whatever it matches (e.g. --golden "eval/golden/demo_*.json" = union).

CLI:  uv run python -m ml.slices.evaluate.gold [--golden eval/golden] [--out labels.parquet]
"""
import argparse
import glob
import json
import os
import re

import polars as pl

GOLDEN_DIR = "eval/golden"
USER_IDS = {"demo_dash": "real:demo"}
KEY_BAND = {"top10": 1, "runners_up": 1, "best": 1, "candidates_random": 2, "low_scored": 3, "corpus_random": 4}
SCHEMA = {"user_id": pl.String, "uid": pl.String, "grade": pl.Int8, "band": pl.Int8, "company": pl.String,
          "source_file": pl.String}


def _user_id(doc: dict, fallback: str) -> str:
    if doc.get("user_id"):
        return str(doc["user_id"])
    user = str(doc.get("user") or fallback)
    if user in USER_IDS:
        return USER_IDS[user]
    return user if user.startswith("real:") else "real:" + re.split(r"[_\s]", user)[0].lower()


def _band(key: str, item: dict):
    if item.get("band") is not None:
        return int(item["band"])
    if key in KEY_BAND:
        return KEY_BAND[key]
    m = re.match(r"band_?(\d)", key)
    return int(m.group(1)) if m else None


def parse_golden(doc, fallback_user: str = "unknown", source_file: str = "") -> pl.DataFrame:
    if isinstance(doc, list):  # pooled judgments: a bare list of items
        doc = {"user": fallback_user, "pool": doc}
    uid_user = _user_id(doc, fallback_user)
    rows = []
    for key, val in doc.items():
        if not isinstance(val, list):
            continue
        for item in val:
            if isinstance(item, dict) and "uid" in item and "grade" in item and item["grade"] is not None:
                g = int(item["grade"])
                if not 0 <= g <= 3:
                    raise ValueError(f"{source_file}: grade {g} out of 0-3 for uid {item['uid']}")
                rows.append({"user_id": uid_user, "uid": str(item["uid"]), "grade": g, "band": _band(key, item),
                             "company": item.get("company"), "source_file": source_file})
    df = pl.DataFrame(rows, schema=SCHEMA)
    # one label per (user, job): keep the highest grade if a job was judged twice
    return df.sort("grade", descending=True).unique(["user_id", "uid"], keep="first", maintain_order=True)


def _is_pool(path: str) -> bool:
    return "_pool_" in os.path.basename(path)


def load_labels(golden=GOLDEN_DIR, include_pool: bool | None = None) -> pl.DataFrame:
    """golden: a directory, a glob, or a list of json paths. include_pool only affects the directory form."""
    if include_pool is None:
        include_pool = os.environ.get("GOLD_INCLUDE_POOL", "") not in ("", "0")
    if isinstance(golden, (list, tuple)):
        files = list(golden)
    elif os.path.isdir(golden):
        files = sorted(f for f in glob.glob(os.path.join(golden, "*.json")) if include_pool or not _is_pool(f))
    else:
        files = sorted(glob.glob(golden))
    frames = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            doc = json.load(fh)
        frames.append(parse_golden(doc, fallback_user=os.path.basename(f).split("_")[0], source_file=os.path.basename(f)))
    if not frames:
        return pl.DataFrame(schema=SCHEMA)
    return (pl.concat(frames).sort("grade", descending=True)
            .unique(["user_id", "uid"], keep="first", maintain_order=True))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", default=GOLDEN_DIR)
    ap.add_argument("--out", default=None, help="optional parquet path for the labels table")
    ap.add_argument("--pool", action="store_true", help="directory form: also read *_pool_*.json (union labels)")
    a = ap.parse_args(argv)
    lab = load_labels(a.golden, include_pool=a.pool or None)
    print(lab.group_by("user_id", "band", "grade").len().sort("user_id", "band", "grade"))
    if a.out:
        lab.write_parquet(a.out)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
