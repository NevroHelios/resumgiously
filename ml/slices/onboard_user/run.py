"""C7 onboarding: real resumes and synthetic load users -> user_profiles.

  uv run python -m ml.slices.onboard_user.run [--dev] [--real eval/users eval/users/hypo] [--synthetic users/synthetic_load_users_1000000.parquet]

--real       parse every *.txt in the folder (rule-based, no LLM) and write user_profiles to features/dev/ if --dev
             (else features/). Default folder: eval/users.
--synthetic  convert the load users (vectorised) and write user_profiles to the full features/ path. When both are given,
             real users go to features/dev/ (with --dev) and synthetic to features/; without --dev
             both land in the one full-path file.
With neither flag, --real eval/users eval/users/hypo is used (real:demo + the 8 hypothetical eval applicants).
"""
import argparse
import glob
import json
import os
import time

import polars as pl

from ml.core import contracts
from . import parse, profile, skills, synthetic, user_mix


def real_profiles(folder, dev: bool):
    """folder: one folder or a list of folders (e.g. eval/users eval/users/hypo); every *.txt directly inside."""
    matcher = skills.get_matcher(dev=True)  # dictionary built on the dev sample is the one available during dev
    arch = user_mix.ArchModel()            # C6 model from cache/archetypes/; empty mixes if it is missing
    rows, debug = [], {}
    folders = [folder] if isinstance(folder, str) else list(folder)
    for p in [p for f in folders for p in sorted(glob.glob(os.path.join(f, "*.txt")))]:
        r = parse.load(p)
        uid = r.header.get("user_id") or "real:" + os.path.splitext(os.path.basename(p))[0].removeprefix("real_")
        row, dbg = profile.build_profile(r, matcher, uid)
        row["arch_ids"], row["arch_w"] = arch.mix(row["skill_ids"], row["skill_w"], row["target_text"],
                                                  anchor_text=dbg["anchor_text"])
        dbg["arch_entropy"] = round(user_mix.entropy(row["arch_w"]), 3)
        rows.append(row)
        debug[uid] = dbg
    df = pl.DataFrame(rows, schema=contracts.SCHEMAS["user_profiles"])
    return df, debug, matcher.source


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--real", nargs="+", help="one or more folders of resume .txt files")
    ap.add_argument("--synthetic")
    a = ap.parse_args(argv)
    if not a.real and not a.synthetic:
        a.real = ["eval/users", "eval/users/hypo"]
    outputs = {}

    if a.real:
        t0 = time.time()
        df, debug, src = real_profiles(a.real, a.dev)
        outputs.setdefault(a.dev, []).append(df)
        print(f"real users: {df.height} parsed in {time.time() - t0:.2f}s  (skill matcher: {src})")
        for uid, d in debug.items():
            row = df.filter(pl.col("user_id") == uid).row(0, named=True)
            print(json.dumps(dict(user_id=uid, stage=row["stage"], level=row["level"], country=row["country"],
                                  engineering=row["engineering"], tau=round(d["tau"], 2), pro_months=d["pro_months"],
                                  top_skills=[(n, round(w, 3)) for n, w in d["top_skills"]],
                                  entries=[(e["org"], round(e["recency"], 3)) for e in d["entries"]],
                                  arch=list(zip(row["arch_ids"], row["arch_w"])), arch_entropy=d.get("arch_entropy"),
                                  exp_years=row["exp_years"], languages=row["languages"], remote_only=row["remote_only"],
                                  countries_ok=row["countries_ok"], open_to_relocate=row["open_to_relocate"],
                                  query_text=row["query_text"][:300]), ensure_ascii=False, indent=1))

    if a.synthetic:
        t0 = time.time()
        src = pl.read_parquet(a.synthetic)
        t1 = time.time()
        df = synthetic.convert(src)
        t2 = time.time()
        outputs.setdefault(False, []).append(df)
        print(f"synthetic users: {df.height:,}  read {t1 - t0:.2f}s  convert {t2 - t1:.2f}s")

    for dev, frames in outputs.items():  # real + synthetic share one file when both target the full path
        t0 = time.time()
        out = contracts.write(pl.concat([contracts.validate(f, "user_profiles") for f in frames]), "user_profiles", dev=dev)
        print(f"wrote {sum(f.height for f in frames):,} rows -> {out} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
