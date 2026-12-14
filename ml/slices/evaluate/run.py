"""Evaluate one day's matches: gold metrics for labeled real users, per-persona sanity on synthetic users, load test.

  uv run python -m ml.slices.evaluate.run [--dev] [--day 2026-12-07] [--what gold,persona,load]
         [--sample-users 50000] [--k 10]

Reads contract tables only: matches (required for gold/persona), candidates (optional, for recall@50/200),
user_profiles, job_level / job_location (optional; fallbacks are stated in the output), the corpus and eval/golden.
If `matches` is missing, says so and exits 0 (daily_match has not run for that day yet).
Writes ml/slices/evaluate/results/eval_<day>[_dev].{json,md}; `load` writes results/load_test[_dev].{json,md}.

gold     for each user in eval/golden: nDCG@10 and nDCG@3 (gain 2^g-1, unlabeled = 0, ideal from the user's labels),
         judged@10, recall@10 of the final picks, recall@10/50/200 of the user's candidates group (retrieval),
         relevant = grade >= 1 (top 10 and runners-up), plus recall at grade >= 2. Every gold uid with its ranks.
persona  sanity.report() over each user's top k: level-gap distribution, level-window and location-filter violations,
         never-company hits, duplicate companies, share of users with k matches; one row per persona + ALL.
load     load_test on the 1M synthetic users with the mock matcher (dev: first 100k users).
"""
import argparse
import json
import os
import sys
import time

import polars as pl

from ml.core import contracts as C
from ml.slices.evaluate import sanity
from ml.slices.evaluate.gold import load_labels
from ml.slices.evaluate.metrics import per_list, read_matches, recall_at

OUT_DIR = "ml/slices/evaluate/results"
WHAT = ("gold", "persona", "load")
REC_KS = (10, 50, 200)
# held-out users: reported, never tuned on (their golden files are not read while developing the matcher)
# Held-out users rotate: each round adds fresh applicants (never looked at while tuning); after a round is measured,
# its new users join the tune set. nl_sre_senior and pl_qa_auto stay held out for the whole project.
# Round 2 held out us_backend_go, in_data_analyst, fr_devops_junior (now tune); round 3 holds out the three below.
HELD_OUT = frozenset({"hypo:nl_sre_senior", "hypo:pl_qa_auto",   # permanent
                      "hypo:ca_ios_mid", "hypo:sg_data_scientist", "hypo:gb_security_senior"})  # round 3


def gold_summary(gold: dict, held_out=HELD_OUT) -> dict:
    """Macro averages over users with a golden file, tune set and held-out set separately. A user with labels but no
    picks counts as nDCG 0 (the matcher returned nothing for them)."""
    out = {}
    for name, sel in (("tune", lambda u: u not in held_out), ("held_out", lambda u: u in held_out)):
        us = sorted(u for u in gold if sel(u))
        row = {"users": len(us)}
        for k in ("ndcg@10", "ndcg@3", "judged@10"):
            vals = [gold[u].get(k) or 0.0 for u in us]
            row[k] = round(sum(vals) / len(vals), 4) if vals else None
        row["per_user_ndcg@10"] = {u: gold[u].get("ndcg@10") for u in us}
        out[name] = row
    return out


def latest_lists(matches: pl.DataFrame) -> pl.DataFrame:
    last = matches.group_by("user_id").agg(pl.col("date").max())
    return matches.join(last, on=["user_id", "date"], how="semi")


def user_group(cands: pl.LazyFrame, user_id: str, picked: list[str]) -> str | None:
    """The candidates group of a user: the key daily_match gives users without archetypes ("u:<user_id>|..."),
    else the group whose candidate list contains most of the user's picks."""
    exact = (cands.select("group_key").unique().filter(pl.col("group_key").str.starts_with(f"u:{user_id}|"))
             .collect()["group_key"])
    if exact.len() == 1:
        return exact[0]
    if not picked:
        return None
    ov = (cands.filter(pl.col("uid").is_in(picked)).group_by("group_key").len().sort("len", descending=True)
          .head(1).collect())
    return ov["group_key"][0] if ov.height else None


def gold_section(matches: pl.DataFrame, cands: pl.LazyFrame | None, labels: pl.DataFrame) -> dict:
    out = {}
    m = latest_lists(matches)
    info = pl.DataFrame({"uid": m["uid"].unique()}).with_columns(company=pl.lit(None, pl.String),
                                                                 arch=pl.lit(None, pl.Int64))
    for user_id in sorted(labels["user_id"].unique()):
        lab = labels.filter(pl.col("user_id") == user_id)
        mu = m.filter(pl.col("user_id") == user_id).sort("rank")
        r = {"n_labels": lab.height, "n_relevant_g1": int((lab["grade"] >= 1).sum()),
             "n_relevant_g2": int((lab["grade"] >= 2).sum()), "in_matches": mu.height > 0, "n_picks": mu.height}
        if mu.height:
            r["date"] = mu["date"][0]
            for k in (10, 3):
                pk = per_list(mu, lab, info.filter(pl.col("uid").is_in(mu["uid"].implode())), k=k).row(0, named=True)
                r[f"ndcg@{k}"] = pk[f"ndcg@{k}_unl0"]
                r[f"judged@{k}"] = pk[f"judged@{k}"]
            for g in (1, 2):
                rc = recall_at(mu, lab, ks=(10,), min_grade=g)
                r[f"picks_recall@10_g{g}"] = rc["recall@10"][0] if rc.height else None
        cand_rank = {}
        if cands is not None:
            gk = user_group(cands, user_id, mu["uid"].to_list())
            r["candidates_group"] = gk
            if gk is not None:
                cu = (cands.filter(pl.col("group_key") == gk).select(pl.lit(user_id).alias("user_id"), "rank", "uid")
                      .collect())
                r["candidates_n"] = cu.height
                for g in (1, 2):
                    rc = recall_at(cu, lab, ks=REC_KS, min_grade=g)
                    for k in REC_KS:
                        r[f"cand_recall@{k}_g{g}"] = rc[f"recall@{k}"][0] if rc.height else None
                ranked = cu.sort("rank").unique("uid", keep="first", maintain_order=True)
                cand_rank = dict(zip(ranked["uid"], range(1, ranked.height + 1)))
        pick_rank = dict(zip(mu["uid"], mu["rank"].cast(pl.Int64)))
        r["gold"] = [{"uid": u, "grade": int(g), "company": c, "pick_rank": pick_rank.get(u),
                      "candidate_pos": cand_rank.get(u)}
                     for u, g, c in lab.sort("grade", descending=True).select("uid", "grade", "company").iter_rows()]
        out[user_id] = r
    return out


def persona_section(matches: pl.DataFrame, day: str, dev: bool, k: int, sample: int, seed: int = 0) -> dict:
    m = latest_lists(matches)
    users = m["user_id"].unique().sort()
    if sample and users.len() > sample:
        users = users.sample(sample, seed=seed).sort()
        m = m.filter(pl.col("user_id").is_in(users.implode()))
    uf = sanity.user_facts(users, day, dev)
    if uf is None:
        return {"skipped": "user_profiles table missing: no user facts for the sanity checks"}
    jobs, prov = sanity.job_facts(m["uid"], day, dev)
    rep = sanity.report(m, uf, jobs, k=k)
    return {"k": k, "users_in_matches": int(matches["user_id"].n_unique()), "users_evaluated": int(users.len()),
            "users_without_profile": int(users.len() - uf.height), "provenance": prov, "table": rep.to_dicts()}


def _md_table(rows: list[dict], digits=3) -> list[str]:
    if not rows:
        return ["(empty)"]
    cols = list(rows[0])
    f = lambda v: "" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v).replace("|", r"\|"))
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
        ["| " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows]


def to_markdown(rep: dict) -> str:
    L = [f"# Evaluate: matches {rep['day']}{' (dev)' if rep['dev'] else ''}", "",
         f"Run {rep['run_at']}. matches: `{rep['matches_path']}`. candidates: `{rep.get('candidates_path')}`.", ""]
    if "gold" in rep:
        if "gold_summary" in rep:
            L += ["## Gold macro (tune vs held-out)", ""]
            L += _md_table([{"set": k, **{c: v for c, v in r.items() if c != "per_user_ndcg@10"}}
                            for k, r in rep["gold_summary"].items()])
            L += [""] + _md_table([{"user": u, "set": k, "ndcg@10": v} for k, r in rep["gold_summary"].items()
                                   for u, v in r["per_user_ndcg@10"].items()]) + [""]
        L += ["## Gold (labeled users)", "", "Relevant = grade >= 1 (top 10 and runners-up) unless marked g2 (grade >= 2). "
              "nDCG counts unlabeled picks as 0. picks_* = final matches; cand_* = the user's candidates group "
              "(retrieval, before per-user filters).", ""]
        for uid, r in rep["gold"].items():
            L.append(f"### {uid}")
            L += _md_table([{k: v for k, v in r.items() if k != "gold"}])
            if uid in HELD_OUT:          # keep held-out labels out of the readable report (they stay in the json)
                L += ["", "Gold jobs: held-out user, not listed.", ""]
                continue
            L += ["", "Gold jobs:", ""] + _md_table(r["gold"]) + [""]
    if "persona" in rep:
        p = rep["persona"]
        L += ["## Persona sanity (top %s)" % p.get("k", ""), ""]
        if "skipped" in p:
            L += [p["skipped"], ""]
        else:
            L += [f"Users evaluated: {p['users_evaluated']:,} of {p['users_in_matches']:,} in matches "
                  f"({p['users_without_profile']:,} without a profile). Job level: {p['provenance']['level']}. "
                  f"Location: {p['provenance']['location']}. Jobs found in corpus: "
                  f"{p['provenance']['jobs_found_in_corpus']:,}/{p['provenance']['jobs']:,}.", ""]
            L += _md_table(p["table"]) + [""]
    if "load" in rep:
        L += ["## Load test", "", rep["load"], ""]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--day", default=C.DAY)
    ap.add_argument("--what", default="gold,persona", help="comma list of gold, persona, load (load takes minutes)")
    ap.add_argument("--golden", default="eval/golden")
    ap.add_argument("--k", type=int, default=10, help="top k for the persona sanity report")
    ap.add_argument("--sample-users", type=int, default=50_000, help="users sampled for the sanity report (0 = all)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="read daily_match's --dry-run outputs "
                    "(features[/dev]/_daily_match/dry_run/) instead of the contract tables; report tagged _dryrun")
    a = ap.parse_args(argv)
    what = [w.strip() for w in a.what.split(",") if w.strip()]
    bad = [w for w in what if w not in WHAT]
    if bad:
        ap.error(f"unknown --what {bad}; choose from {list(WHAT)}")

    mpath, cpath = C.path("matches", a.day, a.dev), C.path("candidates", a.day, a.dev)
    if a.dry_run:
        dd = os.path.join("features", "dev" if a.dev else "", "_daily_match", "dry_run")
        mpath, cpath = (os.path.join(dd, f"{t}_{a.day}.parquet") for t in ("matches", "candidates"))
    rep = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "day": a.day, "dev": a.dev, "matches_path": mpath,
           "candidates_path": cpath if os.path.exists(cpath) else None}
    if {"gold", "persona"} & set(what):
        if not os.path.exists(mpath):
            print(f"matches table not found: {mpath}\n  daily_match has not written matches for {a.day}"
                  f"{' (dev)' if a.dev else ''} yet; nothing to evaluate for gold/persona.", flush=True)
            what = [w for w in what if w == "load"]
            if not what:
                return 0
        else:
            matches = read_matches(mpath)
            print(f"matches: {matches.height:,} rows, {matches['user_id'].n_unique():,} users ({mpath})")
            if not os.path.exists(cpath):
                print(f"candidates table not found ({cpath}): recall@50/200 skipped")
    if "gold" in what:
        cands = pl.scan_parquet(cpath) if os.path.exists(cpath) else None
        rep["gold"] = gold_section(matches, cands, load_labels(a.golden))
        rep["gold_summary"] = gold_summary(rep["gold"])
    if "persona" in what:
        rep["persona"] = persona_section(matches, a.day, a.dev, a.k, a.sample_users)
    if "load" in what:
        from ml.slices.evaluate import load_test
        args = ["--out-dir", a.out_dir] + (["--limit-users", "100000", "--tag", "dev"] if a.dev else [])
        load_test.main(args)
        rep["load"] = f"see {a.out_dir}/load_test{'_dev' if a.dev else ''}.md"
    if any(w in rep for w in WHAT):
        os.makedirs(a.out_dir, exist_ok=True)
        stem = os.path.join(a.out_dir, f"eval_{a.day}{'_dev' if a.dev else ''}{'_dryrun' if a.dry_run else ''}")
        with open(stem + ".json", "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, default=str)
        md = to_markdown(rep)
        with open(stem + ".md", "w", encoding="utf-8") as fh:
            fh.write(md)
        print(md)
        print("wrote", stem + ".json", stem + ".md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
