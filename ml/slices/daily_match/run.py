"""Nightly match: user_profiles + corpus (+ job_* tables if present) -> candidates, matches, impressions.

  uv run python -m ml.slices.daily_match.run --dev                 # dev real users (real:demo) on the 117k dev jobs
  uv run python -m ml.slices.daily_match.run --dev --users 10000   # + 10k synthetic load users
  uv run python -m ml.slices.daily_match.run [--users N]           # full corpus, full (or sampled) user table

Writes features[/dev]/{candidates,matches,impressions}_<day>.parquet via contracts.write(), a timing sidecar
matches_<day>.meta.json (read by evaluate/ablate) and, when real:demo is present, the golden-set recall check.
Impressions are logged for real users only (synthetic load users are never shown anything) unless --log-synthetic.
"""
import argparse
import json
import math
import os
import time
from datetime import datetime

import numpy as np
import polars as pl

from ml.core import contracts
from ml.slices.daily_match import impressions, profiles, ranker
from ml.slices.daily_match.config import CFG
from ml.slices.daily_match.match import Matcher

GOLDEN = "eval/golden/demo_top10_{day}.json"
GOLD_USER = "real:demo"


def golden_labels(day) -> dict[str, int]:
    """uid -> grade for every judged job in the golden file (top10 + runners_up)."""
    p = GOLDEN.format(day=day)
    if not os.path.exists(p):
        return {}
    doc = json.load(open(p, encoding="utf-8"))
    return {r["uid"]: int(r["grade"]) for k, v in doc.items() if isinstance(v, list)
            for r in v if isinstance(r, dict) and "uid" in r and r.get("grade") is not None}


def golden_check(day, gold_user_full: pl.DataFrame | None, cand: pl.DataFrame, gkey: str | None) -> dict | None:
    """Ranks of every golden job in the gold user's full ranked eligible list + nDCG@10 (gain 2^g-1, unlabeled 0,
    ideal from the labels: same definition as evaluate/run.py) + the position in the user's candidate list."""
    lab = golden_labels(day)
    if gold_user_full is None or not lab:
        return None
    rank = dict(zip(gold_user_full["uid"].to_list(), gold_user_full["rank"].to_list()))
    pkey = f"u:{GOLD_USER}|{gkey}"
    gc = cand.filter(pl.col("group_key") == (pkey if (cand["group_key"] == pkey).any() else gkey))
    grank = dict(zip(gc["uid"].to_list(), gc["rank"].to_list()))
    out = {"user": GOLD_USER, "group_key": gkey, "eligible_ranked": gold_user_full.height, "n_labels": len(lab),
           "per_uid": {u: {"grade": g, "user_rank": rank.get(u), "cand_rank": grank.get(u)} for u, g in lab.items()}}
    for k in (10, 50, 200):
        out[f"in_top{k}"] = sum(1 for u in lab if rank.get(u) is not None and rank[u] <= k)
    out["in_candidates"] = sum(1 for u in lab if u in grank)
    top = gold_user_full.sort("rank")["uid"].head(10).to_list()
    dcg = sum((2 ** lab.get(u, 0) - 1) / math.log2(i + 2) for i, u in enumerate(top))
    ideal = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(lab.values(), reverse=True)[:10]))
    out["ndcg@10"] = round(dcg / ideal, 4) if ideal else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--users", type=int, default=None, help="synthetic users to sample (dev default 0, full default all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=CFG["top_k"])
    ap.add_argument("--day", default=contracts.DAY)
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--no-impressions", action="store_true")
    ap.add_argument("--log-synthetic", action="store_true", help="also log impressions for syn:* users")
    ap.add_argument("--no-ann", action="store_true", help="BM25 only (no embeddings)")
    ap.add_argument("--no-rescore", action="store_true", help="no per-user rescoring (group lists only)")
    ap.add_argument("--progress", type=int, default=0, help="print progress every N groups")
    ap.add_argument("--dry-run", action="store_true", help="write candidates/matches/meta under "
                    "features[/dev]/_daily_match/dry_run/ instead of the contract tables; no impressions")
    ap.add_argument("--synthetic-text", action="store_true",
                    help="COST BENCHMARK ONLY: give each synthetic user the title + head of a random dev job as "
                         "query text, so the per-user BM25 + embedding path runs for every user")
    ap.add_argument("--shown-days", type=int, default=None, help="already-shown window (0 = off)")
    ap.add_argument("--explore", type=int, default=None, help="explore slots in the top k (0 = off)")
    ap.add_argument("--ranker", choices=["linear", "lgbm"], default=None, help="C11 scorer (default CFG['ranker'])")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help='override a CFG entry for ablations, e.g. --set title_compound=false --set weights.title=0.8')
    a = ap.parse_args(argv)
    CFG["top_k"] = a.top_k
    for kv in a.set:
        k, v = kv.split("=", 1)
        *path, last = k.split(".")
        d = CFG
        for p_ in path:
            d = d[p_]
        if last not in d:
            raise SystemExit(f"--set: unknown CFG key {k}")
        d[last] = json.loads(v)
    if a.shown_days is not None:
        CFG["shown_window_days"] = a.shown_days
    if a.explore is not None:
        CFG["explore_slots"] = a.explore
    if a.no_ann:
        CFG["ann"] = False
    if a.ranker:
        CFG["ranker"] = a.ranker
    if a.no_rescore:
        CFG["user_rescore"] = False
    t0 = time.perf_counter()

    users = profiles.load_users(a.dev, a.users, a.seed, a.day)
    t_users = time.perf_counter() - t0
    m = Matcher(a.dev, a.day, rebuild=a.rebuild_index)
    print(f"[daily_match] users={users.height}  jobs={m.n}  provenance={m.provenance}  archetype text: {m.arch_text.source}")

    if a.synthetic_text:
        rng = np.random.default_rng(a.seed)
        heads = m.index.heads
        syn = users["user_id"].str.starts_with("syn:") & (users["query_text"].fill_null("") == "")
        txt = [" ".join(heads[int(i)].split()[:60]) for i in rng.integers(len(heads), size=int(syn.sum()))]
        qt = users["query_text"].to_list()
        it = iter(txt)
        users = users.with_columns(pl.Series("query_text", [next(it) if f else q for f, q in zip(syn.to_list(), qt)],
                                             pl.String))
    # group key per user from a light projection; members become dicts one group at a time (1M users never sit in
    # memory as Python dicts)
    keys = [profiles.group_key(r) for r in users.select("user_id", "stage", "level", "arch_ids", "arch_w",
                                                         "target_text", "query_text").iter_rows(named=True)]
    users = users.with_columns(pl.Series("_gk", keys, pl.String))
    parts = users.partition_by("_gk", as_dict=True, include_key=False)
    parts = {k[0]: v for k, v in parts.items()}
    print(f"[daily_match] {len(parts)} groups (mean {users.height / max(len(parts), 1):.1f} users/group)")
    t_shown = time.perf_counter()
    shown = impressions.recent_shown(a.day, a.dev) if CFG["shown_window_days"] else None
    m.set_shown(shown, a.day)
    t_shown = time.perf_counter() - t_shown
    print(f"[daily_match] already shown (last {CFG['shown_window_days']} days before {a.day}): "
          f"{0 if shown is None else shown.height} (user, job) pairs for {len(m.shown)} users")
    t_enc = time.perf_counter()
    if m.ann is not None:
        light = ("user_id", "level", "arch_ids", "arch_w", "target_text", "query_text")
        enc = m.prepare_queries({gk: g.select(light).to_dicts() for gk, g in parts.items()})
    else:
        enc = m.prepare_queries({})
    t_enc = time.perf_counter() - t_enc
    print(f"[daily_match] query embeddings: {enc} ({t_enc:.1f}s)  ann: {m.ann.source if m.ann else 'off'}")

    t_match = time.perf_counter()
    cands, mframes, retr_s, rank_s = [], [], 0.0, 0.0
    gold_full, gold_key = None, None
    for gi, (gk, gdf) in enumerate(parts.items()):
        members = gdf.to_dicts()
        cand, r, fulls, (tr, tk) = m.match_group(gk, members, keep_all_for=(GOLD_USER,))
        cands.append(cand)
        if r:
            mframes.append(pl.DataFrame(r, schema=contracts.SCHEMAS["matches"]))
        retr_s += tr
        rank_s += tk
        if GOLD_USER in fulls:
            gold_full, gold_key = fulls[GOLD_USER], gk
        if a.progress and (gi + 1) % a.progress == 0:
            el = time.perf_counter() - t_match
            print(f"[daily_match] {gi + 1}/{len(parts)} groups, {el:.0f}s", flush=True)
    t_match = time.perf_counter() - t_match

    cand = pl.concat(cands) if cands else pl.DataFrame(schema=contracts.SCHEMAS["candidates"])
    matches = pl.concat(mframes) if mframes else pl.DataFrame(schema=contracts.SCHEMAS["matches"])
    if a.dry_run:      # same validation + parquet, but outside the contract paths (nobody mistakes it for a run)
        dd = os.path.join("features", "dev" if a.dev else "", "_daily_match", "dry_run")
        os.makedirs(dd, exist_ok=True)
        p_c, p_m = os.path.join(dd, f"candidates_{a.day}.parquet"), os.path.join(dd, f"matches_{a.day}.parquet")
        contracts.validate(cand, "candidates").write_parquet(p_c, compression="zstd")
        contracts.validate(matches, "matches").write_parquet(p_m, compression="zstd")
        a.no_impressions = True
    else:
        p_c = contracts.write(cand, "candidates", a.day, a.dev)
        p_m = contracts.write(matches, "matches", a.day, a.dev)
    explore = pl.DataFrame(m.explore_rows, schema={k: v for k, v in impressions.EXPLORE_SCHEMA.items()
                                                    if k != "shown_at"}) if m.explore_rows else None
    added, added_ex = 0, 0
    if not a.no_impressions:
        shown_at = datetime.now()
        keep = (lambda df: df) if a.log_synthetic else (lambda df: df.filter(~pl.col("user_id").str.starts_with("syn:")))
        shown_m = keep(matches)
        if shown_m.height:
            p_i, added = impressions.append(shown_m, a.day, a.dev, shown_at)
        if explore is not None:
            added_ex = impressions.append_explore(keep(explore), a.day, a.dev, shown_at)
    total = time.perf_counter() - t0

    n_users = users.height
    covered = matches.group_by("user_id").len().filter(pl.col("len") >= 3).height
    meta = {
        "day": a.day, "dev": a.dev, "users": n_users, "jobs": m.n, "groups": len(parts), "top_k": a.top_k,
        "coverage_at3": round(covered / max(n_users, 1), 4),
        "provenance": m.provenance, "archetype_text": m.arch_text.source,
        "ann": m.ann.source if m.ann else "off", "user_rescore": CFG["user_rescore"], "encode": enc,
        "ranker": CFG["ranker"] if m.score_fn is not ranker.linear_score else "linear",
        "show_restricted": CFG["show_restricted"], "synthetic_text_benchmark": a.synthetic_text,
        "timing_s": {"load_users": round(t_users, 2), **m.timing, "encode_queries": round(t_enc, 2),
                     "retrieval": round(retr_s, 2),
                     "rank_filter_reasons": round(rank_s, 2), "match_total": round(t_match, 2), "total": round(total, 2)},
        "ms_per_user": round(1000 * t_match / max(n_users, 1), 3),
        "rescore": {"users": m.rescore_n, "us_per_user": round(1e6 * m.rescore_s / max(m.rescore_n, 1), 1),
                    "group_pool_s": round(m.grouppool_s, 2),
                    "ms_per_group_pool": round(1000 * m.grouppool_s / max(len(parts), 1), 2)},
        "ms_per_group_retrieval": round(1000 * retr_s / max(len(parts), 1), 2),
        "total_s": round(total, 2), "impressions_added": added, "explore_impressions_added": added_ex,
        "already_shown": {"window_days": CFG["shown_window_days"], "users_with_history": len(m.shown),
                          "pairs": 0 if shown is None else shown.height, "load_s": round(t_shown, 2)},
        "explore": {"slots": CFG["explore_slots"], "picks": 0 if explore is None else explore.height,
                    "by_kind": {} if explore is None else dict(explore.group_by("kind").len().iter_rows())},
        "candidates_rows": {"total": cand.height,
                            **dict(cand.select(pl.when(pl.col("group_key").str.starts_with("u:")).then(pl.lit("personal"))
                                               .when(pl.col("group_key").str.contains("@")).then(pl.lit("local"))
                                               .otherwise(pl.lit("group")).alias("kind")).group_by("kind").len()
                                   .iter_rows())},
        "candidates_bytes": os.path.getsize(p_c),
    }
    g = golden_check(a.day, gold_full, cand, gold_key)
    if g:
        meta["golden"] = g
    with open(p_m.replace(".parquet", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[daily_match] wrote {p_c} ({cand.height} rows), {p_m} ({matches.height} rows), impressions +{added}")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("provenance", "golden")}, indent=1))
    if g:
        print(f"[golden] {GOLD_USER}: nDCG@10={g['ndcg@10']}  top10={g['in_top10']} top50={g['in_top50']} "
              f"top200={g['in_top200']} of {g['n_labels']} (in candidates: {g['in_candidates']}, "
              f"eligible ranked: {g['eligible_ranked']})")
        for u, v in g["per_uid"].items():
            print(f"   {u[:10]}  grade={v['grade']}  user_rank={v['user_rank']}  cand_rank={v['cand_rank']}")
        with pl.Config(fmt_str_lengths=200, tbl_width_chars=250, tbl_rows=20):
            print(matches.filter(pl.col("user_id") == GOLD_USER).select("rank", "uid", "score", "reasons"))
    return meta


if __name__ == "__main__":
    main()
