"""Does sampling the final list with a temperature shuffle it for the better? Blind-graded like web_ablation.

  uv run python eval/temp_ablation.py [--days 30] [--picked] [--temps 0,0.3,1,3] [--seeds 2]

For every eval applicant, the serving matcher's full ranked list (company cap applied, current CFG) is turned into a
top 10 by Plackett-Luce sampling: p(job) ~ exp(z / T), z = (score - max score) / std of the top-50 scores, so T is in
"standard deviations of the top of the list". T = 0 is the deterministic list. Two levels:
  pool:  sample from every job that passed the filters
  top30: sample only from the 30 best (top-k, then temperature)
Each (T, level, seed) top 10 is graded 0-3 by the same blind Claude grader (cached in eval/ablation/grades.json), and
mean grade@10 is compared with T = 0 by a paired per-applicant bootstrap.

Offline evaluation only.
"""
import argparse, concurrent.futures as cf, json, os, sys, time
import numpy as np
import polars as pl

sys.path.insert(0, ".")
sys.path.insert(0, "eval")
from ml.core import contracts as C  # noqa: E402
from ml.slices.daily_match.config import CFG  # noqa: E402
from ml.slices.daily_match import profiles as P  # noqa: E402
import web_ablation as WA  # noqa: E402


def full_list(m, u, days):
    CFG.update(WA.R7)
    uu = {**u, "user_id": f"{u['user_id']}#temp", "max_age_days": days, "include_undated": False,
          "roles_explicit": bool(u.get("picked"))}
    gk = "u:" + uu["user_id"]
    m.prepare_queries({gk: [uu]})
    _, rows, fulls, _ = m.match_group(gk, [uu], keep_all_for=(uu["user_id"],))
    m.explore_rows.clear()
    m.group_vec.pop(gk, None)
    f = fulls[uu["user_id"]].filter(~pl.col("already_shown"))
    return f["uid"].to_list(), f["score"].to_numpy().astype(np.float64)


def sample(uids, score, T, level, seed, k=10):
    if T == 0:
        return uids[:k]
    n = 30 if level == "top30" else len(uids)
    s = score[:n]
    z = (s - s.max()) / max(float(np.std(score[:50])), 1e-6)
    # Plackett-Luce without replacement = top-k of Gumbel-perturbed logits
    g = np.random.default_rng(seed).gumbel(size=n)
    return [uids[i] for i in np.argsort(-(z / T + g))[:k]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--picked", action="store_true")
    ap.add_argument("--temps", default="0,0.3,1,3")
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    temps = [float(t) for t in a.temps.split(",")]
    CFG["tech_only"] = CFG["dated_only"] = True
    CFG["show_restricted"] = True
    users = P.normalize_users(pl.read_parquet(C.path("user_profiles", dev=True))).to_dicts()
    if a.picked:
        users = [{**u, "target_text": " / ".join(WA.PICKED[u["user_id"]]), "picked": WA.PICKED[u["user_id"]],
                  "gkey": u["user_id"] + "@picked"} for u in users if u["user_id"] in WA.PICKED]
    from ml.slices.daily_match.match import Matcher
    t0 = time.time()
    m = Matcher(dev=False, verbose=False)
    print(f"matcher loaded in {time.time() - t0:.0f}s", flush=True)
    tops = {}
    for u in users:
        uids, score = full_list(m, u, a.days)
        t = {}
        for T in temps:
            for level in (("pool", "top30") if T else ("det",)):
                for sd in (range(a.seeds) if T else [0]):
                    t[f"T{T}|{level}|{sd}"] = sample(uids, score, T, level, hash((u["user_id"], T, level, sd)) % 2**32)
        tops[u["user_id"]] = t
    tag = f"{a.days}d" + ("_picked" if a.picked else "")
    json.dump(tops, open(f"{WA.OUT}/temp_tops_{tag}.json", "w"), indent=1)
    allu = sorted({x for t in tops.values() for l in t.values() for x in l})
    corp = pl.scan_parquet(C.CORPUS).filter(pl.col("uid").is_in(allu)).select(
        "uid", "company", "title", "location", "posted", pl.col("description").str.slice(0, 1800).alias("d")).collect()
    jobs = {r["uid"]: r for r in corp.iter_rows(named=True)}
    cp = f"{WA.OUT}/grades.json"
    cache = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else {}
    from web import claude_llm as CL
    CL.init()
    with cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(WA.grade, u, sorted({x for l in tops[u["user_id"]].values() for x in l}), jobs, cache)
                for u in users]
        for f in futs:
            cache.update(f.result())
    json.dump(cache, open(cp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    rows = []
    for u in users:
        for key, l in tops[u["user_id"]].items():
            T, level, sd = key.split("|")
            for r, x in enumerate(l, 1):
                g = cache.get(f"{u.get('gkey', u['user_id'])}|{x}")
                if g:
                    rows.append(dict(user=u["user_id"], T=float(T[1:]), level=level, seed=int(sd), rank=r,
                                     grade=g[0], cat=g[1]))
    df = pl.DataFrame(rows)
    df.write_parquet(f"{WA.OUT}/temp_graded_{tag}.parquet")
    per = df.group_by("user", "T", "level").agg(pl.col("grade").mean())     # seeds averaged
    base = per.filter(pl.col("T") == 0).select("user", pl.col("grade").alias("g0"))
    rng = np.random.default_rng(0)
    out = []
    for (T, level), g in per.filter(pl.col("T") > 0).join(base, on="user").group_by("T", "level"):
        d = (g["grade"] - g["g0"]).to_numpy()
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        sub = df.filter((pl.col("T") == T) & (pl.col("level") == level))
        out.append(dict(T=T, level=level, mean=round(float(g["grade"].mean()), 3), delta=round(float(d.mean()), 3),
                        lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3),
                        better=int((d > 0).sum()), worse=int((d < 0).sum()),
                        wrong=round(float((sub["grade"] == 0).mean()), 3)))
    d0 = df.filter(pl.col("T") == 0)
    print(f"T=0 (deterministic): mean {d0['grade'].mean():.3f}, wrong {(d0['grade'] == 0).mean():.3f}, n={d0.height}")
    with pl.Config(tbl_rows=50):
        print(pl.DataFrame(out).sort("level", "T"))
    json.dump(out, open(f"{WA.OUT}/temp_summary_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
