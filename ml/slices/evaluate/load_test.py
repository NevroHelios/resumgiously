"""Load test: 1M synthetic users -> groups -> time a pluggable match_group per group -> projections to 1e9 users.

  uv run python -m ml.slices.evaluate.load_test [--key arch1|level] [--workers 8] [--executor thread|process]
         [--matcher ml.slices.evaluate.mock_matcher:match_group] [--sample-groups 0] [--time-keys ...]
         [--usd-per-vcpu-hour 0.04] [--proj-cores 64] [--out-dir ml/slices/evaluate/results]

Group keys are "|"-joined user columns; `region` is derived (IN, NA = US/CA, ROW) as in code/gen_synthetic_users.py.
Group stats are reported for every key in --stat-keys; timing runs for --key (and any --time-keys).
--sample-groups N times a uniform random sample of N groups and scales the total by n_groups / N.

Projection (stated in the output):
  A  "1 group per 1000 users" (ML_COMPONENTS assumption): G = N/1000 groups of 1000 users.
  B  "this key": G = expected distinct keys when N users are drawn from the measured key shares
     (sum_k 1 - (1-p_k)^N), so the group count saturates at the key's cardinality.
  Per-group time is a + b*users, fitted by least squares on the timed groups' elapsed seconds (measured while
  --workers groups run concurrently, so it includes contention; it is not per-thread CPU time).
  worker-seconds = G*a + N*b; wall = worker-seconds / --proj-cores; cost = worker-hours * --usd-per-vcpu-hour
  (i.e. one worker = one vCPU, an assumption: numpy/Polars may use extra threads inside a worker).
  The process CPU time of the whole timing run (time.process_time, thread/serial executors only) is reported next to
  the summed elapsed time so the two can be compared.
"""
import argparse
import importlib
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import polars as pl

USERS = "users/synthetic_load_users_1000000.parquet"
OUT_DIR = "ml/slices/evaluate/results"
DEFAULT_KEY = "arch1|level"
STAT_KEYS = ["arch1|level", "arch1|level|region", "arch1|level|country"]
SCALES = [1e5, 1e6, 1e8, 1e9]
USERS_PER_GROUP_ASSUMED = 1000


def key_expr(key: str) -> pl.Expr:
    parts = []
    for c in key.split("|"):
        if c == "region":
            parts.append(pl.col("country").replace_strict({"IN": "IN", "US": "NA", "CA": "NA"}, default="ROW"))
        else:
            parts.append(pl.col(c).cast(pl.String))
    return pl.concat_str(parts, separator="|").alias("gk")


def group_stats(users: pl.DataFrame, key: str) -> dict:
    sz = users.group_by(key_expr(key)).len()["len"]
    return {"groups": sz.len(), "users_per_group_mean": round(float(sz.mean()), 1), "p50": int(sz.median()),
            "p90": int(sz.quantile(0.9)), "max": int(sz.max()), "share_users_in_groups_under_10":
            round(float(sz.filter(sz < 10).sum() / sz.sum()), 4)}


def load_matcher(spec: str):
    mod, _, fn = spec.partition(":")
    m = importlib.import_module(mod)
    return getattr(m, fn or "match_group"), getattr(m, "setup", None)


_WORKER: dict = {}


def _init_worker(spec, context):
    fn, setup = load_matcher(spec)
    if setup:
        setup(context)
    _WORKER["fn"] = fn


def _time_one(args):
    gk, df = args
    t0 = time.perf_counter()
    out = _WORKER["fn"](gk, df)
    dt = time.perf_counter() - t0
    n3 = int(out.group_by("user_id").len().filter(pl.col("len") >= 3).height) if out.height else 0
    return {"group": gk, "users": df.height, "seconds": dt, "rows": out.height, "users_with_3": n3}


def time_groups(users: pl.DataFrame, key: str, spec: str, workers: int, executor: str, sample: int,
                context: dict, seed: int = 0) -> dict:
    u = users.with_columns(key_expr(key))
    parts = u.partition_by("gk", as_dict=True)
    keys = sorted(k[0] for k in parts)
    n_groups = len(keys)
    if sample and sample < n_groups:
        keys = list(np.random.default_rng(seed).choice(keys, size=sample, replace=False))
    tasks = [(k, parts[(k,)].drop("gk")) for k in keys]
    tasks.sort(key=lambda t: -t[1].height)  # biggest first: better packing across workers
    t0, c0 = time.perf_counter(), time.process_time()
    if workers <= 1:
        _init_worker(spec, context)
        res = [_time_one(t) for t in tasks]
    elif executor == "process":
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(spec, context)) as ex:
            res = list(ex.map(_time_one, tasks, chunksize=4))
    else:
        _init_worker(spec, context)
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(_time_one, tasks))
    wall = time.perf_counter() - t0
    proc_cpu = time.process_time() - c0 if executor != "process" or workers <= 1 else None
    r = pl.DataFrame(res)
    sec, n = r["seconds"].to_numpy(), r["users"].to_numpy()
    b, a = np.polyfit(n, sec, 1) if len(r) > 2 else (0.0, float(sec.mean()))
    a, b = max(float(a), 0.0), max(float(b), 0.0)
    scale = n_groups / len(r)
    return {
        "key": key, "groups_total": n_groups, "groups_timed": len(r), "workers": workers, "executor": executor,
        "users_timed": int(n.sum()),
        "users_per_group": {"mean": round(float(n.mean()), 1), "p50": int(np.median(n)), "max": int(n.max())},
        "seconds_per_group": {"mean": float(sec.mean()), "p50": float(np.percentile(sec, 50)),
                              "p95": float(np.percentile(sec, 95)), "max": float(sec.max())},
        "fit_seconds": {"a_per_group": a, "b_per_user": b},
        "worker_seconds_timed": float(sec.sum()), "wall_seconds_timed": wall,
        "process_cpu_seconds_timed": proc_cpu,
        "worker_seconds_all_groups_est": float(sec.sum() * scale), "wall_seconds_all_groups_est": wall * scale,
        "share_users_with_3_matches": float(r["users_with_3"].sum() / max(n.sum(), 1)),
        "matches_rows": int(r["rows"].sum()),
    }


def project(timing: dict, shares: np.ndarray, usd_per_vcpu_hour: float, cores: int) -> list[dict]:
    a, b = timing["fit_seconds"]["a_per_group"], timing["fit_seconds"]["b_per_user"]
    rows = []
    for N in SCALES:
        for model in ("A_1_group_per_1000", "B_this_key"):
            G = N / USERS_PER_GROUP_ASSUMED if model.startswith("A") else float(np.sum(-np.expm1(N * np.log1p(-shares))))
            cpu = G * a + N * b
            rows.append({"users": int(N), "model": model, "groups": round(G), "users_per_group": round(N / G, 1),
                         "worker_hours": cpu / 3600, "wall_hours_at_cores": cpu / 3600 / cores,
                         "usd": cpu / 3600 * usd_per_vcpu_hour,
                         "usd_per_1000_users": cpu / 3600 * usd_per_vcpu_hour / N * 1000})
    return rows


def _md(x) -> str:
    return str(x).replace("|", r"\|")


def to_markdown(report: dict) -> str:
    L = [f"# Load test ({report['run_at']})", "", f"Users: {report['users']:,} from `{report['users_file']}`. "
         f"Matcher: `{report['matcher']}`. Machine: {report['machine']}.", "",
         "## Group stats", "", "| key | groups | users/group mean | p50 | p90 | max | share of users in groups <10 |",
         "|---|---|---|---|---|---|---|"]
    for k, s in report["group_stats"].items():
        L.append(f"| {_md(k)} | {s['groups']:,} | {s['users_per_group_mean']} | {s['p50']} | {s['p90']} | {s['max']:,} | "
                 f"{s['share_users_in_groups_under_10']} |")
    L += ["", "## Timing per group", "", "| key | groups (timed/total) | workers | users/group mean / p50 / max | "
          "s/group p50 | p95 | max | fit a (s/group) | fit b (us/user) | wall s | sum of group s | process CPU s | "
          "users with 3 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in report["timing"]:
        s, u = t["seconds_per_group"], t["users_per_group"]
        L.append(f"| {_md(t['key'])} | {t['groups_timed']:,}/{t['groups_total']:,} | {t['workers']} ({t['executor']}) | "
                 f"{u['mean']} / {u['p50']} / {u['max']:,} | {s['p50']:.4f} | {s['p95']:.4f} | {s['max']:.3f} | "
                 f"{t['fit_seconds']['a_per_group']:.4f} | {t['fit_seconds']['b_per_user'] * 1e6:.2f} | "
                 f"{t['wall_seconds_all_groups_est']:.1f} | {t['worker_seconds_all_groups_est']:.1f} | "
                 f"{'' if t.get('process_cpu_seconds_timed') is None else format(t['process_cpu_seconds_timed'], '.1f')} | "
                 f"{t['share_users_with_3_matches']:.3f} |")
    L += ["", "## Projections (key: " + report["projection_key"] + ")", "", report["projection_note"], "",
          "| users | model | groups | users/group | worker h | wall h | USD | USD per 1000 users |", "|---|---|---|---|---|---|---|---|"]
    for p in report["projections"]:
        L.append(f"| {p['users']:.0e} | {p['model']} | {p['groups']:,} | {p['users_per_group']:,} | {p['worker_hours']:.3g} | "
                 f"{p['wall_hours_at_cores']:.3g} | {p['usd']:.3g} | {p['usd_per_1000_users']:.2g} |")
    L += ["", "## Notes", ""] + [f"- {n}" for n in report["notes"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", default=USERS)
    ap.add_argument("--key", default=DEFAULT_KEY, help="group key timed and projected (default arch1|level, C9)")
    ap.add_argument("--time-keys", nargs="*", default=[], help="extra keys to time (e.g. arch1|level|region)")
    ap.add_argument("--stat-keys", nargs="*", default=STAT_KEYS)
    ap.add_argument("--matcher", default="ml.slices.evaluate.mock_matcher:match_group")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--executor", choices=["thread", "process"], default="thread")
    ap.add_argument("--sample-groups", type=int, default=0, help="0 = time every group")
    ap.add_argument("--limit-users", type=int, default=0, help="use only the first N users (smoke tests)")
    ap.add_argument("--usd-per-vcpu-hour", type=float, default=0.04)
    ap.add_argument("--proj-cores", type=int, default=64)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    users = pl.read_parquet(a.users)
    if a.limit_users:
        users = users.head(a.limit_users)
    cshare = users["country"].value_counts(normalize=True)
    context = {"country_share": dict(zip(cshare["country"].to_list(), cshare["proportion"].to_list()))}
    stats = {k: group_stats(users, k) for k in a.stat_keys}
    timing = []
    for k in [a.key] + [k for k in a.time_keys if k != a.key]:
        print(f"timing {k} ...", flush=True)
        timing.append(time_groups(users, k, a.matcher, a.workers, a.executor, a.sample_groups, context))
        print(json.dumps(timing[-1]["seconds_per_group"]), flush=True)
    shares = users.group_by(key_expr(a.key)).len()["len"].to_numpy() / users.height
    proj = project(timing[0], shares, a.usd_per_vcpu_hour, a.proj_cores)
    g_meas = stats.get(a.key, group_stats(users, a.key))["groups"]
    implied = users.height / g_meas
    notes = [
        f"Assumption A (ML_COMPONENTS): ~1 group per {USERS_PER_GROUP_ASSUMED} users. Measured on {users.height:,} users "
        f"with key {a.key}: {g_meas:,} groups = 1 group per {implied:,.0f} users.",
        f"Key {a.key} has bounded cardinality, so model B saturates: at 1e8-1e9 users the group count stays near the "
        "key's cardinality and per-user work (coefficient b; in the mock: filters + jitter + top 3 over the group's 1000) "
        "dominates. This is a property of the cost model, extrapolated, not measured above 1e6.",
        "Mock matcher: random 117k x 64 job matrix, Polars top_k(1000) per group, numpy per-user filters and top 3. "
        "It validates plumbing and gives an order of magnitude; it has no BM25/ANN index, ranker features or I/O. "
        "Swap in the real C9/C11 with --matcher module:function.",
        "Times are elapsed seconds per group measured with all workers running at once (contention included). "
        "'sum of group s' adds them up; 'process CPU s' is the measured CPU time of the whole run (all threads, "
        "including BLAS/Polars helper threads). Projections use the fitted elapsed times as worker-seconds.",
        f"Cost: {a.usd_per_vcpu_hour} USD per worker-hour, assuming 1 worker = 1 vCPU (on-demand compute, no "
        f"storage/network); wall time assumes {a.proj_cores} workers with perfect scaling. Only the measured user count ({users.height:,}) is real; other scales are extrapolated.",
        "Per-group time with threads includes contention from other workers; use --workers 1 for clean per-group latency.",
    ]
    report = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "users_file": a.users, "users": users.height,
              "matcher": a.matcher, "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical cores",
              "group_stats": stats, "timing": timing, "projection_key": a.key,
              "projection_note": f"a = {timing[0]['fit_seconds']['a_per_group']:.4g} s/group, "
                                 f"b = {timing[0]['fit_seconds']['b_per_user']:.3g} s/user (least-squares fit on timed groups).",
              "projections": proj, "notes": notes}
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.join(a.out_dir, "load_test" + (f"_{a.tag}" if a.tag else ""))
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    md = to_markdown(report)
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    print("wrote", stem + ".json", stem + ".md")


if __name__ == "__main__":
    main()
