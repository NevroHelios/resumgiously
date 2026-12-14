"""Rust-only measurement: 1M synthetic resumes x 2.26M jobs.
A  where the scoring time goes (per-group counters from the kernel: jobs scanned, passed filters, user x job pairs, ns,
   thread), thread utilisation, and big groups split into chunks
B  the full cross product (every user x every job) measured on a sample and extrapolated
C  accuracy with the user's node inferred from their resume skills (not handed over from the seed job)
D  per-request latency p50/p99 (parse + score one user) and QPS with 12 concurrent callers
usage: bench_rust.py OUT.json
"""
import ctypes, json, os, sys, threading, time

import numpy as np
import polars as pl
import scipy.sparse as sp

ROOT = os.environ.get("REPO_ROOT", os.getcwd())
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
DAY = "2026-12-07"; OUT = sys.argv[1]; N = 1_000_000; K = 50; CAP = 96
LOG = {}


def say(k, v):
    LOG[k] = v; print(k, json.dumps(v, default=float), flush=True)
    json.dump(LOG, open(OUT, "w"), indent=1, default=float)


P = ctypes.c_void_p
L = ctypes.CDLL(os.path.join(HERE, "fastparse", "target", "release", "fastparse.dll"))
L.fp_load_dict.restype = P; L.fp_load_dict.argtypes = [ctypes.c_char_p]
L.fp_parse_batch.argtypes = [P, P, P, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, P, P, P, P]
L.fp_score.argtypes = [ctypes.c_int64, P, P, P, P, P, P, P, P, P, P, ctypes.c_int64, P, P, P, P, ctypes.c_int64,
                       ctypes.c_int64, P, ctypes.c_int, ctypes.c_int, P, P, P, P]
D = L.fp_load_dict(os.path.join(HERE, "skills_dict.json").encode())
SIDS = json.load(open(os.path.join(HERE, "skills_dict.json"), encoding="utf-8"))["sids"]
SID_IX = {s: i for i, s in enumerate(SIDS)}; NSK = len(SIDS)


def ptr(a): return a.ctypes.data_as(P)


def parse(texts, threads):
    bs = [t.encode("utf-8") for t in texts]
    offs = np.zeros(len(bs) + 1, np.int64); offs[1:] = np.cumsum([len(b) for b in bs])
    buf = np.frombuffer(b"".join(bs), np.uint8); n = len(bs)
    oy = np.empty(n, np.float32); os_ = np.empty(n, np.int8); ol = np.empty(n, np.int8)
    on = np.zeros(n, np.int32); ok = np.full(n * CAP, -1, np.int32)
    t = time.perf_counter()
    L.fp_parse_batch(D, ptr(buf), ptr(offs), n, threads, 3, CAP, ptr(oy), ptr(os_), ptr(ol), ptr(on), ptr(ok))
    dt = time.perf_counter() - t
    cnt = np.minimum(on, CAP)
    uptr = np.zeros(n + 1, np.int64); uptr[1:] = np.cumsum(cnt)
    ok2 = ok.reshape(n, CAP); uidx = ok2[np.arange(CAP)[None, :] < cnt[:, None]].astype(np.int32)
    return dt, {"ptr": uptr, "idx": uidx, "lvl": np.clip(ol, 0, 6).astype(np.int8), "yrs": np.nan_to_num(oy).astype(np.float32)}


# ---------------- jobs ----------------
from ml.slices.daily_match.jobs import age_days_expr
t0 = time.perf_counter()
J = (pl.read_parquet(os.path.join(ROOT, f"corpus/jobs_corpus_{DAY}.parquet"), columns=["uid", "title", "country", "posted", "salary_max"])
     .join(pl.read_parquet(os.path.join(ROOT, f"features/job_level_{DAY}.parquet"), columns=["uid", "level"]), on="uid", how="left")
     .join(pl.read_parquet(os.path.join(ROOT, f"features/job_structure_{DAY}.parquet"), columns=["uid", "exp_min"]), on="uid", how="left")
     .join(pl.read_parquet(os.path.join(ROOT, f"features/job_location_{DAY}.parquet"), columns=["uid", "mode"]), on="uid", how="left")
     .join(pl.read_parquet(os.path.join(ROOT, f"features/job_archetypes_{DAY}.parquet"), columns=["uid", "arch_ids"]), on="uid", how="left")
     .join(pl.read_parquet(os.path.join(ROOT, f"features/job_pay_est_{DAY}.parquet"), columns=["uid", "q50"]), on="uid", how="left")
     .unique("uid", keep="first", maintain_order=True)
     .with_columns(age_days_expr(DAY), pl.col("salary_max").cast(pl.Float32, strict=False).alias("smax")))
NJ = J.height
ccs = J["country"].fill_null("??"); cmap = {c: i for i, c in enumerate(ccs.unique().sort().to_list())}
A = {"level": J["level"].fill_null(-1).to_numpy().astype(np.int8), "exp": J["exp_min"].fill_null(-1).to_numpy().astype(np.float32),
     "age": J["age_days"].fill_null(9999).clip(0, 32000).to_numpy().astype(np.int16),
     "cc": ccs.replace_strict(cmap, return_dtype=pl.UInt16).to_numpy(),
     "remote": J["mode"].fill_null("").str.starts_with("remote").to_numpy(),
     "pay": J["q50"].fill_null(J["smax"]).fill_null(np.nan).to_numpy().astype(np.float32),
     "node": J["arch_ids"].list.first().fill_null(65535).to_numpy().astype(np.uint16)}
js = pl.read_parquet(os.path.join(ROOT, f"features/job_skills_{DAY}.parquet"), columns=["uid", "skill_id", "surface"])
jsu = js.select("uid", "skill_id").unique().join(J.select("uid").with_row_index("row"), on="uid").with_columns(
    pl.col("skill_id").replace_strict(SID_IX, default=-1, return_dtype=pl.Int32).alias("col")).filter(pl.col("col") >= 0)
X = sp.csr_matrix((np.ones(jsu.height, np.float32), (jsu["row"].to_numpy(), jsu["col"].to_numpy())), shape=(NJ, NSK)); X.sum_duplicates()
KEYC = np.where(A["remote"], 4095, A["cc"]).astype(np.int64)
key = A["node"].astype(np.int64) * 4096 + KEYC
o = np.argsort(key, kind="stable")
LA = {k: np.ascontiguousarray(v[o]) for k, v in A.items()}; XL = X[o]; KL = key[o]
NNZ = np.diff(XL.indptr).astype(np.float32); JPTR = XL.indptr.astype(np.int64); JIDX = XL.indices.astype(np.int32)
W = np.array([1.0, 0.3, 0.3, 0.5, float(np.nanpercentile(A["pay"], 95))], np.float32)
say("jobs", {"n": NJ, "skill_links": int(X.nnz), "fresh_30d": int((A["age"] <= 30).sum()), "build_s": round(time.perf_counter() - t0, 1)})


def score(gptr, gmem, sl, U, threads, stats=True):
    g_n = len(gptr) - 1
    oi = np.empty(len(gmem) * K, np.int32); osc = np.empty(len(gmem) * K, np.float32)
    st = np.zeros(6 * g_n, np.int64)
    t = time.perf_counter()
    L.fp_score(g_n, ptr(sl), ptr(gptr), ptr(gmem), ptr(JPTR), ptr(JIDX), ptr(LA["age"]), ptr(LA["exp"]), ptr(LA["level"]),
               ptr(LA["pay"]), ptr(NNZ), NJ, ptr(U["ptr"]), ptr(U["idx"]), ptr(U["lvl"]), ptr(U["yrs"]), len(U["lvl"]), NSK,
               ptr(W), K, threads, ptr(oi), ptr(osc), ptr(st) if stats else None, None)
    return time.perf_counter() - t, oi.reshape(-1, K), osc.reshape(-1, K), st.reshape(-1, 6)


def make_groups(node, cc, chunk=None):
    k = node.astype(np.int64) * 100_000 + cc.astype(np.int64)
    order = np.argsort(k, kind="stable"); ks = k[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ends = np.r_[starts[1:], len(ks)]
    if chunk:
        s2 = [np.arange(a, b, chunk) for a, b in zip(starts, ends)]; starts = np.concatenate(s2)
    gptr = np.r_[starts, len(ks)].astype(np.int64)
    u0 = order[starts]; n_, c_ = node[u0].astype(np.int64), cc[u0].astype(np.int64)
    k1, k2 = n_ * 4096 + c_, n_ * 4096 + 4095
    sl = np.stack([np.searchsorted(KL, k1), np.searchsorted(KL, k1 + 1), np.searchsorted(KL, k2), np.searchsorted(KL, k2 + 1)], 1)
    return gptr, order.astype(np.int32), sl.reshape(-1).astype(np.int64)


# ---------------- 1M resumes (generated once, cached) ----------------
cache = os.path.join(HERE, "syn_1m.parquet")
if not os.path.exists(cache):
    tt = J.select("uid", "title").join(js.group_by("uid").agg(pl.col("surface").unique().head(14)), on="uid").filter(pl.col("surface").list.len() >= 3)
    PT, PS, PU = tt["title"].to_list(), tt["surface"].to_list(), tt["uid"].to_list()
    MONS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(); PREFIX = ["", "", "", "Senior ", "Lead ", "Junior ", "Associate "]
    r = np.random.default_rng(7); seeds = r.integers(0, len(PT), N); texts = []
    def ds(y, s): yi, mi = int(y), int((y % 1) * 12); return [f"{MONS[mi]} {yi}", f"{yi}", f"{MONS[mi]}. {yi}", f"{MONS[mi].upper()} {yi}"][s]
    t = time.perf_counter()
    for i, s in enumerate(seeds):
        sk = list(PS[s]); r.shuffle(sk)
        grad = 2027.5 - r.choice([0, 0.5, 1, 2, 4, 7, 12], p=[.15, .1, .2, .2, .15, .12, .08])
        style = r.integers(0, 4); sep = r.choice([" – ", " - ", " to ", "—"])
        ls = [f"Person {i}", "", "EDUCATION", f"B.Tech, Some University, {ds(grad - 4, style)}{sep}{ds(grad, style)}", "", "EXPERIENCE"]
        tcur = grad
        for kk in range(r.integers(0, 4)):
            kind = r.choice(["job", "intern", "student"], p=[.6, .3, .1]); a = tcur + r.uniform(0, 0.3); b = min(a + r.uniform(0.25, 4), 2026.9)
            if a >= 2026.8: break
            pre = {"job": r.choice(PREFIX), "intern": "Intern - ", "student": "Secretary, Coding Club - "}[kind]
            ls += [f"Acme {kk}, {pre}{PT[s] if kk == 0 else PT[r.integers(0, len(PT))]}, {ds(a, style)}{sep}{'Present' if b >= 2026.85 else ds(b, style)}",
                   f"- Built things with {', '.join(sk[kk * 2:kk * 2 + 3])}"]
            tcur = b
        ls += ["", "PROJECTS", f"Project {i}", f"- Used {', '.join(sk[6:9])}", "", "SKILLS", ", ".join(sk[:10])]
        texts.append("\n".join(ls))
    pl.DataFrame({"text": texts, "seed_uid": [PU[s] for s in seeds]}).write_parquet(cache)
    say("generate_1m_s", round(time.perf_counter() - t, 1))
S = pl.read_parquet(cache)
TEXTS = S["text"].to_list()
row_of = dict(zip(J["uid"].to_list(), range(NJ)))
SEED = np.array([row_of[u] for u in S["seed_uid"].to_list()])
TRUE_NODE, CC = A["node"][SEED], A["cc"][SEED]          # the user's country is stated; their role node is the truth label

# ---------------- parse ----------------
tparse, U = parse(TEXTS, 12)
say("parse_1m", {"s": round(tparse, 2), "resumes_per_s": int(N / tparse), "skills_per_resume_mean": round(len(U["idx"]) / N, 1)})

# ---------------- node from the resume (for accuracy) ----------------
t = time.perf_counter()
valid = A["node"] != 65535
onehot = sp.csr_matrix((np.ones(valid.sum(), np.float32), (A["node"][valid].astype(np.int64), np.flatnonzero(valid))), shape=(int(A["node"][valid].max()) + 1, NJ))
C = (onehot @ X).toarray()                                  # node x skill counts
idf = np.log((C.shape[0] + 1) / (1 + (C > 0).sum(0)))       # skills common to every node say little
Cn = C / np.maximum(C.sum(1, keepdims=True), 1) * idf
Cn /= np.maximum(np.linalg.norm(Cn, axis=1, keepdims=True), 1e-9)
Us = sp.csr_matrix((np.ones(len(U["idx"]), np.float32), U["idx"], U["ptr"]), shape=(N, NSK))
sim = Us @ Cn.T.astype(np.float32)
top3 = np.argsort(-sim, axis=1)[:, :3]
NODE = top3[:, 0].astype(np.uint16)
say("node_from_resume", {"s": round(time.perf_counter() - t, 2), "top1_acc": round(float(np.mean(NODE == TRUE_NODE)), 4),
                         "top3_acc": round(float(np.mean((top3 == TRUE_NODE[:, None]).any(1))), 4), "nodes": int(C.shape[0])})

# ---------------- A: where the time goes ----------------
for label, node, chunk in [("oracle node, groups as is", TRUE_NODE, None), ("oracle node, chunks of 64", TRUE_NODE, 64),
                           ("oracle node, chunks of 16", TRUE_NODE, 16), ("resume node, chunks of 64", NODE, 64)]:
    gptr, gmem, sl = make_groups(node, CC, chunk)
    dt, oi, osc, st = score(gptr, gmem, sl, U, 12)
    busy = st[:, 3].sum() / 1e9
    per_thread = np.bincount(st[:, 4], weights=st[:, 3] / 1e9, minlength=12)
    gs = np.diff(gptr); slow = np.argsort(-st[:, 3])[:5]
    say(f"score.{label}", {
        "wall_s": round(dt, 2), "groups": int(len(gs)), "users_per_group_p50": float(np.median(gs)), "users_per_group_max": int(gs.max()),
        "jobs_scanned": int(st[:, 0].sum()), "jobs_after_filters": int(st[:, 1].sum()), "user_x_job_pairs_scored": int(st[:, 2].sum()),
        "pairs_per_user_mean": int(st[:, 2].sum() / N), "pairs_per_s": int(st[:, 2].sum() / dt),
        "ns_per_pair": round(busy * 1e9 / max(st[:, 2].sum(), 1), 2),
        "busy_thread_s": round(busy, 1), "thread_utilisation": round(busy / (dt * 12), 3),
        "busiest_thread_s": round(float(per_thread.max()), 2), "idlest_thread_s": round(float(per_thread.min()), 2),
        "slowest_groups": [{"users": int(st[g, 5]), "jobs_scanned": int(st[g, 0]), "jobs_passed": int(st[g, 1]),
                            "s": round(st[g, 3] / 1e9, 2)} for g in slow],
        "share_of_busy_in_top_1pct_groups": round(float(np.sort(st[:, 3])[::-1][:max(1, len(gs) // 100)].sum() / st[:, 3].sum()), 3)})
    if label.startswith("resume node"):
        RES = (gmem, oi)

# ---------------- C: accuracy (resume-inferred node) ----------------
gmem, oi = RES
pick_user = np.empty(N, np.int64); pick_user[gmem] = np.arange(N)
picks = oi[pick_user]                                       # (N, K) layout rows, -1 pad
orig = np.where(picks >= 0, o[np.maximum(picks, 0)], -1)
seed_in = np.mean((orig == SEED[:, None]).any(1))
node_ok = np.mean(np.where(picks >= 0, A["node"][np.maximum(orig, 0)] == TRUE_NODE[:, None], False).sum(1) / np.maximum((picks >= 0).sum(1), 1))
# skill overlap of picks with the user's own seed job (did we find jobs like the one their resume was built from?)
smp = np.random.default_rng(3).choice(N, 20_000, replace=False)
Xs = X[SEED[smp]]; ov = []
for i, u in enumerate(smp):
    pr = orig[u][orig[u] >= 0]
    if len(pr):
        a = set(Xs[i].indices); ov.append(np.mean([len(a & set(X[j].indices)) / max(len(a), 1) for j in pr[:10]]))
fresh_seed = np.mean(A["age"][SEED] <= 30)
say("accuracy.resume_node", {"users_with_50_picks": round(float(np.mean(picks[:, -1] >= 0)), 4),
    "pick_in_true_node": round(float(node_ok), 4), "own_seed_job_in_top50": round(float(seed_in), 4),
    "seed_job_is_fresh_30d (upper bound for the line above)": round(float(fresh_seed), 4),
    "top10_skill_overlap_with_seed_job": round(float(np.mean(ov)), 4)})

# ---------------- B: the full cross product ----------------
smp = np.random.default_rng(5).choice(N, 512, replace=False).astype(np.int32)
for m in (1, 64, 512):
    gm = smp[:m]; gptr = np.array([0, m], np.int64); sl = np.array([0, NJ, 0, 0], np.int64)
    dt, _, _, st = score(gptr, gm, sl, U, 1)
    say(f"cross_product.one_thread.{m}_users_x_all_jobs", {"s": round(dt, 3), "jobs_passed_filters": int(st[0, 1]),
        "pairs": int(st[0, 2]), "ns_per_user_job": round(dt * 1e9 / (m * NJ), 2)})
per = dt / (512 * NJ)
say("cross_product.extrapolated_1M_x_all", {"pairs": N * NJ, "hours_1_thread": round(per * N * NJ / 3600, 2),
    "hours_12_threads_at_6x": round(per * N * NJ / 3600 / 6, 2)})

# ---------------- D: per-request latency and QPS ----------------
rq = np.random.default_rng(9).choice(N, 5000, replace=False)
lat, lp, ls_ = [], [], []
for u in rq:
    t = time.perf_counter()
    _, Uu = parse([TEXTS[u]], 1)
    t1 = time.perf_counter()
    s1 = Us[u]
    n_ = int(NODE[u]); c_ = int(CC[u]); k1, k2 = n_ * 4096 + c_, n_ * 4096 + 4095
    sl = np.array([np.searchsorted(KL, k1), np.searchsorted(KL, k1 + 1), np.searchsorted(KL, k2), np.searchsorted(KL, k2 + 1)], np.int64)
    score(np.array([0, 1], np.int64), np.zeros(1, np.int32), sl, Uu, 1, stats=False)
    t2 = time.perf_counter()
    lat.append(t2 - t); lp.append(t1 - t); ls_.append(t2 - t1)
q = lambda a, p: round(1000 * float(np.percentile(a, p)), 3)
say("latency_ms.one_request_one_thread (parse + node + score, ctypes incl.)",
    {"p50": q(lat, 50), "p90": q(lat, 90), "p99": q(lat, 99), "max": q(lat, 100),
     "parse_p50": q(lp, 50), "parse_p99": q(lp, 99), "score_p50": q(ls_, 50), "score_p99": q(ls_, 99)})

for nthreads in (1, 6, 12):
    done = [0]; stop = time.perf_counter() + 10; lk = threading.Lock(); lats = []
    def worker(seed):
        r = np.random.default_rng(seed); my = []
        while time.perf_counter() < stop:
            u = int(r.integers(0, N)); t = time.perf_counter()
            _, Uu = parse([TEXTS[u]], 1)
            n_ = int(NODE[u]); c_ = int(CC[u]); k1, k2 = n_ * 4096 + c_, n_ * 4096 + 4095
            sl = np.array([np.searchsorted(KL, k1), np.searchsorted(KL, k1 + 1), np.searchsorted(KL, k2), np.searchsorted(KL, k2 + 1)], np.int64)
            score(np.array([0, 1], np.int64), np.zeros(1, np.int32), sl, Uu, 1, stats=False)
            my.append(time.perf_counter() - t)
        with lk: lats.extend(my)
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(nthreads)]
    t = time.perf_counter(); [x.start() for x in ts]; [x.join() for x in ts]; el = time.perf_counter() - t
    say(f"qps.{nthreads}_concurrent_callers", {"qps": int(len(lats) / el), "p50_ms": q(lats, 50), "p99_ms": q(lats, 99)})
