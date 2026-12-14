"""recall@50 of role x country buckets against exhaustive scoring, with the role the user states.
Synthetic resumes are built from a seed job (as in bench_rust.py); the user's stated role is the seed job's role node,
then a share of users get a wrong but related role (the node their resume looks most like, other than the true one)
to model 80-90% accurate role labels.
Bucketed:   jobs in (stated role, user's country) + (stated role, remote); same filters and score.
Exhaustive: every job in the user's country + every remote job, any role; same filters and score.
usage: recall_bench.py OUT.json [N_USERS]"""
import ctypes, json, os, sys, time

import numpy as np
import polars as pl
import scipy.sparse as sp

ROOT = os.environ.get("REPO_ROOT", os.getcwd())
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
DAY = "2026-12-07"; OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 20_000; K = 50; CAP = 96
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
ptr = lambda a: a.ctypes.data_as(P)


def parse(texts, threads):
    bs = [t.encode("utf-8") for t in texts]
    offs = np.zeros(len(bs) + 1, np.int64); offs[1:] = np.cumsum([len(b) for b in bs])
    buf = np.frombuffer(b"".join(bs), np.uint8); n = len(bs)
    oy = np.empty(n, np.float32); os_ = np.empty(n, np.int8); ol = np.empty(n, np.int8)
    on = np.zeros(n, np.int32); ok = np.full(n * CAP, -1, np.int32)
    L.fp_parse_batch(D, ptr(buf), ptr(offs), n, threads, 3, CAP, ptr(oy), ptr(os_), ptr(ol), ptr(on), ptr(ok))
    cnt = np.minimum(on, CAP)
    uptr = np.zeros(n + 1, np.int64); uptr[1:] = np.cumsum(cnt)
    uidx = ok.reshape(n, CAP)[np.arange(CAP)[None, :] < cnt[:, None]].astype(np.int32)
    return {"ptr": uptr, "idx": uidx, "lvl": np.clip(ol, 0, 6).astype(np.int8), "yrs": np.nan_to_num(oy).astype(np.float32)}


# ---------------- jobs (same features as bench_rust.py) ----------------
from ml.slices.daily_match.jobs import age_days_expr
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
W = np.array([1.0, 0.3, 0.3, 0.5, float(np.nanpercentile(A["pay"], 95))], np.float32)


def layout(key):
    o = np.argsort(key, kind="stable"); XL = X[o]
    return {"o": o, "key": key[o], "A": {k: np.ascontiguousarray(v[o]) for k, v in A.items()},
            "jptr": XL.indptr.astype(np.int64), "jidx": XL.indices.astype(np.int32), "nnz": np.diff(XL.indptr).astype(np.float32)}


ROLE = layout(A["node"].astype(np.int64) * 4096 + KEYC)          # role, then country (remote = 4095)
GEO = layout(KEYC * 65536 + A["node"].astype(np.int64))           # country, then role: one country = one contiguous range


def score(Lo, gptr, gmem, sl, U, threads=12):
    g_n = len(gptr) - 1
    oi = np.empty(len(gmem) * K, np.int32); osc = np.empty(len(gmem) * K, np.float32); st = np.zeros(6 * g_n, np.int64)
    a = Lo["A"]; t = time.perf_counter()
    L.fp_score(g_n, ptr(sl), ptr(gptr), ptr(gmem), ptr(Lo["jptr"]), ptr(Lo["jidx"]), ptr(a["age"]), ptr(a["exp"]), ptr(a["level"]),
               ptr(a["pay"]), ptr(Lo["nnz"]), NJ, ptr(U["ptr"]), ptr(U["idx"]), ptr(U["lvl"]), ptr(U["yrs"]), len(U["lvl"]), NSK,
               ptr(W), K, threads, ptr(oi), ptr(osc), ptr(st), None)
    dt = time.perf_counter() - t
    out_i = np.empty((len(gmem), K), np.int32); out_s = np.empty((len(gmem), K), np.float32)
    out_i[gmem] = oi.reshape(-1, K); out_s[gmem] = osc.reshape(-1, K)
    rows = np.where(out_i >= 0, Lo["o"][np.maximum(out_i, 0)], -1)  # back to corpus rows
    return dt, rows, np.where(out_i >= 0, out_s, -np.inf), int(st.reshape(-1, 6)[:, 2].sum())


def groups(key, chunk=64):
    order = np.argsort(key, kind="stable"); ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ends = np.r_[starts[1:], len(ks)]
    starts = np.concatenate([np.arange(a, b, chunk) for a, b in zip(starts, ends)])
    return np.r_[starts, len(ks)].astype(np.int64), order.astype(np.int32), order[starts]


def bucketed(node, cc, U):
    gptr, gmem, first = groups(node.astype(np.int64) * 100_000 + cc)
    n_, c_ = node[first].astype(np.int64), cc[first].astype(np.int64)
    k1, k2 = n_ * 4096 + c_, n_ * 4096 + 4095; KL = ROLE["key"]
    sl = np.stack([np.searchsorted(KL, k1), np.searchsorted(KL, k1 + 1), np.searchsorted(KL, k2), np.searchsorted(KL, k2 + 1)], 1)
    return score(ROLE, gptr, gmem, sl.reshape(-1).astype(np.int64), U)


def exhaustive(cc, U):
    gptr, gmem, first = groups(cc.astype(np.int64))
    c_ = cc[first].astype(np.int64); KG = GEO["key"]
    sl = np.stack([np.searchsorted(KG, c_ * 65536), np.searchsorted(KG, (c_ + 1) * 65536),
                   np.full(len(c_), np.searchsorted(KG, 4095 * 65536)), np.full(len(c_), np.searchsorted(KG, 4096 * 65536))], 1)
    return score(GEO, gptr, gmem, sl.reshape(-1).astype(np.int64), U)


# ---------------- synthetic resumes, each labelled with its seed job's role ----------------
tt = J.select("uid", "title").with_row_index("row").join(js.group_by("uid").agg(pl.col("surface").unique().head(14)), on="uid") \
      .filter((pl.col("surface").list.len() >= 3) & pl.col("row").is_in(np.flatnonzero(A["node"] != 65535)))
PT, PS, PR = tt["title"].to_list(), tt["surface"].to_list(), tt["row"].to_numpy()
MONS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(); PREFIX = ["", "", "", "Senior ", "Lead ", "Junior ", "Associate "]
r = np.random.default_rng(11); seeds = r.integers(0, len(PT), N); texts = []
def ds(y, s): yi, mi = int(y), int((y % 1) * 12); return [f"{MONS[mi]} {yi}", f"{yi}", f"{MONS[mi]}. {yi}", f"{MONS[mi].upper()} {yi}"][s]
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
SEED = PR[seeds]; TRUE_ROLE = A["node"][SEED]; CC = A["cc"][SEED]
U = parse(texts, 12)

# the related role a user would pick by mistake: the node their resume looks most like, other than the true one
valid = A["node"] != 65535
onehot = sp.csr_matrix((np.ones(valid.sum(), np.float32), (A["node"][valid].astype(np.int64), np.flatnonzero(valid))),
                       shape=(int(A["node"][valid].max()) + 1, NJ))
C = (onehot @ X).toarray(); idf = np.log((C.shape[0] + 1) / (1 + (C > 0).sum(0)))
Cn = C / np.maximum(C.sum(1, keepdims=True), 1) * idf; Cn /= np.maximum(np.linalg.norm(Cn, axis=1, keepdims=True), 1e-9)
sim = sp.csr_matrix((np.ones(len(U["idx"]), np.float32), U["idx"], U["ptr"]), shape=(N, NSK)) @ Cn.T.astype(np.float32)
sim[np.arange(N), TRUE_ROLE] = -np.inf
NEAR = np.argmax(sim, axis=1).astype(np.uint16)
say("setup", {"users": N, "jobs": NJ, "roles": int(C.shape[0])})

# ---------------- exhaustive reference ----------------
dt_x, ex_rows, ex_sc, ex_pairs = exhaustive(CC, U)
has = (ex_rows[:, 0] >= 0)
say("exhaustive", {"s": round(dt_x, 2), "pairs_scored": ex_pairs, "users_with_any_match": round(float(has.mean()), 4)})
ex_true_role = np.where(ex_rows >= 0, A["node"][np.maximum(ex_rows, 0)] == TRUE_ROLE[:, None], False)
say("exhaustive.share_of_top50_in_stated_role", round(float(ex_true_role.sum() / max((ex_rows >= 0).sum(), 1)), 4))

for acc in (1.0, 0.9, 0.8):
    wrong = np.random.default_rng(int(acc * 100)).random(N) >= acc
    stated = np.where(wrong, NEAR, TRUE_ROLE).astype(np.uint16)
    dt_b, b_rows, b_sc, b_pairs = bucketed(stated, CC, U)
    rec, rec_role, sratio = [], [], []
    for u in np.flatnonzero(has):
        e = ex_rows[u][ex_rows[u] >= 0]; b = b_rows[u][b_rows[u] >= 0]
        rec.append(len(np.intersect1d(e, b)) / len(e))
        er = e[A["node"][e] == TRUE_ROLE[u]]               # exhaustive picks in the role the user actually wants
        if len(er): rec_role.append(len(np.intersect1d(er, b)) / len(er))
        se = ex_sc[u][np.isfinite(ex_sc[u])]; sb = b_sc[u][np.isfinite(b_sc[u])]
        sratio.append(sb[:len(se)].sum() / max(se.sum(), 1e-9))
    say(f"bucketed.role_label_accuracy_{int(acc * 100)}", {
        "s": round(dt_b, 2), "pairs_scored": b_pairs, "pairs_skipped_vs_exhaustive": round(1 - b_pairs / ex_pairs, 4),
        "recall_at_50_vs_exhaustive_any_role": round(float(np.mean(rec)), 4),
        "recall_at_50_vs_exhaustive_same_role": round(float(np.mean(rec_role)), 4),
        "score_ratio_top50": round(float(np.mean(sratio)), 4),
        "speedup_vs_exhaustive": round(dt_x / dt_b, 1)})
