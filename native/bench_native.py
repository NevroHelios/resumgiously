"""Python vs Rust vs C++ (MSVC): resume parsing (years, stage, level, skills) and the group skill-overlap scorer.

1. fidelity: every output compared with the Python reference on the 467 eval resumes + N synthetic resumes
2. speed:    per resume / per user, 1..12 threads, batch sizes; Python single process and a 12-process pool
3. full run: 1M synthetic resumes parsed + matched against 2.2M jobs with the native kernels
usage: bench_native.py N_SYN N_FULL OUT.json
"""
import ctypes, glob, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import polars as pl
import scipy.sparse as sp

ROOT = os.environ.get("REPO_ROOT", os.getcwd())
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
DAY = "2026-12-07"
N_SYN = int(sys.argv[1]); N_FULL = int(sys.argv[2]); OUT = sys.argv[3]
THREADS = [1, 2, 4, 6, 8, 12]
CAP = 96
LOG = {}


def say(k, v):
    LOG[k] = v
    print(k, json.dumps(v, default=float), flush=True)
    json.dump(LOG, open(OUT, "w"), indent=1, default=float)


# ---------------- native libs ----------------
def load_lib(path, prefix):
    L = ctypes.CDLL(path)
    P = ctypes.c_void_p
    getattr(L, prefix + "_load_dict").restype = P
    getattr(L, prefix + "_load_dict").argtypes = [ctypes.c_char_p]
    getattr(L, prefix + "_parse_batch").argtypes = [P, P, P, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, P, P, P, P]
    getattr(L, prefix + "_score").argtypes = [ctypes.c_int64, P, P, P, P, P, P, P, P, P, P, ctypes.c_int64, P, P, P, P,
                                              ctypes.c_int64, ctypes.c_int64, P, ctypes.c_int, ctypes.c_int, P, P]
    if prefix == "fp":  # the Rust kernel also takes optional stats and per-job bonus arrays (null = off)
        getattr(L, prefix + "_score").argtypes += [P, P]
    return L




def ptr(a): return a.ctypes.data_as(ctypes.c_void_p)


def native_parse(name, texts, threads, mode=3):
    L, p = LIBS[name]
    bs = [t.encode("utf-8") for t in texts]
    offs = np.zeros(len(bs) + 1, np.int64); offs[1:] = np.cumsum([len(b) for b in bs])
    buf = np.frombuffer(b"".join(bs), np.uint8) if bs else np.zeros(1, np.uint8)
    n = len(bs)
    oy = np.empty(n, np.float32); os_ = np.empty(n, np.int8); ol = np.empty(n, np.int8)
    on = np.zeros(n, np.int32); ok = np.full(n * CAP, -1, np.int32)
    t = time.perf_counter()
    getattr(L, p + "_parse_batch")(DICTS[name], ptr(buf), ptr(offs), n, threads, mode, CAP, ptr(oy), ptr(os_), ptr(ol), ptr(on), ptr(ok))
    dt = time.perf_counter() - t
    sk = [ok[i * CAP:i * CAP + min(on[i], CAP)].tolist() for i in range(n)]
    return dt, oy, os_, ol, sk


SIDS = json.load(open(os.path.join(HERE, "skills_dict.json"), encoding="utf-8"))["sids"]
SID_IX = {s: i for i, s in enumerate(SIDS)}
LIBS, DICTS = {}, {}

# ---------------- python reference ----------------
from ml.slices.onboard_user.parse import parse_resume
from ml.slices.onboard_user import profile as PR
from ml.core.skill_matcher import SkillMatcher
from ml.core.contracts import STAGES
_SM = None


def py_one(t, mode=3):
    global _SM
    y = st = lv = None; sk = []
    if mode & 1:
        r = parse_resume(t); y = PR.exp_years(r); stn = PR.infer_stage(r); st = STAGES.index(stn); lv = PR.infer_level(r, stn)
    if mode & 2:
        if _SM is None: _SM = SkillMatcher.load()
        sk = sorted({SID_IX[s] for s, _, _ in _SM.extract(t) if s in SID_IX})
    return y, st, lv, sk


def py_chunk(args):
    texts, mode = args
    return [py_one(t, mode) for t in texts]



def main():
    global LIBS, DICTS

    LIBS = {"rust": (load_lib(os.path.join(HERE, "fastparse", "target", "release", "fastparse.dll"), "fp"), "fp"),
            "cpp": (load_lib(os.path.join(HERE, "cpp", "fastparse_cpp.dll"), "cp"), "cp")}
    DICTS = {}
    for name, (L, p) in LIBS.items():
        t = time.perf_counter()
        DICTS[name] = getattr(L, p + "_load_dict")(os.path.join(HERE, "skills_dict.json").encode())
        say(f"dict_load_s.{name}", round(time.perf_counter() - t, 2))

    # ---------------- synthetic resumes ----------------
    rng = np.random.default_rng(11)
    jt = pl.read_parquet(os.path.join(ROOT, f"corpus/jobs_corpus_{DAY}.parquet"), columns=["uid", "title"])
    lvl = pl.read_parquet(os.path.join(ROOT, f"features/job_level_{DAY}.parquet"), columns=["uid", "level"])
    skl = pl.read_parquet(os.path.join(ROOT, f"features/job_skills_{DAY}.parquet"), columns=["uid", "surface"])
    sk_by = skl.group_by("uid").agg(pl.col("surface").unique().head(14))
    pool_jobs = jt.join(sk_by, on="uid").join(lvl, on="uid", how="left").filter(pl.col("surface").list.len() >= 3)
    PJ_T = pool_jobs["title"].to_list(); PJ_S = pool_jobs["surface"].to_list(); PJ_U = pool_jobs["uid"].to_list()
    MONS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    PREFIX = ["", "", "", "Senior ", "Lead ", "Junior ", "Associate ", "Intern - ", "Staff "]


    def dstr(y, style):
        yi, mi = int(y), int((y % 1) * 12)
        return [f"{MONS[mi]} {yi}", f"{yi}", f"{MONS[mi]}. {yi}", f"{MONS[mi].upper()} {yi}"][style]


    def gen(n, seed=0):
        """Varied resumes: 0-3 roles (job / internship / student society), mixed date styles and separators, education
        range or graduation year, skills from the seed job's own mentions; header block on a third of them."""
        r = np.random.default_rng(seed)
        seeds = r.integers(0, len(PJ_T), n)
        out = []
        for i, s in enumerate(seeds):
            skills = list(PJ_S[s]); r.shuffle(skills)
            grad = 2027.5 - r.choice([0, 0.5, 1, 2, 4, 7, 12], p=[.15, .1, .2, .2, .15, .12, .08])
            lines = []
            if r.random() < 0.33:
                lines += [f"user_id: syn{seed}_{i}", f"country: IN", ""]
            lines += [f"Person {i}", "", r.choice(["EDUCATION", "Education", "Academic Background:"])]
            style = r.integers(0, 4); sep = r.choice([" – ", " - ", " to ", "—"])
            lines.append(f"B.Tech, Some University, {dstr(grad - 4, style)}{sep}{dstr(grad, style)}" if r.random() < 0.8
                         else f"B.Sc, College, {int(grad)}")
            lines += ["", r.choice(["EXPERIENCE", "Work Experience", "Professional Experience"])]
            t = grad
            for k in range(r.integers(0, 4)):
                kind = r.choice(["job", "intern", "student"], p=[.6, .3, .1])
                a = t + r.uniform(0, 0.3); b = min(a + r.uniform(0.25, 4), 2026.9)
                if a >= 2026.8: break
                end = "Present" if b >= 2026.85 else dstr(b, style)
                title = PJ_T[s] if k == 0 else PJ_T[r.integers(0, len(PJ_T))]
                pre = {"job": r.choice(PREFIX[:7]), "intern": "Intern - ", "student": "Secretary, Coding Club - "}[kind]
                lines.append(f"Acme {k}, {pre}{title}, {dstr(a, style)}{sep}{end}")
                lines.append(f"- Built things with {', '.join(skills[k * 2:k * 2 + 3])}")
                t = b
            lines += ["", "PROJECTS", f"Project {i}", f"- Used {', '.join(skills[6:9])}", "", "SKILLS", ", ".join(skills[:10])]
            out.append("\n".join(lines))
        return out


    eval_files = sorted(glob.glob(os.path.join(ROOT, "eval", "users", "**", "*.txt"), recursive=True))
    EVAL = [open(f, encoding="utf-8").read() for f in eval_files]
    t = time.perf_counter(); SYN = gen(N_SYN, 1); say("gen_python_us_per_resume", round(1e6 * (time.perf_counter() - t) / N_SYN, 1))

    # ---------------- 1. fidelity ----------------
    for setname, texts in [("eval_467", EVAL), (f"synthetic_{N_SYN}", SYN)]:
        t = time.perf_counter(); ref = [py_one(x) for x in texts]; tpy = time.perf_counter() - t
        say(f"python_single_us_per_resume.{setname}", round(1e6 * tpy / len(texts), 1))
        for name in LIBS:
            dt, oy, os_, ol, sk = native_parse(name, texts, 1)
            yok = np.mean([(r[0] is None and np.isnan(y)) or (r[0] is not None and not np.isnan(y) and abs(r[0] - y) <= 0.011)
                           for r, y in zip(ref, oy)])
            sok = np.mean([r[1] == s for r, s in zip(ref, os_)]); lok = np.mean([r[2] == l for r, l in zip(ref, ol)])
            kok = np.mean([r[3] == s for r, s in zip(ref, sk)])
            jac = np.mean([len(set(r[3]) & set(s)) / max(len(set(r[3]) | set(s)), 1) for r, s in zip(ref, sk)])
            bad = [i for i, (r, s) in enumerate(zip(ref, sk)) if r[3] != s][:3]
            ybad = [i for i, (r, y) in enumerate(zip(ref, oy)) if not ((r[0] is None and np.isnan(y)) or (r[0] is not None and not np.isnan(y) and abs(r[0] - y) <= 0.011))][:3]
            say(f"fidelity.{setname}.{name}", {"years_same": round(float(yok), 4), "stage_same": round(float(sok), 4),
                "level_same": round(float(lok), 4), "skills_exact_same": round(float(kok), 4), "skills_jaccard": round(float(jac), 4),
                "us_per_resume_1thread": round(1e6 * dt / len(texts), 1), "speedup_vs_python": round(tpy / dt, 1),
                "skill_diff_examples": [{"py_only": sorted(set(SIDS[x] for x in set(ref[i][3]) - set(sk[i]))),
                                         "native_only": sorted(set(SIDS[x] for x in set(sk[i]) - set(ref[i][3])))} for i in bad],
                "years_diff_examples": [(ref[i][0], float(oy[i])) for i in ybad]})

    # planted-skill recall (truth = the seed job's own skill mentions placed in the text)
    # ---------------- 2. speed: parse ----------------
    BIG = SYN * max(1, 100_000 // len(SYN))
    BIG = BIG[:100_000]
    for name in LIBS:
        for mode, label in [(1, "rules"), (2, "skills"), (3, "both")]:
            res = {}
            for th in THREADS:
                dt = native_parse(name, BIG, th, mode)[0]
                res[th] = round(1e6 * dt / len(BIG), 2)
            say(f"parse_us_per_resume.{name}.{label}", {"by_threads": res, "speedup_12_vs_1": round(res[1] / res[12], 1),
                                                       "resumes_per_s_peak": int(1e6 / min(res.values()))})
        bres = {}
        for bsz in [100, 1_000, 10_000, 100_000]:
            chunks = [BIG[i:i + bsz] for i in range(0, 100_000, bsz)][: max(1, 20_000 // bsz) if bsz < 10_000 else None]
            tot = sum(native_parse(name, c, 12)[0] for c in chunks); n = sum(len(c) for c in chunks)
            bres[bsz] = round(1e6 * tot / n, 2)
        say(f"parse_batch_size_us_per_resume.{name}.12threads", bres)

    for procs in [6, 12]:
        sub = BIG[:24_000]
        t = time.perf_counter()
        with Pool(procs) as pp:
            pp.map(py_chunk, [(sub[:2], 3)] * procs * 4)      # warm: each worker builds its skill automaton first
            t = time.perf_counter()
            pp.map(py_chunk, [(sub[i:i + 500], 3) for i in range(0, len(sub), 500)])
        say(f"python_pool_us_per_resume.{procs}procs", round(1e6 * (time.perf_counter() - t) / len(sub), 1))

    # ---------------- 3. jobs layout ----------------
    del BIG
    jobs = pl.read_parquet(os.path.join(ROOT, f"corpus/jobs_corpus_{DAY}.parquet"), columns=["uid", "country", "posted", "salary_max"])
    from ml.slices.daily_match.jobs import age_days_expr
    J = (jobs.join(pl.read_parquet(os.path.join(ROOT, f"features/job_level_{DAY}.parquet"), columns=["uid", "level"]), on="uid", how="left")
         .join(pl.read_parquet(os.path.join(ROOT, f"features/job_structure_{DAY}.parquet"), columns=["uid", "exp_min"]), on="uid", how="left")
         .join(pl.read_parquet(os.path.join(ROOT, f"features/job_location_{DAY}.parquet"), columns=["uid", "mode"]), on="uid", how="left")
         .join(pl.read_parquet(os.path.join(ROOT, f"features/job_archetypes_{DAY}.parquet"), columns=["uid", "arch_ids"]), on="uid", how="left")
         .join(pl.read_parquet(os.path.join(ROOT, f"features/job_pay_est_{DAY}.parquet"), columns=["uid", "q50"]), on="uid", how="left")
         .unique("uid", keep="first", maintain_order=True)
         .with_columns(age_days_expr(DAY), pl.col("salary_max").cast(pl.Float32, strict=False).alias("smax")))
    NJ = J.height
    cc_codes = J["country"].fill_null("??")
    ccv = cc_codes.unique().sort(); cc_map = {c: i for i, c in enumerate(ccv.to_list())}
    A = {"level": J["level"].fill_null(-1).to_numpy().astype(np.int8),
         "exp": J["exp_min"].fill_null(-1).to_numpy().astype(np.float32),
         "age": J["age_days"].fill_null(9999).clip(0, 32000).to_numpy().astype(np.int16),
         "cc": cc_codes.replace_strict(cc_map, return_dtype=pl.UInt16).to_numpy(),
         "remote": J["mode"].fill_null("").str.starts_with("remote").to_numpy(),
         "pay": J["q50"].fill_null(J["smax"]).fill_null(np.nan).to_numpy().astype(np.float32),
         "node": J["arch_ids"].list.first().fill_null(65535).to_numpy().astype(np.uint16)}
    # job skills in the same id space as the resume parser (skills_dict ids)
    js = pl.read_parquet(os.path.join(ROOT, f"features/job_skills_{DAY}.parquet"), columns=["uid", "skill_id"]).unique()
    js = js.join(J.select("uid").with_row_index("row"), on="uid").with_columns(
        pl.col("skill_id").replace_strict(SID_IX, default=-1, return_dtype=pl.Int32).alias("col")).filter(pl.col("col") >= 0)
    X = sp.csr_matrix((np.ones(js.height, np.float32), (js["row"].to_numpy(), js["col"].to_numpy())), shape=(NJ, len(SIDS)))
    X.sum_duplicates()
    cc_l = np.where(A["remote"], 4095, A["cc"]).astype(np.int64)
    key = A["node"].astype(np.int64) * 4096 + cc_l
    o = np.argsort(key, kind="stable")
    L = {k: np.ascontiguousarray(v[o]) for k, v in A.items()}; XL = X[o]; KL = key[o]
    NNZ = np.diff(XL.indptr).astype(np.float32)
    jptr, jidx = XL.indptr.astype(np.int64), XL.indices.astype(np.int32)
    pay_ref = float(np.nanpercentile(A["pay"], 95))
    W = np.array([1.0, 0.3, 0.3, 0.5, pay_ref], np.float32)
    uid_row = dict(zip(J["uid"].to_list(), range(NJ)))
    say("jobs", {"n": NJ, "skills_nnz": int(X.nnz)})

    def users_from(texts, seeds_uid, name="rust", threads=12):
        dt, oy, os_, ol, sk = native_parse(name, texts, threads)
        rows = np.array([uid_row.get(u, 0) for u in seeds_uid])
        uptr = np.zeros(len(sk) + 1, np.int64); uptr[1:] = np.cumsum([len(s) for s in sk])
        uidx = np.array([x for s in sk for x in s], np.int32)
        return dt, {"ptr": uptr, "idx": uidx, "lvl": np.clip(ol, 0, 6).astype(np.int8), "yrs": np.nan_to_num(oy).astype(np.float32),
                    "node": A["node"][rows], "cc": A["cc"][rows]}

    def groups(U):
        k = U["node"].astype(np.int64) * 100_000 + U["cc"].astype(np.int64)     # (node, country); level is a filter
        order = np.argsort(k, kind="stable"); ks = k[order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); gptr = np.r_[starts, len(ks)].astype(np.int64)
        g_n = len(starts); sl = np.zeros(4 * g_n, np.int64)
        for g in range(g_n):
            u = order[starts[g]]; n_, c = int(U["node"][u]), int(U["cc"][u])
            k1, k2 = n_ * 4096 + c, n_ * 4096 + 4095
            sl[4 * g:4 * g + 2] = np.searchsorted(KL, [k1, k1 + 1]); sl[4 * g + 2:4 * g + 4] = np.searchsorted(KL, [k2, k2 + 1])
        return g_n, sl, gptr, order.astype(np.int32)

    def native_score(name, U, G, threads, k=50):
        g_n, sl, gptr, gmem = G
        Lb, p = LIBS[name]
        oi = np.empty(len(gmem) * k, np.int32); osc = np.empty(len(gmem) * k, np.float32)
        t = time.perf_counter()
        getattr(Lb, p + "_score")(g_n, ptr(sl), ptr(gptr), ptr(gmem), ptr(jptr), ptr(jidx), ptr(L["age"]), ptr(L["exp"]),
                                  ptr(L["level"]), ptr(L["pay"]), ptr(NNZ), NJ, ptr(U["ptr"]), ptr(U["idx"]), ptr(U["lvl"]),
                                  ptr(U["yrs"]), len(U["lvl"]), len(SIDS), ptr(W), k, threads, ptr(oi), ptr(osc),
                                  *((None, None) if p == "fp" else ()))
        return time.perf_counter() - t, oi.reshape(-1, k), osc.reshape(-1, k)

    def py_score(U, G, max_groups, k=50):
        g_n, sl, gptr, gmem = G
        Usk = sp.csr_matrix((np.ones(len(U["idx"]), np.float32), U["idx"], U["ptr"]), shape=(len(U["lvl"]), len(SIDS)))
        out = {}; n_users = 0
        t = time.perf_counter()
        for g in range(min(g_n, max_groups)):
            mem = gmem[gptr[g]:gptr[g + 1]]; lv, yr = U["lvl"][mem].astype(np.int32), U["yrs"][mem]
            idxs, scs = [], []
            for a, b in (sl[4 * g:4 * g + 2], sl[4 * g + 2:4 * g + 4]):
                if b <= a: continue
                jl = L["level"][a:b].astype(np.int32)
                ok = (L["age"][a:b] <= 30) & (L["exp"][a:b] <= yr.max() + 1.0) & ((jl < 0) | ((jl >= lv.min() - 1) & (jl <= lv.max() + 1)))
                ix = np.flatnonzero(ok)
                if not len(ix): continue
                ov = (XL[a:b][ix] @ Usk[mem].T).toarray()
                pay = np.nan_to_num(L["pay"][a:b][ix] / np.float32(pay_ref))
                s = (W[0] * ov / np.sqrt(np.maximum(NNZ[a:b][ix], 1))[:, None] + (W[1] * pay + W[2] * np.exp(-L["age"][a:b][ix] / np.float32(14)))[:, None]
                     - W[3] * np.abs(jl[ix][:, None] - lv[None, :]) * (jl[ix] >= 0)[:, None])
                s = np.where(L["exp"][a:b][ix][:, None] <= yr[None, :] + 1.0, s, -np.inf)
                idxs.append(ix + a); scs.append(s)
            n_users += len(mem)
            if not idxs: continue
            ix = np.concatenate(idxs); s = np.vstack(scs); kk = min(k, len(ix))
            p_ = np.argpartition(-s, kk - 1, axis=0)[:kk]
            for j, u in enumerate(range(gptr[g], gptr[g + 1])):
                col = s[p_[:, j], j]; out[u] = set(ix[p_[:, j]][np.isfinite(col)].tolist())
        return time.perf_counter() - t, n_users, out

    # ---------------- 4. scoring: fidelity + speed on N_SYN users ----------------
    seeds_uid = [PJ_U[i] for i in np.random.default_rng(1).integers(0, len(PJ_U), N_SYN)]  # gen(seed=1) seeds
    _, U = users_from(SYN, [PJ_U[s] for s in np.random.default_rng(1).integers(0, len(PJ_T), N_SYN)])
    G = groups(U)
    say("groups.synthetic", {"users": N_SYN, "groups": int(G[0]), "users_per_group_p50": float(np.median(np.diff(G[2]))),
                             "max": int(np.diff(G[2]).max())})
    tp, nu, ref = py_score(U, G, 10**9)
    say("score.python_scipy", {"users": nu, "ms_per_user": round(1000 * tp / nu, 3)})
    for name in LIBS:
        res = {}
        for th in THREADS:
            dt, oi, osc = native_score(name, U, G, th)
            res[th] = round(1000 * dt / len(G[3]), 4)
        same = np.mean([len(ref[u] & set(oi[u][oi[u] >= 0].tolist())) / max(len(ref[u]), 1) for u in ref])
        say(f"score.{name}", {"ms_per_user_by_threads": res, "speedup_1thread_vs_python": round((1000 * tp / nu) / res[1], 1),
                              "speedup_12_vs_1": round(res[1] / res[12], 1), "top50_same_as_python": round(float(same), 4)})

    # ---------------- 5. full run ----------------
    if N_FULL:
        t = time.perf_counter(); FULL = gen(N_FULL, 7); tg = time.perf_counter() - t
        fseeds = [PJ_U[s] for s in np.random.default_rng(7).integers(0, len(PJ_T), N_FULL)]
        txt_gb = sum(len(x) for x in FULL) / 1e9
        for name in LIBS:
            t0 = time.perf_counter()
            dpar, U = users_from(FULL, fseeds, name, 12)
            t1 = time.perf_counter(); G = groups(U); t2 = time.perf_counter()
            dsc, oi, _ = native_score(name, U, G, 12)
            say(f"full_run.{name}", {"resumes": N_FULL, "text_gb": round(txt_gb, 2), "generate_python_s": round(tg, 1),
                                    "parse_s": round(dpar, 1), "encode+marshal_s": round(t1 - t0 - dpar, 1),
                                    "group_s": round(t2 - t1, 1), "score_s": round(dsc, 1), "groups": int(G[0]),
                                    "users_per_group_p50": float(np.median(np.diff(G[2]))),
                                    "users_with_50_picks": round(float(np.mean(oi[:, -1] >= 0)), 3),
                                    "total_native_s": round(dpar + dsc, 1)})
            del U, oi


if __name__ == "__main__":
    main()
