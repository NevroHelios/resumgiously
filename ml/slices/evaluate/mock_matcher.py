"""Mock group matcher for the load test: validates plumbing and gives a realistic order of magnitude for the
group-level top-k plus per-user filtering. It is NOT the real C9/C11 (no BM25, no ANN index, no ranker features).

Per group:  random query vector . 117k x 64 job matrix  -> Polars top_k(1000)  (stands in for retrieval + RRF)
Per user:   level window, country-or-remote, remote_only filters on the group's 1000, plus a per-user score jitter
            (stands in for the per-user ranker), then top 3.
Plugin contract (any matcher module can follow it):
  setup(context: dict) -> None        optional, called once per worker before the first group
  match_group(group_key: str, users_df: pl.DataFrame) -> pl.DataFrame   rows in the `matches` contract schema
"""
import threading
import zlib

import numpy as np
import polars as pl

N_JOBS, DIM, TOP_N, K = 117_000, 64, 1000, 3
DATE = "2026-12-07"
_STATE: dict = {}
_LOCK = threading.Lock()


def setup(context: dict | None = None):
    """Build the random job table once per process. context: n_jobs, dim, country_share {code: p}, seed."""
    context = context or {}
    with _LOCK:
        if _STATE:
            return
        rng = np.random.default_rng(context.get("seed", 7))
        n, d = context.get("n_jobs", N_JOBS), context.get("dim", DIM)
        share = context.get("country_share") or {"US": 0.4, "DE": 0.3, "IN": 0.3}
        codes = list(share)
        p = np.array([share[c] for c in codes], dtype=float)
        _STATE.update(
            emb=rng.standard_normal((n, d), dtype=np.float32) / np.sqrt(d),
            level=rng.choice(7, size=n, p=[.08, .25, .27, .2, .1, .07, .03]).astype(np.int8),
            country=rng.choice(len(codes), size=n, p=p / p.sum()).astype(np.int16),
            remote=rng.random(n) < 0.15,
            codes={c: i for i, c in enumerate(codes)},
        )


def match_group(group_key: str, users_df: pl.DataFrame) -> pl.DataFrame:
    if not _STATE:
        setup()
    s = _STATE
    rng = np.random.default_rng(zlib.crc32(group_key.encode()))
    q = rng.standard_normal(s["emb"].shape[1]).astype(np.float32)
    scores = s["emb"] @ q
    cand = (pl.DataFrame({"score": scores}).with_row_index("j").top_k(TOP_N, by="score"))
    j = cand["j"].to_numpy()
    cs = cand["score"].to_numpy()
    jl, jc, jr = s["level"][j], s["country"][j], s["remote"][j]

    ul = users_df["level"].to_numpy().astype(np.int16)
    lo = users_df["level_lo"].to_numpy().astype(np.int16)
    hi = users_df["level_hi"].to_numpy().astype(np.int16)
    uc = users_df["country"].replace_strict(s["codes"], default=-1, return_dtype=pl.Int16).to_numpy()
    ro = users_df["remote_only"].to_numpy()
    uids = users_df["user_id"].cast(pl.String).to_numpy()

    out_u, out_j, out_s, out_r = [], [], [], []
    for a in range(0, len(ul), 4096):
        b = a + 4096
        ok = ((jl[None, :] >= (ul[a:b] + lo[a:b])[:, None]) & (jl[None, :] <= (ul[a:b] + hi[a:b])[:, None])
              & ((jc[None, :] == uc[a:b, None]) | jr[None, :]) & (~ro[a:b, None] | jr[None, :]))
        sc = np.where(ok, cs[None, :] + 0.05 * rng.standard_normal(ok.shape, dtype=np.float32), -np.inf)
        top = np.argpartition(-sc, K, axis=1)[:, :K]
        ts = np.take_along_axis(sc, top, axis=1)
        order = np.argsort(-ts, axis=1)
        top, ts = np.take_along_axis(top, order, axis=1), np.take_along_axis(ts, order, axis=1)
        keep = np.isfinite(ts)
        rows, cols = np.nonzero(keep)
        out_u.append(uids[a:b][rows])
        out_j.append(j[top[rows, cols]])
        out_s.append(ts[rows, cols])
        out_r.append(cols + 1)
    n = sum(len(x) for x in out_u)
    if n == 0:
        return pl.DataFrame(schema={"user_id": pl.String, "date": pl.String, "rank": pl.Int8, "uid": pl.String,
                                    "score": pl.Float32, "reasons": pl.String})
    return pl.DataFrame({
        "user_id": np.concatenate(out_u), "date": DATE, "rank": np.concatenate(out_r).astype(np.int8),
        "uid": pl.Series(np.concatenate(out_j)).cast(pl.String), "score": np.concatenate(out_s).astype(np.float32),
        "reasons": "mock",
    })


def sleep_match_group(group_key: str, users_df: pl.DataFrame, base_s=0.005, per_user_s=2e-6) -> pl.DataFrame:
    """Even cheaper mock: sleeps a + b*n_users. Use to test the harness without CPU load."""
    import time
    time.sleep(base_s + per_user_s * users_df.height)
    return users_df.select(pl.col("user_id").cast(pl.String), date=pl.lit(DATE), rank=pl.lit(1, pl.Int8),
                           uid=pl.lit("j0"), score=pl.lit(0.0, pl.Float32), reasons=pl.lit("sleep"))
