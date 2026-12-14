"""C11 ranker: one feature function for serving and training, the day-0 linear score, and the LightGBM lambdarank model.

`pool_features(m, u, ix, gsc, loc, gp)` is THE feature computation. `Matcher.rank_user` calls it on every user's
filtered pool at serving time, and `train.py` (same folder) builds its training rows from the `full` frames that
`rank_user` returns (`keep_all`), so training and serving read the same numbers (no train/serve skew).
Missing inputs degrade to NaN or 0 instead of failing: no embeddings -> `ann_cos`/`ann_rank` NaN; no C6 tables ->
`arch` 0, `filler` NaN; no C2 exp_min -> `exp_gap` NaN; no own query -> `bm25_own` 0, `bm25_rank` NaN.

Scorer selection: CFG["ranker"] = "linear" (day-0 weights) | "lgbm" (model in cache/ranker/; falls back to linear
with a warning if the model file is missing, LightGBM is not installed, or the model's feature list differs).
"""
import json
import os
import time
import warnings

import numpy as np

from ml.slices.daily_match import profiles as P
from ml.slices.daily_match.config import CFG

# order = the model's column order; changing it requires retraining (the model meta stores the list and is checked)
FEATURES = [
    "day0",          # the day-0 linear score itself (the model starts from it)
    "retrieval",     # normalised weighted RRF of the user's lists (group rank, own BM25, own ANN)
    "group_rank",    # log2(1 + rank) of the job in the group/local list fusion (injected/top-up docs rank last)
    "bm25_own",      # user's own BM25 score / pool max (0 without a query)
    "bm25_rank",     # log2(1 + rank) by own BM25 (NaN when 0 / no query)
    "ann_cos",       # user's own embedding cosine (NaN without an embedding for the job or user)
    "ann_rank",      # log2(1 + rank) by own cosine (NaN when missing)
    "coverage",      # share of the user's core skills in the job
    "cov_n",         # number of core skills hit
    "title",         # target role named in the title (idf-weighted)
    "arch",          # cosine of user and job archetype mixes
    "exp",           # experience fit in [0, 1]
    "exp_gap",       # exp_min - user years (NaN when the JD states none)
    "lang",          # 0 when a required language is missing
    "level_fit",     # day-0 level fit (confidence-blended)
    "level_gap",     # job level - user level (raw)
    "level_conf",    # confidence of the job level
    "loc_fit",       # location fit (in country 1, remote 1/0.6, countries_ok 0.9, visa 0.25)
    "remote",        # any remote mode
    "fresh",         # exp(-age / tau)
    "filler",        # C6 filler score (NaN without job_archetypes)
    "has_salary",
    "city",          # round 2: the user's named metro (1), unknown city (0.8), other city in country (0.4); remote = 1
    "conflict",      # round 2: title names another occupation (trainer, recruiter, sales ...) not in the user's target
    "must",          # round 5: share of the job's must-have skills the user has (neutral when few are named)
    "unverified",    # round 5: employer has no verified careers source
    "red_flag",      # round 5: scam cues on a verified employer's posting
]
# monotone variant: more fit never hurts, more missing years never helps
MONOTONE = {"level_fit": 1, "exp": 1, "loc_fit": 1, "exp_gap": -1}
LINEAR_KEYS = {"retrieval": "retrieval", "coverage": "coverage", "level": "level_fit", "location": "loc_fit",
               "fresh": "fresh", "title": "title", "arch": "arch", "exp": "exp", "lang": "lang",
               "city": "city", "conflict": "conflict",
               # round 5/6: these were computed in fit_features but missing here, so they never reached the main score
               "must": "must", "unverified": "unverified", "red_flag": "red_flag", "filler": "filler"}
MODEL_DIR = "cache/ranker"


def _rank_log(score: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """log2(1 + rank) by descending score among valid entries; NaN elsewhere."""
    out = np.full(len(score), np.nan, np.float32)
    pos = np.flatnonzero(valid)
    if len(pos):
        o = pos[np.argsort(-score[pos], kind="stable")]
        out[o] = np.log2(2 + np.arange(len(o))).astype(np.float32)
    return out


def linear_score(F: dict) -> np.ndarray:
    w = CFG["weights"]
    return sum(np.float32(w[k]) * np.nan_to_num(F[c], nan=0.0) for k, c in LINEAR_KEYS.items()).astype(np.float32)


def pool_features(m, u: dict, ix: np.ndarray, gsc: np.ndarray, loc: np.ndarray, gp=None,
                  base_retr: np.ndarray | None = None) -> tuple[dict, dict]:
    """Every C11 feature over the user's filtered pool ix (gsc: group score, loc: location fit from user_filter,
    base_retr: the retrieval feature when per-user rescoring is off, i.e. group bm25 / max).
    -> (features {name: float32 array, in FEATURES order}, aux for reasons/personal lists: hits, core, cov_mode,
    own_bm, own_cos)."""
    n = len(ix)
    core = m.core_skills(u, ix, gsc)
    cov, hits, cov_mode = m.coverage(u, ix, core)
    if CFG["user_rescore"]:
        t = time.perf_counter()
        retr, own_bm, own_cos = m.user_lists(u, ix, gsc, gp)
        m.rescore_s += time.perf_counter() - t
        m.rescore_n += 1
    else:
        retr = base_retr if base_retr is not None else np.zeros(n, np.float32)
        own_bm, own_cos = np.zeros(n, np.float32), np.full(n, np.nan, np.float32)
    ex = m.fit_features(u, ix)
    lvl = m.level_fit(u, ix)
    bmax = float(own_bm.max()) if n else 0.0
    cos_ok = np.isfinite(own_cos)
    F = {
        "retrieval": retr.astype(np.float32),
        "group_rank": _rank_log(np.asarray(gsc, np.float64), np.ones(n, bool)),
        "bm25_own": (own_bm / bmax if bmax > 0 else np.zeros(n)).astype(np.float32),
        "bm25_rank": _rank_log(own_bm, own_bm > 0),
        "ann_cos": own_cos.astype(np.float32),
        "ann_rank": _rank_log(np.nan_to_num(own_cos, nan=-np.inf), cos_ok),
        "coverage": cov.astype(np.float32),
        "cov_n": hits.sum(1).astype(np.float32) if hits.size else np.zeros(n, np.float32),
        "title": ex["title"], "arch": ex["arch"], "exp": ex["exp"],
        "exp_gap": (m.exp_min[ix] - P.exp_years(u)).astype(np.float32),
        "lang": ex["lang"], "city": ex["city"], "conflict": ex["conflict"],
        "level_fit": lvl.astype(np.float32),
        "level_gap": (m.level[ix] - int(u["level"])).astype(np.float32),
        "level_conf": m.level_conf[ix].astype(np.float32),
        "loc_fit": np.asarray(loc, np.float32),
        "remote": m.remote_any[ix].astype(np.float32),
        "fresh": m.fresh[ix].astype(np.float32),
        "filler": m.filler[ix] if m.filler is not None else np.full(n, np.nan, np.float32),
        "has_salary": m.has_salary[ix].astype(np.float32),
    }
    F.update(must=ex["must"], unverified=ex["unverified"], red_flag=ex["red_flag"])
    F["day0"] = linear_score(F)
    if u.get("roles_explicit"):            # roles the user picked are an instruction: title weighs x title_explicit_mult
        mult = CFG["title_explicit_mult"]
        t = np.nan_to_num(F["title"])
        # the same rule for every field: with enough jobs titled like the user's roles, jobs whose title names none
        # of them rank below those (a resume's text match must not outrank the roles asked for); with few, nothing
        # is demoted and the app says so (web: role_hits banner)
        # roles that name role-graph nodes: the graph scope is the tier, however few jobs are in it
        graph = CFG.get("role_graph") and hasattr(m, "graph_scope") and m.graph_scope(u)[0] is not None
        if graph or (CFG["role_tier_min_hits"] and int((t >= 0.5).sum()) >= CFG["role_tier_min_hits"]):
            F["day0"] = F["day0"] - CFG["role_tier_pen"] * (t < CFG["role_tier_below"])
        F["day0"] = F["day0"] + (mult - 1.0) * CFG["weights"]["title"] * np.nan_to_num(F["title"])
    if CFG["min_core_hits"]:               # fewer core-skill hits than this: to the bottom (never in the top k)
        F["day0"] = F["day0"] - 10.0 * (F["cov_n"] < CFG["min_core_hits"])
    F = {k: F[k] for k in FEATURES}
    return F, {"hits": hits, "core": core, "cov_mode": cov_mode, "own_bm": own_bm, "own_cos": own_cos}


def matrix(F: dict) -> np.ndarray:
    return np.column_stack([F[k] for k in FEATURES]).astype(np.float32) if len(F["day0"]) else \
        np.zeros((0, len(FEATURES)), np.float32)


class LgbmRanker:
    """A saved LightGBM booster + its meta (feature list). score() returns higher = better."""

    def __init__(self, path: str):
        import lightgbm as lgb
        meta = json.load(open(path.replace(".txt", ".meta.json"), encoding="utf-8"))
        if meta.get("features") != FEATURES:
            raise ValueError(f"model {path} was trained on other features: retrain")
        self.booster = lgb.Booster(model_file=path)
        self.meta, self.path = meta, path

    def score(self, F: dict) -> np.ndarray:
        if not len(F["day0"]):
            return np.zeros(0, np.float32)
        off = float(self.meta.get("day0_offset") or 0.0)      # residual models boost from offset * day0
        return (self.booster.predict(matrix(F), num_threads=1) + off * F["day0"]).astype(np.float32)


def model_path(day: str) -> str:
    return os.path.join(MODEL_DIR, f"lgbm_{day}.txt")


_CACHE: dict = {}


def scorer(day: str):
    """-> callable(F) -> score, by CFG["ranker"]. lgbm falls back to linear (with a warning) when unusable."""
    kind = CFG.get("ranker", "linear")
    if kind == "linear":
        # day0 = linear score + per-user adjustments (picked-role title boost, core-hit floor); recomputing
        # linear_score here dropped those (round 8's min_core_hits variants were no-ops because of it)
        return lambda F: F["day0"] if "day0" in F else linear_score(F)
    path = CFG.get("ranker_model") or model_path(day)
    if path not in _CACHE:
        try:
            _CACHE[path] = LgbmRanker(path).score
        except Exception as e:                      # missing file / lightgbm / feature drift: never break the nightly run
            warnings.warn(f"ranker 'lgbm' unusable ({e}); using the day-0 linear score")
            _CACHE[path] = linear_score
    return _CACHE[path]
