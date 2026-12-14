"""C11 LightGBM lambdarank: training rows from the matcher's own feature function, LOUO experiments, final fit.

  uv run python -m ml.slices.daily_match.train build --what dev  [--ann]   # tune users' pools on dev (hand labels)
  uv run python -m ml.slices.daily_match.train build --what rsyn [--ann]   # rsyn:* pools on the full corpus (C10 labels)
  uv run python -m ml.slices.daily_match.train experiments [--ann]          # LOUO over the 7 tune users -> results json
  uv run python -m ml.slices.daily_match.train fit --variant <name> [--ann] # final model -> cache/ranker/lgbm_<day>.txt

Rows come from `Matcher.match_group(..., keep_all_for=users)`: the `full` frame holds every feature of
`ranker.pool_features` for the user's filtered pool, exactly what serving scores. Labeled jobs that are not in the pool
are injected (`Matcher.inject`, group score 0, flagged `injected`) so they can be trained on; evaluation ranks only the
real pool (injected rows dropped), with the ideal DCG from all of the user's labels (as evaluate does).
Held-out users (evaluate.run.HELD_OUT) are never built, trained or tuned on: their golden files are not even opened.
Hyper-parameters are fixed priors (small trees, fixed rounds), not searched.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import polars as pl

from ml.core import contracts
from ml.slices.daily_match import profiles as P
from ml.slices.daily_match import ranker as R
from ml.slices.daily_match.config import CFG

DAY = contracts.DAY
OUT = R.MODEL_DIR
HELD_OUT = frozenset({"hypo:nl_sre_senior", "hypo:pl_qa_auto", "hypo:ca_ios_mid", "hypo:sg_data_scientist",
                      "hypo:gb_security_senior"})    # = evaluate.run.HELD_OUT (asserted in tests)
RSYN_PROFILES = "features/dev/user_profiles_rsyn_{day}.parquet"
LLM_LABELS = "features/pair_labels_{day}.parquet"
LLM_CKPT = "cache/label_pairs/ckpt_v3/part_*.parquet"
LLM_PAIRS = "cache/label_pairs/pairs.parquet"
GATED_W = 0.5          # weight of C10 pairs that the user's hard gates would remove (never served, still informative)
N_NEG = 150            # unlabeled in-pool jobs sampled per hand-labeled user as grade 0 (evaluate counts them as 0)
PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05, num_leaves=15,
              min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=4, seed=0, deterministic=True, force_row_wise=True)
ROUNDS = {"hand": 150, "llm": 300, "finetune": 100}


def _p(name, ann):
    return os.path.join(OUT, f"{name}{'_ann' if ann else ''}_{DAY}.parquet")


# ------------------------------------------------------------------ labels
def hand_labels() -> pl.DataFrame:
    """Golden + pool labels of the tune users only (held-out files are skipped by name, never read)."""
    from ml.slices.evaluate import gold
    skip = {h.replace(":", "_") for h in HELD_OUT}
    files = [f for f in sorted(glob.glob("eval/golden/*.json")) if not any(s in os.path.basename(f) for s in skip)]
    lab = gold.load_labels(files).select("user_id", "uid", "grade")
    assert not lab["user_id"].is_in(list(HELD_OUT)).any()
    return lab.sort("grade", descending=True).unique(["user_id", "uid"], keep="first")


def llm_labels() -> pl.DataFrame:
    p = LLM_LABELS.format(day=DAY)
    df = pl.read_parquet(p) if os.path.exists(p) else pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(LLM_CKPT))])
    return df.select("user_id", "uid", pl.col("grade").cast(pl.Int8),
                     (pl.col("p1") + 2 * pl.col("p2") + 3 * pl.col("p3")).alias("exp_grade"), "stratum")


# ------------------------------------------------------------------ rows from the matcher
def build(what: str, ann: bool) -> str:
    from ml.slices.daily_match.match import Matcher
    CFG["ann"] = ann
    CFG["explore_slots"] = 0
    CFG["ranker"] = "linear"
    dev = what == "dev"
    if dev:
        users = P.load_users(dev=True).filter(~pl.col("user_id").is_in(list(HELD_OUT)))
        lab = hand_labels()
    else:                         # every sampled C10 pair (grades are joined at training time: the labeler may still run)
        users = P.normalize_users(pl.read_parquet(RSYN_PROFILES.format(day=DAY)))
        lab = pl.read_parquet(LLM_PAIRS).select("user_id", "uid", "stratum", pl.lit(None, pl.Int8).alias("grade"))
    lab = lab.filter(pl.col("user_id").is_in(users["user_id"].implode()))
    t0 = time.perf_counter()
    m = Matcher(dev=dev, verbose=False)
    print(f"[train] matcher {'dev' if dev else 'full'} loaded in {time.perf_counter() - t0:.0f}s, ann={m.ann is not None}")
    uidx = pl.DataFrame({"uid": m.uid, "doc": np.arange(m.n, dtype=np.int64)})
    j = lab.join(uidx, on="uid", how="inner")
    print(f"[train] labels {lab.height}, in corpus {j.height}")
    m.inject = {u: g["doc"].to_numpy() for (u,), g in j.group_by(["user_id"])}
    m.inject_ungated = not dev        # C10 pairs were sampled without the user's gates: keep them, flagged `gated`
    rows = users.to_dicts()
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(P.group_key(r), []).append(r)
    if m.ann is not None:
        light = ("user_id", "level", "arch_ids", "arch_w", "target_text", "query_text")
        print("[train] encode", m.prepare_queries({k: [{c: u[c] for c in light} for u in v] for k, v in groups.items()}))
    frames = []
    keep_lab = lab.select("user_id", "uid", "grade", *(["stratum"] if not dev else []))
    for gi, (gk, ms) in enumerate(groups.items()):
        _, _, fulls, _ = m.match_group(gk, ms, keep_all_for={u["user_id"] for u in ms})
        for uid_, full in fulls.items():
            f = full.with_columns(pl.lit(uid_).alias("user_id"),
                                  pl.col("uid").is_in(list(m.injected.get(uid_, ()))).alias("injected"),
                                  pl.col("uid").is_in(list(m.gated.get(uid_, ()))).alias("gated"))
            f = f.join(keep_lab.filter(pl.col("user_id") == uid_).drop("user_id"), on="uid", how="left")
            if not dev:                     # C10 users: only the sampled pairs are kept
                f = f.filter(pl.col("stratum").is_not_null()).drop("grade")
            frames.append(f.select("user_id", "uid", "rank", "injected", "gated", *(["grade"] if dev else ["stratum"]),
                                   *R.FEATURES))
        if (gi + 1) % 20 == 0:
            print(f"[train] {gi + 1}/{len(groups)} groups, {time.perf_counter() - t0:.0f}s", flush=True)
    df = pl.concat(frames)
    os.makedirs(OUT, exist_ok=True)
    p = _p(f"rows_{what}", ann)
    df.write_parquet(p)
    print(f"[train] {df.height} rows, {df['user_id'].n_unique()} users, labeled/sampled {df['grade' if dev else 'stratum'].is_not_null().sum()} "
          f"(injected {df['injected'].sum()}) -> {p}")
    return p


def llm_rows(ann: bool, gated_w: float | None = None) -> pl.DataFrame | None:
    """rsyn pool rows joined with the C10 grades available now (final parquet, else the labeler's checkpoints).
    Row weight w: 1, or gated_w for pairs the user's hard gates would have removed (0 = drop them)."""
    rp = _p("rows_rsyn", ann)
    if not os.path.exists(rp):
        return None
    gw = GATED_W if gated_w is None else gated_w
    return (pl.read_parquet(rp).join(llm_labels().select("user_id", "uid", "grade"), on=["user_id", "uid"], how="inner")
            .with_columns(pl.when(pl.col("gated")).then(pl.lit(gw)).otherwise(pl.lit(1.0)).alias("w"))
            .filter(pl.col("w") > 0).sort("user_id", maintain_order=True))


# ------------------------------------------------------------------ metrics
def ndcg10(scores: np.ndarray, uids: list, labels: dict) -> float:
    """Gain 2^g - 1, unlabeled 0, ideal from all the user's labels (evaluate's definition), no diversification."""
    top = np.argsort(-scores, kind="stable")[:10]
    dcg = sum((2 ** labels.get(uids[i], 0) - 1) / np.log2(r + 2) for r, i in enumerate(top))
    ideal = sum((2 ** g - 1) / np.log2(r + 2) for r, g in enumerate(sorted(labels.values(), reverse=True)[:10]))
    return float(dcg / ideal) if ideal else float("nan")


def _hand_train_rows(dev: pl.DataFrame, users, seed=0) -> pl.DataFrame:
    """Labeled rows (pool or injected) + up to N_NEG unlabeled pool rows per user as grade 0."""
    out = []
    for u in users:
        d = dev.filter(pl.col("user_id") == u)
        lab = d.filter(pl.col("grade").is_not_null())
        unl = d.filter(pl.col("grade").is_null() & ~pl.col("injected"))
        unl = unl.sample(min(N_NEG, unl.height), seed=seed).with_columns(pl.lit(0, pl.Int8).alias("grade"))
        out.append(pl.concat([lab, unl], how="diagonal_relaxed"))
    return pl.concat(out, how="diagonal_relaxed").sort("user_id", maintain_order=True)


def _ds(df: pl.DataFrame, weight: float = 1.0):
    df = df.sort("user_id", maintain_order=True)
    X = df.select(R.FEATURES).to_numpy().astype(np.float32)
    y = df["grade"].cast(pl.Int32).to_numpy()
    grp = df.group_by("user_id", maintain_order=True).len()["len"].to_numpy()
    w = weight * (df["w"].to_numpy().astype(np.float32) if "w" in df.columns else np.ones(len(y), np.float32))
    return X, y, grp, w


def train(parts: list[tuple[pl.DataFrame, float]], rounds: int, monotone=False, init_model=None, offset=0.0):
    """offset > 0: boost from offset * day0 (init_score), so the trees learn corrections to the day-0 score;
    predict with predict(X) + offset * day0 (ranker.LgbmRanker reads `day0_offset` from the meta)."""
    import lightgbm as lgb
    Xs, ys, gs, ws = zip(*[_ds(d, w) for d, w in parts if d.height])
    params = dict(PARAMS)
    if monotone:
        params["monotone_constraints"] = [R.MONOTONE.get(f, 0) for f in R.FEATURES]
        params["monotone_constraints_method"] = "advanced"
    X = np.vstack(Xs)
    ds = lgb.Dataset(X, np.concatenate(ys), group=np.concatenate(gs), weight=np.concatenate(ws),
                     feature_name=R.FEATURES, free_raw_data=False,
                     init_score=offset * X[:, R.FEATURES.index("day0")] if offset else None)
    params["day0_offset"] = offset
    b = lgb.train({k: v for k, v in params.items() if k != "day0_offset"}, ds, num_boost_round=rounds,
                  init_model=init_model)
    b.day0_offset = offset
    return b, params


def predict(b, X: np.ndarray) -> np.ndarray:
    return b.predict(X) + getattr(b, "day0_offset", 0.0) * X[:, R.FEATURES.index("day0")]


# name -> (hand rows, C10 rows, mode, monotone, day0 offset). Offset 2 is a prior (day0 spans ~0-4, so trees of
# learning rate 0.05 can re-order within its typical gaps), not searched.
VARIANTS = {
    "hand": (True, False, "joint", False, 0.0), "hand_mono": (True, False, "joint", True, 0.0),
    "hand_resid": (True, False, "joint", True, 2.0),
    "llm": (False, True, "joint", False, 0.0), "llm_mono": (False, True, "joint", True, 0.0),
    "llm_resid": (False, True, "joint", True, 2.0),
    "joint": (True, True, "joint", False, 0.0), "joint_mono": (True, True, "joint", True, 0.0),
    "joint_resid": (True, True, "joint", True, 2.0),
    "finetune": (True, True, "finetune", False, 0.0), "finetune_mono": (True, True, "finetune", True, 0.0),
}
LABEL = {"hand": "(i) hand only", "llm": "(ii) C10 LLM only", "joint": "(iii-a) C10 + hand x{w} joint",
         "finetune": "(iii-b) C10 pretrain -> hand finetune"}


def train_variant(variant: str, dev: pl.DataFrame, users: list, llm, hand_w: float):
    use_hand, use_llm, mode, mono, off = VARIANTS[variant]
    tr = _hand_train_rows(dev, users) if use_hand else None
    if mode == "finetune":
        b0, _ = train([(llm, 1.0)], ROUNDS["llm"], monotone=mono)
        return train([(tr, 1.0)], ROUNDS["finetune"], monotone=mono, init_model=b0)
    parts = ([(llm, 1.0)] if use_llm else []) + ([(tr, hand_w if use_llm else 1.0)] if use_hand else [])
    return train(parts, ROUNDS["llm" if use_llm else "hand"], monotone=mono, offset=off)


def experiments(ann: bool, hand_w: float = 5.0, variants=None, gated_w=None) -> dict:
    """nDCG@10 per tune user on the user's real pool (pre-diversification). Variants with hand rows: leave one tune
    user out (train on 6). C10-only variants: one model, never sees a tune user's labels."""
    dev = pl.read_parquet(_p("rows_dev", ann))
    llm = llm_rows(ann, gated_w)
    lab = hand_labels()
    users = sorted(dev["user_id"].unique().to_list())
    labels = {u: dict(zip(g["uid"].to_list(), g["grade"].to_list())) for (u,), g in lab.group_by(["user_id"])}
    pools = {u: dev.filter((pl.col("user_id") == u) & ~pl.col("injected")) for u in users}
    X = {u: pools[u].select(R.FEATURES).to_numpy().astype(np.float32) for u in users}
    uids = {u: pools[u]["uid"].to_list() for u in users}
    res = {"day0 linear": {u: ndcg10(X[u][:, R.FEATURES.index("day0")], uids[u], labels[u]) for u in users}}
    variants = variants or [v for v in VARIANTS if llm is not None or not VARIANTS[v][1]]
    if llm is not None:
        print(f"[exp] C10 rows {llm.height} over {llm['user_id'].n_unique()} users")
    for v in variants:
        use_hand = VARIANTS[v][0]
        if use_hand:
            r = {}
            for u in users:
                b, _ = train_variant(v, dev, [x for x in users if x != u], llm, hand_w)
                r[u] = ndcg10(predict(b, X[u]), uids[u], labels[u])
        else:
            b, _ = train_variant(v, dev, users, llm, hand_w)
            r = {u: ndcg10(predict(b, X[u]), uids[u], labels[u]) for u in users}
        res[v] = r
    table = {k: {"macro": round(float(np.nanmean(list(r.values()))), 4), **{u: round(x, 4) for u, x in r.items()}}
             for k, r in res.items()}
    out = {"day": DAY, "ann": ann, "users": users, "hand_weight": hand_w, "n_neg": N_NEG, "rounds": ROUNDS,
           "params": PARAMS, "variants": {k: VARIANTS[k] for k in variants},
           "gated_w": GATED_W if gated_w is None else gated_w,
           "llm_rows": 0 if llm is None else llm.height,
           "llm_users": 0 if llm is None else llm["user_id"].n_unique(), "louo_ndcg10": table}
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"louo{'_ann' if ann else ''}_{DAY}.json")
    json.dump(out, open(p, "w"), indent=1)
    short = {u: u.split(":")[1][:10] for u in users}
    print("| variant | macro | " + " | ".join(short.values()) + " |")
    for k, r in table.items():
        print(f"| {k} | {r['macro']:.3f} | " + " | ".join(f"{r[u]:.3f}" for u in users) + " |")
    print(f"-> {p}")
    return out


def fit(variant: str, ann: bool, hand_w: float = 5.0) -> str:
    """Final model on all 7 tune users (+ C10 rows) -> cache/ranker/lgbm_<day>.txt + .meta.json (features, LOUO,
    mean |SHAP| per feature from LightGBM's built-in TreeSHAP, latency per 1000 rows)."""
    dev = pl.read_parquet(_p("rows_dev", ann))
    users = sorted(dev["user_id"].unique().to_list())
    llm = llm_rows(ann) if VARIANTS[variant][1] else None
    b, params = train_variant(variant, dev, users, llm, hand_w)
    os.makedirs(OUT, exist_ok=True)
    path = R.model_path(DAY)
    b.save_model(path)
    X = dev.select(R.FEATURES).to_numpy().astype(np.float32)
    contrib = b.predict(X, pred_contrib=True)[:, :-1]
    shap = dict(sorted(((f, round(float(v), 4)) for f, v in zip(R.FEATURES, np.abs(contrib).mean(0))),
                       key=lambda x: -x[1]))
    Xl = X[:1000]
    t = time.perf_counter()
    for _ in range(20):
        predict(b, Xl)
    lat = (time.perf_counter() - t) / 20 * 1000 * 1000 / max(len(Xl), 1)
    lp = os.path.join(OUT, f"louo{'_ann' if ann else ''}_{DAY}.json")
    meta = {"features": R.FEATURES, "variant": variant, "ann": ann, "params": params,
            "day0_offset": VARIANTS[variant][4], "hand_weight": hand_w, "train_users": users,
            "held_out_excluded": sorted(HELD_OUT), "llm_rows": 0 if llm is None else llm.height,
            "mean_abs_shap_trees": shap, "latency_ms_per_1000_rows": round(lat, 3),
            "louo": json.load(open(lp)).get("louo_ndcg10") if os.path.exists(lp) else None}
    json.dump(meta, open(path.replace(".txt", ".meta.json"), "w"), indent=1)
    print(f"[fit] {variant} -> {path}  latency {lat:.2f} ms / 1000 rows\n mean |SHAP| (trees): {shap}")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "experiments", "fit"])
    ap.add_argument("--what", choices=["dev", "rsyn"], default="dev")
    ap.add_argument("--ann", action="store_true")
    ap.add_argument("--variant", default="joint")
    ap.add_argument("--hand-weight", type=float, default=5.0)
    ap.add_argument("--gated-w", type=float, default=None, help=f"weight of gated C10 pairs (default {GATED_W})")
    ap.add_argument("--variants", default=None, help="comma list for experiments (default: all available)")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.what, a.ann)
    elif a.cmd == "experiments":
        experiments(a.ann, a.hand_weight, a.variants.split(",") if a.variants else None, a.gated_w)
    else:
        fit(a.variant, a.ann, a.hand_weight)


if __name__ == "__main__":
    main()
