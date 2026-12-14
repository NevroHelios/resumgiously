"""C10 offline labeler: synthetic technical users -> (user, job) pairs -> 0-3 grades from a local LLM.

  uv run python -m ml.slices.label_pairs.run users [--n 400]        # LLM-written resumes -> eval/users/synthetic_tech/
  uv run python -m ml.slices.label_pairs.run pairs [--per-user 60]  # stratified candidates -> cache/label_pairs/pairs.parquet
  uv run python -m ml.slices.label_pairs.run calibrate --variant v1 # real:demo golden + top candidates -> eval/calib_*.json
  uv run python -m ml.slices.label_pairs.run label --variant v2     # all pairs -> features/pair_labels_<day>.parquet

Offline only (never at match time). Every step resumes: resumes already on disk are skipped, labels are checkpointed
per chunk of users under cache/label_pairs/ckpt_<variant>/. Progress goes to logs/label_pairs.log.
"""
import argparse
import glob
import json
import logging
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import polars as pl

from ml.core import contracts
from . import gen_users, llm, metrics, prompts, sample

LOG = "logs/label_pairs.log"
CACHE = "cache/label_pairs"
PAIRS = f"{CACHE}/pairs.parquet"
CALIB_PAIRS = f"{CACHE}/calib_pairs.parquet"
EVAL_DIR = "ml/slices/label_pairs/eval"
GOLDEN = f"eval/golden/demo_top10_{contracts.DAY}.json"
DEMO = "eval/users/real_demo.txt"
JD_TOKENS = 700

log = logging.getLogger("label_pairs")


def setup_log():
    os.makedirs("logs", exist_ok=True)
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
        for h in (logging.FileHandler(LOG, encoding="utf-8"), logging.StreamHandler()):
            h.setFormatter(fmt)
            log.addHandler(h)


# ---------------------------------------------------------------- users
def cmd_users(a):
    os.makedirs(gen_users.OUT_DIR, exist_ok=True)
    specs = [s for s in gen_users.sample_specs(a.n, seed=a.seed) if not os.path.exists(gen_users.file_path(s["user_id"]))]
    log.info(f"users: {len(specs)} of {a.n} resumes to write")
    if not specs:
        return
    model, tok = llm.load()
    t0, done, failed, toks = time.time(), 0, [], 0
    queue = [(s, 0) for s in specs]
    while queue:
        batch, queue = queue[:a.batch], queue[a.batch:]
        prompts_ = [llm.chat(tok, gen_users.SYSTEM, gen_users.persona_prompt(s)) for s, _ in batch]
        outs = llm.generate(model, tok, prompts_, max_new_tokens=1100, seed=batch[0][0]["seed"] + 7919 * batch[0][1])
        for (s, tries), o in zip(batch, outs):
            toks += len(tok.encode(o, add_special_tokens=False))
            c = gen_users.clean(o)
            if c is None:
                (queue.append((s, tries + 1)) if tries < 2 else failed.append(s["user_id"]))
                continue
            with open(gen_users.file_path(s["user_id"]), "w", encoding="utf-8", newline="\n") as f:
                f.write(gen_users.render(s, *c, llm.MODEL_HF))
            done += 1
        el = time.time() - t0
        log.info(f"users: {done}/{len(specs)} written, {len(failed)} failed, {toks / el:.0f} gen tok/s, {el / 60:.1f} min")
    log.info(f"users: done {done}, failed {failed}")


def load_resumes(folder=gen_users.OUT_DIR):
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        txt = open(p, encoding="utf-8").read()
        uid = next(l.split(":", 1)[1].strip() for l in txt.split("\n") if l.startswith("user_id:"))
        out[uid] = txt
    return out


# ---------------------------------------------------------------- pairs
def golden_uids():
    g = json.load(open(GOLDEN, encoding="utf-8"))
    return {r["uid"]: r["grade"] for k in ("top10", "runners_up") for r in g[k]}


def cmd_pairs(a):
    t0 = time.time()
    jobs = sample.tech_jobs(rebuild=a.rebuild)
    log.info(f"pairs: {jobs.height:,} gradeable non-restricted technical jobs ({time.time() - t0:.0f}s)")
    ret = sample.Retriever(jobs)
    log.info(f"pairs: retriever ready ({time.time() - t0:.0f}s)")
    users = load_resumes()
    uids = jobs["uid"].to_numpy()
    rng = np.random.default_rng(a.seed)
    rows = []
    ids = list(users)
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        for u, ranked in zip(chunk, ret.fused([sample.query_text(users[u]) for u in chunk])):
            n_top, n_mid = 20, max(0, a.per_user - 20 - a.n_random)
            for j, s in sample.stratify(ranked, jobs.height, rng, n_top=n_top, n_mid=n_mid, n_rand=a.n_random):
                rows.append((u, uids[j], s))
    pairs = pl.DataFrame(rows, schema={"user_id": pl.String, "uid": pl.String, "stratum": pl.String}, orient="row")
    pairs.write_parquet(PAIRS)
    log.info(f"pairs: {pairs.height:,} pairs for {len(users)} users -> {PAIRS}; strata "
             f"{dict(pairs['stratum'].value_counts().iter_rows())} ({time.time() - t0:.0f}s)")
    # calibration set for real:demo: the 18 golden jobs + top fused candidates that are not golden
    gold = golden_uids()
    ranked = ret.fused([sample.query_text(open(DEMO, encoding="utf-8").read())])[0]
    top = [uids[j] for j in ranked if uids[j] not in gold][:a.n_demo]
    calib = pl.DataFrame({"user_id": "real:demo", "uid": list(gold) + top,
                          "stratum": ["golden"] * len(gold) + ["demo_top"] * len(top)})
    calib.write_parquet(CALIB_PAIRS)
    hits = [i for i, j in enumerate(ranked[:200]) if uids[j] in gold]
    log.info(f"calib pairs: {calib.height} ({len(gold)} golden, {len(top)} demo_top); golden ranks in fused top-200: {hits}")


# ---------------------------------------------------------------- labeling
def job_texts(uids, scorer):
    """uid -> job block (JD truncated to JD_TOKENS). Golden jobs may be outside the cached tech set, so read the corpus."""
    cols = ["uid", "title", "company", "location", "country", "remote", "employment_type", "description"]
    df = pl.scan_parquet(contracts.CORPUS).filter(pl.col("uid").is_in(list(set(uids)))).select(cols).collect()
    df = df.unique("uid")
    return {r["uid"]: prompts.job_block(r, scorer.truncate(r["description"] or "", JD_TOKENS)) for r in df.iter_rows(named=True)}


def score_user(scorer, tok, variant, resume, uids, texts):
    pre, _ = llm.split_chat(tok, prompts.SYSTEM, prompts.user_prefix(variant, resume), "X")
    sufs = [llm.split_chat(tok, prompts.SYSTEM, "", prompts.job_suffix(texts[u]))[1] for u in uids]
    return scorer.score(pre, sufs)


def cmd_calibrate(a):
    model, tok = llm.load()
    scorer = llm.Scorer(model, tok, batch=a.batch)
    calib = pl.read_parquet(CALIB_PAIRS)
    texts = job_texts(calib["uid"].to_list(), scorer)
    resume = open(DEMO, encoding="utf-8").read()
    res = {}
    for v in a.variant.split(","):
        t0 = time.time()
        probs, mass = score_user(scorer, tok, v, resume, calib["uid"].to_list(), texts)
        el = time.time() - t0
        df = calib.with_columns(pl.Series("grade", probs.argmax(1).astype(np.int8)),
                                *[pl.Series(f"p{k}", probs[:, k]) for k in range(4)],
                                pl.Series("eg", metrics.expected_grade(probs)), pl.Series("mass", mass))
        gold = golden_uids()
        g = df.filter(pl.col("stratum") == "golden").with_columns(pl.col("uid").replace_strict(gold).alias("gold"))
        o = df.filter(pl.col("stratum") == "demo_top")
        r = dict(variant=v, model=llm.MODEL_HF, n=df.height, seconds=round(el, 1), pairs_per_s=round(df.height / el, 2),
                 digit_mass_min=round(float(mass.min()), 3),
                 golden=dict(spearman_eg=round(metrics.spearman(g["eg"], g["gold"]), 3),
                             kappa_quadratic=round(metrics.weighted_kappa(g["grade"], g["gold"]), 3),
                             kappa_linear=round(metrics.weighted_kappa(g["grade"], g["gold"], weights="linear"), 3),
                             exact=round(float((g["grade"] == g["gold"]).mean()), 3),
                             mean_eg=round(float(g["eg"].mean()), 3),
                             confusion={f"gold{k}": dict(g.filter(pl.col("gold") == k)["grade"].value_counts()
                                                         .sort("grade").iter_rows()) for k in (1, 2, 3)},
                             rows=[(rw["gold"], int(rw["grade"]), round(rw["eg"], 2)) for rw in g.iter_rows(named=True)]),
                 demo_top=dict(grade_dist=dict(o["grade"].value_counts().sort("grade").iter_rows()),
                               mean_eg=round(float(o["eg"].mean()), 3)),
                 auc_golden_vs_top=round(_auc(g["eg"].to_numpy(), o["eg"].to_numpy()), 3))
        res[v] = r
        log.info("calibrate " + json.dumps(r))
        os.makedirs(EVAL_DIR, exist_ok=True)
        df.write_parquet(f"{EVAL_DIR}/calib_demo_{v}.parquet")
        json.dump(r, open(f"{EVAL_DIR}/calib_demo_{v}.json", "w"), indent=1)


def _auc(pos, neg):
    """P(golden job scores above an unlabelled top candidate): golden jobs were hand-picked as the best fits."""
    if not len(pos) or not len(neg):
        return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def cmd_label(a):
    pairs = pl.read_parquet(PAIRS)
    users = load_resumes()
    ck = f"{CACHE}/ckpt_{a.variant}"
    os.makedirs(ck, exist_ok=True)
    done = set()
    for p in glob.glob(f"{ck}/*.parquet"):
        done |= set(pl.read_parquet(p, columns=["user_id"])["user_id"].unique().to_list())
    todo = [u for u in pairs["user_id"].unique(maintain_order=True).to_list() if u not in done]
    if a.max_users:
        todo = todo[:a.max_users]
    log.info(f"label[{a.variant}]: {len(done)} users done, {len(todo)} to go, {pairs.height:,} pairs total")
    model_name = f"{llm.MODEL_HF}|{a.variant}"
    if todo:
        model, tok = llm.load()
        scorer = llm.Scorer(model, tok, batch=a.batch)
        jobs = sample.tech_jobs()
        need = pairs.filter(pl.col("user_id").is_in(todo))
        t0, n_done = time.time(), 0
        for c0 in range(0, len(todo), a.chunk):
            chunk = todo[c0:c0 + a.chunk]
            sub = need.filter(pl.col("user_id").is_in(chunk))
            jt = jobs.filter(pl.col("uid").is_in(sub["uid"].unique().to_list()))
            texts = {r["uid"]: prompts.job_block(r, scorer.truncate(r["description"] or "", JD_TOKENS))
                     for r in jt.iter_rows(named=True)}
            parts = []
            for u in chunk:
                s = sub.filter(pl.col("user_id") == u)
                probs, mass = score_user(scorer, tok, a.variant, users[u], s["uid"].to_list(), texts)
                parts.append(s.with_columns(pl.Series("grade", probs.argmax(1).astype(np.int8)),
                                            *[pl.Series(f"p{k}", probs[:, k]) for k in range(4)],
                                            pl.Series("mass", mass), pl.lit(model_name).alias("model")))
            out = pl.concat(parts)
            out.write_parquet(f"{ck}/part_{c0 // a.chunk + len(done):05d}_{chunk[0].replace(':', '_')}.parquet")
            n_done += out.height
            el = time.time() - t0
            rate = n_done / el
            left = need.height - n_done
            log.info(f"label[{a.variant}]: +{out.height} pairs ({len(chunk)} users), {n_done:,}/{need.height:,} this run, "
                     f"{rate:.2f} pairs/s, ETA {left / rate / 60:.0f} min, grades {dict(out['grade'].value_counts().sort('grade').iter_rows())}")
    allp = pl.concat([pl.read_parquet(p) for p in sorted(glob.glob(f"{ck}/*.parquet"))])
    if a.max_users and allp["user_id"].n_unique() < pairs["user_id"].n_unique():
        log.info(f"label[{a.variant}]: partial run ({allp.height:,} pairs); not writing the contract table")
        return
    path = contracts.write(allp, "pair_labels")
    dist = dict(allp["grade"].value_counts().sort("grade").iter_rows())
    by = allp.group_by("stratum").agg(pl.col("grade").cast(pl.Float32).mean().alias("mean_grade"), pl.len()).sort("stratum")
    log.info(f"label[{a.variant}]: wrote {allp.height:,} rows -> {path}; grade dist {dist}; by stratum {by.rows()}; "
             f"min digit mass {allp['mass'].min():.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("users"); p.add_argument("--n", type=int, default=400); p.add_argument("--batch", type=int, default=12)
    p.add_argument("--seed", type=int, default=7)
    p = sp.add_parser("pairs"); p.add_argument("--per-user", type=int, default=60); p.add_argument("--n-random", type=int, default=15)
    p.add_argument("--n-demo", type=int, default=60); p.add_argument("--seed", type=int, default=11)
    p.add_argument("--rebuild", action="store_true")
    p = sp.add_parser("calibrate"); p.add_argument("--variant", default="v1"); p.add_argument("--batch", type=int, default=4)
    p = sp.add_parser("label"); p.add_argument("--variant", required=True); p.add_argument("--batch", type=int, default=4)
    p.add_argument("--chunk", type=int, default=10); p.add_argument("--max-users", type=int, default=0)
    a = ap.parse_args(argv)
    setup_log()
    {"users": cmd_users, "pairs": cmd_pairs, "calibrate": cmd_calibrate, "label": cmd_label}[a.cmd](a)


if __name__ == "__main__":
    main()
