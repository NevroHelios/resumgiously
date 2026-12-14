"""C6 skill families + role archetypes -> contract tables `archetypes`, `job_archetypes` (+ skills_dict.family).

  uv run python -m ml.slices.archetypes.run --dev [--k 120] [--select-k 60,120,200 [--select-only]]   # fit on dev
  uv run python -m ml.slices.archetypes.run [--chunk 200000]                              # apply saved model to full corpus

--dev   C6a: Leiden families on the dev skill co-occurrence PMI graph -> skills_dict (dev) gets `family`.
        C6b: fit MiniBatchNMF on dev, save the model to cache/archetypes/, transform every dev job, write both tables.
        --select-k fits each k twice (2 seeds) and logs stability / coherence / title purity to eval/k_select.json.
full    loads the saved model and transforms the full corpus in uid chunks (no refit); families from the model are
        written into the full skills_dict only with --write-families (the skills slice owns that file's build).
"""
import argparse
import json
import os
import re
import time

import numpy as np
import polars as pl
import scipy.sparse as sp

from ml.core import contracts
from . import families as FAM, features as F, model as M

HERE = os.path.dirname(__file__)
EVAL = os.path.join(HERE, "eval")
_TITLE_NORM = re.compile(r"(?i)\s*\((?:[mwfdhxo]\s*/\s*){1,3}[mwfdhxo]\)|\s*\(all genders?\)|\s*\(gn\)")


def norm_title(t):
    return re.sub(r"\s+", " ", _TITLE_NORM.sub("", t or "")).strip().lower()


def load_inputs(dev, uids=None):
    js = contracts.read("job_skills", dev=dev)
    jobs = pl.scan_parquet(contracts.corpus_path(dev)).select("uid", "title")
    if uids is not None:
        js, jobs = js.filter(pl.col("uid").is_in(uids)), jobs.filter(pl.col("uid").is_in(uids))
    jobs = jobs.collect().with_columns(tokens=pl.col("title").map_elements(F.title_tokens, return_dtype=pl.List(pl.String)))
    return js.collect(), jobs


def job_filler(tf, fam_map, uids):
    t = tf.join(fam_map, on="skill_id", how="left").group_by("uid").agg(
        n=pl.col("skill_id").n_unique(), nf=pl.col("family").drop_nulls().n_unique())
    t = pl.DataFrame({"uid": uids}).join(t, on="uid", how="left").fill_null(0)
    return FAM.filler_score(t["n"].to_numpy(), t["nf"].to_numpy()), t["n"].to_numpy()


def summarize(W, H, vocab, jobs, level, k, top_jobs=200):
    names = dict(pl.read_parquet(contracts.path("skills_dict", dev=True)).select("skill_id", "name").iter_rows())
    ns = len(vocab.skills)
    tot = W.sum(axis=1, keepdims=True)
    S = np.divide(W, tot, out=np.zeros_like(W), where=tot > 0)
    dom = S.argmax(axis=1)
    nonempty = tot.ravel() > 0
    titles = np.array([norm_title(t) for t in jobs["title"].to_list()], dtype=object)
    lvl_dom = jobs.select("uid").join(level.select("uid", "domain"), on="uid", how="left")["domain"].fill_null("other").to_numpy()
    rows = []
    for a in range(k):
        h = H[a]
        sk = [i for i in np.argsort(-h[:ns])[:10] if h[i] > 0.02]
        tk = [i for i in np.argsort(-h[ns:])[:10] if h[ns + i] > 0.02]
        # titles/domain from the jobs this archetype DOMINATES, most loaded first (falls back to top-loaded jobs)
        mine = np.flatnonzero((dom == a) & nonempty)
        idx = mine[np.argsort(-S[mine, a])][:top_jobs] if len(mine) >= 5 else np.argsort(-S[:, a])[:top_jobs]
        tt = pl.Series("t", titles[idx]).value_counts(sort=True).head(10)["t"].to_list() if len(idx) else []
        domain = "other"
        if len(idx):
            d = pl.Series("d", lvl_dom[idx]).value_counts(sort=True).filter(pl.col("d") != "other")
            if d.height and d["count"][0] >= 0.25 * len(idx):   # majority C16 domain of its top jobs, ignoring 'other'
                domain = d["d"][0]
        rows.append(dict(arch_id=a, domain=domain,
                         top_skills=[names.get(vocab.skills[i], vocab.skills[i]) for i in sk],
                         top_title_tokens=[vocab.tokens[i] for i in tk],
                         top_titles=tt, share=float((dom[nonempty] == a).mean()),
                         mean_w=float(S[nonempty, a].mean()), n_dominant=int((dom[nonempty] == a).sum())))
    return pl.DataFrame(rows)


def select_k(X, fitw, B, ns, ks, titles_norm):
    out = []
    for k in ks:
        t0 = time.time()
        H1 = M.fit_nmf(X, k, seed=0, fit_weights=fitw)
        t1 = time.time()
        H2 = M.fit_nmf(X, k, seed=1, fit_weights=fitw)
        st_mean, st_p10 = M.stability(H1, H2)
        coh, n_coh = M.coherence(H1, B, ns)
        W = M.transform(X, H1)
        pur = M.title_purity(W, titles_norm)
        r = dict(k=k, fit_s=round(t1 - t0, 1), stability_mean=round(st_mean, 3), stability_p10=round(st_p10, 3),
                 skill_npmi=round(coh, 3), n_scored=n_coh, title_purity=round(pur, 3))
        print(r, flush=True)
        out.append(r)
    return out


def dev_run(a):
    t0 = time.time()
    js, jobs = load_inputs(True)
    level = contracts.read("job_level", dev=True, lazy=False)
    uids = jobs["uid"].to_list()
    print(f"inputs: {jobs.height} jobs, {js.height} skill hits ({time.time() - t0:.1f}s)", flush=True)

    # ---- C6a families
    pairs = js.select("uid", "skill_id").unique()
    fam, fstats = FAM.skill_families(pairs)
    print("families:", fstats, flush=True)
    fam_map = fam.select("skill_id", "family")
    sd = contracts.read("skills_dict", dev=True, lazy=False)
    sd2 = sd.drop("family").join(fam_map, on="skill_id", how="left")
    contracts.write(sd2, "skills_dict", dev=True)   # same rows, `family` filled; skills slice ignores the column

    # ---- C6b features
    tf = F.skill_tf(js)
    filler, n_sk = job_filler(tf, fam_map, uids)
    vocab = F.Vocab.fit(tf, jobs, jobs.height)
    X, n_in = vocab.rows(uids, tf, jobs["tokens"].to_list())
    fitw = (0.6 + 0.4 * (1 - filler)).astype(np.float32)
    fallback = n_sk < F.MIN_SKILLS
    empty = np.asarray(X.getnnz(axis=1)) == 0
    print(f"X {X.shape} nnz {X.nnz}; fallback(<{F.MIN_SKILLS} skills) {fallback.mean():.3f}; empty rows {empty.mean():.3f} "
          f"({time.time() - t0:.1f}s)", flush=True)
    os.makedirs(EVAL, exist_ok=True)

    titles_norm = np.array([norm_title(t) for t in jobs["title"].to_list()], dtype=object)
    if a.select_k:   # on a row sample: each fit is ~2 min on the full dev matrix while ingest jobs hog the CPU
        rs = np.random.default_rng(0).choice(X.shape[0], min(a.select_sample, X.shape[0]), replace=False)
        Xs = X[rs]
        B = (Xs[:, :len(vocab.skills)] > 0).astype(np.float32).tocsc()
        res = select_k(Xs, fitw[rs], B, len(vocab.skills), [int(x) for x in a.select_k.split(",")], titles_norm[rs])
        json.dump(dict(sample=len(rs), results=res), open(os.path.join(EVAL, "k_select.json"), "w"), indent=1)
        if a.select_only:
            return

    t1 = time.time()
    H = M.fit_nmf(X, a.k, seed=0, fit_weights=fitw)
    t2 = time.time()
    W = M.transform(X, H)
    t3 = time.time()
    print(f"fit k={a.k} {t2 - t1:.1f}s, transform {t3 - t2:.1f}s", flush=True)
    ids, ws = M.top_mix(W)
    ja = pl.DataFrame({"uid": uids, "arch_ids": ids, "arch_w": ws, "filler": filler},
                      schema={"uid": pl.String, "arch_ids": pl.List(pl.UInt16), "arch_w": pl.List(pl.Float32),
                              "filler": pl.Float32})
    summ = summarize(W, H, vocab, jobs, level, a.k)
    contracts.write(ja, "job_archetypes", dev=True)
    contracts.write(summ, "archetypes", dev=True)
    M.save(H, vocab, a.k, contracts.DAY, meta=dict(
        families={r[0]: r[1] for r in fam_map.drop_nulls().iter_rows()},
        domains=summ["domain"].to_list(), fitted_on="dev", n_jobs=jobs.height))
    summ.write_parquet(os.path.join(EVAL, "archetypes_full_dev.parquet"))
    fam_names = FAM.family_names(fam, dict(sd.select("skill_id", "name").iter_rows()))

    stats = dict(jobs=jobs.height, k=a.k, fit_s=round(t2 - t1, 1), transform_s=round(t3 - t2, 1),
                 fallback_share=round(float(fallback.mean()), 4), empty_share=round(float(empty.mean()), 4),
                 filler_ge_0_5=round(float((filler >= 0.5).mean()), 4), mean_archetypes_per_job=round(
                     float(np.mean([len(x) for x in ids])), 2),
                 n_features=dict(skills=len(vocab.skills), title_tokens=len(vocab.tokens)), families=fstats,
                 family_examples=dict(list(fam_names.items())[:25]),
                 domains=summ.group_by("domain").agg(pl.len(), pl.col("share").sum()).sort("share", descending=True).to_dicts(),
                 total_s=round(time.time() - t0, 1))
    # fallback jobs: how often the dominant archetype is driven by title tokens
    json.dump(stats, open(os.path.join(EVAL, "dev_stats.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("family_examples",)}, indent=1, ensure_ascii=False))


def full_run(a):
    t0 = time.time()
    H, vocab, spec = M.load(contracts.DAY)
    fam_map = pl.DataFrame({"skill_id": list(spec["families"]), "family": list(spec["families"].values())})
    all_uids = pl.scan_parquet(contracts.corpus_path(False)).select("uid").collect()["uid"].to_list()
    parts, counts = [], np.zeros(spec["k"])
    for off in range(0, len(all_uids), a.chunk):
        u = all_uids[off:off + a.chunk]
        js, jobs = load_inputs(False, uids=u)
        tf = F.skill_tf(js)
        filler, _ = job_filler(tf, fam_map, jobs["uid"].to_list())
        X, _ = vocab.rows(jobs["uid"].to_list(), tf, jobs["tokens"].to_list())
        W = M.transform(X, H)
        ids, ws = M.top_mix(W)
        nz = W.sum(axis=1) > 0
        counts += np.bincount(W[nz].argmax(axis=1), minlength=spec["k"])
        parts.append(pl.DataFrame({"uid": jobs["uid"], "arch_ids": ids, "arch_w": ws, "filler": filler},
                                  schema={"uid": pl.String, "arch_ids": pl.List(pl.UInt16),
                                          "arch_w": pl.List(pl.Float32), "filler": pl.Float32}))
        print(f"  {off + len(u):,}/{len(all_uids):,}  {time.time() - t0:.0f}s", flush=True)
    contracts.write(pl.concat(parts), "job_archetypes", dev=False)
    summ = contracts.read("archetypes", dev=True, lazy=False).with_columns(
        share=pl.Series((counts / counts.sum()).astype(np.float64)))
    contracts.write(summ, "archetypes", dev=False)
    if a.write_families:
        sd = contracts.read("skills_dict", dev=False, lazy=False)
        contracts.write(sd.drop("family").join(fam_map, on="skill_id", how="left"), "skills_dict", dev=False)
    print(f"full: {len(all_uids):,} jobs in {time.time() - t0:.0f}s")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--k", type=int, default=120)
    ap.add_argument("--select-k")
    ap.add_argument("--select-sample", type=int, default=50_000)
    ap.add_argument("--select-only", action="store_true")
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--write-families", action="store_true")
    a = ap.parse_args(argv)
    dev_run(a) if a.dev else full_run(a)


if __name__ == "__main__":
    main()
