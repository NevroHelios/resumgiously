"""C6a skill families: skill co-occurrence graph (jobs as documents), PMI edge weights, Leiden at two resolutions.

Edge (a, b) kept when the pair co-occurs in >= MIN_CO jobs and PMI > 0; weight = NPMI (in (0, 1]).
Coarse families (resolution RES_COARSE) and fine families (RES_FINE) via RBConfiguration (modularity with resolution).
family string = "c<coarse>.f<fine>"; skills outside the graph (too rare or no positive-PMI neighbour) get null.
"""
import math

import igraph as ig
import leidenalg as la
import numpy as np
import polars as pl
import scipy.sparse as sp

MIN_DF, MIN_CO = 5, 3
RES_COARSE, RES_FINE = 2.0, 4.0     # dev: ~15 coarse families, ~55 fine ones with >= 5 skills


def cooccurrence(pairs: pl.DataFrame, min_df=MIN_DF):
    """pairs: (uid, skill_id) distinct. Returns skills, df vector, co-occurrence (upper triangle, COO), n_jobs."""
    df = pairs.group_by("skill_id").len().filter(pl.col("len") >= min_df).sort("skill_id")
    skills = df["skill_id"].to_list()
    idx = {s: i for i, s in enumerate(skills)}
    p = pairs.filter(pl.col("skill_id").is_in(skills))
    uids = p["uid"].unique().to_list()
    upos = {u: i for i, u in enumerate(uids)}
    r = np.fromiter((upos[u] for u in p["uid"].to_list()), np.int64, p.height)
    c = np.fromiter((idx[s] for s in p["skill_id"].to_list()), np.int64, p.height)
    B = sp.csr_matrix((np.ones(p.height, np.float32), (r, c)), shape=(len(uids), len(skills)))
    C = sp.triu(B.T @ B, k=1).tocoo()
    n_jobs = pairs["uid"].n_unique()
    return skills, df["len"].to_numpy().astype(np.float64), C, n_jobs


def pmi_graph(skills, dfv, C, n_jobs, min_co=MIN_CO):
    keep = C.data >= min_co
    a, b, co = C.row[keep], C.col[keep], C.data[keep].astype(np.float64)
    pmi = np.log(co * n_jobs / (dfv[a] * dfv[b]))
    npmi = pmi / -np.log(co / n_jobs)
    pos = pmi > 0
    g = ig.Graph(n=len(skills), edges=list(zip(a[pos].tolist(), b[pos].tolist())))
    g.es["weight"] = npmi[pos].tolist()
    g.vs["name"] = skills
    return g


def leiden(g, resolution, seed=0):
    part = la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight",
                             resolution_parameter=resolution, seed=seed, n_iterations=-1)
    return np.asarray(part.membership), part.quality()


def skill_families(pairs: pl.DataFrame, seed=0):
    """Returns (DataFrame skill_id, family, coarse, fine, degree) and a stats dict."""
    skills, dfv, C, n_jobs = cooccurrence(pairs)
    g = pmi_graph(skills, dfv, C, n_jobs)
    deg = np.asarray(g.degree())
    coarse, _ = leiden(g, RES_COARSE, seed)
    fine, _ = leiden(g, RES_FINE, seed)
    # renumber by size so c0 / f0 are the largest families; isolated skills -> null
    def renum(m):
        sizes = np.bincount(m[deg > 0], minlength=m.max() + 1)
        order = np.argsort(-sizes, kind="stable")
        rank = np.empty_like(order); rank[order] = np.arange(len(order))
        return rank[m]
    coarse, fine = renum(coarse), renum(fine)
    out = pl.DataFrame({"skill_id": skills, "coarse": coarse, "fine": fine, "degree": deg, "df": dfv}).with_columns(
        family=pl.when(pl.col("degree") > 0).then(pl.format("c{}.f{}", "coarse", "fine")).otherwise(None))
    stats = dict(skills_in_graph=int((deg > 0).sum()), skills_min_df=len(skills), edges=g.ecount(),
                 n_coarse=int(out.filter(pl.col("degree") > 0)["coarse"].n_unique()),
                 n_fine=int(out.filter(pl.col("degree") > 0)["fine"].n_unique()))
    return out, stats


def filler_score(n_skills: np.ndarray, n_fam: np.ndarray) -> np.ndarray:
    """C4 filler in [0, 1]: 1 = no usable skill signal. info = min(1, n/6) x (0.5 + 0.5 min(1, families/3))."""
    info = np.minimum(1.0, n_skills / 6.0) * (0.5 + 0.5 * np.minimum(1.0, n_fam / 3.0))
    return (1.0 - info).astype(np.float32)


def family_names(fam: pl.DataFrame, names: dict, top=4) -> dict:
    """family -> 'top skill names' (by document frequency), for the README / inspection."""
    out = {}
    for f, sids in (fam.drop_nulls("family").sort("df", descending=True).group_by("family", maintain_order=True)
                    .agg(pl.col("skill_id").head(top)).iter_rows()):
        out[f] = ", ".join(names.get(s, s) for s in sids)
    return out
