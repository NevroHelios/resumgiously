"""Pair sampling: per user, candidate jobs from the technical job set via e5-small (dense) + BM25, fused with RRF.

Strata per user: top20 (fused ranks 1-20), mid21_200 (random from fused ranks 21-200), random (uniform technical job).
Restricted (JobSpy) rows are excluded: they are never shipped, so the ranker should not be trained on them.
Jobs whose description is shorter than MIN_DESC characters are dropped (cannot be graded).
"""
import json
import os
import re

import numpy as np
import polars as pl

from ml.core import contracts

EMB = f"features/job_emb_{contracts.DAY}.npy"
EMB_META = f"features/job_emb_{contracts.DAY}_e5small_meta.json"
EMB_INDEX = f"features/job_emb_index_{contracts.DAY}.parquet"
JOBS_CACHE = "cache/label_pairs/jobs_tech.parquet"
MIN_DESC = 300
DESC_CHARS = 6000  # stored text per job; token truncation happens at label time
RRF_K = 60


def tech_jobs(rebuild=False) -> pl.DataFrame:
    if os.path.exists(JOBS_CACHE) and not rebuild:
        return pl.read_parquet(JOBS_CACHE)
    ix = pl.read_parquet(EMB_INDEX).filter(~pl.col("restricted"))
    cols = ["uid", "title", "company", "location", "country", "remote", "employment_type", "description"]
    jobs = (pl.scan_parquet(contracts.CORPUS).join(ix.lazy().select("row", "uid"), on="uid").select(["row"] + cols)
            .filter(pl.col("description").str.len_chars() >= MIN_DESC)
            .with_columns(pl.col("description").str.slice(0, DESC_CHARS))
            .unique("uid", keep="first").sort("row").collect())
    os.makedirs(os.path.dirname(JOBS_CACHE), exist_ok=True)
    jobs.write_parquet(JOBS_CACHE, compression="zstd")
    return jobs


_SK = re.compile(r"^(technical skills|skills)\s*$", re.I)


def query_text(resume: str, max_chars=1500) -> str:
    """target + skills section + experience/project header lines: the parts that say what the person does."""
    lines = [l.strip() for l in resume.replace("\r\n", "\n").split("\n")]
    target = next((l.split(":", 1)[1].strip() for l in lines if l.lower().startswith("target:")), "")
    sec, skills, heads = None, [], []
    for l in lines:
        if not l:
            continue
        low = l.lower().rstrip(":")
        if low in ("education", "technical skills", "skills", "experience", "projects", "achievements"):
            sec = low
            continue
        if sec in ("technical skills", "skills"):
            skills.append(l)
        elif sec in ("experience", "projects") and not l.startswith("-"):
            heads.append(l)
    return (f"{target}. {target}. " + " ".join(skills) + " " + " ".join(heads))[:max_chars]


class Retriever:
    def __init__(self, jobs: pl.DataFrame, device="cuda"):
        import torch
        import bm25s
        self.jobs = jobs
        meta = json.load(open(EMB_META))
        self.prefix = meta["query_prefix"]
        emb = np.load(EMB, mmap_mode="r")
        rows = jobs["row"].to_numpy()
        self.E = torch.from_numpy(np.ascontiguousarray(emb[rows])).to(device)  # float16, normalised
        from sentence_transformers import SentenceTransformer
        self.enc = SentenceTransformer(meta["model"], device=device)
        self.enc.max_seq_length = 512
        docs = (jobs["title"].fill_null("") + " " + jobs["title"].fill_null("") + " " +
                jobs["description"].str.slice(0, 2500)).to_list()
        self.bm = bm25s.BM25()
        self.bm.index(bm25s.tokenize(docs, stopwords="en", show_progress=False), show_progress=False)
        self._tok = bm25s.tokenize

    def fused(self, queries: list[str], n=1000) -> list[np.ndarray]:
        """-> per query, job positions (into self.jobs) sorted by RRF over dense top-n and BM25 top-n."""
        import torch
        q = self.enc.encode([self.prefix + t for t in queries], normalize_embeddings=True, convert_to_tensor=True,
                            batch_size=64).half()
        dense = torch.topk(q @ self.E.T, n, dim=1).indices.cpu().numpy()
        bm_idx, _ = self.bm.retrieve(self._tok(queries, stopwords="en", show_progress=False), k=n, show_progress=False)
        out = []
        for d, b in zip(dense, bm_idx):
            s = {}
            for r, j in enumerate(d):
                s[int(j)] = s.get(int(j), 0) + 1 / (RRF_K + r + 1)
            for r, j in enumerate(b):
                s[int(j)] = s.get(int(j), 0) + 1 / (RRF_K + r + 1)
            out.append(np.array(sorted(s, key=s.get, reverse=True)))
        return out


def stratify(ranked: np.ndarray, n_jobs: int, rng: np.random.Generator, n_top=20, n_mid=25, n_rand=15, exclude=()):
    """-> list of (job position, stratum)."""
    ex = set(exclude)
    ranked = np.array([j for j in ranked if j not in ex])
    top = ranked[:n_top]
    mid_pool = ranked[n_top:200]
    mid = rng.choice(mid_pool, size=min(n_mid, len(mid_pool)), replace=False) if len(mid_pool) else []
    taken = set(top.tolist()) | set(int(x) for x in mid) | ex
    rand = []
    while len(rand) < n_rand:
        j = int(rng.integers(n_jobs))
        if j not in taken:
            taken.add(j)
            rand.append(j)
    return ([(int(j), "top20") for j in top] + [(int(j), "mid21_200") for j in mid] + [(j, "random") for j in rand])
