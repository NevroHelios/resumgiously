"""C8/C9 dense side: job embeddings from embed_jobs + GPU query encoding + exact inner-product search.

Inputs (read at run time; another slice may re-generate them with a different model):
  features/job_emb_<day>.npy             float16, L2-normalised, one row per embedded (technical) job
  features/job_emb_<day>_meta.json       {"model": <path or hub id>, "dim": ..., "query_prefix"?: ...,
                                          "trust_remote_code"?: bool}
  features/job_emb_index_<day>.parquet   row -> uid  (contract `job_emb_index`)
Only the corpus rows present in the index are searchable (dev: the ~18k dev uids that were embedded). Jobs without an
embedding simply have no ANN rank: RRF then rests on BM25 for them.

Query side: e5 models need the "query: " prefix (passages were embedded with "passage: "); bge-m3 / gte need none.
The meta's `query_prefix` wins when present. Encoding runs on the GPU in fp16; encoding more than
CFG["ann_cpu_max_queries"] texts on CPU is refused (minutes per 10k on CPU; hours at 1M).
Search is exact (flat inner product = cosine) with a torch matmul on the GPU, or numpy on CPU: at 280k x 384 a flat
scan is ~0.1 GFLOP per query, faster than building an IVF index for ~1k group queries a night.
"""
import json
import os
import time

import numpy as np
import polars as pl

from ml.core import contracts
from ml.slices.daily_match.config import CFG


def emb_paths(day=contracts.DAY):
    npy = contracts.path("job_emb", day, False).replace(".parquet", ".npy")
    return npy, npy.replace(".npy", "_meta.json"), contracts.path("job_emb_index", day, False)


def query_prefix(meta: dict) -> str:
    if "query_prefix" in meta:
        return meta["query_prefix"] or ""
    name = os.path.basename(str(meta.get("model", ""))).lower()
    return "query: " if "e5" in name else ""


class Ann:
    """Embeddings of the corpus rows that have one; doc ids are corpus rows (== BM25 doc ids)."""

    def __init__(self, uids: np.ndarray, day=contracts.DAY, verbose=True):
        npy, meta_p, idx_p = emb_paths(day)
        self.ok = all(os.path.exists(p) for p in (npy, meta_p, idx_p))
        self.source = "missing" if not self.ok else None
        if not self.ok:
            return
        t0 = time.perf_counter()
        self.meta = json.load(open(meta_p))
        self.model_name = self.meta["model"]
        self.prefix = query_prefix(self.meta)
        E = np.load(npy, mmap_mode="r")
        ix = pl.read_parquet(idx_p, columns=["row", "uid"])
        pos = pl.DataFrame({"uid": uids, "doc": np.arange(len(uids), dtype=np.int64)})
        hit = ix.join(pos, on="uid", how="inner").sort("doc")
        self.doc = hit["doc"].to_numpy()                          # embedded corpus rows, ascending
        rows = hit["row"].to_numpy()
        self.E = np.ascontiguousarray(E[rows]).astype(np.float16)  # (n_emb, dim), normalised
        self.dim = self.E.shape[1]
        self.n_docs = len(uids)
        self.emb_of = np.full(self.n_docs, -1, np.int64)          # corpus row -> embedding row (-1 = none)
        self.emb_of[self.doc] = np.arange(len(self.doc))
        self._model = None
        self.model_load_s = 0.0
        self._Et = None
        try:
            import torch
            self.cuda = torch.cuda.is_available()
        except ImportError:
            self.cuda = False
        self.source = (f"{self.model_name} dim={self.dim} prefix={self.prefix!r} rows={len(self.doc):,}/"
                       f"{len(ix):,} embedded ({'cuda' if self.cuda else 'cpu'})")
        self.load_s = round(time.perf_counter() - t0, 2)
        if verbose:
            print(f"[ann] {self.source} in {self.load_s}s")

    # ------------------------------------------------------------------ query encoding (GPU)
    def encode(self, texts: list[str], batch=256) -> np.ndarray:
        """-> (n, dim) float32 L2-normalised query vectors."""
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        if not self.cuda and len(texts) > CFG["ann_cpu_max_queries"]:
            raise SystemExit(f"[ann] CUDA not available: refusing to encode {len(texts):,} queries on CPU "
                             f"(limit {CFG['ann_cpu_max_queries']}); run with a GPU or --no-ann")
        if self._model is None:
            t0 = time.perf_counter()
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device="cuda" if self.cuda else "cpu",
                                              trust_remote_code=bool(self.meta.get("trust_remote_code", False)))
            if self.cuda:
                self._model.half()
            self._model.max_seq_length = min(CFG["ann_query_max_len"], self._model.max_seq_length or 512)
            self.model_load_s = round(time.perf_counter() - t0, 2)
        v = self._model.encode([self.prefix + t for t in texts], batch_size=batch, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
        return v.astype(np.float32)

    # ------------------------------------------------------------------ search
    def _gpu_E(self):
        if self._Et is None:
            import torch
            self._Et = torch.from_numpy(self.E).cuda()
        return self._Et

    def cosine_all(self, q: np.ndarray) -> np.ndarray:
        """Cosine of one query against every embedded doc -> (n_emb,) float32."""
        if self.cuda:
            import torch
            qt = torch.from_numpy(q.astype(np.float16)).cuda()
            return (self._gpu_E() @ qt).float().cpu().numpy()
        return self.E.astype(np.float32) @ q.astype(np.float32)

    def search(self, q: np.ndarray, elig: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Top n eligible embedded docs for query q. -> (doc idx, cosine, full cosine vector over corpus rows with
        -inf where a doc has no embedding) so local lists can re-use the same scores."""
        cos = self.cosine_all(q)
        full = np.full(self.n_docs, -np.inf, np.float32)
        full[self.doc] = cos
        ok = elig[self.doc]
        cand = self.doc[ok]
        c = cos[ok]
        k = min(n, len(cand))
        if k == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32), full
        part = np.argpartition(-c, k - 1)[:k]
        part = part[np.argsort(-c[part], kind="stable")]
        return cand[part], c[part], full

    def doc_matrix(self, docs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Embeddings of the given corpus rows that have one -> (positions into docs, (m, dim) float32)."""
        e = self.emb_of[docs]
        has = np.flatnonzero(e >= 0)
        return has, self.E[e[has]].astype(np.float32)
