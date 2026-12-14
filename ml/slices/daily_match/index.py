"""C9 lexical side: bm25s index over  title x3 + must-haves + first ~300 description tokens.

Persisted (not a contract table) under features[/dev]/_daily_match/bm25_<day>/:
  *.csc.index.npy, vocab.index.json, params.index.json   bm25s file layout (term-major), loaded with bm25s.BM25.load
  *.csr.doc.npy         the same weights doc-major (per-user rescoring slices pool rows; older indexes derive it)
  heads.parquet         (uid + lowercased title + description head, for core-skill coverage)
  meta.json             (row count, whether must-haves were indexed, build time)
The build streams the corpus in batches through worker processes and computes the lucene BM25 weights itself (same
numbers as bm25s, tested), so the 2.2M-row corpus never sits in memory as Python token lists. The full corpus prunes
terms seen in fewer than `bm25_min_df_full` docs; the full index is memory-mapped at load.
Rebuilt automatically only when the corpus row count changes or job_structure appears/disappears (the only upstream
table that changes the indexed text). Job features (level, location, ...) are rebuilt every run in jobs.py.
"""
import json
import os
import re
import time

import bm25s
import numpy as np
import polars as pl
from bm25s.stopwords import STOPWORDS_EN

from ml.core import contracts
from ml.slices.daily_match.config import CFG

TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
STOP = set(STOPWORDS_EN)


def stem(t: str) -> str:
    """Light plural stemmer (no PyStemmer installed): evaluations -> evaluation, companies -> company."""
    if len(t) > 4 and t[-1] == "s" and t[-2] not in "su":
        return t[:-3] + "y" if t.endswith("ies") else t[:-1]
    return t


def tokenize(text: str | None) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall((text or "").lower()) if t not in STOP]


_COMPOUND = [(re.compile(r"(?i)\bfront[\s-]+end\b"), "frontend"), (re.compile(r"(?i)\bback[\s-]+end\b"), "backend"),
             (re.compile(r"(?i)\bfull[\s-]+stack\b"), "fullstack"), (re.compile(r"(?i)\bdev[\s-]*ops\b"), "devops"),
             (re.compile(r"(?i)\bdev[\s-]*sec[\s-]*ops\b"), "devsecops"), (re.compile(r"(?i)\bml[\s-]*ops\b"), "mlops"),
             (re.compile(r"(?i)\bgolang\b"), "go"), (re.compile(r"(?i)\bnode[\s.]?js\b"), "nodejs"),
             (re.compile(r"(?i)\bnext[\s.]?js\b"), "nextjs"), (re.compile(r"(?i)\bci\s*/\s*cd\b"), "cicd")]


def compound(text: str | None) -> str:
    """Spelling variants of role words as one token ("Front-End" / "front end" -> frontend). Used for title fit
    (titles and target phrases); the BM25 index keeps the plain tokenizer."""
    t = text or ""
    if not CFG.get("title_compound", True):
        return t
    for rx, rep in _COMPOUND:
        t = rx.sub(rep, t)
    return t


def desc_head(desc: str | None, n_tokens: int) -> str:
    """Prefix of the description that holds its first n_tokens raw tokens."""
    d = (desc or "")[: n_tokens * 15]
    end = len(d)
    for i, m in enumerate(TOKEN_RE.finditer(d)):
        if i == n_tokens:
            end = m.start()
            break
    return d[:end]


def index_dir(dev=False, day=contracts.DAY):
    return os.path.join("features", "dev" if dev else "", "_daily_match", f"bm25_{day}")


def _tokenize_batch(args):
    """Worker: (titles, descs, must-haves) -> (local vocab in first-seen order, flat local ids, doc lengths, heads).
    Module level so a spawned process can import it."""
    titles, descs, mhs, rep, n_desc = args
    vocab: dict[str, int] = {}
    flat, lens, heads = [], [], []
    for title, desc, must in zip(titles, descs, mhs):
        title = title or ""
        head = desc_head(desc, n_desc)
        heads.append((title + " \n " + head).lower())
        toks = tokenize(title) * rep
        if must:
            toks += tokenize(" ".join(m.replace("_", " ") for m in must))
        toks += tokenize(head)
        flat += [vocab.setdefault(t, len(vocab)) for t in toks]
        lens.append(len(toks))
    return list(vocab), np.asarray(flat, np.int32), np.asarray(lens, np.int64), heads


def _batches(dev, day, has_struct):
    """Corpus rows in order, CFG['index_batch'] at a time (title, description, must-haves); never the whole corpus."""
    import pyarrow.parquet as pq
    mh = None
    if has_struct:
        uids = pl.read_parquet(contracts.corpus_path(dev), columns=["uid"])
        st = pl.read_parquet(contracts.path("job_structure", day, dev), columns=["uid", "must_haves"]).unique(
            "uid", keep="first")
        mh = uids.join(st, on="uid", how="left", maintain_order="left")["must_haves"]
        del uids, st
    f = pq.ParquetFile(contracts.corpus_path(dev))
    start = 0
    for b in f.iter_batches(batch_size=CFG["index_batch"], columns=["uid", "title", "description"]):
        df = pl.from_arrow(b)
        n = df.height
        m = mh.slice(start, n).to_list() if mh is not None else [None] * n
        yield df["uid"], (df["title"].to_list(), df["description"].to_list(), m, CFG["title_repeat"],
                          CFG["desc_tokens"])
        start += n


def _results(jobs_iter, workers):
    """Tokenize batches in order; at most workers+1 batches in flight (bounded memory)."""
    if workers <= 0:
        for uid, args in jobs_iter:
            yield uid, _tokenize_batch(args)
        return
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        q = deque()
        for uid, args in jobs_iter:
            q.append((uid, ex.submit(_tokenize_batch, args)))
            if len(q) > workers:
                u, fut = q.popleft()
                yield u, fut.result()
        while q:
            u, fut = q.popleft()
            yield u, fut.result()


def bm25_weights(tf, doc_len: np.ndarray, k1=1.5, b=0.75, chunk=200_000):
    """In place on a doc-major CSR of term counts: lucene BM25 term weights, exactly as bm25s 0.3 computes them
    (idf = log(1 + (N - df + 0.5) / (df + 0.5)) stored as float32; tfc = tf / (k1 (1 - b + b dl / avgdl) + tf) in
    float64; weight = idf * tfc stored as float32). Row chunks keep the float64 temporaries small."""
    n = tf.shape[0]
    avg = doc_len.mean()
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.zeros(tf.shape[1], np.float32)
    nz = df > 0
    idf[nz] = np.log(1 + (n - df[nz] + 0.5) / (df[nz] + 0.5))
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        a, z = tf.indptr[r0], tf.indptr[r1]
        rows = np.repeat(np.arange(r0, r1), np.diff(tf.indptr[r0:r1 + 1]))
        t = tf.data[a:z].astype(np.float64)
        norm = k1 * ((1 - b) + b * doc_len[rows] / avg)
        tf.data[a:z] = (idf[tf.indices[a:z]].astype(np.float64) * (t / (norm + t))).astype(np.float32)
    return tf


def build(dev=False, day=contracts.DAY, verbose=True, min_df=None) -> dict:
    """Streamed build: tokenize batches (in worker processes), merge vocabularies in first-seen order, build a
    doc-major term-count CSR, BM25 weights in place, then save the term-major CSC in the bm25s file layout (so
    bm25s.BM25.load / get_scores work unchanged) + the doc-major CSR (per-user rescoring) + heads."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scipy import sparse
    t0 = time.perf_counter()
    has_struct = os.path.exists(contracts.path("job_structure", day, dev))
    min_df = min_df if min_df is not None else CFG["bm25_min_df" if dev else "bm25_min_df_full"]
    out = index_dir(dev, day)
    os.makedirs(out, exist_ok=True)
    vocab: dict[str, int] = {}
    mats, lens, n = [], [], 0
    hw = None
    hp = os.path.join(out, "heads.parquet")
    for uid, (lv, flat, ln, heads) in _results(_batches(dev, day, has_struct), CFG["index_workers"]):
        g = np.fromiter((vocab.setdefault(t, len(vocab)) for t in lv), np.int64, len(lv))
        ids = g[flat] if len(flat) else np.zeros(0, np.int64)
        rows = np.repeat(np.arange(len(ln)), ln)
        m = sparse.csr_matrix((np.ones(len(ids), np.float32), (rows, ids)), shape=(len(ln), int(g.max(initial=0)) + 1))
        m.sum_duplicates()
        mats.append(m)
        lens.append(ln)
        tbl = pa.table({"uid": uid.to_arrow(), "head": pa.array(heads, pa.large_string())})
        hw = hw or pq.ParquetWriter(hp, tbl.schema, compression="zstd")
        hw.write_table(tbl)
        n += len(ln)
        if verbose:
            print(f"[index] {n:,} docs tokenized, vocab {len(vocab):,} ({time.perf_counter() - t0:.0f}s)", flush=True)
    if hw is not None:
        hw.close()
    t_tok = time.perf_counter() - t0
    V = len(vocab)
    for i, m in enumerate(mats):                      # widen every batch to the final vocab, then stack
        m.resize((m.shape[0], V))
    X = sparse.vstack(mats, format="csr", dtype=np.float32)
    del mats
    doc_len = np.concatenate(lens) if lens else np.zeros(0, np.int64)
    X = bm25_weights(X, doc_len)
    keep_terms = None
    if min_df > 1:                                    # prune rare terms (doc lengths stay as tokenized)
        df = np.bincount(X.indices, minlength=V)
        keep_terms = np.flatnonzero(df >= min_df)
        X = X[:, keep_terms].tocsr()
        X.sort_indices()
        words = list(vocab)
        vocab = {words[j]: i for i, j in enumerate(keep_terms.tolist())}
        del words
    C = X.tocsc()
    C.sort_indices()
    np.save(os.path.join(out, "data.csc.index.npy"), C.data.astype(np.float32))
    np.save(os.path.join(out, "indices.csc.index.npy"), C.indices.astype(np.int32))
    np.save(os.path.join(out, "indptr.csc.index.npy"), C.indptr.astype(np.int64))
    del C
    np.save(os.path.join(out, "data.csr.doc.npy"), X.data.astype(np.float32))
    np.save(os.path.join(out, "indices.csr.doc.npy"), X.indices.astype(np.int32))
    np.save(os.path.join(out, "indptr.csr.doc.npy"), X.indptr.astype(np.int64))
    nnz = int(X.nnz)
    del X
    with open(os.path.join(out, "vocab.index.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    with open(os.path.join(out, "params.index.json"), "w") as f:
        json.dump({"k1": 1.5, "b": 0.75, "delta": 0.5, "method": "lucene", "idf_method": "lucene",
                   "dtype": "float32", "int_dtype": "int32", "num_docs": n, "version": bm25s.__version__,
                   "backend": "numpy"}, f, indent=4)
    stale = os.path.join(out, "job_features.parquet")   # older layout cached features here; now rebuilt every run
    if os.path.exists(stale):
        os.remove(stale)
    meta = {"rows": n, "vocab": len(vocab), "vocab_before_prune": V, "min_df": min_df, "nnz": nnz,
            "must_haves_indexed": has_struct, "builder": "streamed",
            "text": f"title x{CFG['title_repeat']} + must-haves + first {CFG['desc_tokens']} description tokens",
            "seconds": {"tokenize": round(t_tok, 1), "total": round(time.perf_counter() - t0, 1)}}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if verbose:
        print(f"[index] built {out}: {meta}")
    return meta


def is_stale(dev=False, day=contracts.DAY) -> bool:
    meta_p = os.path.join(index_dir(dev, day), "meta.json")
    if not os.path.exists(meta_p):
        return True
    meta = json.load(open(meta_p))
    n = pl.scan_parquet(contracts.corpus_path(dev)).select(pl.len()).collect().item()
    has_struct = os.path.exists(contracts.path("job_structure", day, dev))
    return meta["rows"] != n or meta["must_haves_indexed"] != has_struct


class Index:
    """BM25 over the corpus (doc id == corpus row == jobs.build_job_features idx) + lowercased text heads."""

    def __init__(self, dev=False, day=contracts.DAY, rebuild=False, verbose=True):
        if rebuild or is_stale(dev, day):
            build(dev, day, verbose)
        self.dir = index_dir(dev, day)
        self.meta = json.load(open(os.path.join(self.dir, "meta.json")))
        self.mmap = not dev                         # full corpus: page the matrices in, do not copy them to RAM
        self.bm25 = bm25s.BM25.load(self.dir, mmap=self.mmap)
        self.vocab = self.bm25.vocab_dict
        self.n = self.meta["rows"]
        self._heads = None
        self._csr = None

    @property
    def heads(self) -> list[str]:
        if self._heads is None:
            self._heads = pl.read_parquet(os.path.join(self.dir, "heads.parquet"), columns=["head"])["head"].to_list()
        return self._heads

    @property
    def doc_major(self):
        """Doc-major CSR (n_docs x vocab) of the BM25 term weights: lets a user's own query be scored on a few
        thousand pool docs (row slice) instead of the whole corpus. Saved by the streamed build; derived from the
        term-major matrix for older indexes (~1 s on dev)."""
        if self._csr is None:
            from scipy.sparse import csc_matrix, csr_matrix
            p = os.path.join(self.dir, "data.csr.doc.npy")
            mm = "r" if self.mmap else None
            if os.path.exists(p):
                ld = lambda name: np.load(os.path.join(self.dir, name), mmap_mode=mm)   # noqa: E731
                self._csr = csr_matrix((ld("data.csr.doc.npy"), ld("indices.csr.doc.npy"), ld("indptr.csr.doc.npy")),
                                       shape=(self.n, len(self.vocab)))
            else:
                sc = self.bm25.scores
                self._csr = csc_matrix((sc["data"], sc["indices"], sc["indptr"]),
                                       shape=(self.n, len(sc["indptr"]) - 1)).tocsr()
        return self._csr

    def query_weights(self, tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Pre-tokenized query -> (unique vocab ids, counts): bm25s sums a repeated token once per repeat."""
        q = self.query_ids(tokens)
        if not q:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        ids, cnt = np.unique(np.asarray(q, np.int64), return_counts=True)
        return ids, cnt.astype(np.float32)

    def query_ids(self, tokens: list[str]) -> list[int]:
        return [self.vocab[t] for t in tokens if t in self.vocab]

    def scores(self, tokens: list[str]) -> np.ndarray:
        """BM25 score of every doc for a pre-tokenized query (repeated tokens count again: query term weight)."""
        q = self.query_ids(tokens)
        if not q:
            return np.zeros(self.n, dtype=np.float32)
        return self.bm25.get_scores(q).astype(np.float32)
