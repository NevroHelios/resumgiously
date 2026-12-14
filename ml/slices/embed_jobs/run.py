"""Embed the technical jobs on the GPU (refuses to run on CPU).
uv run python -m ml.slices.embed_jobs.run [--model e5-small] [--dev] [--max-len 512] [--batch 64]
Models and their query/passage prefixes are in MODELS; the meta json records model, path, revision and prefixes so
consumers can embed queries the same way (query_prefix + text, normalised).
Outputs: features[/dev]/job_emb_<day>.npy  (float16, L2-normalised, rows aligned with)
         features[/dev]/job_emb_index_<day>.parquet  (uid, row, bucket, restricted)
Checkpoints every chunk in cache/emb_<dev|full>/ so a crash resumes where it stopped."""
import argparse, glob, json, os, time
import numpy as np, polars as pl, torch
from ml.core import contracts as C
from ml.slices.embed_jobs.select import select

MODELS = {  # qp/dp = query/passage prefix
    "e5-small": {"path": "cache/models/multilingual-e5-small", "hf": "intfloat/multilingual-e5-small", "qp": "query: ", "dp": "passage: "},
    "e5-base": {"path": "cache/models/multilingual-e5-base", "hf": "intfloat/multilingual-e5-base", "qp": "query: ", "dp": "passage: "},
    "bge-m3": {"path": "cache/models/bge-m3", "hf": "BAAI/bge-m3", "qp": "", "dp": ""},
    "gte-base": {"path": "cache/models/gte-multilingual-base", "hf": "Alibaba-NLP/gte-multilingual-base", "qp": "", "dp": ""},
}
CHUNK = 20_000

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", action="store_true")
    ap.add_argument("--model", default="e5-small", choices=sorted(MODELS))
    ap.add_argument("--max-len", type=int, default=512); ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available: refusing to embed on CPU (torch %s)" % torch.__version__)
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    df = select(C.corpus_path(a.dev)).sort("uid")
    cfg = MODELS[a.model]
    texts = (cfg["dp"] + df["title"].fill_null("") + " | " + df["company"].fill_null("") + "\n"
             + df["description"].fill_null("").str.slice(0, 8000)).to_list()
    print(f"{len(texts):,} technical jobs selected in {time.time() - t0:.0f}s", flush=True)
    ck = f"cache/emb_{'dev' if a.dev else 'full'}_{C.DAY}_L{a.max_len}_{a.model}"; os.makedirs(ck, exist_ok=True)
    m = SentenceTransformer(cfg["path"], device="cuda", trust_remote_code=cfg.get("trust", False)); m.half(); m.max_seq_length = a.max_len
    n_chunks = (len(texts) + CHUNK - 1) // CHUNK; t1 = time.time(); done_now = 0
    for i in range(n_chunks):
        f = f"{ck}/chunk_{i:04d}.npy"
        if os.path.exists(f): continue
        e = m.encode(texts[i * CHUNK:(i + 1) * CHUNK], batch_size=a.batch, normalize_embeddings=True, convert_to_numpy=True)
        np.save(f, e.astype(np.float16)); done_now += len(e)
        r = done_now / (time.time() - t1); left = len(texts) - (i + 1) * CHUNK
        print(f"chunk {i + 1}/{n_chunks}  {r:,.0f} docs/s  ETA {max(left, 0) / r / 60:.1f} min", flush=True)
    E = np.concatenate([np.load(f"{ck}/chunk_{i:04d}.npy") for i in range(n_chunks)])
    assert E.shape[0] == len(texts)
    out = C.path("job_emb", dev=a.dev).replace(".parquet", ".npy")
    np.save(out, E)
    C.write(df.select("uid", "bucket", "restricted").with_row_index("row").with_columns(pl.col("row").cast(pl.Int32)),
            "job_emb_index", dev=a.dev)
    meta = {"n": int(E.shape[0]), "dim": int(E.shape[1]), "max_len": a.max_len, "model": cfg["path"], "model_name": a.model, "model_hf": cfg["hf"], "trust_remote_code": cfg.get("trust", False),
            "revision": json.load(open("cache/models/revisions.json")).get(cfg["hf"], {}).get("revision") if os.path.exists("cache/models/revisions.json") else None,
            "query_prefix": cfg["qp"], "passage_prefix": cfg["dp"], "normalized": True, "dtype": "float16",
            "doc_text": "passage_prefix + title + ' | ' + company + newline + description (truncated to max_len tokens)",
            "gpu": torch.cuda.get_device_name(0), "minutes": round((time.time() - t0) / 60, 1),
            "docs_per_s": round(done_now / max(time.time() - t1, 1e-9)), "bytes": os.path.getsize(out)}
    json.dump(meta, open(out.replace(".npy", "_meta.json"), "w"), indent=1); print(meta)

if __name__ == "__main__":
    main()
