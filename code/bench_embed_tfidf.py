"""GPU e5-small throughput + TF-IDF size on the dev sample; projects to 1M and 2.2M jobs. Writes logs/bench_embed_tfidf.json."""
import json, time, os, numpy as np, polars as pl, torch, scipy.sparse as sp
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
df = pl.read_parquet("features/dev/jobs_dev_2026-12-07.parquet")
tcol = "description" if "description" in df.columns else [c for c in df.columns if "desc" in c][0]
texts = ("passage: " + df["title"].fill_null("") + "\n" + df[tcol].fill_null("")).to_list()
out = {"n_dev": len(texts), "gpu": torch.cuda.get_device_name(0)}
m = SentenceTransformer("cache/models/multilingual-e5-small", device="cuda"); m.half()
for L in (128, 256, 512):
    m.max_seq_length = L; s = texts[:20000]; m.encode(s[:512], batch_size=256)
    torch.cuda.synchronize(); t = time.time(); e = m.encode(s, batch_size=256, normalize_embeddings=True); torch.cuda.synchronize()
    dps = len(s) / (time.time() - t); out[f"e5_docs_per_s_len{L}"] = round(dps)
    out[f"e5_minutes_1M_len{L}"] = round(1e6 / dps / 60, 1); out[f"e5_minutes_2.2M_len{L}"] = round(2.2e6 / dps / 60, 1)
t = time.time(); v = TfidfVectorizer(min_df=5, max_df=0.5, max_features=500_000, sublinear_tf=True, dtype=np.float32)
X = v.fit_transform(df[tcol].fill_null("").to_list()); out["tfidf_fit_s_dev"] = round(time.time() - t, 1)
sp.save_npz("cache/_tfidf_dev.npz", X, compressed=True)
nnz_per_doc = X.nnz / X.shape[0]; ram = X.data.nbytes + X.indices.nbytes + X.indptr.nbytes
out.update(vocab=X.shape[1], nnz_per_doc=round(nnz_per_doc), tfidf_ram_mb_dev=round(ram / 1e6),
    tfidf_disk_mb_dev=round(os.path.getsize("cache/_tfidf_dev.npz") / 1e6),
    tfidf_ram_gb_1M=round(ram / X.shape[0] * 1e6 / 1e9, 2), tfidf_ram_gb_2_2M=round(ram / X.shape[0] * 2.2e6 / 1e9, 2),
    tfidf_disk_gb_2_2M=round(os.path.getsize("cache/_tfidf_dev.npz") / X.shape[0] * 2.2e6 / 1e9, 2))
os.remove("cache/_tfidf_dev.npz")
json.dump(out, open("logs/bench_embed_tfidf.json", "w"), indent=1); print(json.dumps(out, indent=1))
