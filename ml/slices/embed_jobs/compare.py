"""Compare embedding models on the dev technical subset (GPU only).
uv run python -m ml.slices.embed_jobs.compare [--models e5-small,e5-base,bge-m3,gte-base] [--cache DIR]
Metrics per (model, doc variant):
  t2jd  : query = job title + its requirement skills -> find its own JD (or a same title+company posting) among ~18k; MRR, R@10
  dup   : doc -> doc recall@10 of near-duplicate postings (same title+company, different description text)
  golden: ranks of the 18 golden jobs for the resume query and a short target+skills query
  dps   : docs/s at max_len 512, fp16 (full variant, encode time only)
Doc variants: full = title | company + description (first 512 tokens); treq = title + extracted must-haves."""
import argparse, json, os, time
import numpy as np, polars as pl, torch
from ml.slices.embed_jobs.select import select
from ml.slices.embed_jobs.run import MODELS

DEV = "features/dev/jobs_dev_2026-12-07.parquet"
GOLD = "eval/golden/demo_top10_2026-12-07.json"
RESUME = "eval/users/real_demo.txt"
SHORT_Q = ("AI engineer, LLM evaluation, AI safety engineering, agentic and RAG engineering. Skills: Python, LLM evals, "
           "RAG, agents, tool calling, MCP, reranking, hybrid search, FastAPI, TypeScript, Docker, AWS")


def doc_texts(df, st):
    full = (df["title"].fill_null("") + " | " + df["company"].fill_null("") + "\n"
            + df["description"].fill_null("").str.slice(0, 8000)).to_list()
    mh = df.select("uid", "title", "description").join(st.select("uid", "must_haves"), on="uid", how="left")
    treq = [f"{t or ''}\n" + ("; ".join(m) if m is not None and len(m) else (d or "")[:1500])
            for t, d, m in zip(mh["title"], mh["description"], mh["must_haves"])]
    return {"full": full, "treq": treq}


def topk(Q, E, k):
    S = torch.from_numpy(Q).cuda().half() @ torch.from_numpy(E).cuda().half().T
    return S.topk(k, dim=1).indices.cpu().numpy(), S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="e5-small,e5-base,bge-m3,gte-base")
    ap.add_argument("--cache", default="cache/emb_compare")
    ap.add_argument("--n-queries", type=int, default=2000)
    a = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    from sentence_transformers import SentenceTransformer
    os.makedirs(a.cache, exist_ok=True)
    df = select(DEV).sort("uid")
    st = pl.read_parquet(DEV.replace("jobs_dev", "job_structure"))
    sk = pl.read_parquet(DEV.replace("jobs_dev", "job_skills"))
    docs = doc_texts(df, st)
    uid2row = {u: i for i, u in enumerate(df["uid"])}
    # title -> JD queries
    req = (sk.filter(pl.col("section").is_in(["requirements", "title"])).group_by("uid", maintain_order=True)
           .agg(pl.col("surface").unique(maintain_order=True).head(8)))
    req = req.filter(pl.col("surface").list.len() >= 3).filter(pl.col("uid").is_in(df["uid"].implode()))
    req = req.sample(min(a.n_queries, req.height), seed=0)
    key = (df["title"].fill_null("").str.to_lowercase().str.strip_chars() + "@" + df["company"].fill_null("").str.to_lowercase()).to_list()
    by_key = {}
    for i, k in enumerate(key): by_key.setdefault(k, []).append(i)
    t_rows = [uid2row[u] for u in req["uid"]]
    t_q = [f"{df['title'][r]}: {', '.join(s)}" for r, s in zip(t_rows, req["surface"])]
    t_rel = [set(by_key[key[r]]) for r in t_rows]
    # near-duplicate clusters: same title+company, different description prefix
    dprefix = df["description"].fill_null("").str.slice(0, 300).to_list()
    d_rows, d_rel = [], []
    for k, rows in by_key.items():
        if len(rows) < 2: continue
        for r in rows:
            rel = {o for o in rows if o != r and dprefix[o] != dprefix[r]}
            if rel: d_rows.append(r); d_rel.append(rel)
    gold = json.load(open(GOLD, encoding="utf-8"))
    g_rows = [uid2row[x["uid"]] for x in gold["top10"] + gold["runners_up"] if x["uid"] in uid2row]
    resume = open(RESUME, encoding="utf-8").read()
    print(f"{df.height} docs, {len(t_q)} t2jd queries, {len(d_rows)} dup queries, {len(g_rows)} golden", flush=True)

    out = []
    for name in a.models.split(","):
        cfg = MODELS[name]
        m = SentenceTransformer(cfg["path"], device="cuda", trust_remote_code=cfg.get("trust", False),
                                model_kwargs={"torch_dtype": torch.float16})
        m.max_seq_length = 512
        bs = 128 if "small" in name else 64
        enc = lambda xs, p: m.encode([p + x for x in xs], batch_size=bs, normalize_embeddings=True, convert_to_numpy=True).astype(np.float16)
        Qt = enc(t_q, cfg["qp"]); Qg = enc([resume, SHORT_Q], cfg["qp"])
        for var, texts in docs.items():
            f = f"{a.cache}/{name}_{var}.npy"; dps = None
            if os.path.exists(f) and os.path.exists(f + ".json"):
                E = np.load(f); dps = json.load(open(f + ".json"))["dps"]
            else:
                torch.cuda.synchronize(); t0 = time.time()
                E = enc(texts, cfg["dp"]); torch.cuda.synchronize(); dps = len(texts) / (time.time() - t0)
                np.save(f, E); json.dump({"dps": dps}, open(f + ".json", "w"))
            I, _ = topk(Qt, E, 1000)
            rr = [next((1 / (j + 1) for j, x in enumerate(row) if x in rel), 0.0) for row, rel in zip(I, t_rel)]
            r10 = np.mean([any(x in rel for x in row[:10]) for row, rel in zip(I, t_rel)])
            I, _ = topk(E[d_rows], E, 11)
            dup = np.mean([len(rel & set(row[row != r][:10])) / min(len(rel), 10) for row, r, rel in zip(I, d_rows, d_rel)])
            _, S = topk(Qg, E, 1)
            ranks = (S.argsort(dim=1, descending=True).argsort(dim=1)[:, g_rows] + 1).cpu().numpy()
            res = {"model": name, "variant": var, "t2jd_mrr": round(float(np.mean(rr)), 3), "t2jd_r10": round(float(r10), 3),
                   "dup_r10": round(float(dup), 3), "dps": round(dps)}
            for qn, rk in zip(["resume", "short"], ranks):
                res[f"{qn}_med"] = int(np.median(rk)); res[f"{qn}_top10"] = int((rk <= 10).sum())
                res[f"{qn}_top100"] = int((rk <= 100).sum()); res[f"{qn}_top1000"] = int((rk <= 1000).sum())
            print(res, flush=True); out.append(res)
        del m; torch.cuda.empty_cache()
    t = pl.DataFrame(out); print(t)
    json.dump(out, open(f"{a.cache}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
