# embed_jobs (C8): technical-job selection + GPU embeddings

```
uv run python -m ml.slices.embed_jobs.run --model e5-small [--dev] [--max-len 512] [--batch 64]   # the shipped embeddings
uv run python -m ml.slices.embed_jobs.compare [--models e5-small,e5-base,bge-m3,gte-base]        # model bake-off on dev (GPU)
uv run python -m ml.slices.embed_jobs.select [corpus.parquet]                                     # print bucket counts only
uv run pytest -q ml/slices/embed_jobs/tests                                                       # CPU only, no model loaded
```
`run.py`'s `--model` default is `bge-m3`; the shipped embeddings are e5-small, so pass `--model e5-small`.

Outputs (`features[/dev]/`):
- `job_emb_<day>.npy`: float16, L2-normalised, 384-d, one row per selected job.
- `job_emb_index_<day>.parquet` (contract `job_emb_index`): `uid, row, bucket, restricted`. It maps uids to rows.
- `job_emb_<day>_meta.json`: model path, HF id, revision, query and passage prefixes, max_len, timing. `daily_match/ann.py`
  reads the model and `query_prefix` from it, so queries are embedded the same way as the jobs.

The full run also left `*_e5small` copies of all three files (same bytes; the meta copy has the newer, fuller fields).

## GPU only
`run.py` exits with an error if CUDA is not available: it never embeds on CPU. `compare.py` asserts CUDA too.
`daily_match` encodes user queries on the GPU and refuses more than 1k queries on CPU. Checkpoints go to
`cache/emb_<dev|full>_<day>_L<max_len>_<model>/chunk_*.npy` (20k docs each), so a crash resumes at the next chunk.

## What `select.py` picks, and why
The users are technical (real:demo and the hypo users are software, data and ML people), and embedding all 2.2M jobs at
~300 docs/s would take about 2 hours of GPU. So only technical jobs are embedded. Non-technical users fall back to
BM25 in daily_match. A job gets a `bucket` and is kept when any rule holds:

| bucket | rule |
|---|---|
| `it` | EURES rows with an ESCO occupation whose ISCO code is IT (25xx, 35xx, 2120; `config/esco_isco.json`) |
| `it` | no occupation code and the title matches `IT_RE` (`code/tech_share.py`: software, developer, data engineer/scientist, ML/AI, DevOps, QA, cloud ... in EN/DE/FR/ES/PT/IT/NL/PL/RU/JA) |
| `tech_sw` | a generic technical title (ISCO 211/213/214/215/31, `TECH_RE` engineer/technician words, or analyst / scientist / research / architect / product manager / founding / intern) **and** >= 3 distinct software terms in the first 6,000 description characters |
| `tech_sw` | no occupation code and >= 6 distinct software terms, whatever the title |

Software terms (`SW_TERMS`, 33 regexes): python, java, sql, kubernetes, docker, AWS/Azure/GCP, APIs, react,
TypeScript/JavaScript, C++, Go, Rust, LLMs, machine learning, PyTorch, TensorFlow, git, CI/CD, microservices, linux,
backend/frontend, software, AI/ML, benchmarks, evals, training data, data pipelines, cloud.

A non-IT occupation code wins over the title: a EURES row coded as a non-technical occupation is not picked up by an IT
title word. The software-term rule exists for titles like "Mechanical Engineer" or "Research Scientist", which are
technical only when the posting describes software work.

**Full corpus (2026-12-07 corpus):** 280,003 of 2,217,484 jobs (12.6%): `it` 225,665, `tech_sw` 54,338; 90,026
of them are `restricted` (JobSpy) rows. Selection takes 168 s (`logs/embed_jobs_full.log`). Dev: 18,087 of 117,172.

Doc text: `passage_prefix + title + " | " + company + "\n" + description[:8000]`, truncated to `max_len` tokens.

## Benchmarks (RTX 3060, fp16)
`logs/bench_embed_tfidf.json` (dev, 117,172 jobs), e5-small throughput by max_len:

| max_len | docs/s | 1M jobs | 2.2M jobs |
|---|---|---|---|
| 128 | 1,287 | 12.9 min | 28.5 min |
| 256 | 914 | 18.2 min | 40.1 min |
| 512 | 378 | 44.0 min | 96.9 min |

The TF-IDF alternative on the same sample: fit 62.7 s, vocabulary 136,124, 207 non-zeros per doc, 194 MB RAM / 135 MB
on disk for dev; projected 3.65 GB RAM / 2.53 GB disk for 2.2M jobs.

**Shipped full run** (`features/job_emb_2026-12-07_meta.json`): 280,003 jobs, 384-d, max_len 512, e5-small, **17.8 min
at 312 docs/s**, 215 MB on disk (float16).

## Model bake-off (`compare.py`, dev technical subset; `cache/emb_compare/results{,_e5}.json`)
- `t2jd`: the query is a job title plus its requirement skills, and the target is its own JD (or a same title +
  company posting) among ~18k jobs. MRR and recall@10 over 2,000 queries.
- `dup R@10`: recall@10 of near-duplicate postings.
- `dps`: docs/s at max_len 512.
- Doc variants: `full` = title | company + description; `treq` = title + C2 must-haves.

| model | variant | t2jd MRR | t2jd R@10 | dup R@10 | docs/s |
|---|---|---|---|---|---|
| **e5-small** | full | **0.574** | 0.708 | 0.684 | **343** |
| e5-small | treq | **0.852** | **0.929** | 0.550 | 427 |
| e5-base | full | 0.535 | 0.681 | 0.475 | 129 |
| e5-base | treq | 0.822 | 0.921 | 0.482 | 200 |
| bge-m3 | full | 0.564 | 0.708 | **0.943** | 30 |
| bge-m3 | treq | 0.826 | 0.921 | 0.699 | 50 |
| gte-base | full | 0.480 | 0.645 | 0.801 | 76 |
| gte-base | treq | 0.577 | 0.745 | 0.667 | 163 |

**e5-small is kept.** It is best or tied on title-to-JD retrieval in both variants. bge-m3 is better only on
duplicate recall (0.94 vs 0.68), which is a dedup task, not matching, and it is ~11x slower (30 vs 343 docs/s,
about 2.5 hours for the 280k jobs vs ~18 min). No model finds demo's 18 golden jobs well from the resume or a short
target query (0-2 of 18 in the top 10 for every model; `resume_*` / `short_*` fields), so the dense side is one
signal among several in daily_match, not a ranker on its own.

## Files
| file | role |
|---|---|
| `select.py` | technical-job filter (`select(corpus_path)` -> uid, title, company, description, restricted, bucket) |
| `run.py` | GPU embedding with chunk checkpoints; `MODELS` holds paths, HF ids and prefixes |
| `compare.py` | model bake-off (t2jd, dup, golden ranks, speed) |
| `tests/test_select.py` | bucket rules on a 10-row fixture parquet (ISCO map monkeypatched) |

## Gaps
- Non-technical jobs have no embedding (by design); a non-technical user gets BM25-only rescoring.
- `run.py --model` defaults to bge-m3, not the shipped e5-small.
- The `treq` variant wins t2jd for every model, but the shipped embeddings use `full`: treq needs `job_structure`
  first and loses duplicate recall. Not yet tested inside daily_match.
- `select.py` imports `code/tech_share.py` through `sys.path` (relative to the repo root), so run it from the root.
