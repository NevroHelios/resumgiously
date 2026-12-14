# resumgiously

A job-matching engine over **2.2 million live job postings**. You give it a resume and the roles you want, and it
returns ranked picks, each with the reasons it ranked. The batch engine, written in Rust, matches **1 million users
against 2.26 million jobs in about 10 seconds** on one 6-core desktop CPU.

The repository holds the whole system: corpus collection from 50+ sources, a feature pipeline that reads each job
once, the matcher, an evaluation harness, a native engine with benchmarks, and a web app with a chat guide.
No LLM call is made per job or per match.

## At a glance

| | |
|---|---|
| Corpus | 2.6M rows fetched in one day from 50+ live sources; **2.22M unique** after dedup (2.26M after later top-ups) |
| Batch matching | **1M users x 2.26M jobs in ~10 s**: parse 3.0 s + score 6.7 s, 12 threads, Ryzen 5 5500GT |
| Work skipped | **99.7%** of user x job pairs are never scored: role x country buckets, then freshness, experience, level and pay filters |
| Recall of the shortcut | **99.7% recall@50** against scoring every eligible job, while scoring **1.7%** of its pairs (29x faster) |
| Load balancing | skewed groups split into chunks: scoring **27.1 s to 6.7 s (4.1x)** |
| Resume parsing | **313k resumes/s** (12 threads, synthetic resumes), output identical to the Python reference |
| Rust parse vs LLM parse | on 6 real resumes, matching on the Rust parse returns **81%** of the top 30 that matching on a Claude parse returns, at $0 and microseconds per resume |
| Online latency | **p99 0.87 ms** for one request (parse + score, top 50, one thread); 4.4k requests/s with 12 callers |
| Match quality | held-out nDCG@10 **0.525 to 0.680** across evaluation rounds, on blind-judged hypothetical applicants |

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/corpus-dark.png">
  <img alt="Unique jobs by source type" src="docs/img/corpus-light.png" width="720">
</picture>

The corpus is live postings only: employer applicant-tracking systems (Greenhouse, Lever, Ashby, iCIMS, Workday and
20 more), public employment portals (EURES, Trudvsem), job-board feeds and big-company career sites. Fetchers respect
robots.txt, back off on 429 and stop on 403. Rows from job boards whose terms forbid scraping are flagged
`restricted`, kept for internal testing only, and hidden from any public deployment; their fetchers are not in this
repository. See [DATA_SOURCES.md](DATA_SOURCES.md).

### Scale: 1M users in ~10 seconds

The batch engine groups users by the role they ask for and their country, scans only the jobs in that role and
country (plus remote jobs in that role), filters them, and scores what is left with a linear model over shared skills,
level fit, freshness and pay. A group's jobs are scanned once for all its members.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/skew-dark.png">
  <img alt="Scoring time before and after splitting skewed groups" src="docs/img/skew-light.png" width="720">
</picture>

The first version took 27 s, and most of that was a handful of huge groups: the top 1% of groups held 86% of the work,
so 11 of 12 threads sat idle near the end. Splitting groups into chunks of 64 users evens the load (6% of the work in
the top 1%) and cut scoring to 6.7 s.

| 1M users x 2.26M jobs | time |
|---|---:|
| Parse 1M resumes (Rust, 12 threads) | 3.0 s |
| Score: role x country groups as formed | 27.1 s |
| Score: groups split into chunks of 64 | **6.7 s** |
| Score, Python + SciPy (same scorer, 1 thread, extrapolated) | ~5.5 min |
| Score every user against every job (no buckets, 12 threads, extrapolated) | ~11 min |
| First pipeline: BM25 + embeddings + rescoring, Python | 2 h 25 min |

### Does the shortcut lose good matches?

Bucketing by role is only safe if it keeps what an exhaustive search would find. On 20,000 synthetic users with a
stated role, the bucketed top 50 is compared with the top 50 from scoring every job in the user's country plus every
remote job, with the same filters and score:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/recall-dark.png">
  <img alt="recall@50 at three role-label accuracies" src="docs/img/recall-light.png" width="720">
</picture>

- When the stated role is right, buckets recover **99.7%** of the exhaustive top 50 in that role, from 1.7% of the
  pairs (0.18 s vs 5.29 s for 20k users).
- Recall falls in step with wrong role labels (89.6% at 90% right, 80.0% at 80% right), so the loss comes from the
  label, not from the search.
- Without the role constraint, only a third of the exhaustive top 50 is in the stated role at all: skill overlap alone
  pulls in jobs from neighbouring roles. That is why users pick roles and the engine buckets by them.

### Parsing: Rust, C++ and Python

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/parse-dark.png">
  <img alt="Resume parsing throughput by implementation" src="docs/img/parse-light.png" width="720">
</picture>

The parser (sections, dates, years of experience, career stage, level, and skills from a 400k-alias dictionary) was
ported from Python to Rust and C++. All three produce identical output on 467 evaluation resumes and 20,000 synthetic
ones (same years, stage, level and skill set on every resume).

| | Rust | C++ | Python |
|---|---:|---:|---:|
| µs per resume, 1 thread (synthetic) | 21.1 | 46.0 | 191.8 |
| Resumes per second, 12 threads | **313k** | 172k | 26k (12 processes) |
| Speed-up over Python, 1 thread, evaluation resumes | **86.7x** | 41.5x | 1x |
| Scoring, ms per user, 1 thread | **0.047** | 0.053 | 0.331 |
| Same top 50 as Python scoring | 98.8% | 98.8% | — |

Evaluation resumes are longer than the synthetic ones and take about six times as long to parse (127 µs each on one
thread).

### Rust parse vs LLM parse: same matches?

Whether two parses look alike matters less than whether they lead to the same jobs. Six real resumes were parsed twice,
once by the Rust parser and once by Claude, and both parses went through the same matcher:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/parse_vs_llm-dark.png">
  <img alt="Overlap of top-30 matches, Rust parse vs Claude parse" src="docs/img/parse_vs_llm-light.png" width="720">
</picture>

On average 81% of the top 30 is the same, and two users got (nearly) identical lists. Against the full pipeline's own
picks, the Rust parse agrees slightly more often than the Claude parse (63 vs 60 of 180 picks). The sample is six
people, so read it as "no worse", not as a precise number.

### Learning from feedback

Each pick can be saved, applied to, or rejected with a reason (role, company, level, location, pay). A rejection
updates the user's profile only along the reason given, so rejecting one company does not push the user away from the
role.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/feedback-dark.png">
  <img alt="precision@10 by feedback policy" src="docs/img/feedback-light.png" width="720">
</picture>

## How it works

```
50+ live sources ──> combine + dedup ──> one corpus (2.2M jobs)
                                           │  read once per job, no LLM:
                                           ├─ skills (Aho-Corasick over ESCO + hand aliases)
                                           ├─ structure (sections, years, must-haves, languages)
                                           ├─ level, location mode, company type, pay (posted or estimated)
                                           ├─ role archetypes (NMF over skills) + role graph (262 roles)
                                           └─ embeddings for technical jobs (GPU)
resume + chosen roles ──> parse ──> profile ──> role x country bucket ──> filters ──> linear score ──> picks + reasons
                                                                                        ▲
                                                 feedback (save / apply / reject with reason)
```

- **Roles, not keywords.** A role graph of 262 roles across AI, software, business and operations maps each pick to
  the roles a user chose, with weighted links to neighbouring roles.
- **Hard constraints first.** Location, work mode, level band, years, pay floor, posting age, languages and blocked
  companies are filters, not score terms.
- **LLMs only where volume is low.** Claude parses an uploaded resume once and answers chat questions; matching never
  calls a model. Every LLM call has a rule-based fallback.
- **Evaluation.** Golden sets for 15 applicants (one real, 14 hypothetical ones written per persona, held out until
  measured, judged blind), pooled re-grading, a 1M-user load test, and a 300-user, 10-day feedback simulation.

The full design, with diagrams, is in [ARCHITECTURE.md](ARCHITECTURE.md); the components and their evaluation are in
[ML_COMPONENTS.md](ML_COMPONENTS.md).

## Repository

| Path | What |
|---|---|
| `code/` | Corpus collection: ATS APIs, employment portals, feeds, sitemaps, career pages, Common Crawl slug discovery |
| `ml/slices/ingest_jobs/` | Per-job features: skills, structure, level, location, company, salary |
| `ml/slices/{archetypes,embed_jobs}/` | Role archetypes (NMF) and job embeddings |
| `ml/slices/daily_match/` | The matcher: profiles, filters, retrieval, ranking, reasons, pay |
| `ml/slices/{onboard_user,reply}/` | Resume parsing, preferences, feedback; reply understanding |
| `ml/slices/evaluate/` | Metrics, gold labels, load test, persona simulation |
| `native/` | Rust and C++ parser + scorer, benchmarks and their results ([native/README.md](native/README.md)) |
| `web/` | FastAPI server and React front end ([web/README.md](web/README.md)) |
| `data/role_graph/` | The role graph and its viewer |
| `eval/` | Hypothetical and synthetic resumes, reply sets, evaluation scripts |

**Not included:** the job corpus and derived features (several GB; rebuilt by `code/` and `ml/`), real people's
resumes, and anything derived from them (gold sets, judged pools). Tests that need them are skipped with the reason.

## Run it

Needs Python 3.12 with [uv](https://docs.astral.sh/uv/), Node 20+ with [pnpm](https://pnpm.io/), and Rust for
`native/`.

```bash
uv sync                                     # Python dependencies
uv run pytest                               # 523 tests; 26 that need local data are skipped
cd web/ui && pnpm install && pnpm build     # front end -> web/ui/dist
cd ../.. && uv run python -m web.server     # http://127.0.0.1:8000 (needs a corpus, see DATA_SOURCES.md)
```

Collect a corpus with the fetchers in `code/` (see [DATA_SOURCES.md](DATA_SOURCES.md)), build features with each
slice's `run.py`, then run the native benchmarks as described in [native/README.md](native/README.md).

## Stack

Python 3.12, Polars, DuckDB, NumPy/SciPy, scikit-learn, LightGBM, pyahocorasick, PyTorch (embeddings, GPU), Rust
(rayon), C++, FastAPI, React + TypeScript (Vite), Claude for resume parsing and chat.
