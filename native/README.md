# native: Rust and C++ engine

Ports of the Python resume parser and the batch scorer, built as shared libraries and driven from Python with
`ctypes`. Results from the runs quoted in the main README are in `results/`.

| File | What |
|---|---|
| `fastparse/src/lib.rs` | Rust: resume parser (`fp_parse_batch`) and grouped scorer (`fp_score`), parallel with rayon |
| `cpp/fastparse.cpp` | The same parser and scorer in C++ (`cp_*`), for comparison |
| `export_dict.py` | Exports the exact alias table the Python skill matcher builds, so all three parsers agree |
| `bench_native.py` | Fidelity (Rust and C++ vs the Python reference), parse throughput by thread count, scoring speed |
| `bench_rust.py` | 1M users x all jobs: where scoring time goes, group skew, cross product, latency and QPS |
| `recall_bench.py` | recall@50 of role x country buckets against exhaustive scoring, at 100 / 90 / 80% role-label accuracy |

## How the scorer works

- Jobs are sorted by `(role, country)`, with remote jobs under a country code of their own, so each bucket is one
  contiguous range.
- Users are grouped by `(stated role, country)` and split into chunks of at most 64. A chunk scans its two ranges
  (its country, and remote) once for all members.
- Per job: freshness (30 days), years and level filters, then `score = shared_skills / sqrt(job_skills) + pay + freshness
  - level_gap`, with a bounded heap per user for the top 50.
- Shared skills are counted through an inverted list of the chunk's skills, so a job costs its own skill count, not
  users x skills.

## Run

Needs Rust, Python 3.12 with uv, and a corpus with features built (see the main README).

```bash
cd native/fastparse && cargo build --release && cd ../..
PYTHONPATH=. uv run python native/export_dict.py native/skills_dict.json
uv run python native/bench_native.py native/results/bench_full.json
uv run python native/bench_rust.py native/results/bench_rust.json
uv run python native/recall_bench.py native/results/recall.json 20000
```

Set `REPO_ROOT` if you run the scripts from outside the repository root. `cpp/build.bat` builds the C++ library with
MSVC.

## Results in brief (Ryzen 5 5500GT, 6 cores / 12 threads)

| | |
|---|---:|
| Parse 1M synthetic resumes, 12 threads | 3.0 s (313k-338k / s) |
| Score 1M users x 2.26M jobs, chunks of 64 | 6.7 s |
| Same, groups unsplit | 27.1 s |
| Pairs scored per user (mean) | ~6.2k of 2.26M |
| recall@50 vs exhaustive, stated role right | 99.7% |
| One request (parse + score, top 50), p50 / p99 | 0.39 / 0.87 ms |
| Fidelity vs Python on 467 evaluation + 20k synthetic resumes | identical |
