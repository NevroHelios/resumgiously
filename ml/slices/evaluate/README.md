# evaluate/ — evaluation harness (build first; matchers plug into it)

Reads contract tables only (`matches`, `candidates`, `user_profiles`, `job_level`, `job_location`, `job_archetypes`),
the golden JSONs, the synthetic users and the corpus (for `company`, `title`, `country`, `remote`). Writes nothing
outside this folder (`results/`).

**Entry point:** `uv run python -m ml.slices.evaluate.run [--dev] [--what gold,persona,load]` (default `gold,persona`;
`load` reruns the load test: minutes on 1M users; `--dev` uses the first 100k users). It reads
`features/[dev/]matches_<day>.parquet` and, if present, `candidates_<day>.parquet`. If `matches` is missing it prints
so and exits 0. Output: `results/eval_<day>[_dev].{json,md}`.

Status (2026-12-08): gold runs per eval user (real:demo + 8 hypothetical users, see "Gold metrics" below) with a
tune vs held-out macro summary; persona sanity reads the `job_level` and `job_location` contracts (no fallbacks on
dev). Current numbers: the round table in `ml/slices/daily_match/README.md` ("Round 1"): macro nDCG@10 0.673 tune (7) /
0.709 held-out (2), union labels with pool. `results/eval_2026-12-07_dev.md` is the last full dev run (03:08, before
round 1's profile fields).

| Module | CLI | What |
|---|---|---|
| `run.py` | `uv run python -m ml.slices.evaluate.run [--dev] [--what gold,persona,load] [--k 10] [--sample-users 50000]` | gold metrics per real user + per-persona sanity + load test, for one day |
| `sanity.py` | (library) | per-persona sanity on top-k picks: level gap, window/location/never-company violations, duplicate companies, share with k matches |
| `gold.py` | `uv run python -m ml.slices.evaluate.gold [--out labels.parquet]` | `eval/golden/*.json` → labels `(user_id, uid, grade 0-3, band)`; the real user's file → `real:demo` |
| `personas.py` | (library) | persona = `stage\|eng/non_eng` from `user_profiles` → `eval/users/*.txt` header → `users/synthetic_load_users_*.parquet` |
| `metrics.py` | `uv run python -m ml.slices.evaluate.metrics --matches <parquet> [--k 3] [--out x.json]` | NDCG@k, P@k, judged@k, coverage@k, diversity@k, one row per persona + ALL |
| `ablate.py` | `uv run python -m ml.slices.evaluate.ablate "features/dev/matches_*_2026-12-07.parquet" [--by-persona] [--out results/ablation]` | one comparison table across matches tables, with latency if logged |
| `load_test.py` | `uv run python -m ml.slices.evaluate.load_test [--key arch1\|level] [--workers 8] [--executor thread\|process] [--matcher mod:fn] [--sample-groups N] [--time-keys ...]` | groups + per-group timing on the 1M synthetic users, projections to 1e9 |
| `mock_matcher.py` | (plugin) | default `match_group` for the load test; also `sleep_match_group` |
| `simulate.py` | `uv run python -m ml.slices.evaluate.simulate [--users 200 --days 30]` | P1 persona-simulation stub |
| `simulate.py --matcher daily_match` (+ `simulate_real.py`) | `uv run python -m ml.slices.evaluate.simulate --matcher daily_match --users 300 --days 10 [--seed 1]` | wave 3: persona simulation on the real matcher + C13 + C7 feedback (~2.5 min) |

Run everything with `PYTHONUTF8=1 PYTHONIOENCODING=utf-8 uv run ...` from the project root. Tests:
`uv run pytest -q ml/slices/evaluate/tests` (26 tests).

## Gold metrics in run.py (per labeled eval user)
- **Users:** every user with a file in `eval/golden/`: `real:demo` (`demo_top10_<day>.json`, 18 jobs, band 1, grades
  3/2/1) and the 8 `hypo:*` users (`hypo_<name>_<day>.json`, one per user). `gold.py` reads
  them into one labels table `(user_id, uid, grade 0-3, band)`.
- **Pool labels:** `demo_pool_<day>.json` holds 102 more judged demo jobs pooled from system outputs (band null,
  includes JobSpy rows and low grades). Skipped by default; `GOLD_INCLUDE_POOL=1` (or `gold --pool`, or an explicit
  `--golden` glob) reads the union, 120 labels for demo. The round results use the union.
- **Tune vs held-out:** `HELD_OUT = {hypo:nl_sre_senior, hypo:pl_qa_auto}` in `run.py`. `gold_summary()` reports macro
  nDCG@10, nDCG@3 and judged@10 for the tune set (7 users) and the held-out set (2) separately; a labelled user with
  no picks counts as 0. Held-out users' gold jobs are kept out of the readable `.md` report (they stay in the json),
  and their golden files are not read while developing the matcher. See ARCHITECTURE.md "Iteration protocol".
- **Relevant = grade >= 1**, so runners-up count; `_g2` columns use grade >= 2.
- `ndcg@10`, `ndcg@3`: gain `2^grade - 1`, unlabeled picks = 0, ideal DCG from the user's own labels (so a list can
  only reach 1.0 by holding the user's best-graded jobs). `judged@k` = labeled share of the top k.
- `picks_recall@10_*`: final `matches` list. `cand_recall@{10,50,200}_*`: the user's `candidates` group (retrieval,
  before per-user filters); the group is `u:<user_id>|...` (daily_match writes one per real user), else the group
  holding most of the user's picks. Without `candidates`, recall@50/200 are not reported (matches hold <= 10 picks).
- `--dry-run` reads daily_match's `--dry-run` outputs (`features[/dev]/_daily_match/dry_run/`), which is how rounds
  are scored without touching the contract tables.
- Every gold uid of a tune user is listed with its pick rank and candidate position, so misses are visible.
- Bands 2-4 are not sampled yet; the pool file is the only source of low grades, so precision-type numbers remain
  optimistic.

## Persona sanity in run.py (top 10, synthetic users; sample of 50k users by default)
One row per persona (`stage\|eng`) + ALL: `share_full@10`, `picks_mean`, level-gap shares (`job level - user level`:
<=-2, -1, 0, +1, >=+2, unknown), `outside_window` (gap outside `[level_lo, level_hi]`), `loc_violation` / `loc_unknown`,
`never_company`, `users_dup_company` (users with a repeated company in their top 10), `dup_company_mean`.
- Location rule: remote_global ok; remote_only user + onsite/hybrid = violation; onsite/hybrid/remote_region whose
  country list excludes the user's country = violation; no country list or unknown mode = unknown. `UK` = `GB`.
- Job facts come from `job_level` / `job_location` when they exist; until then from fallbacks (title regex for level;
  corpus `country`/`remote` columns for location, where remote jobs count as eligible and about half the dev corpus
  has no country, hence high `loc_unknown`). The report prints which source was used. Treat fallback numbers as rough.

## Metric definitions for metrics.py / ablate.py (k = 3 by default)
- A ranked list = one `(user_id, date)`; per-list values are averaged per user, then per persona group, plus `ALL`.
- **Gain** `2^grade - 1`, discount `log2(pos + 1)`; ideal DCG from the user's own gold labels. Users without a
  grade ≥ 1 label get no NDCG.
- **Unlabeled pairs, two variants.** `*_unl0`: unlabeled = grade 0 (pessimistic). `*_lab`: condensed list, unlabeled
  pairs dropped before taking the top k (optimistic). `judged@k` = share of the top k that is labeled; read both
  variants through it. With today's gold set (the real user only, band 1 only, all grades ≥ 1) `*_lab` is close to meaningless
  for bad rankers until bands 2–4 are labeled; use `*_unl0` as the headline.
- **P@k**: grade ≥ 2 is relevant. `unl0` divides by k, `lab` by the number of labeled items taken.
- **coverage@k**: share of users (in matches ∪ gold ∪ optional universe) whose list has ≥ k distinct jobs.
- **diversity@k**: mean distinct dominant archetypes (`job_archetypes.arch_ids[0]`) in the top k if C6 is built,
  else distinct companies. Both `div_arch@k` and `div_company@k` are always reported.
- **Latency** in ablations: `latency_ms` column in the matches parquet, or a sidecar `<stem>.timing.json` /
  `<stem>.meta.json` with `ms_per_user` or `total_s`. (The contract `validate()` drops extra columns, so the sidecar
  is the reliable channel; daily_match should write one.)
- Quality numbers come only from real users (ML_COMPONENTS "Users at three scales"); synthetic users are used here only
  for persona lookup in coverage/diversity and for the load test.

## Load test (1M synthetic users, mock matcher)
See `results/load_test.md` / `.json` for the full run (2026-12-08 01:01, 12-core AMD laptop, 8 threads, mock matcher,
3 picks per user). Measured, for key `arch1|level` (1,008 groups, all timed): **12.2 s wall** for 1M users, 92.7 s summed
per-group elapsed time, 77.5 s process CPU; per group p50 0.044 s, p95 0.32 s, max 3.0 s (the 43,680-user group);
99.98% of users got 3 picks. Finer keys: `+region` 19.1 s wall (2,988 groups), `+country` 169.7 s wall (29,545 groups).
Fit `a + b*users`: a = 0.026 s/group, b = 66 us/user. Timings move by ~30% between runs on this laptop (an earlier run
gave 17.4 s wall). Everything other than the 1M run is extrapolated from that fit: 1e9 users = ~18-26 worker-hours,
~1 USD at an assumed 0.04 USD/vCPU-hour, compute only. These are **mock** numbers: they measure the harness, the
group partitioning and numpy filtering, not BM25/ANN retrieval or a ranker, and nothing about I/O or storage.

Group stats match `users/synthetic_load_users_1000000_report.json` (1,008 / 2,988 / 29,545 groups).

Projection models (both printed): **A** = the ML_COMPONENTS assumption (N/1000 groups of 1000 users). **B** = this key:
expected distinct keys when N users are drawn from the measured key shares. `arch1|level` has a bounded cardinality
(144 × 7), so at 1e8–1e9 users B keeps ~1,008 groups of ~1e5–1e6 users each: the "1 group per 1000 users" assumption
only holds near 1e6; above that the cost model is dominated by the per-user term b, not per-group retrieval
(a model property, not measured).
The mock has no BM25/ANN index or ranker, so absolute numbers are a floor for plumbing; plug the real C9/C11 in with
`--matcher ml.slices.daily_match.<module>:match_group` (signature `match_group(group_key, users_df) -> matches_df`,
optional `setup(context)` called once per worker).

## Persona simulation (P1 stub) — plumbing, not accuracy
`simulate.py`: 12 archetypes, 3,000 jobs, users with a hidden preferred archetype and a hidden avoided company, a flat
random starting `user_mix`, 3 picks a day (1 exploratory), clicks from an assumed model, the C7 update
`α·user_mix + β·mean(liked) − γ·mean(role-rejected)`, and `reject_company` going only to the never-list.
`recovery()` reports hidden-archetype top-1 recovery, its weight, and how often the avoided company is blocked.
Default run (200 users, 30 days): top-1 recovery 0.47 with feedback vs 0.06 without (chance 0.08); avoided company
blocked for 58%, no other company ever blocked. This only shows the loop and the attribution split are wired; the click
model returns its own assumptions, so never quote it as match quality.

## Persona simulation on the real matcher (wave 3), loop check, not match quality
Results are in `results/simulate_daily_match{,_seed1}.{json,md}`.

**Setup:**
- 300 synthetic `syn:*` users, each with a hidden truth:
  - 25% are "company_only": their only hidden preference is 1–2 disliked companies.
  - The rest get independent traits: archetype drift (the true archetype is the profile's 2nd one), no level stretch
    upward, remote-only, needs a listed salary, disliked companies.
- Each day, the real `daily_match` plugin ranks 120 jobs per user on the dev index, and the first 10 the user has not
  seen are shown.
  - ANN is off because the GPU is busy. Synthetic users have no text anyway.
- Behaviour comes from a noisy assumed model. Replies are generated as EN/Hinglish/DE text and parsed by C13, which
  reads the simulator's templates with 0.84 accuracy.
- The profiles are then updated by `onboard_user.feedback.apply_feedback`.

**Metric:** "ranked p@10" is the share of the matcher's top 10 for the current profile that is relevant under the
hidden truth.

| ranked p@10 | day 0 | day 3 | day 9 (seed 0) | day 9 (seed 1) |
|---|---|---|---|---|
| frozen (no feedback) | 0.146 | 0.146 | 0.146 | 0.133 |
| naive (every negative = role rejection) | 0.146 | 0.164 | 0.166 | 0.174 |
| **attribution (C7 + per-user logistic)** | 0.146 | **0.174** | **0.181** | **0.191** |
| oracle (hidden truth in the profile) | 0.227 | 0.227 | 0.227 | 0.251 |

**Learning curve:**
- With attribution, the loop closes 43% (seed 0) and 49% (seed 1) of the frozen→oracle gap. Naive closes 25% / 35%.
- Most of the gain comes in days 1–3, and it keeps creeping up through day 9.

**Per trait, day 9, seed 0 (frozen → attribution, oracle in brackets):**
- remote: 0.051 → 0.122 (0.157)
- level: 0.058 → 0.105 (0.144)
- pay: 0.037 → 0.083 (0.104)
- drift: 0.018 → 0.055 (0.177)

**Profile recovery, day 9 (seed 0 / seed 1):**
- `remote_only` is set for 62% / 76% of remote users, and for 0% of the others.
  - An earlier version let implicit signals alone set it and wrongly set it for 14%. Now C15 hard filters need an
    explicit reply.
- The level window is narrowed for 81% / 90% of the users who should get it.
- `hide_no_salary` is set for 83% / 95%.
- Disliked companies blocked: 32% / 30%.
- Non-disliked companies blocked: 5% / 4%. All of these come from implicit 6-skip blocks.

**Company rejections must not move `user_mix`:**
- With attribution, 0 company rejections entered the γ term, against 148 / 171 for naive. The counterfactual
  `user_mix` L1 they caused is 0.0 for attribution against 1.94 / 2.58 for naive.
- Company-only users still drift in L1 (0.51 by day 9) because their likes feed the β term, which is legitimate.
  Their dominant archetype changed for 4% / 16%, against 7% / 18% for naive.

**Limits:**
- Absolute precision is low even for the oracle (0.23). For textless synthetic users, the matcher retrieves by C6
  archetype words alone, and only about 30% of its top 10 load ≥ 0.3 on the user's archetype.
- Drift recovery is only ~21%, because without an exploration slot the true archetype is rarely shown.
- `p@10 shown` (what the user actually saw) falls day over day in every arm. The sim walks down a fixed list.
- **These results (02:52 / 02:54) predate** daily_match's already-shown filter and exploration slot. `simulate_real.py`
  has since been wired to both (the plugin's `set_context(impressions, date)` gets the simulated impression log, so
  the matcher itself skips shown jobs and holds 1 explore slot). Re-run both seeds before quoting drift recovery.

## Open items
- Gold is 9 users (1 real, 8 hypothetical), so macro nDCG moves by several points per user; 20-50 real users are
  needed before any number is an evaluation rather than a check.
- Bands 2-4 (sampled negatives) are not labeled for any user; with JobSpy rows shown, unlabeled good fits count as 0.
- Persona `loc_violation` ignores `sponsors_visa`, `countries_ok` and region scopes, so it over-counts.
- Re-run the persona simulation with the seen-filter and exploration slot (above).
- Persona `engineering` for `eval/users/*.txt` is inferred from the `target:` line unless an `engineering:` header line
  is given; add the line when labelling new users.
