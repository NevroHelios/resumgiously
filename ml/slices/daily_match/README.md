# daily_match (C9 retrieval, C11 day-0 rank, C14 reasons, C7 impression log)

```
uv run python -m ml.slices.daily_match.run --dev                   # dev real users (real:demo), 117k dev jobs
uv run python -m ml.slices.daily_match.run --dev --users 10000     # + 10k synthetic load users
uv run python -m ml.slices.daily_match.run [--users N]             # full corpus (2.2M jobs) + full user table (1M)
uv run python -m ml.slices.daily_match.run --users 300 --no-ann --dry-run   # full-corpus smoke test (see below)
uv run python -m pytest -q ml/slices/daily_match/tests             # 19 tests (~20 s; the golden one loads the dev index)
uv run python -m ml.slices.evaluate.run --dev --what gold,persona  # golden + persona sanity on the last run
```
Options: `--top-k` (default 10), `--seed`, `--rebuild-index`, `--no-impressions`, `--log-synthetic`, `--no-ann`
(BM25 only), `--no-rescore` (group lists only), `--shown-days N` (already-shown window, 0 = off), `--explore N`
(exploration slots, 0 = off), `--dry-run` (tables + meta go to `features[/dev]/_daily_match/dry_run/`, no impressions),
`--progress N` (log every N groups), `--synthetic-text` (COST BENCHMARK ONLY: gives every synthetic user the
words of a random job as query text, so per-user BM25 + embedding runs for all users).
Outputs (all through `contracts.write`): `candidates`, `matches`, `impressions` in `features[/dev]/`, plus a sidecar
`matches_<day>.meta.json` with provenance, timing per stage, rescoring cost, coverage and the golden check.

## Files
| file | role |
|---|---|
| `config.py` | every knob: N, RRF k and per-user list weights, local top N, storage caps, eligibility (restricted, visa), score weights, fits, company cap, already-shown window, exploration |
| `index.py` | BM25 over `title x3 + C2 must-haves + first 300 description tokens`, persisted in `features[/dev]/_daily_match/bm25_<day>/` in the bm25s file layout + a doc-major copy for per-user scoring on pool docs. Streamed build (50k-row batches, 6 tokenizer processes, lucene weights computed in numpy, tested equal to bm25s); the full index drops terms in < 2 docs and is memory-mapped |
| `ann.py` | C8 dense side: loads `features/job_emb_<day>.npy` + `job_emb_index` (only rows whose uid is in this corpus), reads `model`, `query_prefix`, `trust_remote_code` from `job_emb_<day>_meta.json` (e5 → `"query: "` when no prefix is given), GPU query encoding (refuses >1k queries on CPU), exact inner-product search (torch on GPU) |
| `jobs.py` | per-job features (~3–7 s on dev): age, level + confidence, location mode + countries + regions → `elig_countries`, visa, company key, salary, unpaid trial, `restricted` |
| `profiles.py` | loads `user_profiles`, group key, group query, user text, skill names and aliases |
| `match.py` | `Matcher`: group retrieval (BM25 + ANN, RRF), local lists, per-user filters, per-user rescoring (`GroupPool`), score, caps, top-k |
| `ranker.py` | C11: `pool_features` (THE feature function, used by `rank_user` at serving and by training), `linear_score` (day-0), `LgbmRanker`, `scorer()` by `CFG["ranker"]` |
| `train.py` | C11 training: rows from the matcher's own `keep_all` frames, LOUO experiments, final fit -> `cache/ranker/` |
| `reasons.py` | C14 templates |
| `impressions.py` | append-only impression log; `recent_shown` (the already-shown window); the exploration sidecar |
| `plugin.py` | adapter for `evaluate.load_test` and the persona simulation (`set_context(impressions, date)`, `match_group(..., keep_all=True)`) |

## Pipeline
1. **Group key (C9):** (dominant archetype, level) → `a<arch>|L<lvl>`. C6 is built now, so every dev and synthetic user has one (real:demo → `a9|L1`, LLM/ML). Fallbacks `q:<target terms>|L` / `s:<stage>|L` remain for users without archetypes.
2. **Group lists:** BM25 over the group query (tokens used by ≥ 20% of members + C6 archetype words) and ANN over the group vector (normalised mean of the members' query embeddings; groups with no member text encode their query words), each top 1000 over the group-eligible jobs, fused by RRF (k = 60) → `candidates` `<group>`. Per distinct (country, remote_only, visa-allowed) a local list re-uses both score vectors → `<group>@<CC>[:remote][:novisa]`.
3. **Eligibility:** posted ≤ 365 days ago (unknown allowed); inside the members' level bands (hard only for job level confidence ≥ 0.6); `restricted` rows only if `show_restricted` (**default True for tests, as the user asked; production sets False**).
4. **Per-user filters:** level band; location (below); `remote_only`, `hide_no_salary`, `hide_unpaid_trial`, `never_companies`; **already shown**: any job in the user's impressions with `shown_at` in [day − 30, day) (`shown_window_days`; the match day itself is outside the window, so re-running a day is idempotent) is never picked again. Shown jobs are still scored, so the profile's ranking (`keep_all`, golden check, simulation's "ranked" metric) keeps them, flagged `already_shown`. Last-resort top-up if < 30 unshown jobs survive.
5. **Per-user rescoring (fixes group-query dilution):** each user's pool (group list ∪ their local list, ~1–2k docs) is re-ranked by weighted RRF of the group rank (w 0.5), the user's OWN BM25 query (target ×2 + query_text) scored on the pool docs only (sparse column slice of a doc-major matrix sliced once per group), and the user's OWN query embedding (cosine on the pool docs, matvec). No corpus-wide query per user. Every real user's fused list is written to `candidates` as `u:<user_id>|<group>` (evaluate reads it as the user's retrieval list).
6. **Day-0 score (C11):** `1.0·retrieval + 0.6·core-skill coverage + 0.5·level fit + 0.2·location fit + 0.1·freshness + 0.5·title fit + 0.3·archetype fit + 0.5·experience fit + 0.5·language fit`; retrieval = normalised per-user RRF. Round-1 features (see "Round 1" below).
7. **Caps:** at most 1 job per company in the top 10 (`max_per_company`; `strict_company_cap`: a user with too few companies gets fewer picks, never a repeat); at most 2 visa-abroad jobs (`max_visa_abroad_top`); duplicate postings (same normalised title at the same company or at a company whose key contains the other's, `dedup_titles`) keep one.
8. **Exploration (C9/C7), 1 of the top 10** (`explore_slots`, 0 = off; `explore_position`, default the last slot). It replaces the 10th pick (a short list gets it appended). Source, drawn by a RNG seeded with crc32(`user_id|date`), with chance ∝ weight: the user's 2nd and 3rd archetypes (their `arch_w`) or an adjacent level (`explore_level_w` = 0.25).
   - Archetype source: jobs whose top C6 archetype is that one (loading ≥ 0.3), highest loading first. These pass the same user filters, the already-shown filter, the company cap and the visa cap. The first 50 survivors are scored with the day-0 features minus retrieval, and the pick is uniform among the best 5.
   - Level source: jobs from the user's own pool at gap ±1 (confident level), choosing the gap the main picks have least of. The pick is uniform among the best 5 by score. A user whose band excludes ±1 gets no level exploration.
   - Marked in reasons ("Something a bit different: from your #2 interest (platform engineer · ci/cd, python) · …" / "… one level up from your usual picks · …").
   - Marked in impressions: the contract has no slot column, so each explore pick is logged in the sidecar `features[/dev]/_daily_match/impressions_explore_<day>.parquet` (user_id, uid, position, shown_at, kind, arch_id, level_gap). `impressions.explore_log()` returns the day's impressions with `is_explore`. **Proposal for the lead:** add `slot: String` ("main" | "explore") to the `impressions` contract and drop the sidecar.
9. Reasons (C14) and impressions (real users only).

**Location rules.**
| job | eligible for a user in country C | loc fit |
|---|---|---|
| onsite/hybrid in C, remote listing C | yes | 1.0 |
| remote_global (incl. C3 region GLOBAL) | yes | 1.0 |
| remote with a region (EUROPE, NA, APAC …) and no country list | if C is in the region | 1.0 |
| remote, no country and no region (421 dev jobs; C3 writes them as `remote_region` with empty lists) | yes | 0.6 |
| onsite/hybrid abroad with `sponsors_visa` | only if the profile says `open_to_relocate` (field not yet in the contract), else only from level ≥ 2 | 0.25, max 2 in top 10 |
When C3 lists countries they are authoritative (e.g. "Europe" without RU); regions only widen remote jobs with no country list.

## Round 1 (2026-12-08): grader errors fixed generally
All read the optional contract columns and degrade when they are null.
- **Experience** (C2 `exp_min` vs `user_profiles.exp_years`, fallback `stage_years`): gated when `exp_min > exp_years + exp_gate_slack` (2; `exp_gate` hard|soft), else `exp fit = 1 − gap/(slack+1)`. When C16 is unsure (conf < 0.6) `exp_min` raises the job level (`exp_level`: 2+ yrs → mid, 5+ → senior, 8+ → lead), conf 0.6, `level_src` `…+exp`.
- **Location:** visa-abroad onsite only when `open_to_relocate` is True (`visa_min_user_level` None; an int restores the old level guess). `countries_ok` opens onsite/hybrid in those countries (fit 0.9). Remote jobs with no scope whose location text names a place and never says remote ("San Mateo" + ATS remote flag) become remote in that country, or `unknown` (not shown) when the place is not recognised. Persona `loc_violation` 1.9% → 0.0% (5k synthetic).
- **Language** (C2 `langs_required`): a required language not in `languages` is gated (`lang_gate`); profiles without `languages` assume English + the country's language (`COUNTRY_LANG`) and get a soft 0 instead.
- **Title fit:** target_text split into role phrases (`/ ; , or and`; bracketed tools count `title_secondary` 0.5; place and seniority segments dropped); fit = max over phrases of the idf-weighted (over job titles) share of the phrase's words in the job title. **Archetype fit:** cosine of user_mix and the job's C6 loadings.
- `profiles.group_query` broke frequency ties by Python set order (hash-randomised per process), so multi-member groups retrieved differently run to run; now ties go to first use.
- Weights on priors (title like level 0.5, archetype 0.3 as a weaker version of the same signal, exp like level, lang like level), not searched.

nDCG@10, macro (GOLD_INCLUDE_POOL=1, `--no-ann`, `run --dry-run` then `evaluate --dry-run --what gold`; tune = real:demo
+ 6 hypo users, held-out = hypo:nl_sre_senior, hypo:pl_qa_auto, never tuned on):

| | tune (7) | held-out (2) |
|---|---|---|
| before round 1 | 0.541 | 0.533 |
| round 1, profiles without the new fields (fallbacks) | 0.677 | 0.570 |
| round 1, profiles with exp_years / languages / countries_ok (03:42) | **0.673** | **0.709** |
| same, without title fit / without exp fit+gate | 0.648 / 0.615 | 0.513 / 0.701 |

## Round 2 (2026-12-08): ANN on, new held-out applicants, city / role-conflict / title-country
Protocol: three NEW hypothetical applicants (hypo:us_backend_go, hypo:in_data_analyst, hypo:fr_devops_junior), golden
pools built from matcher top 30 (ANN on and off) + own candidates top 50 + plain BM25 top 30 + plain dense top 30, judged
blind to source. They were held out for the round-2 baseline, then their failures were read and they joined the tune
set; round 3 holds out three fresh ones (ca_ios_mid, sg_data_scientist, gb_security_senior). nl_sre_senior and
pl_qa_auto stay held out permanently. Unjudged top-10 picks are graded after each variant (`eval/pool_unjudged.py`),
so every number below has judged@10 >= 0.96. `bash eval/round.sh <tag> [--set key=json ...]` runs one variant.

| variant (ANN on, union labels) | tune (7) | held-out (5: nl_sre, pl_qa + the 3 round-2 users) |
|---|---|---|
| round-1 code, BM25 only (upstream tables rebuilt since round 1) | 0.643 | — |
| round-1 code, ANN on | 0.695 | 0.525 |
| + title compounds ("Front End" = frontend, full stack, devops, CI/CD, Node.js ...) | 0.703 | 0.528 |
| + role conflict (trainer / tutor / faculty / postdoc / recruiter / sales titles, weight -0.7) | 0.705 | 0.549 |
| + city fit (metros named in the target: other in-country city 0.4, no city 0.8, weight 0.5) | 0.695 | 0.579 |
| + title-country gate (title names only countries the user does not accept; full names only) | **0.695** | **0.582** |

Per new user, baseline → final: in_data_analyst 0.49 → 0.69, us_backend_go 0.42 → 0.49, fr_devops_junior 0.61 → 0.63.
The permanent held-out pair did not move (nl_sre 0.71, pl_qa 0.39). The tune loss is be_newgrad_blr (a grade-3 Pune
job for a "Bengaluru or remote India" target now ranks lower: the judge was more lenient than the stated target).
A first title-country version read 2-letter codes ("QA", "IT", "HR") as countries and cut pl_qa_auto 0.39 → 0.16; caught
by checking gated titles corpus-wide (not the held-out labels), fixed by matching full names only.
C11 LightGBM (train.py) still loses to the linear score (LOUO 0.689 linear vs 0.686 best variant), so `ranker: linear`.

## Round 3 (2026-12-08): fresh held-out applicants after the round-2 fixes
Held out: nl_sre_senior, pl_qa_auto (permanent) + ca_ios_mid, sg_data_scientist, gb_security_senior (new, golden pools
judged blind, judges reported only counts back). Tune: the other 10 (round-2 users included).

| variant | tune (10) | held-out (5) |
|---|---|---|
| round-2 final code | 0.668 | **0.680** |
| + C3: a 150+ country list is global only when it names US, GB, IN, DE, CA and FR ("Afghanistan, Albania, ... " board exports that leave out the US were remote_global) | 0.669 | 0.680 |

New held-out users on first sight: sg_data_scientist 0.77, gb_security_senior 0.58, ca_ios_mid 0.94 (only one relevant
job in the dev pool: noisy). In round 2 the fresh held-out users started at 0.42-0.61 and tune led held-out by 0.17;
after the general fixes the next fresh set scores at tune level (0.680 vs 0.669). Round-3 changes move tune by about
0.001: a plateau for rule-level fixes on this dev sample.
Where the remaining loss is (tune users, top 10): main picks average grade 1.86 with 8% zeros; the explore slot
(rank 10, by design) averages 0.5. The zeros left are mostly location-scope errors in C3 and judge strictness beyond the
stated target (e.g. a Pune job graded 3 for a "Bengaluru or remote India" target).

## Round 4 (2026-12-08): hard level band for students, stretch option, C2 years fixes
Trigger: a side-by-side with a competitor's list for real:demo (final-year student, India). 8 of our top 10 were
"mid" roles asking 2-6 years, because the default band was ±1 level and the years gate allowed exp_years + 2.

**Changes**
- **C2 years parsing.** Added two phrasings: "AI/ML Engineer (about 3–6 years)" (years in brackets on a role line) and
  "6+ [4+ / 2+] years" (degree-tiered; the bachelor's number is kept).
  - Dev: 118 more jobs get exp_min, 122 rows change.
  - Regression tests: `structure/tests/test_structure_extra.py`.
- **Stage-dependent band** (`CFG["strict_stages"]`, empty since 2026-12-09: students and new grads were merged into
  exp_0_2, which keeps (−1, +1) and slack 2; the history below is how the strict stages behaved).
  - These users' level comes from their education stage, which is reliable. They get a hard band (−1, 0), with no
    step up, and a tight years gate: exp_min ≤ exp_years + 0.5.
  - Everyone else keeps (−1, +1) and slack 2. Their level is read from title words, which is noisy.
- **Experience range** (2026-12-10, `u["exp_range"]` → `profiles.apply_exp_range`): a span of stages the user picks
  (`new_grad`, `exp_0_2` ... `exp_10_plus`). Band = exactly the span's levels (`range_levels`), level fit 1 inside it,
  years gate on the top stage (`range_years`, slack 0.5 when the top is new grad), no tight mode, and the list shared
  among the span's levels by weighted round robin (`_mix_levels`, `range_level_w`). Only users who pick a range are
  affected, so the eval numbers below still hold.
- **Company type** (`u["company_groups"]`, `u["hide_staffing"]`): a hard filter on `job_company.company_group`.
- **`stretch`** (new optional `user_profiles` field). The user opts in to one level up and slack 2. The web app asks
  for it in the level question and shows a switch on the matches page (students and new grads only).

**Results** (macro nDCG@10, union labels; tune 10 / held-out 5)

| variant | tune | held-out | demo |
|---|---|---|---|
| old (±1, slack 2) + C2 fix | 0.669 | 0.680 | 0.531 |
| hard band (−1, 0) + slack 0.5 for **everyone** | 0.616 | 0.456 | 0.676 |
| slack 0.5, ±1 band | 0.637 | 0.669 | 0.486 |
| hard band for students/new grads only, slack 2 | 0.670 | 0.680 | 0.610 |
| hard band for students/new grads + their slack 0.5 (**default**) | **0.672** | **0.680** | **0.676** |

- A hard band for everyone hurt experienced users whose level is under-read:
  - pl_qa (2.8 years, read as entry): 0.39 → 0.11
  - ca_ios (5.3 years, read as mid): 0.94 → 0.45
  - sg_ds: 0.77 → 0.40
- the real user's gain comes from the band, not the years gate. Most of the bad mid picks state no years at all.
- Cost of the default: be_newgrad 0.556 → 0.502 and uk_ml_phd 0.774 → 0.710. Their judges graded some
  one-level-up roles as relevant. Those users can turn stretch on.
- Not done yet: pooled re-grading of the newly picked, unjudged jobs. Judged@10 is 0.92 for tune.

## Golden set (real:demo, 18 labels, dev)
nDCG@10 (gain 2^g−1, unlabeled = 0) and the number of the 18 golden jobs in his ranked list top 10/50/200.
"Grouped" = the real user plus the 135 synthetic users of his archetype group `a9|L1` (their profiles have no text).

| step | nDCG@10 | top 10/50/200 |
|---|---|---|
| start (level 0, BM25 only, restricted hidden, no archetypes) | 0.410 | 5 / 10 / 13 |
| + level fix (level 1, window reaches mid) | 0.135 | 2 / 9 / 15 |
| + `show_restricted` (JobSpy rows visible) | 0.034 | 1 / 5 / 11 |

Ablation on the final code, archetypes landed. To compare like with like, JobSpy rows are hidden here (see the note below the table).

| variant (restricted hidden) | solo | grouped |
|---|---|---|
| group lists only (BM25 + group ANN), no rescoring | 0.242 · 3/10/16 | 0.240 · 2/8/13 |
| + rescoring, own BM25 only (no ANN anywhere) | 0.231 · 3/10/17 | 0.273 · 4/11/17 |
| rescoring with own ANN only | 0.319 · 3/8/13 | 0.319 · 3/8/13 |
| + rescoring, group + own BM25 + own ANN, level weight 0.3 | 0.303 · 5/9/15 | 0.338 · 5/9/15 |
| **shipped: same, level weight 0.5** | **0.431 · 5/9/14** | **0.432 · 5/9/14** |
| shipped with group list weight 1.0 instead of 0.5 | 0.434 · 5/9/14 | 0.440 · 5/9/14 |

- **With JobSpy rows shown (the shipped default), nDCG@10 is 0.093 · 1/5/11.** This is a label gap, not a ranking failure. All 18 golden jobs are non-JobSpy; his top 10 is now mostly Indeed rows. Several look like good fits ("LLM Evaluation Engineer", Mallow; "Associate AI Evaluation Engineer", QKTech; "ML Engineer I – AI Governance, Agentic AI", UST), but nobody has judged them. Label bands 2–4 including JobSpy rows before reading this number.
- Rescoring and ANN are what bring quality back after the level fix: +0.19 nDCG over the group lists solo, +0.19 grouped. The own embedding is the strongest single list.
- Weights were set on priors, not searched:
  - Group list at 0.5, because it only stands in for the user's own lists. It is a wash against 1.0.
  - Level weight 0.5. The retrieval feature is now an RRF value with a wider spread than bm25/max, so 0.3 had made seniority nearly inert. Anything from 0.45 to 0.9 gives 0.34–0.43, so 0.5 sits on a plateau, not a peak.
  - These are 18 labels from one user: a sanity check, not an evaluation.
- Evaluate (`eval_2026-12-07_dev.md`, last 10k run): the user's list `u:real:demo|a9|L1` has candidate recall@50/200 of 0.33 / 0.67 (g ≥ 1). Before, evaluate had matched the wrong group (`a3|L0@IN`, a synthetic group), which is where the reported ranks of 174–832 came from.

**2026-12-08 check (already-shown filter, exploration slot, storage caps):** evaluate `--dev --what gold,persona`, real users, shipped settings (JobSpy shown):

| labels | nDCG@10 | nDCG@3 | cand recall@50 / @200 (g ≥ 1) |
|---|---|---|---|
| golden only (18) | 0.093 → 0.093 | 0.000 → 0.000 | 0.278 / 0.667 → same |
| union with pool (`GOLD_INCLUDE_POOL=1`, 120) | 0.322 → 0.322 | 0.143 → 0.143 | 0.483 / 0.787 → same |

- Picks 1–9 are identical to before. Slot 10 is now the explore pick, which is unlabeled, so union judged@10 drops from 1.0 to 0.9.
- Persona sanity (10k, no ANN) is unchanged with explore on vs off: full@10 0.963 / 0.962, duplicate company 0, outside window 2.5% / 2.6%, loc_violation 1.9% / 1.9%.

## Persona sanity (10k synthetic + demo, evaluate `--what persona`)
| | before | now |
|---|---|---|
| users with a duplicate company in top 10 | 56.1% | **0.0%** |
| loc_violation, ALL | 8.2% | **1.6%** |
| loc_violation, year_1 / year_3_4 eng | 24.7% / 19.1% | **0 / 0** |
| outside level window | 2.5% | 2.9% |
| share with a full 10 | 93.3% | 98.3% |

- The location violations were matcher-side. All 7,760 violating picks were onsite or hybrid jobs abroad flagged `sponsors_visa`. They are about 0.5% of jobs, and they went to students and juniors at fit 0.5. The fix: those jobs are now allowed only from level 2 up (or when the profile says the user will relocate), at fit 0.25, and at most 2 in a top 10.
- The remaining 1.6% are those visa-abroad picks for mid-level and more senior users. Evaluate's rule ignores `sponsors_visa`, so it still counts them as violations.
- Visa detection itself had false positives in C3: "No immigration support/sponsorship" and "Visa sponsorship available: No" read as positive. These are fixed in `ingest_jobs/location/rules.py` with tests. Dev `job_location` was re-run: 565 → 543 jobs flagged as sponsoring.
- `loc_unknown` rose to 18%. These are the newly eligible remote jobs with no scope or a region-only scope, which evaluate cannot check.

## Runtime (dev, 117k jobs, RTX 3060 shared with other jobs, one process)
| run | 10k synthetic + demo |
|---|---|
| normal (synthetic profiles have no text: only demo encoded) | 39–46 s total: features 3 s, ANN load 2 s, encode 9 s (8.5 s is model load), retrieval 13 s for 551 groups (24 ms/group), filter + score + reasons 11 s (1.1 ms/user) |
| `--synthetic-text` (every user has text: the cost ceiling) | 75 s: encoding 10k queries 5.6 s after the model loads (~1.8k/s), retrieval 26 s (47 ms/group, including GroupPool 19 ms), filter + rescore + score 27 s (2.7 ms/user, of which rescoring is 1.1 ms/user; a micro-benchmark of one user is 0.6 ms) |

**1M projection (dev corpus).**
- Each piece:
  - Query encoding: ~9–10 min of GPU, in one burst.
  - Groups: 560 × ~50 ms ≈ 0.5 min.
  - Per user: 2.7 ms × 1M ≈ 45 min in one process, or ≈ 6 min across 8 processes (groups are independent).
- On the full corpus (2.2M jobs, 280k embedded), each BM25 and ANN vector is about 19× longer. Group retrieval grows to roughly 0.5–1 s/group, about 5–10 min for 560 groups; this is not measured.
- The per-user cost does not grow with the corpus, because rescoring touches only pool docs.

**Candidates table size.** In-memory lists are unchanged (group top 1000, local top 1000 per market, user pools of
1–2k). Only what is written is capped, and the contract schema is unchanged:

| list | written | why |
|---|---|---|
| group `<group>` | top 1000 (`store_group_n`) | the contract's "top 1000" |
| local `<group>@<CC>[:remote][:novisa]` | top 200 (`store_local_n`) | debug and small-market checks |
| per user `u:<user_id>\|<group>` | top 200 (`store_personal_n`), real users only | evaluate's recall@50/200 |

- 10k synthetic users + demo on dev (551 groups, no ANN): 4.4M rows / 61 MB before, **1.51M rows / 18.4 MB now** (546k group, 967k local, 200 personal).
- 1M users: grouping the full `user_profiles` gives 560 groups and 34,422 distinct (group, country, remote, visa) markets (mean 61, max 80 per group). That is 560×1000 + 34,422×200 ≈ **7.4M rows ≈ 0.15 GB**, measured at 20 B/row on the full-corpus dry run below (dev: 12 B/row). Uncapped it would be 35M rows ≈ 0.45 GB. Writing a per-user list for every user (`personal_candidates: all`) would add 200M rows ≈ 2.5 GB, so keep `real`.
- `golden.in_candidates` in the meta now counts only labels in the stored top 200 (12 of 18 for demo). `user_rank` is unchanged.

## Full corpus (2.2M jobs, 1M users): readiness
Dry runs, ANN off, GPU untouched, `--dry-run` (writes nothing to the contract paths):
`uv run python -m ml.slices.daily_match.run --users 300 --no-ann --dry-run`.

| | 300 users (first run, index build) | 2,000 users (index cached) |
|---|---|---|
| BM25 index build | 202 s: tokenize 176 s on 6 processes; 4.15M terms → 1.70M after `min_df` 2; 328M nnz; ~2.6 GB per matrix copy | — (load 0.9 s, mmap) |
| job features | 29 s (descriptions streamed, never loaded) | 28 s |
| groups | 187, 87 ms/group | 426, 93 ms/group |
| filter + rescore + score + explore | 2.1 s | 9.4 s (4.7 ms/user) |
| coverage@3 | 0.983 | 0.982 |
| peak RSS | 14.7 GB main, 19.6 GB with tokenizer workers | **8.6 GB** |
| candidates | 243k rows, 5.5 MB | 731k rows, 14.7 MB |

**1M projection (not run: it needs the GPU for real users' text; the 1M synthetic profiles have no text, so only ~560 group-word queries would be encoded).**
- Groups: 560 × (~0.1 s + ~61 local markets × ~10 ms) ≈ 7–10 min.
- Users: 1M × ~4.7 ms ≈ 80 min in one process, or ~10–15 min across 8 processes. Groups are independent, so a process split is straightforward; it is not implemented yet.
- Memory: ~8.6 GB base + matches (10M rows ≈ 2 GB) + users ≈ 12 GB. Members become dicts one group at a time; matches are built as one frame per group.
- Disk: candidates ≈ 0.15 GB, matches ≈ 10M rows (≈ 0.3–0.5 GB, mostly reasons text), BM25 index ≈ 6 GB (term-major + doc-major + heads).
- Index rebuild (the index is cached per day): ~3.5 min, peak ~20 GB with workers. Set `index_workers` lower on a smaller box.

## Known gaps
- `impressions` contract has no slot column: explore picks are marked in a sidecar (see Pipeline 8).
- No `open_to_relocate` field in the `user_profiles` contract. The matcher reads it if present; until then the level gate applies.
- The golden set has no JobSpy rows and no negatives (bands 2–4). With `show_restricted` on, nDCG understates quality.
- Only 18,087 of the 117k dev jobs have an embedding (technical jobs only), so non-technical users get BM25-only rescoring.
- Evaluate's location metric ignores `sponsors_visa` and region scopes.
- C11 LightGBM is built and wired (`ranker: "lgbm"`) but does not beat the linear score: default stays `linear` (see below).

## C11 learned ranker (2026-12-08): built, does NOT beat day-0, linear stays default
```
uv run python -m ml.slices.daily_match.train build --what dev     # tune users' pools (hand labels), dev, no ANN
uv run python -m ml.slices.daily_match.train build --what rsyn    # 400 rsyn:* pools, full corpus (C10 pairs injected)
uv run python -m ml.slices.daily_match.train experiments [--gated-w 0.5]   # LOUO -> cache/ranker/louo_<day>.json
uv run python -m ml.slices.daily_match.train fit --variant hand_resid       # -> cache/ranker/lgbm_<day>.txt + meta
uv run python -m ml.slices.daily_match.run --dev --no-ann --dry-run --ranker lgbm
```
- **Features** (`ranker.FEATURES`, 22): day0, retrieval, group rank, own BM25 (+rank), own ANN cosine (+rank, NaN without
  embeddings), coverage (+count), title, arch, exp fit, exp gap, lang, level fit/gap/conf, loc fit, remote, freshness,
  C6 filler, has_salary. Training rows come from `match_group(keep_all)`, so serving and training share one code path.
  Labeled jobs outside the pool are injected with group score 0 (`Matcher.inject`, training only).
- **Labels:** hand = golden + pool of the 7 tune users (297 labeled in-pool rows + 150 sampled unlabeled pool rows/user
  as 0); C10 = all 24,000 pairs (400 rsyn users, profiles from onboard_user ->
  `features/dev/user_profiles_rsyn_2026-12-07.parquet`). Only 2,036 C10 pairs pass the users' hard gates (sampling
  ignored location/level); gated pairs are kept at weight 0.5 (`GATED_W`) or dropped (`--gated-w 0`).
- Fixed priors, no search: lr 0.05, 15 leaves, 150 rounds (hand) / 300 (C10), hand weight 5, residual offset 2.

LOUO nDCG@10 on the user's real pool, pre-diversification, no ANN (all 24k C10 labels):

| variant | macro (C10 gated 0.5) | macro (gated dropped) |
|---|---|---|
| **day-0 linear** | **0.689** | 0.689 |
| (i) hand only / +monotone / residual on day0 | 0.643 / 0.669 / 0.686 | same |
| (ii) C10 only / +monotone / residual | 0.439 / 0.468 / 0.534 | 0.380 / 0.387 / 0.450 |
| (iii-a) C10 + hand x5 joint / +monotone | 0.611 / 0.568 | 0.625 / 0.621 |
| (iii-b) C10 pretrain -> hand finetune / +monotone | 0.612 / 0.616 | 0.613 / 0.619 |

Held-out (evaluate `--dry-run`, GOLD_INCLUDE_POOL=1, no ANN), best variant `hand_resid` trained on all 7 tune users:
linear 0.667 vs lgbm 0.658 nDCG@10 (nDCG@3 0.432 vs 0.386). Tune with lgbm is 0.846, but that is in-sample.
- C10 labels hurt every time (kappa vs gold was 0.28); 6-7 hand-labeled users are too few to beat a prior-set score.
- The model stays in `cache/ranker/` for the next round (more hand labels, ANN features after the GPU is free).
- Not done: ANN-feature rows (`build --ann`) and SHAP plots (shap is not installed; the fit meta holds mean |TreeSHAP|
  from LightGBM's `pred_contrib`). Latency: 0.83 ms / 1000 rows.


## Round 6 (2026-12-08): blind-graded ablation on the full corpus, serving scope

`eval/web_ablation.py`: the 15 eval applicants, serving scope (dated technical jobs, 265,935), posted within 30 days.
Claude graded each job in any version's top 10 on a 0-3 scale, blind and shuffled, with a failure category.
Comparisons are paired by applicant, with bootstrap 95% intervals.

| Version | Mean grade@10 | Good (2-3) | Wrong (0) | vs base |
|---|---|---|---|---|
| **tight_from_level=2 + remote_unspec=us_only (adopted)** | **1.49** | **47%** | **16%** | **+0.11 [+0.03, +0.19], 8 better / 2 worse** |
| pre_fix (must/unverified/red_flag not in the score) | 1.43 | 45% | 17% | +0.05 [−0.03, +0.13] |
| remote_unspec=us_only alone | 1.42 | 45% | 20% | +0.03 (noise) |
| tight_from_level=2 alone | 1.41 | 44% | 20% | +0.02 (noise) |
| filler weight −0.5 | 1.39 | 42% | 19% | +0.01 (noise) |
| base | 1.39 | 42% | 19% | |
| no ANN | 1.32 | 37% | 19% | −0.07 [−0.18, +0.02], 5 better / 7 worse |
| level_hi=0 for every stage | 1.31 | 39% | 23% | −0.07: junior applicants lose (pl_qa 1.7 → 0.6) |

**Why the base top 10s miss** (grade 0-1): level or experience 32, location 24, real job but a poor match 12,
wrong field 9, not a real job 6, stale 2, skill soup 2. With the adopted change, level misses fall to 19.

**Findings**
- **Bug fixed:** must, unverified and red_flag were never in `ranker.LINEAR_KEYS`, so they never reached the main
  score. Now they're in. Measured effect: no clear gain.
- **ANN:** helps a little, not proven. Kept (215 MB, milliseconds per query).
- **Skill-soup penalty:** no effect; the ranker already keeps those jobs out of the top 10.
- **Caveat:** 7 versions were compared on the same 15 applicants. The adopted change needs confirming on new held-out
  applicants.
