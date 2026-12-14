# ML components

Context: job matching MVP. Jobs are ingested live from public ATS JSON APIs, public employment portals and job-board feeds (live data only, no historical dumps; see `DATA_SOURCES.md`). Each user gets 3 jobs every morning in a WhatsApp-style chat. Hard constraint: no LLM call per job at ingest and no LLM call per user at match time. LLMs are allowed only offline (labeling) or on low-volume paths (user replies).

Priority: **P0** = needed for the demo, **P1** = build if time allows, **P2** = design doc only.

Only two components involve training: the optional encoder fine-tune (C8) and the ranker (C11). Do not fine-tune an LLM.

## Status (2026-12-08, after the overnight build and eval rounds)
Code lives in vertical slices (`ARCHITECTURE.md`), not the layout suggested at the end. Numbers are in each slice's README.
All P0 components in the build order are built and run end to end on the full corpus and 1M load users; 407 tests pass.

| component | status |
|---|---|
| C1 skills, C2 structure, C3 location, C16 level | built, dev + full corpus (2,217,484 jobs). C3: a long country list counts as remote_global only if it includes US, GB, IN, DE, CA, FR (144 full-corpus jobs moved to remote_region) |
| C1b alias mining | missing (P1) |
| C2 LLM fallback | missing (P1); rules only |
| C2 years (round 4) | added "(about 3–6 years)" and degree-tiered "6+ [4+ / 2+] years"; full corpus re-run: +2,065 jobs with exp_min |
| C4 filler | built: `job_archetypes.filler` from C6 families; `skills_dict.family` filled for 1,822 / 13,741 skills |
| C5 dedup / ghost | partial (P1): corpus-level dedup and same-title dedup in daily_match; no MinHash, no ghost signals |
| C6 archetypes | built, k=80 (fitted on dev, full corpus transformed) |
| C7 profiles | built: rule parser, evidence × recency, user_mix with target anchor, prefs, feedback + attribution; apprenticeships / alternance / Werkstudent / stagiaire count as internships |
| C8 embeddings | off-the-shelf built: multilingual-e5-small, 512 tokens, 280,003 technical jobs, GPU (`embed_jobs/`); exact GPU search instead of FAISS (P1), no fine-tune (P1) |
| C9 retrieval | built: group BM25 + ANN, RRF, per-user rescoring (title compounds, city fit, role conflict, title-country gate), exploration slot at rank 10. Full 1M run done |
| C10 LLM labels | built: local Qwen3-4B, 24k pairs. Kappa vs gold 0.28: lenient at the top, ignores location. Not used for training |
| C11 ranker | built: LightGBM lambdarank (`daily_match/train.py`) loses to the hand-set linear score on held-out users, with or without C10 labels; linear is the default |
| C12 company outcomes | missing (P1) |
| C13 replies | built, rules only (no LLM yet) |
| C14 reasons | built (templates) |
| C15 legitimacy | on hold; only user-owned filters (remote_only, hide_no_salary, never_companies) exist |
| eval harness | built: gold for 15 users (1 real + 14 hypothetical), rotating held-out protocol, blind agent judges, pooled re-grading, persona simulation, 1M load test |
| web onboarding + matching UI | built (`web/`, see its README): work setup with a salary range per work mode, resume upload, assistant chat (rules + local Qwen3-4B on GPU), matching in 0.2-0.6 s on the full corpus. New user filters in daily_match: work modes, per-mode pay floors (`pay.py`), stay-near-city, avoid keywords |

### Results so far
**Golden-set rounds (macro nDCG@10, union labels).** Each round adds hypothetical applicants who stay out of tuning until measured. They are then rotated into tune; `nl_sre_senior` and `pl_qa_auto` stay held out for good.

| round | tune | held-out |
|---|---|---|
| round 2 baseline (BM25 + ANN) | 0.695 | 0.525 |
| round 2 after fixes (compound titles, role conflict, city fit, title-country gate) | 0.695 | 0.582 |
| round 3 (5 held-out users, 3 of them new) | 0.669 | 0.680 |
| round 3 + C3 long-list fix | 0.669 | 0.680 (plateau) |

- Main picks average grade 1.86/3 with 8% zeros. The explore slot averages 0.5 by design.
- Most remaining zeros are C3 location-scope errors and judge strictness.
- One held-out user (ca_ios_mid) has a single relevant job, so their score is noisy.

**Full run, 1M users × 2,217,484 jobs:**
- Time: 8,720 s in total; 8.6 ms per user and 0.45 s retrieval per group (560 groups).
- Coverage: 99.98% of users get 3 or more picks.
- Output: 9.99M match rows and 7.44M candidate rows.

**Persona simulation (300 users, 10 days), precision@10:**

| policy | p@10 |
|---|---|
| frozen | 0.186 |
| naive feedback | 0.235 |
| attribution | 0.256 |
| oracle | 0.271 |

With attribution, 24% of blocks are wrong (it hides a job the user would have wanted).

**Round 4 (level):**
- Students and new grads get a hard level band (no step up) and a tight years gate (exp_years + 0.5). Others keep ±1 and +2.
- An opt-in `stretch` restores one level up.
- Scores: tune 0.672 and held-out 0.680 (both unchanged); real:demo 0.531 → 0.676. Details are in the daily_match README.

**Open gaps:** C10 label quality, attribution wrong-blocks, the cost of the explore slot, C3 scope errors, only one real user, and the P1 items above.

---|---|
| C1 skills, C2 structure, C3 location, C16 level | built, dev + full corpus (2,217,484 jobs) |
| C4 filler | partial: `job_archetypes.filler` from C6 families; `skills_dict.family` is null until C6 `--write-families` re-runs |
| C5 dedup / ghost | partial: corpus-level dedup and same-title dedup in daily_match; no ghost signals |
| C6 archetypes | built, k=80 (fitted on dev, full corpus transformed) |
| C7 profiles | built: rule parser, evidence × recency, user_mix with target anchor, prefs, feedback + attribution |
| C8 embeddings | off-the-shelf built: multilingual-e5-small on 280,003 technical jobs (`embed_jobs/`); no fine-tune, no FAISS (exact GPU search) |
| C9 retrieval | built: group BM25 + ANN, RRF, per-user rescoring, exploration slot; full corpus dry-run only, 1M run not done |
| C10 LLM labels | running: local Qwen3-4B grading 24k pairs (`label_pairs/`) |
| C11 ranker | partial: hand-set linear day-0 score; LightGBM waits on C10 |
| C12 company outcomes | missing |
| C13 replies | built, rules only (no LLM yet) |
| C14 reasons | built (templates) |
| C15 legitimacy | on hold; only user-owned filters (remote_only, hide_no_salary, never_companies) exist |
| eval harness | built: gold for 9 eval users (tune 7 / held-out 2), persona sanity, 1M load test, persona simulation |

---

## Data in hand
- `corpus/jobs_corpus_2026-12-07.parquet` (+ `.jsonl.gz`): 2,595,361 live jobs before dedup, 2,217,484 unique, from employer job boards, public employment portals (EURES, Trudvsem), job-board feeds and big-company career sites.
  - 393,011 rows are `restricted` (JobSpy: Indeed, LinkedIn, Glassdoor, Naukri) and are for internal use only.
  - Sources and code are documented in `DATA_SOURCES.md`; query it with Polars or DuckDB (`uv run ...`).
  - The original `raw/jobs_2026-12-07.jsonl` (95,961 jobs from Greenhouse, Ashby and Lever) is part of it.

## Data needed first

| Dataset | Use | Source |
|---|---|---|
| Jobs, 2.2M unique live postings | everything | `corpus/jobs_corpus_2026-12-07.parquet`, refreshed by the fetchers in `code/` |
| Skill dictionary + aliases | C1 | ESCO / O*NET skill lists, aliases added by hand and by C1b |
| Users, ~2k | demo + eval | public resume datasets on Hugging Face, plus synthetic resumes sampled from a persona grid: career stage (C16) × engineering / non-engineering × C6 archetype. Personas are data points, not agents |
| Gold labels, ~300 (user, job) pairs graded 0-3 by hand | calibrate C10, final eval | label it yourself, 2-3 hours |
| LLM labels, ~50k pairs | train C11 | C10 |

### Users at three scales
Each tier answers a different question. Never report quality from synthetic users.

| Tier | Count | What it proves | Source |
|---|---|---|---|
| Real | 20–50 | Match quality: the gold set, NDCG, kappa for C10 | Your own resume plus friends and classmates who agree, spread over the persona grid; at least a few non-engineering |
| Realistic | ~2k | Coverage and diversity across personas, and training pairs for C11 via C10 labels | Public resume datasets plus LLM-written resumes from the persona grid (offline), parsed through the real C7 pipeline |
| Load | 1M (projections to 1e8–1e9) | Throughput, latency per stage, cost per user, how many groups form | **Profiles only, no resume text**, generated by script (see below) |

How to generate the 1M load profiles:
- Sample a persona (career stage × engineering / non-engineering) and a location from the corpus's own job geography.
- Draw `user_mix` from a Dirichlet around 1–3 archetypes; the persona's spread sets the concentration, so early students get flatter mixes.
- Assign a C16 level from the stage, a target role for some users, and random C15 preferences.
- Optionally jitter the 2k realistic users' vectors to keep the real-resume shape.
- **Built:** `code/gen_synthetic_users.py` writes `users/synthetic_load_users_1000000.parquet` (16 MB) in about 10 s, plus a group-size report.
  - **Archetypes:** the current file uses the 80 real C6 archetypes (`--archetypes features/dev/archetypes_2026-12-07.parquet`). The first version used 144 provisional keyword archetypes (18 domains × 8 sub-archetypes); it is kept as `users/synthetic_load_users_1000000_provisional.parquet`.
  - **Geography:** user countries follow the corpus's job geography by default (RU, US, DE, IN lead). Pass `--geo IN=0.6,...` for an India-first user base.
- Run the nightly match end to end and report: number of groups, retrieval and ranking time per group, total wall time, and cost per 1000 users.
- The first real user is `eval/golden/demo_top10_2026-12-07.json`. One or two real users are a demo and a sanity check, not an evaluation.

---

## Ingest-side (runs once per job)

### C1. Skill extraction (P0)
- **In:** JD text. **Out:** list of canonical skill IDs, each with section and position.
- **Method:** Aho-Corasick over the dictionary (`pyahocorasick`), case-folded, word-boundary checked. Normalize aliases (`reactjs`, `react.js` to `react`).
- **C1b (P1), alias mining:** embed every unmatched noun phrase that occurs in 50 or more JDs and attach it to the nearest dictionary skill above a similarity threshold. Review the top 200 by hand.
- **Eval:** precision and recall on 100 hand-tagged JDs. Target precision above 0.9.

### C2. JD structuring (P0)
- **Out:** `exp_min`, `exp_max`, `qual_level`, and per-skill `must_have_weight`.
- **Method:** split the JD into sections by header regex (requirements, responsibilities, nice to have, about us). Experience regex: `(\d+)\s*\+?\s*(?:-|to)?\s*(\d+)?\s*(years?|yrs)`.
- **Must-have weight:** `w = section_weight × emphasis × idf`, where section_weight is title 3, requirements 2, responsibilities 1.5, nice-to-have 0.5, and emphasis is 1.5 for must/required/strong, 0.5 for preferred/plus/bonus, 1 otherwise. A job's must-haves are its top 3-5 skills by w.
- **Fallback (P1):** an LLM call only when confidence is low (no sections found, or no experience found in a role that is clearly senior). Log what share of jobs falls back. It should stay under 5%.

### C3. Location mode (P0)
- **Out:** `onsite|hybrid|remote_global|remote_region|sponsors_visa`, plus countries and regions.
- **Method:** ATS fields first (Lever `workplaceType`, Ashby `secondaryLocations` and remote flags), then regex on the text (`remote`, `visa sponsorship`, `authorized to work in`, `relocation`).
- **Eval:** 100 hand-labeled JDs.

### C4. filler_score (P0, heuristic)
- `filler = f(n_skills, n_distinct_skill_families, family entropy)`, where families come from C6a.
- Use it as a ranker feature and as a down-weight when training C6. Never use it as a hard filter.

### C5. Dedup and ghost signals (P1)
- **Dedup:** MinHash LSH on descriptions, plus an exact key on normalized title, company and city.
- **Ghost score (heuristic):** days open, repost count, absent from the company's own ATS board, same JD live for more than 60 days. Becomes a classifier (P2) once outcome labels exist.

---

## Representation (offline, batch)

### C6. Role archetypes (P0, the headline result)
- **C6a, skill families:** a skill co-occurrence graph with PMI edge weights, clustered with Leiden at two resolutions (`igraph` + `leidenalg`). Output: skill to family mapping.
- **C6b, archetypes:** `MiniBatchNMF` on a jobs × skills matrix, TF-IDF weighted, each row scaled by 1/n_skills, high-filler jobs dropped. Try k in {100, 200, 300}. (Built with k=80: k selection on dev found 80 the most stable of 60/80/120; see `ml/slices/archetypes/README.md`.)
- **Out:** `job_mix` (jobs × k) and `components_` (k × skills).
- **Eval:** for each archetype, list its top 10 skills and the 10 most common titles among the jobs most loaded on it. Measure coherence and title purity. Produce the demo chart: one title ("AI engineer", "data engineer") splitting into several archetypes.

### C7. User profile vector (P0)
- **Resume parsing:** sections (experience, projects, skills), then C1 on each.
- **Evidence weight per skill:** 1.0 if found in experience or project bullets with a duration or action verb, 0.3 if only listed in the skills section.
- **Recency depends on career stage:** each entry is weighted `exp(-age/τ)`, where τ is set by the user's career stage (C16).
  - Users close to graduating or already working: short τ, so experience older than about 2 years counts for about 20%.
  - Early users who are still trying things out (1st–2nd year): long τ, so all experience is blended.
  - Example: one candidate's two resume versions, three months apart, moved from computer vision to agents and evals. The profile should follow the newer one.
- **Stated target overrides history:** a target role from onboarding ("I want AI safety roles") anchors `user_mix`, and the rest of the profile only widens it. Example: a generalist with marketing, PM and consulting history plus recent AI-safety work wants AI-safety roles first, without being boxed in.
- `user_mix = nmf.transform(weighted_skill_vector)`.
- **Flatness check:** if the entropy of `user_mix` is above a threshold, mark the user as generic. The chat asks one question, and the 3 picks get spread across their top archetypes.
- **Feedback update (P1):** `user_mix ← α·user_mix + β·mean(liked job_mix) − γ·mean(role-rejected job_mix)`. Company-level rejections from C13 must not move `user_mix`.
- **Log every job shown and every open from day 1 (P0),** with `(user, job, position, shown_at, opened_at, reply)`, even before anything learns from it. This log can't be rebuilt later.
- **Implicit signals (P1):** an opened job is a weak positive. An ignored one is a very weak negative, since only 3 are shown a day on WhatsApp.
  - **Attribution:** before an implicit signal moves anything, work out what drove it: company, archetype, level, location or pay. Fit a small per-user logistic model on those features. Only the factor that explains the signal moves (company → C13's company list, archetype → `user_mix`, level → C16 window).

### C8. Text embeddings (P0 off-the-shelf, P1 fine-tune)
- **Off-the-shelf:** a sentence-embedding model. Jobs are embedded as title + must-haves + first 300 tokens. Users are embedded as target role + top skills + summary.
- **Index:** FAISS IVF (or Qdrant) with payload filters.
- **Fine-tune (P1):** contrastive training with in-batch negatives plus hard negatives from BM25, on (user, positive job, negative job) triples taken from C10 labels.
- **Required ablation:** NDCG@3 for BM25 alone, ANN alone, BM25 + ANN with RRF, and with the fine-tuned encoder. Keep vectors only if they win.

---

## Match-side (nightly)

### C9. Hybrid retrieval + RRF (P0, no training)
- Per user group: eligible bitmap, then BM25 top N and ANN top N, fused with `score = Σ 1/(k + rank)` at k=60, keeping the top 1000.
- **Group key is (dominant archetype, level), with location applied per user, not country in the key.** Measured on 1M synthetic users with 144 archetypes:

  | Group key | Groups | Users per group (mean / median) |
  |---|---|---|
  | archetype, level, country | 29,545 | 34 / 5 |
  | archetype, level, region (IN, North America, rest of world) | 2,988 | 335 / 57 |
  | archetype, level | 1,008 | 992 / 244 |

  - Only the last one matches the "one group per 1000 users" cost assumption.
  - Risk: location filtering after retrieval can leave a user in a small market with too few local jobs in the group's top 1000.
  - Mitigation: retrieve a larger N for groups with many locations, or add a separate top-N for each region in the group (the middle row's cost).
- **Per-user filters run after this:** C15 preferences, the C16 level window and C13's never-take companies filter each user's copy of the group's top 1000. Keep them out of the group key, or the number of groups explodes and the cost model breaks.
- Tune N and k on the gold set.

### C10. LLM as labeler (P0, offline only)
- Grades (user, job) pairs 0-3 with a fixed rubric: must-have coverage, seniority fit, location eligibility, role-intent fit. The output is JSON with the grade and one-line reasons.
- **Calibration:** run it on the 300 gold pairs and report Cohen's kappa against your own labels. Iterate on the rubric until kappa is above 0.6.
- Then label about 50k pairs sampled from C9 candidates: mostly the top ranks, some from the middle and tail.

### C11. Ranker (P0)
- **Day 0:** a linear score with weights tuned on the gold set.
- **Distilled:** LightGBM `lambdarank`. Groups are user IDs, labels come from C10, and the eval metric is NDCG@3.
- **Features:**
  - from retrieval: BM25 score, ANN cosine, RRF rank
  - skill fit: `cosine(user_mix, job_mix)`, must-have coverage, how many of the user's top archetype skills hit
  - experience gap and qualification match
  - career level gap (C16)
  - freshness: `exp(-age/τ)`
  - job quality: filler_score, ghost_score
  - company signals (C12)
  - applicant count, as a log
- **Later (P2):** retrain on real outcomes (reply, interview, hire), with position-bias correction.
- **Report:** SHAP summary plot, latency per 1000 rows.

### C12. Company outcome signals (P1 for the demo, P2 for real)
- Reply rate, interview rate, hire rate and time to reply, each Bayesian-smoothed: `(successes + a) / (trials + a + b)`, with priors per industry.
- **Day 0:** no outcome data exists. Simulate it for the demo and label it as simulated. In the design doc, explain how real outcomes take its place.

### C13. Reply understanding (P0, LLM allowed: low volume)
- **In:** the user's WhatsApp reply to a match. **Out:** intent (`like`, `apply`, `reject_role`, `reject_company`, `reject_location`, `reject_seniority`, `reject_salary`, `other`) plus entities.
- **Method:** an LLM with a strict JSON schema is fine here, since replies are rare compared with matches. Distill into a small classifier later (P2).
- **Effects:**
  - `reject_company` adds the company to the never-take bitmap
  - `reject_role` updates C7
  - `reject_location` and `reject_seniority` update the user's filters

### C15. Legitimacy and real-chance signals (P0, from the real user's hunting experience)
**Status: on hold** (2026-12-08). The design below is kept; only the user-owned preference filters are built.

Ranker targets are "would I apply, and do I have a real chance", not "is it relevant". Each signal is a ranker feature, and the ones marked card also show as a warning on the match card.

**The user owns the flags.** The list below came from one person's tech job hunt, so it is a set of defaults, not rules.
- **No hidden filters:** no flag removes a job on its own. Each one is a preference shown on the match card, off by default, and the user decides.
  - Example: some users accept a trial month or unpaid start, which is common in AI safety.
  - The only exception is a hard filter the user sets themselves, such as minimum pay.
- **Domain-general:** each flag must work outside tech (finance, HR, product, consulting).
  - Most of the corpus is not tech: public employment portals alone are about 878k of 2.2M unique jobs.
  - So "title says ML, skills say HTML/CSS" becomes a title-vs-archetype mismatch (C6), which works in any domain.
- **Status:** on hold for now; the first golden set was labelled without it.

| Flag | Detection | Use |
|---|---|---|
| Low pay + onsite in a costly city (e.g. under ₹25k/month in Mumbai or Pune) | salary regex (₹, k, LPA, per month) + a small city cost table; exception if the user lives in that city | per-user hard filter (user sets min pay) + card |
| Big MNC where cold-apply odds are near zero | brand tier list (hand-made, top ~500 companies) × applicant volume × user pedigree | feature; card "realistically referral-only" |
| Sketchy company name ("Lala company") | name patterns (generic "Tech Solutions", "Infotech", consultancy words), char n-gram classifier on ~500 hand-labeled names; presence on a real ATS board is a strong legit prior | feature |
| Title says ML, skills say HTML/CSS | title-to-archetype mismatch: cosine between the title's typical archetype mix (C6) and the JD's own mix | feature + card |
| "First month is trial", unpaid, "competitive salary" with no number | phrase regex list; `salary_missing` flag | feature + card |
| Mass posters (hundreds of listings across unrelated roles and cities) | per-company posting count, role entropy, near-duplicate JD count (C5) | feature + card |
| Emoji-heavy JD | emojis per 1k characters | weak feature (orange flag) |
| Manual research ("is this company good?") | not scalable directly; the scalable version is aggregated `reject_company` reasons from C13 across users | feature once data exists |

Note: ATS-sourced jobs are already biased toward legit companies (they pay for Greenhouse/Ashby/Lever). These signals matter most for board-scraped sources (Naukri, LinkedIn via JobSpy).

### C16. Career-stage ladders (P0)
Years of experience can't tell that a fresh graduate with club experience fits a consulting *Analyst* role but not *Associate Consultant*, which is two steps up (Analyst → Senior Analyst → Associate Consultant). Ladders can.
- **Output per job:** `(domain, level)`, computed once at ingest like C2.
  - `level` is 0 intern, 1 entry, 2 mid, 3 senior, 4 lead/staff, 5 manager, 6 director+.
  - `domain` comes from C6: map the archetypes (80 as built) by hand to about 10 domains (engineering, data/ML, product, design, consulting, finance, marketing/growth, sales, comms, HR, ops, research, healthcare, trades). That takes about an hour.
- **Layer 1, generic ladder (automatic, about 90% of jobs):**
  - Seniority words: intern / trainee → junior / associate / analyst / graduate → plain title → senior → lead / staff / principal → manager → director / VP / head.
  - Cross-checks: C2 `exp_min`, and ATS seniority fields where a source has them (Himalayas `seniority`, LinkedIn via JobSpy).
- **Layer 2, domain exceptions (the only hand-written part, a few hours):** a small override table where a word means a different level by domain.
  - Consulting: Analyst → Senior Analyst → Associate Consultant → Consultant → Manager. Use two references, an established firm and a startup, and combine their titles (union, not intersection) so both naming styles map.
  - Banking: Analyst → Associate → VP, where VP is mid-level.
  - Big Tech: L3–L7, SDE I/II/III, E3–E7.
  - Government pay grades.
  - "Associate", which is entry level at one firm and mid-level at another.
- **Layer 3, long tail (offline LLM + small model):** an LLM labels the ~5k most frequent titles, including non-English EURES titles, with a level, offline only.
  - Train a small ordinal classifier (LightGBM) on title words, `exp_min` and description cues such as "new grad" or "2027 batch". It covers every title that layers 1 and 2 don't settle.
  - Layer 2 overrides wins over the classifier.
- **Known failure cases to test:**
  - "SDE3" read as junior.
  - The first number in a description read as the years required.
  - A "2027 Batch" title whose body asks for 2026 graduates.
- **User level:** the level of their latest role (C7 recency), or a level from their education stage if they have no work history:
  - 1st year
  - 3rd–4th year
  - just graduated
  - 0–2 years
  - 2–5 years
  - 5–10 years
  - 10+ years
- **Use:** `level_gap = job_level − user_level` is a C11 feature, and an eligible window (for example −1 to +1) becomes a soft filter. The user can widen it, and C13 `reject_seniority` narrows it.
- **Not an ATS-style keyword match:** the role's core requirements still come from C2 must-haves and C6 archetypes. The ladder only adds seniority fit.
- **Eval:** level accuracy on 200 hand-labelled titles across domains and languages; the same 200 calibrate the layer-3 LLM labels.

### C14. Match reasons (P0, templates, no ML)
- Generated from features: "Matches 4 of your 5 core skills · posted 3h ago · replies to 62% of applicants (simulated)".

---

## Evaluation harness (P0, build first)
- Gold set: 300 hand-labeled pairs, frozen.
  - **Per user, label jobs from three bands,** so the set measures recall and has real negatives, not just a top 10:
    1. The hand-picked best fits (graded 2–3).
    2. About 10 random jobs from the candidates the first filters kept.
    3. About 10 that passed the hard gates but scored low.
    4. About 10 random from the whole corpus (mostly 0s).
  - **Drop empty descriptions:** a job with no description text can't be graded, so leave it out of the sample.
  - **Spread users across the persona grid,** most in the hypothesised core group (3rd year of college to 2 years of work) and at least a few non-engineering.
  - **First user:** `eval/golden/demo_top10_2026-12-07.json`, built by `code/golden_top10.py`. It has the top 10 plus 8 near misses, all from band 1; bands 2–4 are still to label.
- Metrics: NDCG@3, precision@3, coverage (share of users with 3 eligible matches), diversity across archetypes in a user's 3 picks. **Report each metric per persona group** (career stage × engineering / non-engineering), not only as an average.
- **Simulated users (P1):** personas with a hidden preference (for example, avoids one company, or prefers a level) generate synthetic clicks.
  - Use these to test that the C7 feedback loop recovers the hidden preference.
  - Don't use them to claim accuracy: the click model only returns its own assumptions.
  - The alpha A/B test validates which persona group matters most.
- Ablation table: BM25 / ANN / hybrid / + ranker / + archetype features.
- Latency per stage. Cost projection at 1e5, 1e6, 1e8 and 1e9 users, assuming about one group per 1000 users. Measure the 1e6 point for real on the synthetic load profiles (see "Users at three scales"), and check the group-size assumption there; only 1e8–1e9 are extrapolated.

## Suggested layout
```
ml/
  skills/      C1, C1b, C2, C4
  location/    C3
  dedup/       C5
  archetypes/  C6
  profiles/    C7
  embed/       C8
  retrieve/    C9
  label/       C10
  rank/        C11
  signals/     C12
  replies/     C13
  reasons/     C14
  eval/        harness, gold set, ablations
```

## Build order
1. Eval harness and gold set.
2. C1, C2, C3, C16.
3. C6.
4. C7.
5. C9 with C8 off-the-shelf.
6. C10.
7. C11.
8. C13 and C14.

Then the P1 items.
