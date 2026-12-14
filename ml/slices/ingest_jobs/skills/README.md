# ingest_jobs/skills: C1 skill dictionary and extraction

Outputs (contract tables, `ml/core/contracts.py`):
- `skills_dict`: one row per canonical skill (`skill_id, name, aliases, source, family=null`)
- `job_skills`: one row per (job, skill, section), first occurrence (`uid, skill_id, surface, section, char_pos`)

```
uv run python -m ml.slices.ingest_jobs.skills.build_dict [--dev]          # dictionary only (~40 s, offline from cache)
uv run python -m ml.slices.ingest_jobs.skills.run [--dev] [--rebuild-dict] [--workers N]
uv run python -m ml.slices.ingest_jobs.skills.eval.coverage                # coverage table below
uv run python -m ml.slices.ingest_jobs.skills.eval.precision_sample --seed 9
uv run python -m pytest -q ml/slices/ingest_jobs/skills/tests
```

## Files
| file | role |
|---|---|
| `esco_fetch.py` | ESCO API pages cached in `cache/esco/` (13,485 skills, all languages). Fetches only missing pages, sequentially and slowly. Six 100-skill `full` pages return HTTP 500 on the server; they are re-fetched as 10-skill sub-pages, and the 6 sub-pages that still fail (60 skills) keep only their preferred labels (`cache/esco/failed.json`). |
| `manual_skills.py` | ~345 hand-curated skills (31 added in round 1, plus `EXTRA_ALIASES` for existing umbrella skills): tech/AI/data, tools, licences, blue-collar certificates, Russian (Trudvsem). Alias syntax `=X` case-sensitive, `~X` case-sensitive and needs context. |
| `build_dict.py` | merges manual + ESCO and cleans aliases (rules below) → `skills_dict` |
| `stop_aliases.txt` | ESCO aliases removed by hand after reviewing the most frequent hits on dev |
| `sections.py` | heading-based section guess (multilingual keyword headings, line or inline `Keyword:`) |
| `run.py` | multiprocessing extraction → `job_skills` |
| `../../../core/skill_matcher.py` | **shared matcher** (also used by onboard_user for resumes) |

## Matcher API (`ml/core/skill_matcher.py`)
```python
from ml.core.skill_matcher import SkillMatcher
m = SkillMatcher.load(dev=True)          # or SkillMatcher(skills_dict_df)
m.extract("Python, Go and C++ on AWS")   # [(skill_id, surface, char_pos), ...]; text[pos:pos+len(surface)] == surface
m.name("m:python")
```
pyahocorasick over a length-preserving case-fold, word-boundary check on both sides (neighbour not a letter, digit or `_`),
leftmost-longest overlap resolution ("machine learning" beats "learning"). Every occurrence is returned; `run.py` keeps
the first per (job, skill, section). `~R`, `~C`, `~Go`, `~Julia` go through a separate regex: case-sensitive, not glued to
`& + # - '`, and kept only if a programming-language skill is hit within 80 chars ("Python or R" yes; "R&D", "C-level",
"Go to market", "Vitamin C" no).

## Dictionary build
- ids: manual `m:<id>`, ESCO `esco:<uuid>`. Manual wins every alias. An ESCO skill whose English preferred label equals a
  manual name/alias is merged into the manual skill (58 merges), which gives manual skills ESCO's multilingual labels.
- ESCO languages: the 22 corpus languages (EU set; no Russian in ESCO).
- ESCO alias cleaning: drop < 3 chars, > 6 tokens, phrases that start or end with a function word ("and procedures"),
  labels with `( ) [ ] /` (a stripped "x (y)" → "x" variant is kept instead), and `stop_aliases.txt`. All-caps aliases of 4 chars or fewer
  become case-sensitive.
- **Single-word ESCO aliases** caused most false positives ("design" is an alt label of *think creatively*, "plan" of
  *blueprints*, "lassen" is "to weld" in Dutch but "to let" in German). They are kept only if (a) they are a preferred
  label as written, (b) the skill's English preferred label is itself one word, and (c) the word is not common
  (doc freq > 0.3%) in another corpus language where it is not this skill's label (per-language token DFs from the dev
  sample, cached in `cache/lang_token_df.json`).
- Ambiguous aliases (several ESCO skills with the same top priority) are dropped (963).
- Result: **13,741 skills (345 manual, 13,396 ESCO), 400.5k aliases** (round 1; was 13,711 / 314 manual). `family` stays null for the archetypes slice to fill.
- Mined n-grams (C1b) are not done yet (P1).

## Eval (dev sample, 117,172 jobs)

### Precision: 3 hand-checked rounds of 50 random hits
A hit is correct if the surface names that skill in the sense the dictionary means (a skill mentioned in a company
blurb still counts if the sense is right; wrong sense, boilerplate or names do not). Labels are in `eval/precision_sample_round*.tsv`.

| round | dictionary state | correct | main errors |
|---|---|---|---|
| 1 (seed 7) | before fixes | 42/50 = 0.84 | company blurbs ("make decisions"), wrong sense (queue *auditing*, *rehabilitation* works), IT incident response → SIEM |
| 2 (seed 8) | after round-1 fixes | 41/50 = 0.82 | ESCO knowledge words in the wrong sense ("data *ecosystems*", "Hybrid *Philosophy*"), metaphor "red team", code "BE-CSS-IDE" |
| 3 (seed 9) | after round-2 fixes (fresh sample) | **46/50 = 0.92** | PPC = production planning, PLM mapped to product mgmt, 2 company blurbs |

The errors from rounds 1 and 2 were fixed after each round, so those rounds overstate the error of the final dictionary.
Round 3 is the only sample drawn after its fixes. Its 0.92 has about ±0.08 error at n=50, so precision is
around the 0.9 target, not clearly above it. Remaining errors are mostly about context, not the dictionary:
skills named in "about the company" text and hospital service lists. Downstream can down-weight the `about`/`benefits`
sections. Recall was not measured (C1 asks for 100 hand-tagged JDs, not done here).

### Round-1 additions (2026-12-08)
Gaps found by matching the skills lines of the non-held-out eval resumes (`eval/users/real_demo.txt`, 6 hypo users)
and common stack names against the dictionary. New skills only where no umbrella exists; tools that fit an existing
umbrella became aliases of it (`EXTRA_ALIASES`), so the C6 archetype features keep their ids and meaning.
- **New (31):** autosar, functional safety (ISO 26262 / ASIL / IEC 61508), automotive spice, misra/static analysis,
  can bus (CAN FD, `CAN, LIN`, FlexRay, automotive ethernet, SOME/IP; bare `CAN` is not an alias: half of its dev hits
  are all-caps headings), uds diagnostics, vector tools (CANoe/CANalyzer/TRACE32), HIL testing, api testing (Postman,
  REST Assured), performance testing, integration testing (Testcontainers, e2e), test management (TestRail, Xray),
  data quality (Great Expectations), change data capture (Debezium), open table formats (Iceberg/Hudi),
  metabase/superset, distributed training (DeepSpeed, FSDP), instruction tuning (SFT, post-training), search & ranking
  (hybrid search, reranking, BM25), llm tool calling, object detection (YOLO), design systems (Storybook), frontend
  build (Vite), web performance (Core Web Vitals), frontend testing (Cypress, Vitest), Vercel/Netlify/Cloudflare,
  Firebase/Supabase, build tools (Gradle/Maven/Bazel/CMake), service mesh (Istio), secrets management (Vault),
  configuration management (Puppet).
- **New aliases:** `Spark` (case-sensitive; ~13/16 sampled hits correct), `Helm`, `AKS`, Kibana/Loki/Jaeger, on-call /
  chaos engineering, AWS CDK/Glue/RDS/Athena, Traefik, Kimball/data vault, WebdriverIO/Robot Framework, Cucumber/
  Gherkin/Mockito, Yocto/Buildroot/bare metal/device drivers/bootloader/AURIX/S32K, segmentation/pose estimation.
- Dev: 3,990 jobs hit at least one new skill id (590,861 hits in all); ≥3-skill coverage 0.489 → 0.491 (≈en 0.662 → 0.665).
  Biggest: integration testing 543 jobs, configuration management 505, design systems 488, api testing 365.

### Coverage: share of jobs with at least 1 and at least 3 distinct skills
`null` language = mostly English sources (Indeed, Greenhouse, Lever...); Trudvsem has its own bucket.

| lang | jobs | ≥1 | ≥3 | median | no description |
|---|---|---|---|---|---|
| **ALL** | 117,172 | 0.753 | **0.491** | 2 | 0.073 |
| null (≈en) | 77,485 | 0.866 | **0.665** | 4 | 0.107 |
| ru (trudvsem) | 13,650 | 0.311 | 0.026 | 0 | 0 |
| de | 12,477 | 0.739 | 0.251 | 1 | 0 |
| nl | 3,006 | 0.716 | 0.265 | 1 | 0 |
| sv | 1,686 | 0.848 | 0.351 | 2 | 0 |
| cs | 1,562 | 0.166 | 0.022 | 0 | 0.128 |
| fr | 1,549 | 0.647 | 0.207 | 1 | 0 |
| en (tagged) | 1,306 | 0.645 | 0.273 | 1 | 0 |
| es | 1,026 | 0.455 | 0.091 | 0 | 0 |
| pl | 619 | 0.943 | 0.113 | 1 | 0 |
| fi / no / bg / sk | 508 / 507 / 406 / 371 | 0.36 / 0.67 / 0.17 / 0.12 | 0.05 / 0.26 / 0.01 / 0.01 | | |
| hr, lt, ro, lv, sl, et, it, da, hu, pt | < 220 each | 0–0.84 | 0–0.55 | | |

Sections of the 580k hits: requirements 32%, other 29%, responsibilities 23%, nice_to_have 6%, title 4%, benefits 3%, about 2%.
Sources: manual 63%, ESCO 37%.

### Runtime
Dev, 11 worker processes on 12 cores: **~45–50 s wall** for 117k jobs (348M chars). About 20 s of that is workers building
the 400k-alias automaton; steady state is about 4,000 jobs/s. Estimate for the full 2.2M corpus: **about 10 min**. `run.py` streams parquet
slices, so the parent never holds all description text. Single-core matching speed is about 3.5M chars/s.
**Full corpus (2026-12-08): 2,217,484 jobs in 1,080 s wall (~18 min, 11 workers, machine shared with other jobs), peak 8.8 GB RSS; 10,473,956 hits, 1,662,027 jobs (75.0%) with ≥1 skill, 48.1% with ≥3; `job_skills` 95 MB on disk.** `run.py` now bounds in-flight batches (Pool.imap drains its input eagerly) and reads 100k-row slices; dev output is byte-identical.

## Known gaps
- **Non-English coverage is low.** ESCO labels are long phrases that job ads rarely use word for word. EURES postings in cs, sk,
  bg, lt, ro and hu are very short (median 250–600 chars). Closed German compounds are missed ("Javakenntnisse",
  "Kassiertätigkeiten"); hyphenated ones are found ("Python-Kenntnisse"). Next step: C1b mining of frequent
  unmatched n-grams per language.
- **Russian (Trudvsem)**: only the manual list (ESCO has no Russian). 2.6% of these jobs have at least 3 skills.
- Bundled manual skills are coarse: "sales" includes business development and account management; "ms_office" includes Google Workspace.
- The section guess is heuristic: about 29% of hits are `other`, and a short bullet like "You have..." can open a requirements block.
- 60 ESCO skills have no alternative labels because their pages always return HTTP 500 on the server.
- Title hits use `char_pos` into the title; every other section uses `char_pos` into the description.
