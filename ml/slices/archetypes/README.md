# archetypes (C6): skill families + role archetypes

```
uv run python -m ml.slices.archetypes.run --dev --k 80                  # fit on dev: families, NMF model, both tables
uv run python -m ml.slices.archetypes.run --dev --select-k 60,80,120 --select-only   # k selection on a 50k sample
uv run python -m ml.slices.archetypes.run [--chunk 200000] [--write-families]          # apply saved model to full corpus
uv run pytest -q ml/slices/archetypes/tests
```
Outputs: `archetypes`, `job_archetypes` (dev and full), `skills_dict.family`, model in `cache/archetypes/model_2026-12-07.{npz,json}`
(H, IDFs, feature order, tokenizer rules; `onboard_user/user_mix.py` re-implements the transform from these files).

## Files
| file | role |
|---|---|
| `families.py` | C6a: skill co-occurrence (jobs as documents), NPMI-weighted graph, Leiden at resolution 2.0 (coarse) and 4.0 (fine); C4 filler score |
| `features.py` | job row = skill block (section-weighted TF x IDF) + title-token block, each L2-normalised; few skills -> title carries the row |
| `model.py` | MiniBatchNMF fit, frozen NNLS transform, top-5 mix (>= 5% share), stability / NPMI / title-purity metrics, save/load |
| `run.py` | CLI (dev fit, k selection, full-corpus transform in chunks) |

## Design
- **Title fallback.** 51% of dev jobs have < 3 dictionary skills (mostly non-English EURES / Trudvsem / HRMOS). Their rows
  are built mostly from title tokens (gender markers, level words, digits dropped; CJK -> character bigrams), so 98.7% of
  jobs still get an archetype (1.3% have no usable skill or title token).
- **Block weights:** >= 3 skills: skill 1.0, title 0.5; fewer: skill 0.6·n/3, title 1.0. Row L2-normalised.
- **High-filler jobs count less at fit time** (row weight 0.6 + 0.4·(1 − filler)) instead of being dropped, so the
  fallback jobs still shape title-only archetypes. Transform uses unscaled rows.
- **Archetype `domain`:** majority C16 domain of the jobs it dominates (≥ 25%, ignoring `other`), else `other`.

## Eval (dev, 117,172 jobs)

### k selection (50k-row sample, 2 seeds per k; `eval/k_select.json`)
| k | stability mean | stability p10 | skill NPMI (top-10) | title purity (top-50 jobs) |
|---|---|---|---|---|
| 60 | 0.892 | 0.619 | **0.227** | 0.121 |
| **80** | **0.899** | **0.674** | 0.200 | 0.130 |
| 120 | 0.873 | 0.377 | 0.149 | 0.140 |
| 200 | run killed, not measured | | | |

**Chosen k = 80.** It has the best stability on both mean and p10 (the 10% least reproducible archetypes still match
across seeds at cosine 0.67, vs 0.38 at k=120), and keeps most of k=60's NPMI (0.200 vs 0.227). k=120 loses on both
stability p10 and NPMI for a small purity gain: the extra archetypes are mostly unstable splits. k=80 is also finer than
k=60 for the tech side (separate LLM/ML, platform, AI safety, data engineering, embedded, Java, .NET, DevOps archetypes),
which is what daily_match groups on. ML_COMPONENTS suggested 100–300; on this 117k sample with 51% title-only rows the
stability data does not support going that high yet. Re-run selection on the full corpus.

### 20 archetypes (top skills | most common titles among the jobs it dominates)
| id | share | top skills | top titles | coherent? |
|---|---|---|---|---|
| 9 | 1.9% | LLMs, machine learning, data science, python, AI agents, LLM evaluation | senior ML engineer; ML engineer, applied AI; research scientist | yes |
| 1 | 1.6% | CI/CD, python, kubernetes, observability, AWS, git | platform engineer; forward deployed engineer | yes |
| 45 | 1.1% | AI safety, red teaming, interpretability, biosecurity, trust and safety | chief of staff; expression of interest; head of groups | yes on skills, titles generic (AI-safety orgs) |
| 26 | 0.8% | SQL, Power BI, data modeling, ETL, data warehousing | data engineer; senior analytics engineer | yes |
| 12 | 1.1% | cybersecurity, SIEM, incident response, IAM, pen testing | security officer; security guard; cyber security intern | mostly; "security guard" leaks in via title token |
| 48 | 0.9% | C++, embedded systems, C, python | senior firmware engineer; embedded systems engineer | yes |
| 63 | 0.6% | java, spring, microservices, REST APIs | java automation test engineer; java technical lead | yes |
| 47 | 1.1% | UX design, figma, adobe CS, graphic design, typography | UI/UX designer; graphic designer | yes |
| 20 | 1.1% | product management, customer insight, UX, market research | product manager; senior PM | yes |
| 7 | 1.7% | digital marketing, SEO, google analytics, social media | SEO intern; social media manager | yes |
| 23 | 1.2% | HR, payroll, workday, employment law, recruiting | HR manager; head of people | yes |
| 59 | 0.8% | CPA/ACCA, IFRS/GAAP, financial statements, auditing, tax | tax manager; chartered accountant; CFO | yes |
| 29 | 0.9% | budgeting & forecasting, financial modeling, financial analysis | FP&A manager; head of finance | yes |
| 13 | 1.9% | RN licence, first aid/CPR, acute care, EHR, infection control | registered nurse (RN) | yes |
| 75 | 4.0% | медицинское образование, surgery, obstetrics, cardiology | врач-онколог; врач-эндокринолог | yes (Russian doctors) |
| 42 | 1.3% | HVAC, plumbing, carpentry, building automation | Anlagenmechaniker SHK; plumber | yes |
| 67 | 2.3% | (no skills: title-only) | водитель автомобиля; водитель такси | yes (title fallback) |
| 2 | 2.0% | sales B2B/B2C, CRM, sales strategies, new business | Vertriebler; менеджер по продажам | yes |
| 32 | 3.4% | English, Swedish, Dutch, French, economics | číšníci a servírky; snickare; teknisk säljare | no: language-skill catch-all |
| 77 | 2.4% | security compliance, EHR, Hindi, IAM (weak) | уборщик служебных помещений | titles coherent (cleaners), skills noise |

Overall: tech, finance, HR, design, marketing, healthcare and the big Russian/German blue-collar title groups are
clean. About 15 of 80 are catch-alls (ids 0, 4, 8, 11, 17, 24, 25, 32, 39, 40, 64, 66, 72, 73, 78): generic soft skills or
languages plus mixed non-English titles, together 23% of dominant assignments. 47 of 80 archetypes map to a C16
domain; the rest are `other`.

### Families (C6a)
1,822 of 1,920 skills (df ≥ 5) are in the PMI graph (70,931 edges). Resolution 2.0 -> 19 coarse families (15 with
> 25 skills); resolution 4.0 -> 80 fine clusters, but as `c<coarse>.f<fine>` strings that is 236 families, 57 with
≥ 5 skills and 107 singletons. Coarse is usable (e.g. sql/power bi/etl, aws/azure/cybersecurity, LLM/trust & safety);
fine is too fragmented to rely on for anything but filler counting.

### Other numbers
| metric | value |
|---|---|
| fallback jobs (< 3 skills) | 51.1% |
| jobs with no archetype (empty row) | 1.3% |
| filler ≥ 0.5 | 59.6% |
| archetypes per job (≥ 5% share, max 5) | 3.38 |
| features | 1,920 skills + 9,518 title tokens |

### Runtime (Windows laptop, dev)
| step | time |
|---|---|
| load inputs | 3 s |
| families + features | 4 s |
| NMF fit k=80 (117k × 11.4k) | 62 s |
| transform 117k jobs | 4 s |
| dev run end to end | 84 s |
| k selection, per k (2 fits on 50k) | ~2 min |

### Full corpus (2026-12-08)
`run.py` without `--dev` applied the dev-fitted model (no refit) to the full corpus:
`features/job_archetypes_2026-12-07.parquet`, **2,217,484 rows in ~161 s** (200k-row chunks, `logs/archetypes_full.log`),
plus `features/archetypes_2026-12-07.parquet`.

## Gaps
- **`skills_dict.family` is currently null** in both the dev and the full `skills_dict` (all 13,741 rows). The skills
  slice rebuilt the dictionary after C6 ran, which dropped the families. The lead will re-run `run.py --write-families`, which
  copies the families saved in the model json into the full `skills_dict` (the dev table only gets them from a `--dev`
  run, which also refits the model). No other slice reads `family` today (C6 computes its filler score from the model, not from this column).
- The model is fitted on dev only (117k jobs); the full corpus is transformed with it, not refitted. k selection
  was also run on dev only.
- Catch-all archetypes come from multilingual title-only rows; a language-aware title vocabulary (or dropping language
  skills from the skill block) is the next fix.
- `domain` for 33 archetypes is `other`; ML_COMPONENTS plans a 1-hour hand mapping.
- No demo chart yet (one title splitting into several archetypes).
