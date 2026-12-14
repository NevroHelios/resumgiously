# onboard_user (C7): resume -> user_profiles

```
uv run python -m ml.slices.onboard_user.run --dev                                        # default folders eval/users + eval/users/hypo: real:demo + 8 hypo -> features/dev/user_profiles_2026-12-07.parquet (9 rows)
uv run python -m ml.slices.onboard_user.run --synthetic users/synthetic_load_users_1000000.parquet   # -> features/user_profiles_2026-12-07.parquet
uv run python -m ml.slices.onboard_user.feedback --dev [--dry-run]                        # C7 feedback: impressions + replies -> user_profiles
uv run pytest -q ml/slices/onboard_user/tests                                             # 42 tests (8 for feedback)
```
With neither `--real` nor `--synthetic`, `--real eval/users eval/users/hypo` is used. Without `--dev`, real and
synthetic users given in one call are concatenated into the one full-path file; the current
`features/user_profiles_2026-12-07.parquet` was written from `--synthetic` alone and holds **only the 1M synthetic
users** (`syn:*`). The 9 eval users (the dev profiles) live only in `features/dev/`. Everything is rule-based: no
LLM, no network.

## Files
| file | role |
|---|---|
| `parse.py` | header (`key: value (note)`), section headings, entries + bullets, date ranges -> fractional years |
| `skills.py` | skill matcher adapter: `ml.core.skill_matcher` when it and `features/dev/skills_dict_*.parquet` exist, else a local ~85-skill keyword list (`FALLBACK`) |
| `profile.py` | stage, C16 level, engineering flag, evidence x recency skill weights, query text, default prefs |
| `prefs.py` | round 1: stated working languages and location preferences (remote_only, countries_ok, open_to_relocate) |
| `feedback.py` | C7 feedback: impressions + C13 replies -> attributed profile updates (see the last section) |
| `user_mix.py` | C7 user_mix: weighted skills + target words -> C6 archetype mix, re-implementing the C6 transform from `cache/archetypes/model_<day>.{npz,json}` |
| `synthetic.py` | vectorised conversion of the 1M load users |
| `run.py` | CLI |

## Design
**Real users (eval/users/*.txt).**
- Header gives `user_id`, `stage`, `country`, `target`. A missing or unknown stage is inferred:
  - still studying, or a new graduate: `exp_0_2` (since 2026-12-09 the old `year_1`, `year_3_4` and `new_grad` are
    part of it; those ids still read and map to `exp_0_2`).
  - otherwise, years of non-intern, non-club work since graduation: `exp_0_2`, `exp_2_5`, `exp_5_10` or `exp_10_plus`.
- **Evidence** per (skill, line):
  - 1.0 for experience headers/bullets and project bullets.
  - 0.7 for a project's tech-stack line and for achievements.
  - 0.5 for the stated target (anchor).
  - 0.3 for the skills list only.
  - Aliases of one skill on the same line count once.
- **Recency:** `exp(-age/τ)`. `age` is the number of years from the entry's midpoint to 2026-12-08; "Present" means today.
  - Undated projects and achievements: age 0.5.
  - τ = 2/ln 5 ≈ 1.24 years, so a 2-year-old entry counts 20%. Students with more than 2 years of study left use τ = 8 years, which blends everything.
- **Skill weight:** `w = 1 − Π(1 − min(evidence·recency, 0.9))`, a noisy-OR.
  - It stays in [0, 1], a skill that appears only in the skills list stays at exactly 0.3, and repeated recent evidence ranks higher.
  - The 0.9 cap keeps a single bullet from tying with a skill used across many roles.
- **Level (C16):**
  - Students with more than 2 years of study left → 0.
  - Other students → 0, or 1 with ≥ 12 evidence-weighted months of work.
  - Working users: the title words of their latest role (senior 3, lead/staff 4, manager 5, director+ 6), read from
    the title part of the header (not the company name), else the stage default.
  - A title's level needs at least the years 9 in 10 employers ask for it (`TITLE_LEVEL_MIN_YEARS`: senior 3,
    lead/staff 4, manager 2, director+ 3; the 10th percentile of `exp_min` of in-scope jobs at that level). With fewer years the level drops to
    the highest one the years meet. Junior words ("analyst", "associate") after 5+ years take the stage default.
  - Stage = the bucket of `exp_years` (jobs while studying count half; work before a degree counts in full).
  - The window is stored as offsets `level_lo=-1, level_hi=+1`, the same convention as the synthetic generator.
- **query_text** (feeds BM25 in daily_match) is the target text, then the top 12 skill names, then the first bullet of the 3 most recent entries (each cut at 220 characters).
  - The target is first and verbatim, so the stated goal anchors retrieval.
- **prefs:** C15 is user-owned and off by default: `remote_only=False`, `min_pay_pctile=null`, `hide_*=False`, `never_companies=[]`.
  Only explicit statements in the header (target, notes, location/preferences keys) turn them on (`prefs.py`):
  - `remote_only`: "remote US only", "wants fully remote within the US", "remote-only", "100% remote", unless the same
    text accepts an office (hybrid / onsite / relocation / "Amsterdam or remote EU").
  - `countries_ok` (onsite/hybrid area): `[country]` + places named as workplaces ("Berlin or remote Germany") or
    relocation targets ("willing to relocate to the Netherlands"; "within the EU" adds the EU/EEA list).
  - `open_to_relocate`: True for "open to relocation / willing to relocate", False for "not open to relocation", else null.
- **languages** (`prefs.py`): ISO codes the user can work in, from a resume "Languages:" line (one naming no human
  language, like "Languages: Python, SQL", is skipped) and header notes ("German B1, English fluent"). Working level =
  native / fluent / professional / B2-C2 / no level given; A1-B1, basic, intermediate, conversational do not count.
  Default `["en"]`; the country's own language only when stated; a stated low English drops the default.
- **exp_years** (`profile.exp_years`): evidence-weighted years like `work_evidence_months` (job 1, internship 0.5,
  student-body role 0.25, doctoral research 0.5) but on a month timeline, so overlapping entries count once at the
  highest weight. Undated resumes fall back to a stated "N years" in the stage note.
- **arch_ids/arch_w (user_mix.py):** row = L2(skill_w × skill IDF over the C6 skill features) + 1.0 × L2(IDF of the target's title tokens), L2-normalised; NNLS against the C6 H (200 multiplicative updates).
  - An archetype needs ≥ 2 supporting features (skills or target words with H ≥ 0.05; a target word counts 2), so one stray high-IDF skill can't pull in a narrow archetype.
  - Top 5 archetypes with ≥ 8% share, renormalised to 1. `entropy()` gives the normalised flatness for the C7 generic-user check.
  - Missing model -> empty lists (daily_match groups by query words).
  - **Title anchor (round 1):** final share = 0.5 · mix(skills + target) + 0.5 · mix(stated role only). The role is
    the target up to its first "(" or ";" (else the latest role's header); statement words (roles, open, remote …) and
    ubiquitous title words (idf < 4: "engineer", whose H column is dominated by one generic engineering archetype) are
    dropped. Like the synthetic users' 0.5 target anchor, the named role stays dominant when shared tooling (CI/CD,
    Docker, Jenkins on a QA automation resume) pulls the skill side to the platform archetype.
  - Effect on the eval users (dev): the QA automation user's dominant archetype moved from #1 platform/CI-CD (0.27,
    tied) to #34 (tester / test automation / QA); the new-grad backend user from #63 (Java) to #53 (software
    engineers); demo, data, embedded, ML intern, PhD and frontend users keep their dominant archetype.

**Synthetic load users.**
- `user_id = "syn:<n>"`. Skills and `query_text` are empty; stage, level, country, prefs and level window are copied.
- Round-1 columns: `countries_ok = [country]`; `exp_years`, `languages`, `open_to_relocate` stay null (the generator states none).
- `user_mix` is anchored on the stated target the same way: `0.5·onehot(target_arch) + 0.5·mix`.
  - Duplicates are merged and sorted with the dominant archetype first.
  - The weights still sum to 1. A pivot target becomes a 50% archetype.
- `target_text = "arch:<id>"` when a target exists, else null.

## Round-1 fields on the eval users (dev)
| user | exp_years | languages | remote_only | countries_ok |
|---|---|---|---|---|
| real:demo | 1.15 | en | F | IN |
| hypo:be_newgrad_blr | 0.38 | en | F | IN |
| hypo:de_data_eng | 4.92 | en, pt (German B1 excluded) | F | DE |
| hypo:de_embedded | 4.54 | de, en | F | DE |
| hypo:in_ml_intern | 0.42 | en | F | IN |
| hypo:uk_ml_phd | 2.62 (PhD at 0.5) | en | F | GB |
| hypo:us_frontend_remote | 6.42 | en | **T** ("remote US only") | US |
| (2 held-out users) | parsed, not inspected for tuning | | | |
`open_to_relocate` is null for all (no one states it).

## Results (real:demo)
- Skill matcher: `ml.core.skill_matcher` over the dev `skills_dict` (36 skills matched; the ~85-skill fallback is no longer used).
- stage `year_3_4`, level 0 (13 professional months < 24), country IN, engineering.
- Entry recency: Syngenta 0.93 > IIT Madras WebOps 0.69 > Lens Academy 0.66 > Suav Tech (2025 – May 2026) 0.46.
- Top skills: LLMs, RAG, Redis, AWS, Postgres, LLM evaluation, Qdrant, Ragas, …
- **user_mix (C6, k=80):** #9 LLM/ML (LLMs, ML, AI agents, LLM evaluation; "ML engineer, applied AI") 0.40,
  #1 platform (CI/CD, kubernetes, observability; "platform engineer") 0.25, #45 AI safety (red teaming, interpretability) 0.23,
  #10 engineering / ML engineer 0.12. Entropy 0.81, so a fairly spread profile, as expected for the stated mixed target.
- `query_text` starts with "AI engineer / LLM evaluation / AI safety engineering roles; …", followed by skills and the Syngenta, WebOps and Hierarchical-RAG bullets.

## Synthetic users on C6 archetypes
`uv run code/gen_synthetic_users.py --archetypes features/dev/archetypes_2026-12-07.parquet` (1M users, 80 archetypes;
the provisional-archetype version is kept as `users/synthetic_load_users_1000000_provisional*.parquet`), then
`--synthetic users/...` -> `features/user_profiles_2026-12-07.parquet`. Every user has a non-empty mix.

| group key | groups | mean users/group | p50 | p90 | max | users in groups < 10 |
|---|---|---|---|---|---|---|
| (dominant archetype, level) | 560 | 1,786 | 959 | 4,181 | 15,050 | 0% |
| (dominant archetype, level, country) | 20,942 | 48 | 10 | 99 | 2,913 | 4.1% |

Dominant = first `arch_ids` entry after target anchoring. (archetype, level) is close to C9's ~1 group per 1,000 users
assumption and has no tiny groups; adding country makes the median group 10 users.

## Runtimes (Windows laptop)
| step | time |
|---|---|
| 1 real resume, parse + profile | 0.01 s |
| 1M synthetic: read | 0.04 s |
| 1M synthetic: convert | 0.5–0.7 s |
| 1M synthetic: write | 0.09 s |
| CLI end to end, incl. Python start | ~4.7 s |

## Gaps
- **user_mix model:** the C6 model (k=80) is fitted on the dev sample only (the full corpus is transformed with it, not refitted); about 15 of 80 archetypes are multilingual catch-alls (see archetypes/README.md). Synthetic users sample those too, in proportion to job share.
- **Parser:**
  - It expects one entry per header line, with the dates on the same line.
  - Two-line layouts (role on one line, dates on the next), tables and PDF-extracted columns are not handled.
  - Heading detection uses a fixed word list (English only).
- **Engineering flag:** a keyword vote over target, then history. It is crude for mixed profiles.
- **Level:** title-word rules only. There are no C16 domain overrides (consulting "Associate", banking VP).
- **Synthetic data:** country codes pass through as generated, including "UK" (not ISO "GB"). daily_match should normalise them, or the generator should be fixed.
- **Not built:** the generic-user threshold on `entropy()` (no labelled data to set it).

## Feedback update + implicit-signal attribution (`feedback.py`, C7 P1, wave 3)
Pure functions plus a thin CLI. The full rules are in the module docstring.
- **Signals:** one per shown job, built by `build_signals(impressions, replies)`.

  | signal | sign | weight |
  |---|---|---|
  | like / apply / more (C13 reply) | + | 1.0 |
  | question | + | 0.3 |
  | opened | + | 0.5 |
  | `not_interested` + reason | − | 1.0 |
  | shown, ignored | − | 0.15 |

- **Attribution:** a per-user logistic regression (sklearn, C = 0.5, sample-weighted) over 8 job-factor features. It
  is fitted once the user has ≥ 12 signals with both classes; before that, hand-set prior coefficients are used.
  - archetype: `user_mix · job_mix`, and the leave-one-out liked-centroid · job_mix
  - level: up and down gaps × level confidence
  - location: onsite, abroad
  - pay: no salary
  - company: earlier negatives on the same company
- A signal's factor is the one with the largest contribution `coef·(x − mean)` in the signal's direction (margin 0.25).
  An explicit C13 reason overrides the model.
- **Updates (only the attributed factor moves):**
  - **company:** → `never_companies`. An explicit reply blocks at once. Implicit skips block only at a weighted count
    ≥ 2 (6 attributed skips) and with no positive signal on that company.
  - **archetype:** → `user_mix ← 0.8·mix + 0.4·mean(liked) − 0.2·mean(archetype-rejected)`, keeping the top 5
    archetypes ≥ 5%. A company rejection is never in the γ term; the log field `mix_l1_from_company` proves it with a
    counterfactual.
  - **level:** → the C16 window shrinks after a weighted count ≥ 2 of level rejections on one side.
  - **location / pay:** → `remote_only` / `hide_no_salary`.
    - These are C15 user-owned hard filters, so at least one explicit reply must back them. Implicit attributions
      only add weight.
    - Pay rejections of salaried jobs raise `min_pay_pctile`, which daily_match does not read yet.
- `attribution=False` is the naive baseline, where every negative is a role rejection. It is used as the A/B arm in
  `evaluate/simulate`.
- **Tests (`tests/test_feedback.py`):**
  - a company rejection leaves `user_mix` bit-identical, while naive mode moves it;
  - role rejections and likes flip the dominant archetype;
  - two level rejections narrow the window, and one does not;
  - a fitted per-user model attributes ≥ 80% of onsite skips to location;
  - repeated skips of one company block it;
  - pay rejections set `hide_no_salary`;
  - batch `apply_feedback` works on contract-shaped tables.
- **Persona simulation (`evaluate/simulate --matcher daily_match`, numbers in `evaluate/README.md`):**
  - Ranked p@10 against the hidden truth rises from 0.146 (frozen) to ~0.17 within 3 days with attribution, against
    0.165 for naive and 0.227 for the oracle.
  - Company rejections moved `user_mix` 0 times with attribution, against ~150 times naive.
  - All of this is a loop check: the clicks come from an assumed model.
- **Gaps:**
  - daily_match now has an exploration slot (slot 10: the user's 2nd/3rd archetype or an adjacent level, logged in
    the sidecar read by `daily_match.impressions.explore_log()`). `feedback.py` does not read the explore marker
    yet, and the drift-recovery figure (~20% in 10 days) was measured before the slot existed; re-run the simulation.
  - Implicit "ignored" needs a time window in production, because an impression from a minute ago is not yet a skip.
  - The `replies` table stores the reason but not the level direction or remote words, so the direction is inferred
    from the job.
- **Evaluation:** only one real user exists, so this is a sanity check, not an evaluation.
