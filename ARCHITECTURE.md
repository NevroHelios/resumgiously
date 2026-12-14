# Architecture

A daily job-matching system: one corpus of live job postings, a feature pipeline that reads each job once, and a
matcher that turns a resume plus a few answers into ten ranked, explained picks. The diagrams are Mermaid, which
GitHub renders.

State as of 2026-12-09:
- **Corpus:** 2,257,571 rows (the 2026-12-07 snapshot plus the Unstop, Indian ATS and biz-scope appends of
  2026-12-08).
- **Processing scope** (embedded, and the only rows re-processed): 421,234 jobs in `job_emb_index`. That is the
  technical buckets (`it`, `tech_sw`), business roles in product, growth, go-to-market and marketing (`biz`, added
  2026-12-08), and operations, program/project management, recruiting/talent, community/organizing, generalist,
  research management/fellowships and policy roles (`ops`, added 2026-12-09; `code/extend_scope.py --bucket ops`).
  Staged on 2026-12-09, live after a server restart (`cache/staged_scope_cov_1209/`): `it2` (7,710 technical titles
  the first selection missed: help desk, SOC, firmware, BI, business analysts, SAP ...) and `bd` (26,434 business
  development, partnerships, SDR and consulting), minus 549 non-technical `tech_sw` titles (finance, audit,
  mechanical, trades): 454,829 rows.
  Rows are dated with the matcher's own date reader (ISO, epoch, "October 16, 2026"). Never re-run on all 2.2M
  rows.
- **Serving scope:** jobs in that index that have a posting date (`tech_only`, `dated_only`). Users choose how
  recent (2 weeks by default).
- **Role graph:** 247 hand-built nodes (fields and roles) in `data/role_graph/`, about 83% of in-scope jobs tagged.
  Picked roles are searched by the graph (§7.7).
- **Web app:** FastAPI at `web/`. Claude (Haiku 5.5) runs on low-volume paths only: resume parsing, typed chat
  messages (edit tools, §6.3), role aliases per role list.
- **Startup:** about 50–60 s with warm caches (§7.1), was 4–6 min.

Contents
1. [System overview](#1-system-overview)
2. [Data acquisition](#2-data-acquisition)
3. [Corpus](#3-corpus)
4. [Feature pipeline (ingest slices)](#4-feature-pipeline-ingest-slices)
5. [Adding new sources: the delta path](#5-adding-new-sources-the-delta-path)
6. [User onboarding](#6-user-onboarding)
7. [Matching](#7-matching), including [picked roles](#76-picked-roles-title-fit-role-fetch-tiering) and the
   [role graph](#77-role-graph) (how a picked role becomes a weighted search scope)
8. [Web application](#8-web-application)
9. [Data contracts](#9-data-contracts)
10. [Evaluation](#10-evaluation)
11. [Code layout and slice rules](#11-code-layout-and-slice-rules)
12. [Constraints and policies](#12-constraints-and-policies)
13. [Known gaps](#13-known-gaps)

---

## 1. System overview

```mermaid
flowchart LR
    subgraph SRC["Sources (live)"]
        ATS["Employer ATS APIs<br/>Greenhouse, Lever, Ashby, Workday,<br/>Keka, Zoho Recruit, Freshteam ..."]
        PUB["Public portals<br/>EURES, Trudvsem, UN"]
        FEED["Job-board feeds<br/>Himalayas, Remotive, Unstop, HN ..."]
        SCR["Scraped boards (restricted)<br/>Indeed, LinkedIn, Glassdoor,<br/>Naukri, YC"]
    end

    subgraph ACQ["Acquisition (code/)"]
        F["fetch_*.py"] --> RAW[("raw/*.jsonl.gz")]
        RAW --> CMB["combine_jobs.py<br/>normalise + dedup"]
        CMB --> PQ["to_parquet.py"]
        RAW -.new source.-> APP["append_corpus.py<br/>(delta path)"]
    end

    CORP[("corpus/jobs_corpus_DAY.parquet<br/>2.23M rows")]

    subgraph ING["Feature pipeline (ml/slices)"]
        LOC["location C3"]
        LVL["level C16"]
        SK["skills C1"]
        ST["structure C2"]
        AR["archetypes C6"]
        EMB["embed_jobs C8<br/>GPU, e5-small"]
    end

    FEAT[("features/*.parquet<br/>+ job_emb.npy")]
    RGD[("data/role_graph<br/>247 hand-built nodes<br/>graph.json + job_nodes.parquet")]

    subgraph SERVE["Serving"]
        IDX["BM25 index<br/>(daily_match/index.py)"]
        M["Matcher<br/>(daily_match/match.py)"]
        WEB["FastAPI web app<br/>(web/)"]
        CL["Claude API<br/>(resume + chat parse only)"]
    end

    SRC --> F
    PQ --> CORP
    APP --> CORP
    CORP --> LOC & LVL & SK & ST & EMB
    SK --> AR
    LOC & LVL & SK & ST & AR & EMB --> FEAT
    CORP --> IDX
    FEAT --> M
    IDX --> M
    CORP -->|"titles tagged<br/>by regex"| RGD
    RGD -->|"picked role -> weighted scope"| M
    M --> WEB
    WEB <--> CL
    USER(("Job seeker")) <--> WEB
```

**Role graph.** Fields and roles are linked in a hand-built graph: for example, AI Safety → Mechanistic
Interpretability, Alignment, Evals. Job titles are tagged with its nodes. A role the user picks becomes a search scope:
that node plus its neighbours. Neighbours are weighted by spreading activation, where a specific neighbour counts
more than a hub, and the scope is cut at 95% of the weight and at 25% of the strongest neighbour. Jobs outside the
scope always rank below jobs inside it. Details in §7.7.

**Three layers**
- **Offline, per job:** fetch, normalise, dedup, then read each job once with rules and small models. This produces
  the feature tables: location, level, skills, structure, archetypes and embeddings.
- **Online, per user:** parse the resume (Claude, with a rule fallback), ask up to six short questions, build one
  matcher user, and run retrieval, gates, scoring, exploration and diversity. The result is 10 picks, 20 more, and a
  separate programs list.
- **Evaluation:** golden labels for one real user and hypothetical applicants, plus blind LLM grading for spot
  checks. Round-based tuning with a held-out set.

**Rules that shape everything**
- No LLM call per job at ingest or per match. Claude runs only on low-volume paths: one call per resume, one per
  typed chat answer, one per role list (aliases). All three are cached in SQLite. Search results are never cached.
- Embeddings and model inference run on the GPU only.
- Re-runs cover technical jobs only.
- Restricted rows (scraped boards whose terms forbid it) are internal-only and hideable with a single flag.

---

## 2. Data acquisition

```mermaid
flowchart TB
    subgraph discover["Company discovery"]
        CC["cc_discover.py<br/>Common Crawl index -> ATS slugs"] --> SL[("config/cc_slugs.json")]
        DS["discover_slugs.py"] --> SL
        YCL["yc-oss companies/all.json<br/>(isHiring)"]
    end

    subgraph fetch["Fetchers -> raw/PREFIX_DAY*.jsonl.gz"]
        FA["fetch_ats.py<br/>Greenhouse, Lever, Ashby, SmartRecruiters,<br/>Workable, Recruitee, Workday, iCIMS ..."]
        FIA["fetch_india_ats.py<br/>Keka, Freshteam, Zoho Recruit"]
        FB["fetch_bigco.py<br/>Amazon, Google, Apple"]
        FE["fetch_eures.py<br/>EURES (public EU portal)"]
        FF["fetch_feeds.py<br/>Himalayas, Remotive, RemoteOK, Arbeitnow,<br/>Jobicy, WWR, HN Who is hiring ..."]
        FU["fetch_unstop.py<br/>Unstop public API"]
        FS["fetch_sitemaps.py / fetch_careerpages.py<br/>schema.org JobPosting on career pages"]
        FJ["fetch_boards_jobspy.py<br/>Indeed, LinkedIn, Glassdoor, Naukri<br/>RESTRICTED"]
        FY["fetch_yc.py<br/>YC Work at a Startup<br/>RESTRICTED"]
    end

    SL --> FA & FIA
    YCL --> FY
    FA --> R1[("ats_jobs_*")]
    FIA --> R1
    FB --> R1
    FE --> R2[("feeds_* / eures")]
    FF --> R2
    FU --> R2
    FS --> R3[("sitemap_* / careerpages_*")]
    FJ --> R4[("boards_jobspy_*")]
    FY --> R5[("boards_yc_*")]
```

**Row format.** Every fetcher writes one JSON line per posting:
- `uid = sha1(src:ext_id)`
- `src, slug, company, ext_id, title, location, remote, posted, url, html`
- optional `salary_min/max, currency, employment_type, department, country, valid_through, apply_url`
- `tos_restricted` for scraped boards
- any source-specific extras, which end up in the corpus `extra` JSON

**Politeness.** Every fetcher identifies as `job-matching-research`, checks robots.txt, keeps few requests in flight,
backs off on 429, and stops on repeated 403. There are no proxies and no block evasion.
- `fetch_india_ats.py` applies robots.txt with Google's longest-match rule. Python's parser wrongly blocks Keka.
- `fetch_yc.py` makes one request every 3 s, waits out 429s, and resumes from its own output file.

**Source types.** The type comes from `combine_jobs.SOURCE_TYPE` and drives the legitimacy check (§7.4) and the
`restricted` flag.

| source_type | Examples | Rows in the 12-07 snapshot |
|---|---|---|
| public_employment_portal | eures, trudvsem | 878,086 |
| employer_ats | greenhouse, lever, ashby, workday, icims, keka, zohorecruit, freshteam ... | 789,202 |
| job_board_scraped (restricted) | indeed, linkedin, glassdoor, naukri, yc | 393,011 |
| job_board_feed | himalayas, remotive, remoteok, unstop, hn_whoishiring ... | 124,669 |
| employer_site | amazon, google, apple | 21,894 |
| job_board_site | cutshort, naturecareers, charityjob, idealist | 5,602 |
| impact_job_board | eawork, probablygood, govai | 2,797 |
| intergovernmental | un, unsystem | 1,863 |
| org_career_page | careerpage | 360 |

The full source list, with terms-of-service notes and exclusions, is in [DATA_SOURCES.md](DATA_SOURCES.md).
Excluded sources:
- Internshala, Apna, Wellfound and similar boards are excluded because their terms forbid scraping.
- AICTE: its robots.txt disallows `/api/`.
- NCS: its terms couldn't be checked automatically.
- Germany's federal job API is not used directly; EURES covers it.

---

## 3. Corpus

```mermaid
flowchart LR
    R[("raw/*_DAY*.jsonl.gz")] -->|FILE_ORDER priority:<br/>ats, feeds, sitemap,<br/>careerpages, jobspy, yc| C["combine_jobs.py"]
    C -->|"drop: same uid<br/>drop: same (company, title, location)<br/>normalised: casefold, strip non-word"| J[("corpus/jobs_corpus_DAY.jsonl.gz")]
    J --> P["to_parquet.py (DuckDB)"] --> Q[("corpus/jobs_corpus_DAY.parquet<br/>zstd, 100k-row groups")]
    C --> N[("jobs_corpus_DAY_counts.json<br/>before/after dedup per source")]
```

- **Dedup.** Exact uid repeats are dropped, then cross-source duplicates with the same normalised
  (company, title, location). Earlier files in `FILE_ORDER` win, so an employer's own ATS copy beats a board copy.
  - The 12-07 snapshot had 2,595,361 raw rows and 2,217,484 unique jobs.
- **Columns** (all strings, unless noted):
  - `uid, source, source_type, company, title, location, country, remote, posted, updated, valid_through`
  - `url, apply_url, description` (HTML converted to text, keeping paragraphs and bullets)
  - `employment_type, department, salary_min, salary_max, salary_currency, language`
  - `restricted` (bool)
  - `extra` (binary JSON: source-specific fields such as Unstop's `paid`, `eligibility`, `skills`, or YC's `yc.*`)
- **Row position is an identifier.** Corpus row number = BM25 doc id = job-cards row. New rows are only ever
  appended (§5), so existing positions never move.
- **Dev sample.** `features/dev/jobs_dev_DAY.parquet`: 117k rows, including every golden-set and AI-safety job. All
  development happens there first.

---

## 4. Feature pipeline (ingest slices)

Each stage reads the corpus (and, for archetypes, `job_skills`). It writes one contract table through
`contracts.write()`, which validates the schema. All stages are rules or small CPU models, apart from embeddings on
the GPU. There are no LLM calls.

```mermaid
flowchart TB
    CORP[("corpus")]
    CORP --> LOC["ingest_jobs/location (C3)<br/>work mode, countries, regions, visa"]
    CORP --> LVL["ingest_jobs/level (C16)<br/>title rules + overrides,<br/>then a model for silent rows"]
    CORP --> SK["ingest_jobs/skills (C1)<br/>dictionary match by JD section"]
    CORP --> ST["ingest_jobs/structure (C2)<br/>sections, years, must-haves,<br/>languages, JD signals"]
    CORP --> SEL["embed_jobs/select<br/>technical-job selection"]
    SD[("skills_dict<br/>ESCO + manual + mined")] --> SK
    SK --> JS[("job_skills")]
    JS --> AR["archetypes (C6)<br/>Leiden skill families,<br/>MiniBatchNMF role archetypes"]
    SEL --> EMB["embed_jobs (C8)<br/>multilingual-e5-small, fp16,<br/>512 tokens, CUDA only"]
    LOC --> T1[("job_location")]
    LVL --> T2[("job_level")]
    ST --> T3[("job_structure")]
    AR --> T4[("job_archetypes<br/>archetypes")]
    EMB --> T5[("job_emb.npy<br/>job_emb_index")]
```

### 4.1 location (C3): `job_location`
- **Work mode:** `onsite | hybrid | remote_global | remote_region | remote_unspecified | unknown`.
- **Places:** `countries` (ISO-2), `regions` and `sponsors_visa`, from location text, the country field, remote
  flags, description cues and currency hints.
- **Caching:** a per-location cache makes 2M rows cheap; it runs in 200k chunks.
- **Remote jobs:** a remote job open to the user's country needs no visa; only onsite or hybrid work abroad does.

### 4.2 level (C16): `job_level`
- **Scale:** levels 0 intern, 1 entry, 2 mid, 3 senior, 4 lead and above.
- **Labels:** title rules and source overrides give the label and its confidence. A plain-title rule label has
  confidence 0.65.
- **Silent rows:** rows no rule covers get a model trained on high-confidence rule labels (EM-adjusted prior).
- **At match time** (`daily_match/jobs.py`) the level can be raised, never lowered. This only happens when
  `level_conf < 0.7`:
  - `bump_level_by_exp`: years asked (`exp_min` ≥ 2/5/8 → at least mid/senior/lead).
  - `bump_level_by_jd`: `jd_level_min` from the JD wording (§4.4).

### 4.3 skills (C1): `skills_dict`, `job_skills`
- **Dictionary:** ESCO skills plus manual entries plus mined aliases. Language-ambiguous aliases are filtered
  (`stop_aliases.txt`).
- **Extraction:** a dictionary matcher (`ml/core/skill_matcher.py`, leftmost-longest) over the title and the sectioned
  description. One row per (job, skill hit), with the `section` it was found in: title, requirements, nice_to_have,
  responsibilities, other.
- **Must-have vs nice-to-have:** hits in `title`/`requirements` are must-haves (`must_ids`); `nice_to_have` hits are
  `nice_ids`. The matcher uses this split (§7.3).

### 4.4 structure (C2): `job_structure`
- Sections found; `exp_min/exp_max` (years asked); `qual_level`; weighted `must_haves`; `langs_required` (for
  example `["de"]` for "German C1").
- **JD signals** (`structure/signals.py`, regex rules):

| Signal | What it reads | Used for |
|---|---|---|
| `jd_level_min`, `jd_level_cues` | sole or founding engineer, own end to end, architect, tech lead, mentor others, set technical direction, proven track record. One cue → at least mid (2); two or more with a strong one → at least senior (3) | level bump (§4.2) |
| `program_kind` | bootcamp, fellowship (not postdoc/research/senior/faculty fellow), residency, training programme, competition | a separate "programs" list |
| `scam_cues` | fee or deposit asked, pay-per-day hooks, WhatsApp/Telegram-only contact, personal mailbox | legitimacy screen (§7.4) |

On the full corpus, 232k jobs have a JD level floor (170k mid, 61k senior) and 1,941 are programs.

### 4.5 archetypes (C6): `archetypes`, `job_archetypes`
- **Skill families:** Leiden communities on the dev skill co-occurrence PMI graph.
- **Role archetypes:** MiniBatchNMF over skill TF and title tokens. Fitted once on dev and saved in
  `cache/archetypes/`.
- **Full-corpus runs** only transform; they never refit.
- **Per job:** top archetype ids and weights, plus a `filler` score (a generic skill soup with few families).
- **Users** get the same mix from their resume skills (`onboard_user/user_mix`).

### 4.6 embeddings (C8): `job_emb.npy`, `job_emb_index`
- **Selection** (`embed_jobs/select.py`) keeps technical jobs only:
  - bucket `it`: an ESCO ISCO code or IT title keywords
  - bucket `tech_sw`: a generic engineer or technical title whose description has ≥ 3 distinct software terms
- **This selection defines "tech jobs"** for the tech-only processing rule.
- **Model:** `multilingual-e5-small`, fp16, max 512 tokens, L2-normalised. Text = `passage: ` + title + company +
  description. Runs on CUDA (RTX 3060) and refuses to run on CPU.
- **Output:** `job_emb_DAY.npy` (n × 384, float16) plus `job_emb_index` (row → uid, bucket, restricted).

---

## 5. Adding new sources: the delta path

Standing rule since 2026-12-08: never reprocess the 2.2M rows. New sources go through `code/append_corpus.py`.

```mermaid
sequenceDiagram
    autonumber
    participant R as raw/*.jsonl.gz (new)
    participant A as append_corpus.py
    participant C as corpus parquet + jsonl.gz
    participant D as corpus/delta/
    participant S as stages (env-redirected)
    participant F as features/
    participant G as GPU (e5-small)

    A->>C: read uids + (company,title,location) keys
    R->>A: normalise rows (combine_jobs.normalize)
    A->>D: jobs_delta_TAG.parquet (new rows only, deduped)
    A->>D: jobs_delta_TAG_tech.parquet (embed select)
    A->>S: ML_CORPUS=delta_tech, ML_FEATURES_DIR=features/delta_TAG
    S->>S: location, level, skills, structure, archetypes
    A->>F: back up tables to cache/before_delta_TAG/
    A->>F: table = old minus delta uids + delta rows
    A->>G: embed delta tech rows
    G->>F: append to job_emb.npy, job_emb_index (rows n..n+k)
    A->>C: append delta rows at the END (polars sink)
    A->>A: assert first n uids unchanged
    A->>C: delete web job-cards cache
    Note over C,F: on next server start the BM25 index sees a new row count and rebuilds
```

- `ml/core/contracts.py` honours two environment variables, so every stage runs unchanged on a delta:
  - `ML_CORPUS`: corpus path override
  - `ML_FEATURES_DIR`: output folder for non-dev tables
- Non-technical delta rows are in the corpus but get no feature rows. The matcher's left joins leave them unscored.
- **2026-12-08 run** (`india1`): 13,194 new rows and 2,512 technical. All stages plus embeddings took 94 s.
- Every append is logged in `corpus/delta/appended.jsonl` (rows before and after), so it can be rolled back by
  slicing the corpus.

---

## 6. User onboarding

### 6.1 Flow

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant W as Browser (web/ui React app)
    participant S as FastAPI (server.py)
    participant O as Onboarding (onboarding.py)
    participant CL as Claude API
    participant P as onboard_user (rules)
    participant E as Engine / Matcher

    U->>W: work setup (modes, min pay per mode,<br/>currency INR, country IN, city)
    W->>S: POST /api/session, /setup
    U->>W: upload resume (PDF/DOCX/TXT)
    W->>S: POST /resume
    S->>O: resume_text -> text
    O->>CL: parse_resume (1 call, JSON schema)
    alt Claude ok
        CL-->>O: education, experience(kind), projects, skills, languages
    else any failure
        O->>P: rule parser (parse.parse_resume)
    end
    O->>P: build_profile -> stage, level, exp_years,<br/>weighted skills, archetype mix
    O-->>W: profile summary + first chat question
    loop up to 6 slots
        U->>W: tap a chip or type free text
        W->>S: POST /chat
        S->>O: answer
        O->>CL: extract(question, answer) (typed text only)
        O->>O: rules fallback, merge, echo what changed
    end
    U->>W: Show matches
    W->>S: POST /match
    S->>E: matcher_user(profile + answers)
    E-->>W: picks (10), more (20), programs (5)
```

### 6.2 Resume to profile (`ml/slices/onboard_user`, `web/claude_llm.py`)
- **Text:** `web/resume_text.py` extracts text from PDF, DOCX or TXT.
- **Claude parse:** `claude_llm.parse_resume` makes one structured-output call (`output_config.format=json_schema`,
  effort low; server-side fallback only on Sonnet / Opus, Haiku has none).
  - It returns education, experience (`kind` = job | internship | student_role), projects, skills by category,
    achievements and spoken languages. Fellowships, research programs, hackathon entries and papers are projects.
  - `likely_roles` are named from the role graph's catalogue (every node name is sent with the resume) and judged
    on the whole resume: recent fellowships, research and organizing in one field add that field's roles.
  - The result is mapped to the same `parse.Resume` shape as the rule parser, so `build_profile` is unchanged.
  - Dates are normalised so each entry has both dates or neither. Ongoing roles end today.
- **Profile** (`onboard_user/profile.py`):
  - **stage:** `exp_0_2 | exp_2_5 | exp_5_10 | exp_10_plus`, the bucket of `exp_years` (one count, so the stage and
    the years shown never disagree; until 2026-12-09 the stage counted only work after the latest degree, and a
    20-year career followed by a recent degree read as 0–2 years).
    Students and new graduates are part of `exp_0_2` (merged 2026-12-09: the three early stages had a hard band with
    no step up, so a new grad already working at an org lost that org's next-level roles). Old ids
    (`year_1`, `year_3_4`, `new_grad`) still read through `contracts.canon_stage`; synthetic personas and labelled
    eval sets keep the 7 stages they were made with (`contracts.PERSONA_STAGES`).
    **Experience range** (2026-12-10): a user can pick "Student / new grad" again, and on Matches can span stages
    (new grad → 0-2 years, new grad → 2-5 years ...). A range is never read from a resume; it sets the level band to
    exactly the levels of its stages (`CFG["range_levels"]`), makes every level inside it full level fit, gates years
    on its top stage (`CFG["range_years"]`; a range ending at new grad gets slack 0.5), and shares the list among its
    levels by weighted round robin (`CFG["range_level_w"]`, even by default). No range: behaviour as before.
  - **company type** (`ingest_jobs/company` → `job_company`): employer type from the company name and the JD's own
    self-description (early startup, scale-up, Big Tech, AI lab, large company, consulting / IT services, public
    sector / nonprofit, small business, recruiter). Users can show only some types and hide recruiters; 70% of jobs
    are unknown and drop out when a type is picked.
  - **level:** students from study and work evidence (more than 2 years of study left: intern; otherwise entry with
    about a year of real work); working users from their latest job title (the title part of the header, not the
    company: "Principal Financial Group"), capped by years: a title's level needs the years employers ask for it
    (`TITLE_LEVEL_MIN_YEARS`, the 10th percentile of `exp_min` of in-scope jobs at that level: senior 3, lead 4,
    manager 2, director+ 3), else the highest level the years meet; "analyst" / "associate" after 5+ years take the
    stage default. Every stage gets the band (−1, +1); `STRICT_STAGES` / `CFG["strict_stages"]` are empty.
  - **Stage and years are one fact** (`Onboarder.rebuild`): a stage picked in the profile panel, or the stage the
    stated years fall in, is built into the profile, so level, band and years gate follow it; a picked stage moves
    the resume's years into its range.
  - **exp_years:** internships and student roles count partially; a job held while studying for a degree counts
    half; work before a degree counts in full.
  - **Country:** any ISO 3166 country is read (`daily_match/iso_countries.py`, copied from the location gazetteer).
    A value still not recognised is kept, never dropped: the matcher finds no jobs in it and shows only worldwide
    ones, and the chat says so (an unread "RS" once switched the location filter off).
  - **Resume roles** (`onboarding.clean_roles`): the resume's target line and Claude's roles become at most 5 short
    titles, role-graph names first; objective sentences, run-ons and bare nouns are dropped.
  - **skills:** weighted by recency and evidence (projects and experience over a skills list), giving the top
    `n_core_skills = 8`.
  - **target_text / query_text:** used for BM25 and the embedding query.
- **Model:** `ANTHROPIC_MODEL` from `.env` (`claude-haiku-5-5` since 2026-12-09; was `claude-sonnet-5-5`). `.env` is
  gitignored. With no key, onboarding falls back to rules only.
- **Chat edit tools** (`claude_llm.edit_turn`, `Onboarder._edit_turn` / `apply_edits`): every typed chat message is
  one Claude call with 10 tools (set_roles, set_level, set_experience, set_work_mode, set_pay_display,
  set_location, set_posting_window, set_job_types, set_preferences, set_languages) and the current settings as
  text. The server applies the calls through `Onboarder.apply_filters` (the same code as `POST /filters`) and
  writes the reply from what actually changed; nothing goes back to the model. A question the edit settled is not
  asked again. No tool call: a typed question gets Claude's short answer, anything else goes to the slot parser.

### 6.3 Chat slots (`web/onboarding.py`)

```mermaid
stateDiagram-v2
    [*] --> target: resume parsed
    target --> relocate: roles / keywords
    relocate --> level: only if onsite or hybrid picked
    target --> level: remote only
    level --> languages
    languages --> avoid
    avoid --> extra
    extra --> ready
    ready --> [*]: Show matches

    note right of relocate
        Stay near CITY | Only in COUNTRY |
        COUNTRY and abroad | Abroad only
    end note
    note right of level
        stage-aware: strict stages are asked
        "just my level" or "include stretch roles"
    end note
```

| Slot | Fills | Notes |
|---|---|---|
| target | target roles, keywords | suggested chips from the profile; overrides `target_text` |
| relocate | `countries_ok`, `cities`, `open_to_relocate`, `abroad_only` | asked only for onsite/hybrid; remote needs no visa |
| level | `level_shift` (−1/0/+1) or `stretch` | stretch = one level up, years slack of 2 |
| languages | ISO-639-1 list | gates JDs requiring a language the user lacks |
| avoid | `never_companies`, avoid keywords | Claude splits companies from keywords |
| extra | anything else | merged through the same extractor |

Every answer is echoed back ("Got it: …"). Nothing is inferred silently.

---

## 7. Matching

`ml/slices/daily_match`. The same code serves the nightly batch (`run.py`, groups of users) and the web app
(`web/engine.py`, one user at a time).

### 7.1 Load (`Matcher.__init__`, about 50 s with warm caches)

```mermaid
flowchart LR
    CORP[("corpus<br/>(no description text)")] --> BJF["jobs.build_job_features"]
    T[("job_location, job_level,<br/>job_structure, job_skills,<br/>job_archetypes")] --> BJF
    BJF --> JF["per-row arrays:<br/>level+conf, mode, countries, age,<br/>pay USD, unpaid, verified,<br/>program_kind, must/nice skills,<br/>langs, title keys, company key"]
    CORP --> IX["BM25 index<br/>(rebuilt when row count changes)"]
    RC[("features/_cache/*<br/>per-uid / per-title row caches")] <--> BJF
    NPY[("job_emb.npy + index")] --> ANN["Ann: corpus row -> embedding row<br/>matrix on GPU"]
    JF & IX & ANN --> M["Matcher"]
    M --> CARDS["web/cards.py<br/>job_cards cache (snippet, urls)"]
```

**Incremental row caches** (`ml/core/rowcache.py`). Every per-job or per-title derivation is stored once on disk
and recomputed only for keys never seen before. Each cache carries a fingerprint (`code_version`) of the function's
source and the module constants it reads: regex patterns, keyword lists, name maps. Sets and dicts are sorted, so
the fingerprint is the same in every process. Editing one function recomputes only that cache. New corpus rows add
only their own keys. Keys that leave the corpus are dropped on write. Whole config dicts (`CFG`) are not part of the
fingerprint: a step passes the settings it uses as `extra`.

| Cache (`features/_cache/`) | Key | Holds | Cold cost |
|---|---|---|---|
| `desc_flags` | uid | unpaid / trial flags, description length, gig flag, "Job type:" line (the only pass over the 7 GB description column) | ~150 s |
| `title_city` | title | role-conflict words, countries a title names | ~60–80 s |
| `title_tokens` | title | title tokens for title fit and title idf | ~30 s |
| `level_rx` | title | level and confidence from the title | ~15 s |
| `title_key` | title, company | dedup key | ~10 s |
| `loc_fallback` | location text, country, remote flag, workplace | regex location fallback | ~4 s |

Warm, those six steps take ~35 s in total instead of ~300 s. What remains on every start is polars joins over 2.2M
rows, numpy arrays, the memory-mapped BM25 index and the embedding matrix on the GPU. The BM25 index is still rebuilt
in full when the corpus row count changes, so an append costs one full tokenisation (§13).

`build_job_features` also derives:
- **age_days:** from `posted`.
- **pay_lo/hi_usd:** annual USD, via `pay.py`. An unpaid job gets pay 0.
- **verified:** the company has a posting from an employer ATS, employer site, career page, public portal,
  intergovernmental or impact board, or the apply URL is on a known ATS host.
- **unpaid:** Unstop `paid: "unpaid"`, or the JD says "unpaid internship", "no stipend", "stipend: nil" and similar.
  "Unpaid leave" doesn't count.
- **Level bumps:** see §4.2.

### 7.2 Per-request pipeline

```mermaid
flowchart TB
    Q["User query<br/>target_text x2 + query_text"] --> B["BM25 top 1000<br/>(title x3 + must-haves + 300 desc tokens)"]
    Q --> A["ANN top 1000<br/>e5 'query:' embedding, GPU cosine"]
    B & A --> RRF["RRF fuse (k=60)<br/>+ local lists per (country, remote_only)"]
    RRF --> POOL["Group pool"]
    POOL --> RES["Per-user rescoring: weighted RRF of<br/>group rank 0.5, own BM25 1.0, own cosine 1.0"]
    RES --> GATE{"Hard gates<br/>(user_filter)"}
    GATE -->|pass| FEAT["fit_features (all in 0..1)"]
    GATE -->|too few left| TOP["personal top-up from full BM25 vector"] --> GATE
    FEAT --> SC["Linear score<br/>sum w_k * feature_k"]
    SC --> DED["Dedup titles, max 1 per company,<br/>max 2 visa-abroad"]
    DED --> EXP["Explore slot (#10):<br/>2nd/3rd archetype or adjacent level"]
    EXP --> RSN["Reasons (C14)"]
    RSN --> OUT["10 picks + 20 more"]
    GATE -.programs_only run.-> PROG["Programs list (top 5)"]
```

### 7.3 Hard gates (`Matcher.user_filter`)

Each row below removes a job before scoring. They are applied as numpy masks over the pool.

| Gate | Rule |
|---|---|
| base_ok | not expired (`max_age_days = 365`; unknown dates pass), has a title, and not (unverified **and** fee/deposit scam cue) |
| serving scope | web: technical jobs only (`tech_only`) and dated jobs only (`dated_only`) |
| recency | the user's window, `max_age_days` (web default 14 days; 1 week, 2 weeks, 1 month, 3 months or any time) |
| restricted | hidden when `show_restricted = False` (production) |
| programs | removed from the main list (`programs_separate`); the programs run keeps only them |
| work mode | the modes the user picked (onsite / hybrid / remote) |
| location | onsite/hybrid only in `countries_ok` (and named metros, via `city_fit`); remote must be open to the user's country (global, or a region including it). Remote jobs naming no country or region are shown to US users only (`remote_unspec = "us_only"`; they are mostly US-only in the JD text); `abroad_only` drops home-country onsite/hybrid; visa-abroad only if `open_to_relocate` |
| title country | a title naming only countries the user doesn't accept is dropped |
| level band | jobs with `level_conf ≥ 0.6`: `level_lo ≤ job − user ≤ level_hi`. Strict stages: (−1, 0). Experienced users at level 2 and above: (−1, 0) too (`tight_from_level`). Levels 0–1 outside the strict stages: (−1, +1). Stretch adds +1 for everyone. **A level the user chose** (chat or filter panel) **is a floor**: `level_lo = 0`. **Internship ticked** (users at level ≤ 2): intern-level jobs (level 0) pass whatever the floor (`wants_interns`), in the group pool and the user filter |
| role scope | picked roles that name role-graph nodes: jobs outside the graph scope are not removed but drop below every in-scope job (§7.7) |
| experience | `exp_min > exp_years + slack` is dropped. Slack is 0.5 for strict stages, 1 for users at level 2 and above, 2 otherwise, and 2 with stretch |
| language | a JD requiring a language the user doesn't list |
| pay floor | per mode: `pay_hi_usd < floor` is dropped. Unknown pay passes; **unpaid counts as 0** |
| unpaid trial | `hide_unpaid_trial` drops trial-month and unpaid postings |
| never companies | user's avoid list (normalised company keys) |
| blocklist | `config/blocklist.json`: companies never shown to anyone (mass posters with no verifiable employer, e.g. actcareers). Matched on the normalised company key, applied in the group pool and the user filter, reloaded when the file changes |
| no relocation (remote from abroad) | with Remote picked and an abroad option chosen, the user can tick "no relocation abroad": remote jobs based in any country are open (worked from home, so visa, passport and relocation don't apply), while onsite / hybrid stay in the home country with no visa jobs (`remote_abroad`, part of `loc_key`) |
| already shown | impressions from the last 30 days (nightly run) |

### 7.4 Scoring (`fit_features` + `CFG["weights"]`)

`score = Σ w_k · f_k`. Every feature is in [0, 1] apart from the penalty flags. The weights are priors, checked on
the golden set but not grid-searched.

| Feature | Weight | Meaning |
|---|---|---|
| retrieval | 1.0 | normalised RRF of the user's lists |
| coverage | 0.6 | share of the user's 8 core skills the job asks for |
| must | 0.4 | share of the job's must-have skills the user has (neutral 0.6 when fewer than 2 named) |
| title | 0.5 (×2 for picked roles) | job title read as a role against target roles (handles "front end" = frontend, bracket tools count half). With picked roles that the graph knows, this is the graph relevance instead (§7.7) |
| level | 0.5 | `level_fit` by gap {0: 1, −1: .8, +1: .7, −2: .4, +2: .3}, blended to 0.6 by (1 − level_conf) |
| exp | 0.5 | 1 when the user has the years asked, falling linearly to 0 at the gate |
| lang | 0.5 | 0 if a required language is missing (soft mode) |
| city | 0.5 | in-country onsite/hybrid outside the named metros: 0.4 (unknown city 0.8) |
| arch | 0.3 | cosine of user and job archetype mixes |
| fresh | 0.3 | `exp(−age / 60 days)`; unknown date 0.5 |
| location | 0.2 | in-country / remote 1.0, remote unspecified 0.6, visa 0.25 |
| conflict | −0.7 | role conflict (e.g. SDR or sysadmin roles pulled in by a shared tool) |
| unverified | −0.15 | employer has no verified careers source (§7.1) |
| red_flag | −0.3 | scam cues on a verified employer's posting (unverified + fee is a hard drop) |

`filler` (skill-soup score) is in the score with weight 0: the round-6 blind test found no gain from a penalty.
must, unverified and red_flag only reached the main score from round 6: before that they were missing from
`ranker.LINEAR_KEYS` and only affected the explore slot.

There is also a LightGBM lambdarank (`ranker.py`, `train.py`), trained on `pair_labels`: Qwen3-4B grades of
(user, job) pairs, labelled offline on the GPU. The model is in `cache/ranker/lgbm_DAY.txt`. Serving uses
`CFG["ranker"] = "linear"` until the LightGBM ranker beats the linear one on held-out users.

### 7.5 Exploration, diversity, reasons
- **Explore slot.** Slot 10 is filled from the user's 2nd/3rd archetype or the adjacent level. It's a seeded random
  pick among the top 5 candidates of that source, after the user's gates. The card is labelled "Something a bit
  different". With picked roles that have a graph scope, the explore pick must come from inside that scope.
- **Diversity.** At most 1 job per company. Same-company duplicate titles collapse to the best one. At most 2
  visa-abroad jobs.
- **Reasons** (`reasons.py`) come from the features: "Matches 6 of your 8 core skills (…)", "has 2 of 5
  must-haves, missing A, B", the level and stage line, location, freshness, and the explore source.

### 7.6 Picked roles (title fit, role fetch, tiering)

Roles shown as chips count as the user's roles (`roles_explicit`). They are picked in the role bar, said in chat,
or guessed from the resume and left in place. They change matching in five ways, all applied the same for every
field:

1. **Role phrases.** `profiles.role_phrases` turns each role into token lists for precise title fit. Claude adds up
   to 8 titles employers post for each role (`claude_llm.expand_roles`, one call per role list, cached).
2. **Learned field fit** (`role_field`). Seed titles give a skill profile per role. A job whose skills lift that
   profile gets field credit, capped at `role_field_cap` and limited to the same kind of work (engineering vs
   business, `_kind_ok`). A title naming another occupation gets none (`role_conflict`, unless the title shares the
   role's words).
3. **Role fetch** (`role_candidates`). Up to 300 jobs with title or field fit ≥ 0.5 are added to the pool, so the
   picked role's jobs are ranked even when the resume text doesn't retrieve them. With a graph scope, every
   in-scope job is fetched.
4. **Title weight ×2** (`title_explicit_mult`).
5. **Tiering** (`ranker.pool_features`). Jobs whose title fit is below 0.3 lose 2.0. That makes them rank below the
   role's jobs. Without a graph scope this applies only when ≥ 10 pool jobs fit the role. With a graph scope it
   always applies (§7.7).

The page shows how many filtered jobs fit the roles (`role_hits`) and a banner when fewer than 5 do.

**Role lists are stored with `;` between roles.** A role name may contain " / " ("Product / Founding Engineer").
Free chat text still splits on " / " (`onboarding.split_roles`). Removing every chip means no roles: matching on
the whole resume, not the resume's guessed roles (`roles_cleared`).

### 7.7 Role graph

```mermaid
flowchart LR
    D[("data/role_graph/drafts/<br/>ai, software, business, operations .json")] --> B["code/role_graph.py<br/>merge, validate, tag titles"]
    B --> G[("graph.json<br/>247 nodes, 747 edges")]
    B --> JN[("job_nodes.parquet<br/>uid -> node ids")]
    G & JN --> RG["RoleGraph<br/>(daily_match/role_graph.py)"]
    R["picked roles"] --> SEED["seeds: nodes the role names"]
    SEED --> RG --> SC["scope: node -> weight"]
    SC --> DV["per-job relevance<br/>(doc_vector)"]
    DV --> TF["title fit, role fetch,<br/>tiering, explore"]
    RES["resume: parsed titles + skills"] --> RG --> RD["reads as, readiness,<br/>role suggestions"]
```

**Graph.** Hand-built by three drafting agents to the spec in `data/role_graph/SPEC.md`, then revised.
- **Nodes** are fields (AI Safety, Deep Learning, Backend Engineering) or roles (AI Engineer, Growth Product
  Manager). Each node has a name, parents (several allowed), title phrases, veto phrases (`not_titles`) and 5–8
  core skills.
- **Edges.** A parent edge weighs 1.0 unless the child sets `parent_w` (e.g. AI PM → AI/ML at 0.4). A related
  edge weighs its closeness `w`: 0.9 nearly the same work, 0.3 loosely adjacent.
- **Design choices.** Research is its own branch (`ml_research`): AI Engineer has no link to Research Engineer, and
  ML Engineer's link is 0.3. AI Security sits under Security, with a 0.3 link to AI Safety.

**Tagging jobs.** Regex on the title only:
- A title gets every node whose phrase it contains as whole words, case-insensitive, unless a veto phrase also
  matches. A job can carry several nodes ("ML Engineer, Computer Vision" → ML Engineer and Computer Vision).
- `code/role_graph.py` tags each distinct title once, writes `job_nodes.parquet` and reports coverage: biz 89%,
  it 83%, tech_sw 68%, 81.5% overall.
- Untagged titles are generic ("Senior Engineer", "Member of Technical Staff") or outside the graph (sales,
  recruiting). They are never in a graph scope.

**Scope: weighted importance.** Spreading activation from the seed nodes (`RoleGraph.importance`):
- The seeds start at weight 1, split evenly over several roles.
- Each hop, a node passes on half its weight (`graph_decay` 0.5), for 3 hops (`graph_hops`).
- The weight is split over its neighbours in proportion to `edge weight / neighbour's degree`. A specific
  neighbour with few links gets more than a hub: a node linked to a (1 link) and b (5 links) sends 5/6 to a and 1/6
  to b.
- `scope` keeps nodes in order of weight until they hold 95% of the total (`graph_mass`). It then cuts the tail:
  a non-seed node weaker than 25% of the strongest neighbour is dropped (`graph_min_rel`).
- Example, AI Engineer → AI Engineer 1.0, AI Agent Engineer .15, LLM/GenAI .11, ML Engineer .10, FDE .09,
  AI Product Engineer .08. Backend and Full-Stack (≈ .01) fall outside.

**How the scope enters matching** (`Matcher.graph_scope`, cached per role text):
- **Per-job relevance** `doc_vector`: 0 outside the scope, else 0.5 + 0.5 × the best node weight among the job's
  nodes. Seed-node jobs score 1.0, the nearest neighbours ~0.55–0.6, the edge of the scope ~0.5.
- **Title fit** (`title_fit`, roles picked): inside the scope it **is** that relevance, so seed jobs rank above
  neighbours. Outside the scope it is capped below the tier line (0.29) whatever the title's words or the JD say.
- **Tiering** applies whenever a graph scope exists, however few jobs are in it. Out-of-scope jobs fill the list
  only after the in-scope ones run out.
- **Role fetch** adds every in-scope job to the pool.
- **Explore** stays inside the scope.
- A role naming no node (free text the graph doesn't know) falls back to §7.6 unchanged.
- The graph reloads when `graph.json` or `job_nodes.parquet` changes on disk (mtime check), with no restart.

**Resume side** (`RoleGraph.resume_nodes`, `readiness_skills`; `Onboarder.graph_view`):
- **Reads as.** Nodes from the job titles held, most recent first (weights 2, 1.4, 1, …), plus each node's share of
  its core skills that the resume lists (at least 2 hits). Normalised to sum 1, top 3 shown: "Your resume reads as
  …".
- **Readiness.** Importance-weighted share of the scope nodes' core skills found among the resume's skills. Below
  25% the page says the roles are a stretch.
- **Suggestions.** The role chips offered are the nodes the resume reads as plus the scope's nearest roles. The
  add-a-role box autocompletes from all graph roles.
- **Known limit.** Skill names match by exact lowercase string ("a/b testing" vs "A/B experiments" misses).
  Mapping both sides to skill ids is pending (§13).

**Tests.** `eval/role_graph_test.py` runs 9 resume × role cases offline: scope, reads-as, readiness and the top 10
in-scope jobs.

### 7.8 Performance
- **Web:** one match takes ~0.5–1.5 s, run twice per request (main list plus the programs-only list).
- **Nightly:** users are grouped by (archetype, country, …). The batch shares one retrieval per group, so it scales
  to 1M synthetic users (load test in `evaluate/`).

---

## 8. Web application

```mermaid
flowchart LR
    subgraph Browser
        H["index.html<br/>(web/ui/dist)"] --- JS["React app<br/>src/App.tsx router<br/>src/screens/*"]
    end
    subgraph Server["web/server.py (FastAPI, port 8000)"]
        API["/api/status, /api/meta<br/>/api/session<br/>/api/session/ID/setup | resume | chat | stretch | match"]
        ONB["onboarding.py<br/>Sessions (in memory)"]
        ENG["engine.py<br/>Matcher held in memory,<br/>loaded in a background thread"]
        LLM["llm.py -> claude_llm.py<br/>(local Qwen fallback path kept)"]
        CARDS["cards.py<br/>job_cards cache"]
    end
    JS <-->|JSON| API
    API --> ONB --> LLM
    API --> ENG --> CARDS
    LLM <-->|HTTPS| ANT["Anthropic API"]
```

**Endpoints**

| Endpoint | Does |
|---|---|
| `GET /api/status` | matcher loading state, load time, job count, assistant name |
| `GET /api/meta` | countries (with currency), currencies, languages, stage labels |
| `POST /api/session` | new session id |
| `POST /api/session/{id}/setup` | work modes, min pay per mode, currency (default INR), period, country (default IN), city |
| `POST /api/session/{id}/resume` | file or text → profile summary + first chat message |
| `POST /api/session/{id}/chat` | one answer (chip value or text) → reply + next question |
| `POST /api/session/{id}/profile` | one fact fixed in the profile panel (`field`: target, level, exp_years, stage, languages, skills_removed, avoid, reloc_countries) → rebuilt profile; 422 on a value it can't use (tested: `web/tests/test_corrections.py`) |
| `POST /api/session/{id}/stretch` | toggle stretch roles (strict stages only) |
| `POST /api/session/{id}/recency` | posted-within window in days (0 = any time) and whether undated jobs show |
| `POST /api/session/{id}/jobtypes` | job types to show (full-time, internship, contract, part-time, temporary, volunteer) |
| `POST /api/session/{id}/roles` | picked roles (`;`-safe list, max 10) and "title must match" |
| `POST /api/session/{id}/filters` | every setting at once, all fields optional: level (a floor), stretch, modes with min pay, currency, period, country, city, relocation and extra countries, posting window, undated, job types, roles, title-must-match, languages, more-of / less-of keywords, hidden companies. Validates, then rebuilds the profile once |
| `POST /api/session/{id}/match` | picks, more, programs, filters applied; jobs marked "not for me" are taken out and the picks refilled (one per company, wildcard kept last) |
| `POST /api/session/{id}/feedback` | save, unsave, not_for_me (reason: company, role, level, location, pay, other; company also adds it to never-show), apply_click, applied, not_yet, changed_mind, heard (no reply, interview, offer, rejected). Session only |
| `GET /api/session/{id}/tracker` | saved and applied jobs with status (session only, until accounts exist) |

**Front end ("Daily Match with Kit").** A React app in `web/ui` (Vite, React 19, TypeScript, `motion` for
animation, `react-router` hash routes), built from `docs/design/BUILD-SPEC.md`. `pnpm build` writes `web/ui/dist`,
which `server.py` serves at `/`. See `web/ui/README.md`.

| File | Does |
|---|---|
| `src/index.css` | design tokens, light and dark (`data-theme` on `<html>`), calm mode (`data-calm`), all components |
| `src/api.ts` | typed API client, session id (sessionStorage) |
| `src/store.tsx` | app state shared by the screens (persisted per tab), toasts, bottom sheet, and Kit's `say()` channel |
| `src/components/Kit.tsx` | Kit the fox, built from face parts (eyes, brows, mouth, extras) |
| `src/components/LiveKit.tsx` | the Kit in each page's header; reacts to what the user types, hovers and saves |
| `src/kitBrain.ts` | what Kit says, worked out by rules from the user's own profile, setup, cards and tracker |
| `src/format.js` | display cleanup: company slugs, country names, mode labels, job types, INR lakh/crore pay, ages, close dates (tested: `pnpm test`) |
| `src/screens/` | welcome, setup, resume, chat (with the editable profile panel), matches, job detail, applications, profile, privacy |
| `src/version.ts` | build id check: open tabs reload into a newer build on their next page change |

- **Versions:** every build gets an id (`package.json` version + git commit + build time), baked into the bundle and
  written to `dist/version.json`. Hashed assets are cached for a year; `index.html` and `version.json` are revalidated,
  and the old build's files are deleted on each build, so no previous version is served.
- **Never shown:** an overall score, "Internal source" rows, "live"/"verified", or "never stored". The privacy page
  says the resume goes to Claude and the parse is cached.
- **Not in the new UI yet:** the old role bar and "All filters" panel. Their endpoints (`/stretch`, `/recency`,
  `/jobtypes`, `/roles`, `/filters`) are kept on the server.

**Matches page.** A greeting, a progress strip of opened picks, mode and pace switches, the pick cards (Kit peeks
over the hovered one with its take on that job), and an end card. "Not for me" refills the picks.

**Cards.** Each card shows the rank, title, cleaned company and location, work mode, age, the level (only when its
confidence is ≥ 0.6), pay converted to the user's currency and period (posted range in a tooltip) or "Pay not
listed", job type, "Closes {date}" when a close date is stated (ISO, within 120 days of the snapshot; further-out
dates are board defaults), visa tags only where known, and up to 4 reasons. The whole card opens the detail view,
which has all reasons, the skills you have and miss, the posting text, a pre-apply checklist, Apply (new tab,
`noopener`, http(s) links only), Save and "Not for me". The 10th pick is the Wildcard.

**Restricted rows** are shown while the app is internal (testers only). A public deployment must start with
`DM_HIDE_RESTRICTED=1`. Cards never carry an "Internal source" tag either way.

**Run:** `uv run python -m web.server --port 8000`.
- **Normal start:** ~50–60 s (row caches warm, BM25 index memory-mapped).
- **After a corpus append:** the BM25 index and the cards cache are rebuilt in full, which takes several minutes.
  Only the new rows go through the row caches.
- Build first: `cd web/ui && pnpm install && pnpm build`. Without `web/ui/dist` the server answers `/` with a
  "front end is not built" page.
- **Defaults:** country India, currency INR (no browser-locale override), posted within 2 weeks.

---

## 9. Data contracts

All tables are `features/<table>_<day>.parquet` (`features/dev/` for the dev sample). Schemas are in
`ml/core/contracts.py`; optional columns may be missing in older files.

```mermaid
erDiagram
    CORPUS ||--o| JOB_LOCATION : uid
    CORPUS ||--o| JOB_LEVEL : uid
    CORPUS ||--o| JOB_STRUCTURE : uid
    CORPUS ||--o{ JOB_SKILLS : uid
    CORPUS ||--o| JOB_ARCHETYPES : uid
    CORPUS ||--o| JOB_EMB_INDEX : uid
    SKILLS_DICT ||--o{ JOB_SKILLS : skill_id
    ARCHETYPES ||--o{ JOB_ARCHETYPES : arch_id
    USER_PROFILES ||--o{ CANDIDATES : group_key
    USER_PROFILES ||--o{ MATCHES : user_id
    USER_PROFILES ||--o{ PAIR_LABELS : user_id
    USER_PROFILES ||--o{ IMPRESSIONS : user_id
    USER_PROFILES ||--o{ REPLIES : user_id

    CORPUS { string uid PK string source string source_type string title string company string description bool restricted binary extra }
    JOB_LOCATION { string uid string mode list countries list regions bool sponsors_visa float confidence }
    JOB_LEVEL { string uid int8 level string level_source string domain float confidence }
    JOB_STRUCTURE { string uid float exp_min float exp_max list must_haves list langs_required int8 jd_level_min string program_kind list scam_cues }
    JOB_SKILLS { string uid string skill_id string surface string section int char_pos }
    SKILLS_DICT { string skill_id string name list aliases string source string family }
    JOB_ARCHETYPES { string uid list arch_ids list arch_w float filler }
    ARCHETYPES { uint16 arch_id string domain list top_skills list top_titles float share }
    JOB_EMB_INDEX { int32 row string uid string bucket bool restricted }
    USER_PROFILES { string user_id string stage int8 level list skill_ids list arch_ids string target_text int8 level_lo int8 level_hi bool stretch }
    CANDIDATES { string group_key string uid float bm25 float ann float rrf int rank }
    MATCHES { string user_id string date int8 rank string uid float score string reasons }
    PAIR_LABELS { string user_id string uid int8 grade float p3 string stratum string model }
    IMPRESSIONS { string user_id string uid int8 position datetime shown_at datetime opened_at }
    REPLIES { string user_id string uid string intent string reason string company }
```

---

## 10. Evaluation

```mermaid
flowchart LR
    U["Eval users<br/>real_demo + 8 hypothetical<br/>(2 held out, rotated)"] --> DM["daily_match.run --dev --dry-run"]
    DM --> EV["evaluate.run --what gold<br/>nDCG@10, recall@200,<br/>judged@10 per user"]
    G[("eval/golden/*.json<br/>hand + pooled labels")] --> EV
    EV --> CMP["eval/cmp.py<br/>tune vs held-out table"]
    CMP --> DEC{"tune up AND<br/>held-out not down?"}
    DEC -->|yes| KEEP["keep, log in daily_match/README.md"]
    DEC -->|no| REV["revert"]
    SPOT["Blind LLM grading (spot check)<br/>Claude grades a shuffled mix of<br/>system picks + random pool jobs 0-3"] -.-> DEC
```

- **Rounds:** `bash eval/round.sh <tag> [--set key=json]` runs a dev dry run plus the gold eval. Compare rounds with
  `uv run python eval/cmp.py tag1 tag2`.
- **Rotation:** each round adds three blind-judged held-out applicants, then rotates them into the tune set.
- **Regression floor** (`daily_match/tests`): at least 12 of the real user's 18 golden jobs in the top 200 and at least 3 in
  the top 10. The floor is 12 since the JD-level signals correctly moved four senior-worded jobs out of a student's
  band.
- **Data vs engineering check** (2026-12-08):
  - Claude graded a blind, shuffled mix of jobs for the real user on a 0–3 scale.
  - System top 10: mean 1.70, rising to 2.00 after the Indian sources were added.
  - Random jobs from the eligible pool: mean 0.33.
  - The ranker ranks well. The limit was data, which the new sources improved.
- **Blind ablation** (`eval/web_ablation.py`, round 6): runs all 15 eval applicants through the full-corpus matcher
  in serving scope, for several versions of the matcher. Claude grades every job in any version's top 10, blind,
  with a failure category. Grades are cached in `eval/ablation/grades.json`.
- **Labels for training:** `label_pairs` grades (user, job) pairs with a local Qwen3-4B on the GPU, offline only.

---

## 11. Code layout and slice rules

The ML system is split by **what the product does**, not by layer. Each slice owns its code, outputs, tests and eval.
Slices never import each other: they exchange parquet tables whose schemas live in `ml/core/contracts.py`.

```
code/                        acquisition: fetch_*.py, combine_jobs.py, to_parquet.py, append_corpus.py, discovery
corpus/                      jobs_corpus_DAY.{jsonl.gz,parquet}, counts, delta/   (gitignored)
raw/                         fetcher outputs                                         (gitignored)
features/                    contract tables, job_emb.npy; features/dev/ for the dev sample
cache/                       models, archetype model, ranker, web cards, backups
ml/
  core/                      contracts (schemas + paths + env overrides), dev sample builder, skill matcher
  slices/
    ingest_jobs/{skills,structure,location,level}
    embed_jobs/              technical selection + GPU embeddings
    archetypes/              skill families + role archetypes
    onboard_user/            resume -> profile (parse, profile, skills, prefs, user_mix)
    daily_match/             jobs features, BM25 index, ANN, Matcher, ranker, reasons, pay, config
    label_pairs/             offline LLM grades for ranker training
    reply/                   reply understanding (rules)
    evaluate/                gold metrics, ablations, load test, persona simulation
web/                         FastAPI app, onboarding, Claude client, engine, cards; web/ui: React front end
eval/                        users/, golden/, round.sh, cmp.py, pooled-judgement scripts
```

**Rules**
- A slice may read any contract table and the corpus. It writes only its own tables, only through
  `contracts.write()`.
- Each slice has `run.py` (`uv run python -m ml.slices.<path>.run [--dev]`), `tests/` and a `README.md` with its
  eval numbers.
- Develop on the dev sample. Full runs happen one at a time, and since 2026-12-08 only on technical jobs (§5).
- Missing upstream tables degrade gracefully: BM25-only without embeddings, and grouping by query words without
  archetypes.
- A tuning change is kept only if it is general: no per-user rules, and no user ids, company names or golden uids in
  matching code.

---

## 12. Constraints and policies

| Area | Policy |
|---|---|
| Data freshness | live data only; postings older than 365 days are ineligible; freshness decays with a 60-day time constant |
| Restricted data | JobSpy boards and YC are `restricted=True`, internal testing only; shown on the internal web app; `DM_HIDE_RESTRICTED=1` before anything goes public |
| Scraping | robots.txt respected, low concurrency, back off on 429, stop on 403; no proxies, no evasion, no embedded API keys |
| LLMs | Claude only for resume parsing, chat answers and role aliases (one call per resume / answer / role list, cached in SQLite); never per job or per match; rule fallback on any failure. Offline eval grading also uses Claude |
| Caching | derived per-job features are cached by key with code fingerprints (§7.1); match results are never cached |
| Compute | embeddings and model inference on GPU only; re-runs on the processing scope only (`job_emb_index`, §header) |
| Secrets | `.env` (ANTHROPIC_API_KEY, ANTHROPIC_MODEL) is gitignored and never logged |
| Privacy | user details never sent to services other than the parsing call; sessions in memory only |

---

## 13. Known gaps

- **BM25 is rebuilt in full on any append.** Rows are tokenised again even when unchanged. Next step: tokenise only
  new rows and recompute the weights. idf depends on every document, but recomputing weights from stored counts
  takes seconds.
- **Row caches assume a uid's description never changes.** A job edited in place under the same uid keeps its old
  flags until its cache file is deleted.
- **Graph tagging is title-only regex.** About 18% of in-scope jobs have no node, and generic phrases mis-tag:
  "Creative Content & AI Intern" → AI Engineer, "International Seller Growth" → Growth. Planned: a description
  fallback (nearest node centroid of the job embeddings plus a core-skill check, marked lower confidence) and more
  vetoes.
- **Readiness matches skills by exact string.** It should compare skill ids.
- **Few matches are not always flagged.** The banner shows only below 5 in-role jobs. Jobs hidden by the user's own
  filters (work mode, window) are not counted or offered.
- **Coverage of small Indian startup internships.** A blind comparison on 2026-12-08 found 6 of a competitor's 8
  picks absent from our corpus. Ranking won that comparison (mean 2.58 vs 2.00 out of 3), but source coverage is the
  bigger gap.

- **Cross-board duplicates with different requirements.** The Mercedes Glassdoor copy states no years, while the
  Indeed copy asks for 3–6. Dedup keeps one copy without merging the stricter requirements.
- **Must-have counts** like "13 of 19" are noisy when requirements sections list many generic skills.
- **Speech or vision roles** can rank for an LLM-focused user on shared skills; there is no sub-domain penalty yet.
- **Unknown pay passes a salary floor.** That's by design, but the cards could mark it.
- **YC:** the restricted fetch runs at YC's rate limit and is appended through the delta path when it finishes.
- **Zoho Recruit** was fetched partially (185 of 459 boards).
- **Ranker:** LightGBM is trained but not served; it needs more pair labels and a held-out win first.
