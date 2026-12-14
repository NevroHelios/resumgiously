# Job corpus: sources and provenance

Only currently open postings were collected; no historical dumps. Everything lives in one file:

**`corpus/jobs_corpus_2026-12-07.jsonl.gz`**: one job per line, de-duplicated, one schema for every source.

## Totals (2026-12-07)

| | jobs |
|---|---:|
| **Before dedup** (all rows fetched) | **2,595,361** |
| After dedup (unique jobs in the corpus) | 2,217,484 |
| removed as the same posting fetched twice | 104,799 |
| removed as the same job on another source | 273,078 |
| of the unique jobs, `restricted` (scraped job boards, internal only) | 393,011 |
| unique jobs safe to ship (`restricted: false`) | 1,824,473 |

### By source type

| source_type | unique jobs |
|---|---:|
| public_employment_portal | 878,086 |
| employer_ats | 789,202 |
| job_board_scraped | 393,011 |
| job_board_feed | 124,669 |
| employer_site | 21,894 |
| job_board_site | 5,602 |
| impact_job_board | 2,797 |
| intergovernmental | 1,863 |
| org_career_page | 360 |

### By source

| source | source_type | before dedup | after dedup |
|---|---|---:|---:|
| eures | public_employment_portal | 650,670 | 576,435 |
| trudvsem | public_employment_portal | 446,861 | 301,651 |
| indeed | job_board_scraped | 348,989 | 337,046 |
| greenhouse | employer_ats | 181,293 | 176,257 |
| icims | employer_ats | 175,425 | 147,167 |
| himalayas | job_board_feed | 123,653 | 120,835 |
| softgarden | employer_ats | 79,074 | 34,111 |
| gupy | employer_ats | 68,967 | 62,716 |
| ashby | employer_ats | 63,708 | 63,034 |
| glassdoor | job_board_scraped | 47,726 | 46,305 |
| lever | employer_ats | 44,328 | 41,953 |
| oracle_hcm | employer_ats | 41,458 | 24,407 |
| hrmos | employer_ats | 37,417 | 36,320 |
| bamboohr | employer_ats | 31,642 | 30,880 |
| ukg | employer_ats | 27,246 | 24,586 |
| adp | employer_ats | 26,068 | 25,297 |
| personio | employer_ats | 22,115 | 22,016 |
| recruitee | employer_ats | 21,137 | 20,237 |
| workable | employer_ats | 20,634 | 13,802 |
| amazon | employer_site | 20,616 | 17,116 |
| greenhouse_eu | employer_ats | 15,546 | 3,936 |
| rippling | employer_ats | 13,121 | 10,334 |
| smartrecruiters | employer_ats | 13,032 | 12,716 |
| workday | employer_ats | 10,777 | 10,283 |
| jobvite | employer_ats | 8,892 | 8,229 |
| teamtailor | employer_ats | 8,525 | 8,362 |
| naukri | job_board_scraped | 6,309 | 5,091 |
| gem | employer_ats | 5,639 | 5,535 |
| arbeitnow | job_board_feed | 5,551 | 3,273 |
| linkedin | job_board_scraped | 4,769 | 4,569 |
| google | employer_site | 2,771 | 2,733 |
| lever_eu | employer_ats | 2,499 | 2,476 |
| apple | employer_site | 2,464 | 2,045 |
| idealist | job_board_site | 2,043 | 2,010 |
| cutshort | job_board_site | 2,010 | 1,825 |
| breezy | employer_ats | 1,989 | 1,944 |
| probablygood | impact_job_board | 1,836 | 1,813 |
| darwinbox | employer_ats | 1,555 | 1,412 |
| unsystem | intergovernmental | 1,471 | 1,448 |
| paylocity | employer_ats | 1,195 | 1,192 |
| charityjob | job_board_site | 1,081 | 1,060 |
| eawork | impact_job_board | 990 | 973 |
| naturecareers | job_board_site | 733 | 707 |
| careerpage | org_career_page | 505 | 360 |
| un | intergovernmental | 432 | 415 |
| hn_whoishiring | job_board_feed | 178 | 178 |
| jobicy | job_board_feed | 100 | 81 |
| weworkremotely | job_board_feed | 100 | 94 |
| remoteok | job_board_feed | 99 | 98 |
| landingjobs | job_board_feed | 60 | 59 |
| workingnomads | job_board_feed | 37 | 37 |
| remotive | job_board_feed | 14 | 14 |
| govai | impact_job_board | 11 | 11 |

Partial sources (collection stopped by decision at 23:05 IST, or by the site's rate limits): eures, trudvsem, workday, workable, apple, idealist, indeed (some countries), linkedin, naukri.

## How "before" and "after" dedup are counted

- **Before dedup** = every row every fetcher wrote (`raw_total`). This is the headline collection number.
- **After dedup** = rows kept in the corpus. A row is dropped if its `uid` was already seen (the same posting
  fetched twice), or if the same *(company, title, location)* was already kept from a higher-priority source
  (the same job posted on several sites). Priority: employer ATS and employer career sites, then public
  employment portals, then job-board feeds, then sitemap-crawled boards, then org career pages, then scraped
  job boards. So the employer's own copy wins.
- Comparison is Unicode-aware (Japanese, Cyrillic and so on compare correctly) and ignores case and punctuation.
  A row without a title is never merged by key.
- Exact numbers per source: `corpus/jobs_corpus_2026-12-07_counts.json`.

## Record schema

| field | meaning |
|---|---|
| `uid` | stable id: sha1 of `source:board:job id` (diff two snapshots by `uid` to see opened/closed jobs) |
| `source` | where the row came from (table below) |
| `source_type` | `employer_ats`, `employer_site`, `intergovernmental`, `public_employment_portal`, `job_board_feed`, `impact_job_board`, `job_board_site`, `org_career_page`, `job_board_scraped` |
| `company`, `title`, `location`, `country`, `remote` | as given by the source (`country` mostly for EURES, Trudvsem, Amazon, Gupy, Indeed) |
| `posted`, `updated`, `valid_through` | dates as given (ISO strings; `valid_through` = application deadline where the source has one) |
| `url` | the posting page; for employer ATSes this is where you apply |
| `apply_url` | the employer's own application link where it differs (Amazon, Google, new Indeed rows) |
| `description` | full job description as **plain text** (converted from HTML; paragraphs, headings and `- ` bullets kept) |
| `employment_type`, `department`, `salary_min`, `salary_max`, `salary_currency`, `language` | where the source gives them |
| `restricted` | `true` for rows scraped from job boards whose terms forbid scraping. **Internal testing only; do not ship.** |
| `extra` | everything else the source provided (board slug, source job id, team, skills, occupation codes, ...) |

Open vs closed: every source lists only open postings at fetch time. Sitemap crawls also drop pages past their
`validThrough` date or older than 60–120 days. Re-fetching and diffing by `uid` is how to detect closed jobs.

## Sources

### Employer applicant-tracking systems (public job-board APIs)
Companies publish their open jobs through their ATS's public job-board endpoint. We fetch those endpoints
directly. Code: `code/fetch_ats.py` (one adapter per ATS). Company lists: `config/ats_slugs.json` and the
per-run lists in `config/`.

| source | endpoint used | region |
|---|---|---|
| greenhouse / greenhouse_eu | `boards-api.greenhouse.io/v1/boards/{co}/jobs?content=true` | global |
| lever / lever_eu | `api.lever.co` / `api.eu.lever.co` `/v0/postings/{co}?mode=json` | global |
| ashby | `api.ashbyhq.com/posting-api/job-board/{co}` | global |
| smartrecruiters | `api.smartrecruiters.com/v1/companies/{co}/postings` (+ detail) | global (incl. CERN) |
| workable | `apply.workable.com` widget API | global (rate-limits hard, so partial) |
| recruitee, breezy, gem, rippling, personio | each vendor's public job-board JSON/XML | EU / US |
| workday | `{tenant}.wdN.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs` (+ detail) | global enterprises (partial: ~1.6k of 4.9k sites done) |
| oracle_hcm | Oracle Recruiting Cloud `recruitingCEJobRequisitions` | global enterprises |
| icims | career-site search pages + schema.org JobPosting on each job page | US enterprises |
| bamboohr | `{co}.bamboohr.com/careers/list` (+ detail) | US/global SMB |
| paylocity, adp, ukg | US payroll/HR suites' public career pages | US |
| darwinbox | `/ms/candidateapi/job` | India |
| hrmos | job pages' schema.org JobPosting | Japan |
| softgarden | job pages' schema.org JobPosting | Germany |
| teamtailor | job pages' schema.org JobPosting | Nordics/EU |
| jobvite | job pages' schema.org JobPosting | US |
| gupy | `portal.gupy.io/api/job-search/jobs` (public portal API, per company) | Brazil (`code/fetch_bigco.py`) |
| keka | Keka Hire careers page API `{co}.keka.com/careers/api/jobs/default/active` (full JD; robots allows `/careers`) | India (`code/fetch_india_ats.py`) |
| freshteam | `{co}.freshteam.com/jobs` list page + schema.org JobPosting on each job page (robots allows `/jobs`) | India / global SMB (`code/fetch_india_ats.py`) |
| zohorecruit | `{co}.zohorecruit.{in,com}/jobs/Careers` list + job record embedded in each `/jobs/Careers/{id}` page (robots allows `/jobs/*`); max 150 jobs per board; **partial** (~185 of 459 boards, stopped: ~1.7 MB per page) | India / global SMB (`code/fetch_india_ats.py`) |

**How companies were found:** Common Crawl's URL index, read straight from `cluster.idx` plus byte-range
requests (`code/cc_discover.py`; crawls CC-MAIN-2026-39/43/47, output `config/cc_slugs.json`). Also guess-probing
104k candidate names from YC, open-jobs-data, feed company names and top domains (`code/build_candidates.py`,
`code/discover_slugs.py`, hits in `config/discover_hits.jsonl`).

### Large employers' own career sites (`code/fetch_bigco.py`)
| source | how |
|---|---|
| amazon | `amazon.jobs/en/search.json`, per country (and per US state, to stay under its 10k cap) |
| google | `google.com/about/careers/applications/jobs/results` list pages (data embedded in the page) |
| apple | `jobs.apple.com` search and detail pages (embedded hydration data); partial |

### Intergovernmental (`code/fetch_bigco.py`)
| source | how |
|---|---|
| un | UN Secretariat, `careers.un.org/api/public/opening/jo/list/filteredV2/en` |
| unsystem | UN-system aggregator `onehr.un.org/ja/api/JobData/list` (UNDP, UNICEF, WHO, World Bank, IMF...); title, agency, duty station, deadline and link only, **no description** |

### Public employment portals
| source | how | notes |
|---|---|---|
| eures | EU job-mobility portal search API `europa.eu/eures/api/jv-searchengine/public/jv-search/search`, split by NUTS region then ISCO occupation to stay under 10k per query (`code/fetch_eures.py`) | **Partial** (stopped early; ~1.9M available). German rows largely originate from Germany's federal employment agency; filter `country` if needed. Descriptions in the posting's own language. |
| trudvsem | Russia's federal job portal open-data API `opendata.trudvsem.ru/api/v1/vacancies`, per region and per day (`code/fetch_bigco.py`) | Partial (~460k available). Employer contact emails and phones were **not** stored. |

### Job-board feeds and APIs (`code/fetch_feeds.py`)
himalayas, remotive, remoteok, arbeitnow, jobicy, workingnomads, weworkremotely, landingjobs: each board's
public API or RSS feed. hn_whoishiring: Hacker News "Who is hiring" thread via the HN API.
unstop (India internships + fresher/entry-level jobs): public search API
`unstop.com/api/public/opportunity/search-result?opportunity={internships|jobs}&oppstatus=open` (robots.txt:
`Allow: /api/public/*`, `Allow: /internship/`, `Allow: /job/`; terms have no scraping clause). Full JD in the list;
postings that apply on the employer's site are confirmed live via `/api/public/competition/{id}`, which also gives
the apply link. Rows carry `internship`, `work_mode` (remote/onsite/hybrid), INR salary, eligibility tags
(`code/fetch_unstop.py`, file `raw/feeds_unstop_<date>.jsonl.gz`).

### Impact / AI-safety job boards (`code/fetch_feeds.py`)
| source | how |
|---|---|
| eawork | 80,000 Hours job board backend `backend.eawork.org/api/jobs/` |
| probablygood | Probably Good's public Airtable, downloaded as CSV (`raw/probablygood_2026-12-07.csv`) |
| govai | GovAI open positions page |

### Job sites crawled via their job sitemaps (`code/fetch_sitemaps.py`)
cutshort (India tech), naturecareers (research), charityjob (UK nonprofit), idealist (nonprofit; partial).
Obeys robots.txt and reads each page's schema.org JobPosting. Postings past `validThrough` or older than the
site's age limit are dropped.

### Organisation career pages (`code/fetch_careerpages.py`)
careerpage: own-website careers pages of impact orgs (Apart Research, GovAI, FAR AI, METR, Epoch, SecureBio...)
plus orgs found in the 80,000 Hours / Probably Good listings that don't use an ATS.

### Scraped job boards: restricted (`code/fetch_boards_jobspy.py`, run with `--i-accept-tos-risk`)
indeed (India + 24 countries), glassdoor (India), linkedin (stopped: blocked), naukri (stopped: CAPTCHA),
collected with the open-source JobSpy library. Their terms of service forbid scraping, so every row is marked
`restricted: true`. **Use for internal volume/testing only; exclude before anything ships.** No proxies or
block evasion were used. Collection stopped wherever a site blocked us.

### Y Combinator startup jobs: restricted (`code/fetch_yc.py`)
yc: Work at a Startup listings on ycombinator.com/companies/<slug>/jobs, for the companies the public yc-oss list
marks as hiring. YC's terms of use forbid scraping. Collected at the user's request (2026-12-08) for internal testing
only: every row is `restricted: true` and hidden when show_restricted is off, like the JobSpy boards. robots.txt
allows these paths; slow, no proxies, stops when blocked. **Exclude before anything ships.**

## Not used, and why
- hh.ru (Russia): API requires a registered app with a contact email.
- Microsoft, Netflix and other Eightfold tenants: endpoint requires login.
- Meta: no usable public endpoint.
- Foundit, Hiring Cafe: refuse scripts (403).
- ReliefWeb: needs an approved app name.
- Germany's federal job API (Bundesagentur): not used directly, by decision.
- YC job board for anything that ships: terms forbid scraping (internal restricted copy only, above).
- Kaggle and other historical dumps: excluded, live data only.
- AICTE National Internship Portal (internship.aicte-india.org): listings are loaded from `/api/`, which its
  robots.txt disallows (`Disallow: /api/`); the server-rendered pages carry no listing data. Not fetched.
- National Career Service (ncs.gov.in): no robots.txt (the path redirects to the app), terms page is rendered
  only by JavaScript, and job search goes through an undocumented app API. Not fetched; needs a manual terms check.
- Internshala, Apna, Wellfound, Freshersworld, Instahyre: not scraped, by decision.

## Folder layout
```
corpus/   jobs_corpus_2026-12-07.jsonl.gz       the corpus (one file)
          jobs_corpus_2026-12-07.parquet        the same, columnar, for fast queries (code/to_parquet.py)
          jobs_corpus_2026-12-07_counts.json    raw / unique / dropped per source
          ai_safety_jobs_2026-12-07.parquet     AI-safety slice (code/ai_safety_slice.py)
eval/     golden/demo_top10_2026-12-07.{json,md}  first golden-set user (code/golden_top10.py)
users/    synthetic_load_users_1000000.parquet  1M synthetic load profiles + report (code/gen_synthetic_users.py)
          provisional_archetypes.parquet        temporary archetypes until C6 exists
raw/      every fetcher's raw output (gzipped JSONL, original HTML descriptions); the user's original
          95,961-job snapshot raw/jobs_2026-12-07.jsonl; the Probably Good CSV
code/     all fetchers + combine_jobs.py (run from the project root)
config/   company/board lists per ATS, Common Crawl discovery output, discovery candidates and hits
state/    resume points for long runs (JobSpy, EURES, discovery)
logs/     run logs
cache/    Common Crawl cluster.idx files (re-downloadable)
```

## Reproduce
```
pip install httpx python-jobspy
python code/fetch_ats.py config/ats_slugs.json            # -> raw/ats_jobs_<date>.jsonl
python code/fetch_feeds.py                                 # -> raw/feeds_<src>_<date>.jsonl
python code/fetch_sitemaps.py                              # -> raw/sitemap_<site>_<date>.jsonl
python code/fetch_careerpages.py                           # -> raw/careerpages_<date>.jsonl
python code/fetch_bigco.py                                 # amazon google apple gupy un unsystem trudvsem
python code/fetch_eures.py                                 # EU portal (EURES_CONC sets parallelism)
python code/combine_jobs.py <date>                         # -> corpus/jobs_corpus_<date>.jsonl.gz
```
`CONC=<n>` sets the number of parallel requests for the fetchers. All of them back off on HTTP 429 and honour Retry-After.
