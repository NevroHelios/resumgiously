# ingest_jobs/company — employer type -> `job_company`

```
uv run python -m ml.slices.ingest_jobs.company.run --dev   # dev sample (117k rows) -> features/dev/job_company_2026-12-07.parquet, ~12 s
uv run python -m ml.slices.ingest_jobs.company.run         # serving scope (job_emb_index, 455k rows), ~2 min
uv run python -m pytest ml/slices/ingest_jobs/company/tests
```

One row per job: `uid, company_type, company_group, headcount, company_tags`. Regex only, no LLM. Jobs outside the
serving scope have no row; the matcher reads them as `unknown`.

## How it works (`rules.py`)

1. **Name lists** on the company field: frontier AI labs, FAANG, other big tech, IT services, Big 4 / strategy
   consulting, government bodies.
2. **Self-descriptions** in the JD: "X is a seed-stage startup", "we are a consultancy", Series A/B vs C+, named VCs,
   YC, stock tickers, "offices in 30 countries", "our client, a ...", TV-L / civil-service pay scales, "is a non-profit",
   Familienunternehmen. Patterns only count text about the employer: "trusted by Fortune 500 companies", "SME
   customers" and "the foundation for ..." describe customers or nothing, and do not match.
3. **Head count** the JD states (people, employees, Mitarbeiter ...): <=50 early startup, 51-1k mid-size, 10k+ enterprise.
4. **Sources**: impact job boards -> nonprofit, intergovernmental sources -> UN etc. The YC company list from
   `fetch_yc.py` (`raw/boards_yc_*_clean.jsonl.gz`) marks YC companies however their jobs arrived.
5. **One type per job** by the `PRIORITY` order (names, then middlemen, then public sector, then funding stage, then
   size). Then a **company vote**: a posting with no cue takes the type that at least 25% of the company's postings
   carry (company boilerplate repeats).

Tags across types: `clearance` (US security clearance / ITAR / DoD), `remote_first`, `public_benefit` (PBC / B Corp).

## Groups (what users pick on Matches)

| group | fine types | scope jobs (2026-12-10) |
|---|---|---|
| Scale-up | scaleup | 23.6k |
| Big Tech | faang, big_tech | 22.5k |
| Large company | enterprise, gcc | 20.4k |
| Early startup | early_startup | 19.7k |
| Consulting / IT services | big4_strategy, it_services, consultancy | 13.7k |
| Small business | family_sme, bootstrapped, midsize | 12.5k |
| Recruiter / staffing (own switch: hide) | staffing | 12.4k |
| Public sector / nonprofit | government, intergovernmental, nonprofit, academic | 7.1k |
| AI lab | frontier_ai_lab | 2.1k |
| unknown | — | 320.7k (70%) |

## Audit (2026-12-10)

10 random matches per JD cue, read by hand, before and after tightening. After: startup ~9/10, scale-up ~9/10, VC-backed
10/10, listed (tickers) 10/10, staffing ~9/10 once Amazon's "contact your Recruiting Partner" boilerplate was excluded,
MNC ~7/10, clearance 10/10. Before tightening, Fortune 500 / SME / nonprofit / mission-driven / "our client" matched
mostly customer mentions, and "government" matched government-as-client text 6/10 times. That is why government is
now pay scales, civil-service titles and agency names only.

**Limits:** 70% of jobs stay unknown, so "only early startups" shows only jobs whose post or company says so.
Employee counts are stated in only 26k JDs; a real size field needs outside company data.
