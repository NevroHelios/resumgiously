# Role graph: draft spec

A hand-built graph of **fields** and **roles** for a job-matching app. Users pick a node such as "AI Safety", and the
app searches that node and then its neighbours, in order of distance. Jobs are tagged to nodes by their **title**.

Four drafters each own one domain and write `data/role_graph/drafts/<domain>.json`.

## Shared root ids

Cross-domain links must use these ids, plus any node id another domain defines under them:

| Domain | Owner | Roots |
|---|---|---|
| `ai` | AI/ML drafter | `ai_ml` (applied ML / AI engineering), `deep_learning`, `ai_safety`, `ml_research`, `data_science` |
| `software` | software drafter | `software` (general SWE), `backend`, `frontend`, `fullstack`, `mobile`, `infra` (devops / SRE / cloud / platform), `security` (cybersecurity), `qa`, `embedded_hw`, `data_eng` (data engineering, analytics engineering, BI, data analyst) |
| `business` | product drafter | `product` (PM / APM / product ops / product strategy), `growth_marketing`, `design` (UX / UI / product design / research), `gtm_eng` (sales / solutions engineering, GTM engineer, developer relations) |
| `operations` | operations drafter | `operations` (ops generalist, biz ops / strategy & ops, chief of staff / founder's office, special projects, head of ops), `program_mgmt` (program / project manager, program officer / grantmaking; links to `software.tpm`), `talent` (recruiter, technical recruiter, talent ops, people ops / HR), `community` (organizing, events, outreach, AI-safety field-building), `policy` (public policy, government affairs, advocacy; AI policy itself stays in `ai_safety.governance`), `research_mgmt` (research manager, research operations, research & policy fellowships) |

- Forward deployed engineer and AI solutions engineer belong to `ai` under `ai_ml`, with a cross-link to `gtm_eng`.
- Child ids are dotted: `ai_safety.mech_interp`, `backend.api`, `product.growth_pm`.

## File format

```json
{"domain": "ai", "nodes": [
  {"id": "ai_safety.mech_interp", "name": "Mechanistic Interpretability", "kind": "field",
   "parents": ["ai_safety", "deep_learning"],
   "related": [{"id": "ml_research", "w": 0.6}],
   "titles": ["interpretability", "mechanistic interpretability", "interpretability researcher"],
   "not_titles": [],
   "skills": ["pytorch", "transformers", "linear algebra", "sparse autoencoders"],
   "n_titles_90d": 41,
   "examples": ["Research Scientist, Interpretability", "..."],
   "note": "optional one line"}
]}
```

| Field | Meaning |
|---|---|
| `kind` | `"field"` (an area: a node with children, or a big area) or `"role"` (a concrete job). |
| `parents` | Node ids. Several parents are allowed and encouraged where real (mech interp sits under AI Safety **and** Deep Learning). Roots have `[]`. |
| `related` | Cross-links that are not parent / child, `w` in (0, 1]: 1 = nearly the same work, 0.3 = loosely adjacent. Use sparingly; only links a hiring manager would accept ("a CV engineer could do this job"). |
| `titles` | Lowercase phrases. A job title containing the phrase as whole words (case-insensitive) is tagged with this node. Prefer specific phrases; a phrase that would also hit jobs of another occupation goes elsewhere or gets a `not_titles` guard. Include common variants (developer / engineer, abbreviations: "sre", "ml", "nlp", "apm"). |
| `not_titles` | Lowercase phrases that veto this node for a title ("red team" for AI red-teaming must not catch "red team operator, penetration testing"). |
| `skills` | 5–15 lowercase key skills a resume would show for this node. |
| `n_titles_90d`, `examples` | Measured on the corpus (below), so nodes reflect what employers post. |
| `generic` | Optional, `true` for a catch-all node (Business Operations & Strategy, Growth Strategy & Operations): when picked roles name it together with a specific node, the search seeds only the specific one. |

Phrases with Japanese or Chinese characters match as substrings (those scripts have no spaces between words), so use
whole compounds ("インフラエンジニア", never a bare "エンジニア").

A draft may also carry an `"extend"` list: `{"id": <node another draft defines>, "titles": [...], "not_titles": [...]}`
adds phrases to that node (and any other key, such as `"generic": true`, is set on it). `drafts/coverage.json` (the
2026-12-09 coverage round: business development, consulting, IT management, business analysis, niche technical
roles, generic / non-English / Japanese titles) uses it.

## Corpus

`data/role_graph/scope_titles.parquet` holds 352k in-scope jobs. Columns: `uid`, `title`, `title_lc`, `company`, `age_days`, `bucket`, `restricted`. Use `age_days <= 90` for counts.

```python
import polars as pl, re
t = pl.read_parquet("data/role_graph/scope_titles.parquet").filter(pl.col("age_days") <= 90)
rx = r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b"
hits = t.filter(pl.col("title_lc").str.contains(rx))
```

Run Python with `uv run python` from the repo root.

## Size and checks

- Aim for the depth a job seeker thinks in: root → field → role, at most 3 levels.
- Rough node counts: ai 60–100, software 60–100, business 40–70, operations 20–40.
- A node with `n_titles_90d` < 5 should be merged into its parent, unless it's a field users would pick by name (for example "AI Governance").
- Spot-check each node's matched titles: a sample of 15 should be mostly that kind of work.
- Report the share of your domain's in-scope titles that map to at least one of your nodes, and the most frequent unmapped titles. Use the `bucket` column and title keywords to judge which titles belong to your domain.
