# ingest_jobs/structure (C2): JD sections, experience, qualification, must-haves -> `job_structure`

```
uv run python -m ml.slices.ingest_jobs.structure.run --dev        # dev sample -> features/dev/job_structure_2026-12-07.parquet
uv run python -m ml.slices.ingest_jobs.structure.run              # full corpus (scheduled runs only)
uv run python -m pytest ml/slices/ingest_jobs/structure/tests -q  # 110 tests
uv run python -m ml.slices.ingest_jobs.structure.eval coverage|score 7|score 8|dump <seed>|langs 31
```

Rules only: no model and no LLM call. Input is the corpus `uid, title, description`. The output follows the contract
schema (`uid, exp_min, exp_max, qual_level, sections_found, must_haves, must_have_w, confidence, langs_required`).

## Pipeline (one pass per job, `extract.structure_one`)
| step | file | what it does |
|---|---|---|
| sections | `lexicon.py`, `sections.py` | Multilingual header lexicon (about 20 languages plus JA/ZH) mapped to `contracts.SECTIONS`. A header counts when it stands alone on a line, ends in a colon or `?`, is bold, or is glued into EURES run-on text (`...WochenstundenWas sind Ihre Aufgaben?-`). "Preferred/Bonus/wünschenswert..." in a requirements header changes it to `nice_to_have`. The text before the first header is `other` and is not listed in `sections_found`. |
| experience | `experience.py` | Number (digits, number words in 10 languages, `five (5)`, `a year`) + optional range or `+` + a year or month unit in about 20 languages. A mention is accepted only with an experience word nearby (`experience/Erfahrung/expérience/опыт/стаж/経験…`), from Indeed's `X: 3 years (Required)` block, or as a "loose" EN form (`5+ years in/of/…ing`) inside requirements or with a `+`/"requires". The `zero` kind covers "no experience required", "graduates welcome", Berufseinsteiger/Quereinsteiger, débutants acceptés, без опыта, … and `0-2 years`. The `vague` kind covers several years/mehrjährige/plusieurs années, which give 2. |
| qualification | `qualification.py` | Degree lexicon. Levels are `none < highschool < diploma (vocational/associate/Ausbildung/MBO/BTS/СПО) < bachelor < master < phd`. The result is the lowest level among required mentions. Mentions in nice-to-have sections or on a "preferred/plus" line count only when nothing required is found. |
| must-haves | `must_haves.py` | Bullets/lines of requirements and nice-to-have sections. Weight `w = section (req 2, nice 0.5) × emphasis (must/required/strong 1.5, preferred/plus/bonus 0.5, else 1)`. Keeps the top 12. The per-skill weight (× idf) is left to the consumer, which joins `job_skills` hits to these phrases. |
| languages | `langs.py` | `langs_required`: ISO codes the JD requires at working level, null when none. **Explicit:** a language name (~30 languages, names written in ~15 languages incl. `Deutschkenntnisse`, `Nederlandse taal`, `języka angielskiego`, `日本語`) counts when its clause has a language cue (fluent, native, bilingual, B2/C1/C2, verhandlungssicher, in Wort und Schrift, courant, vloeiend, flytande…), a generic requirement cue (required, must, sehr gute, vereist, imprescindible…) in a clause about language or a bare line (`English required`, `- German`), or sits on a language line of a requirements section. Not required: soft cues (plus, von Vorteil, wünschenswert, nice to have, basic, A1–B1, Grundkenntnisse…), negation (`no German required`, `keine … erforderlich`), nice_to_have / about / benefits sections, either side of an "or" (`English or German`). Each cue belongs to the nearest mention (a separator `,;(` can move it), cues spread along "and" links (`fluent German and English`), soft cues along strict links (`Bilingual (Spanish/Portuguese) is a plus`). Clauses end at lines, sentences, glued EURES bullets and camel glue. **Implied:** a JD written in a non-English language (stopword vote ≥ 12 hits, English stopwords ≤ 20% of the winner's; script for ja/zh/ko/ru/uk/bg) adds that language; English is never implied. |
| confidence | `extract.py` | `0.1 + 0.3·(req/resp section) + {explicit .35, zero .3, loose .25, vague .15}·exp + 0.15·qual + 0.1·must_haves`, halved for a senior/lead title with no experience found. This is the C2 LLM-fallback trigger: `confidence < 0.4`. |

**Aggregation of experience mentions.** Mentions in the about and benefits sections are ignored. Required mentions beat
mentions in nice-to-have sections or on a "preferred" line, and explicit mentions beat loose ones. `exp_min` is the
**largest** required minimum (`5+ yrs engineering, 2+ yrs Go` -> 5). One exception: when every mention is tied to a
degree path (`BS + 5 yrs; or MS + 3 yrs`), `exp_min` is the easiest path (3). A zero phrase counts only when there is
no numeric mention.

**Company-age false positives** ("founded 20 years ago", "for over 10 years we…", "with 25 years of experience in the
market, Acme…", "seit über 30 Jahren", "depuis plus de 20 ans", "более 20 лет на рынке") are rejected in four ways:
- the mention sits in the about or benefits section;
- hard negative cues sit around the mention (founded/since/seit/depuis/desde/ago/age/contract/befristet/within/after/children…);
- a company subject (we/our/wir/nous/onze/наш…) appears before the mention and no candidate cue (you/candidate/mindestens/minimum/…) does;
- the number is ≥ 15 and there is no candidate cue.

All of these cases are in `tests/`.

## Speed
Python `re` with a few hundred `(?i)` alternatives costs about 30 ms per JD when it is tried at every character (the
inherited splitter took 52 ms per job). Three changes fix this:
- headers are only tried at candidate positions: line starts, after `**`, after a sentence end, at camel glue, and before a colon (`find_headers_slow` is kept as the reference, and the two agree on 276/278 sampled JDs);
- each JD is lowercased once, offsets kept, so the lexicons compile without IGNORECASE and are anchored to word starts;
- a vectorised Polars/Rust pre-screen (`prefilter.py`, a look-around-free superset of each regex) skips the qualification, zero and vague scans on JDs that cannot match.

**Dev run: 117,172 jobs in 47 s on 12 workers** (about 4.8 ms per job per worker, measured while other jobs shared the
machine). Linear extrapolation to the 2.22M corpus is about 15 min. Each worker reads its own row range of the parquet
file, so no text is pickled.

**Full corpus (2026-12-08): 2,217,484 jobs in 1,076 s wall (~18 min; `--workers 11 --chunk 20000`, machine shared with other jobs), peak 5.8 GB RSS; `job_structure` 274 MB on disk.** Full vs dev: exp found 36.3% vs 37.4%, qual found 38.2% vs 36.6%, must-haves 71.1% vs 68.1%, conf < 0.4 21.2% vs 24.4%; median exp 3 in both.

## Eval (dev sample)
**exp_min hand-check, 2 × 50 random dev jobs** (descriptions over 200 chars, `eval.py`). Gold is "the fewest years a
candidate needs per the JD"; the labelling convention is in the JSON files under `eval/`.

| sample | exact exp_min accuracy | notes |
|---|---|---|
| seed 7: tuning | 41/50 = **82%** before fixes, 50/50 after | Misses fixed after reading it: `five (5)`, `a year`, `+5/7 years`, Japanese `5年以上の経験`, `Quereinsteiger_innen`, `без требований к стажу`, `inexperienced individuals`, degree-path aggregation. |
| seed 8: held-out | **47/50 = 94%** (first score, before any change) | Recall 18/20; 1 false positive in 30 jobs with no stated experience. The 3 misses (`24-monatige`, "advantage" read as the age cue, "prior ML experience is not required" read as zero) were then fixed, giving 50/50. |

The held-out 94% is the honest number. Both samples read 100% now only because their misses were fixed.

**Coverage per language** (`eval coverage`). The language comes from the corpus column, or from a stopword/script
detector where that column is null (78% of rows). Values are shares of jobs.

| lang | n | any section | requirements section | exp found | qual found | must-haves |
|---|---|---|---|---|---|---|
| en | 59,619 | .92 | .78 | .61 | .48 | .80 |
| de | 15,796 | .82 | .63 | .22 | .49 | .63 |
| ru | 12,813 | 1.00 | .95 | .10 | .14 | .95 |
| nl | 3,545 | .50 | .27 | .18 | .44 | .27 |
| pt | 2,984 | .93 | .76 | .08 | .44 | .78 |
| fr | 2,363 | .63 | .46 | .26 | .25 | .46 |
| sv | 1,851 | .71 | .49 | .07 | .12 | .52 |
| ja | 1,739 | 1.00 | .91 | .02 | .01 | .91 |
| cs | 1,582 | .34 | .19 | .01 | .06 | .20 |
| es | 1,543 | .50 | .37 | .29 | .16 | .38 |
| pl | 685 | .99 | .90 | .12 | .60 | .92 |
| it | 323 | .74 | .54 | .35 | .47 | .55 |
| bg / sk / lt / sl / hu | 1,079 | ≤.01 | ≤.01 | ≤.01 | ≤.02 | ≤.01 |
| (empty description) | 8,299 | 0 | 0 | 0 | 0 | 0 |

Totals over the 108,634 non-empty JDs:
- exp_min found: 40.3%. Median 3 years, mean 3.9; 7.1% of all jobs are `0`.
- qual_level found: 39.5%.
- no section found: 13.7%.
- senior title with no experience found: 3.6%.
- confidence < 0.4: 18.4%.

Low exp coverage outside EN/DE/ES/IT/FR is mostly genuine: Japanese, Russian (Trudvsem) and Brazilian (Gupy) JDs
rarely state a number of years. Russian JDs usually say "опыт работы" with no years, or put the years in a structured
field outside the description.

**Full corpus with langs_required (2026-12-08 rerun): 2,217,484 jobs in 1,292 s wall (~22 min, 11 workers, GPU labelling job sharing the machine); `langs_required` non-null 48.3%, exp found 36.3%.**

## Eval: langs_required (dev sample)
**Hand check, 30 dev JDs** (seed 31: 20 random JDs > 200 chars that name a language + 10 that do not; labelled before
the first score, labels and convention in `eval/handcheck_langs_seed31.json`; `eval langs 31`). The rules were tuned
on other samples (seeds 1-4 of `mentions()` dumps), never on this one.

| exact set correct | per-code precision | per-code recall | misses |
|---|---|---|---|
| **28/30** | **1.00** (24/24) | **0.92** (24/26) | "submit your application in English, it's our company language" (en not read as required); a short Austrian AMS JD whose German was not detected (too few stopwords) |

**Coverage (dev, 108,873 non-empty JDs; `langs_required` non-null 45.6%).** Language of the JD from `eval.detect`.

| JD language | n | any lang | own language | en required | some non-en required |
|---|---|---|---|---|---|
| en | 59,619 | .15 | .13 | .13 | .06 |
| de | 15,796 | .96 | .96 | .13 | .96 |
| ru | 12,813 | .89 | .89 | .00 | .89 |
| nl | 3,545 | .63 | .59 | .07 | .62 |
| pt / fr / sv / ja | 8,937 | .94-1.00 | .93-1.00 | .01-.17 | .94-1.00 |
| cs / es / pl / no / fi | 4,873 | .23-.79 | .22-.75 | .01-.10 | .22-.77 |

The lower cs/pl/es/nl rows are glued EURES texts and bilingual postings where the stopword vote stays under the bar
(conservative on purpose: a bilingual JD should not imply its local language). Speed: +~1 ms per JD (dev run 117,172
jobs in 72 s on 12 workers while a GPU labelling job shared the machine).

## Known gaps
- **Unsupported scripts and languages:** BG, SK, LT, SL and HU EURES texts are glued, unstructured prose with no header lexicon (≤1% of each). CS, FI and NL headers are only partly covered.
- **The fallback trigger fires too often.** C2's own trigger, `confidence < 0.4`, fires on 18% of non-empty JDs. That is far above the 5% LLM-fallback budget, so it needs a narrower rule (for example only "senior title, no experience found", which is 3.6%) before any fallback is wired.
- **Ambiguous phrasing:**
  - "erste Berufserfahrung" / "first experience" gives null rather than 0–1.
  - The Romanian EURES template "Incepator (1-3 ani)" is read literally as 1–3.
  - The several-years-equals-2 convention is a guess.
- **Degree paths:** the "plain mention wins" rule can pick a bachelor-path number when a plain bullet repeats it.
- **qual_level:** it is the lowest required level, so "Bachelor's or Master's" gives bachelor. "Diploma" in Indian JDs (vocational) and "Diplom" (DE, master-equivalent) are distinguished only by the exact wording.
- **Must-haves are phrases, not skills.** The C2 per-skill weight with idf needs `job_skills`, which does not exist yet; `job_skills.section` plus these weights can be joined downstream.
- **langs_required:** a language required only through an "application language" line is skipped; level words in other scripts (e.g. Cyrillic "А1") are not read; regional variants (Swiss German, Brazilian Portuguese) map to the base code; "English or German" gives neither (an either-or cannot be expressed as a list).
- **Description length:** descriptions are cut at 20k chars (a few scraped pages are over 100k).
