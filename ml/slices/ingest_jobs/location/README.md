# C3 location: work mode, countries, regions, visa → `job_location`

```
uv run python -m ml.slices.ingest_jobs.location.run --dev      # dev sample, ~12 s
uv run python -m ml.slices.ingest_jobs.location.run            # full corpus, in 200k-row chunks
uv run python -m pytest -q ml/slices/ingest_jobs/location/tests
```

Output follows `contracts.SCHEMAS["job_location"]`: `uid, mode, countries, regions, sponsors_visa, confidence`.

## Files
- `geo.py`: the gazetteer and `parse_location()`. It covers 250 countries (ISO2, ISO3, English and local names), admin regions (US states, CA provinces, Indian/AU/DE/BR/FR/ES/MX/CN states), about 400 major cities (including Pune, Bengaluru/Bangalore/Benguluru, Gurugram/Gurgaon, Noida and Hyderabad), and world-region phrases (EMEA, LATAM, DACH, Nordics, "Worldwide"). It uses a single Aho-Corasick pass over the string, followed by a pass for uppercase codes. Ambiguous 2-letter codes are resolved from context: "Chennai, TN" is India, "Memphis, TN" is the US, "Hamburg, DE" is Germany, "Bretten, BW, Germany" is not Botswana, and "Recife, PE" is Brazil, not Peru. EURES `DE:DE244` strings and multi-place strings separated by `;` or `|` are parsed segment by segment.
- `rules.py`:
  - `desc_flags()`: vectorised Polars regex cues on the lowercased description and title. These cover remote, hybrid and onsite, global scope, and three visa levels. Multilingual cues include Homeoffice, mobiles Arbeiten, télétravail, teletrabajo, híbrido, thuiswerken, smart working, удалённо and リモート.
  - `decide()`: one row of signals in, `(mode, countries, regions, visa, confidence)` out.
- `run.py`: chunked driver. It caches parsed locations, so each distinct location string is parsed once.

## Decision order
1. **Mode**:
   1. ATS fields (`remote` text values, UKG 1/2, `extra.workplace` / `extra.hybrid`).
   2. Mode words in the location string ("Remote - US", "Hybrid - Austin").
   3. Title.
   4. Remote-only boards.
   5. Description cues. An explicit full-remote cue beats hybrid, and onsite beats a bare remote mention.
   6. The `remote=true` flag.
   7. If a place is known, the default is `onsite`. Otherwise the job is `unknown`.
2. **Remote scope**:
   - `remote_global` needs "Worldwide", "Anywhere", "Remote, Global", a list of 150 or more countries, or a global cue in the description with no country found.
   - Otherwise the job is `remote_region`, with scope taken from, in order:
     1. The location string. "Anywhere in France" and "Anywhere in Latin America" are scoped, not global.
     2. "must be based in / authorized to work in X" in the description.
     3. US signals: 401(k).
     4. Time zones, only when the clause states them as a condition ("must work PST hours", "within ±2 hours of CET",
        "able to work remotely from the Eastern, Central or Mountain time zones"). Preferences, overlap wishes and
        multi-zone collaboration ("we prefer ET", "some overlap with PT", "our team spans GMT-8 to GMT+1",
        "comfortable across US and EU time zones") are ignored (2026-12-09).
     5. Non-USD salary currency.
     6. A `Location:` line in the description. For remote jobs each sentence is cut at an office-access, time-zone or
        preference cue: "This is a remote role. We provide access to office space in San Francisco" names no scope.
   - Remote jobs with no scope found are `remote_region` with empty lists and conf 0.3.
3. **Countries**:
   1. The location string.
   2. The `country` field. On EURES and trudvsem it is authoritative; elsewhere it is used only when the string gives no country.
   3. A `Location:` line in the description, or a "based in" phrase.
   4. A place named in the title (names only, no 2-letter codes).
   5. Single-country sources (hrmos→JP, gupy→BR, naukri→IN …).
4. **Regions**:
   - For `onsite`, `hybrid` and `unknown`: derived from the countries (EU, EUROPE, NA, LATAM, MENA, AFRICA, APAC). They describe where the job is.
   - For `remote_*`: only explicit scope (EU, EMEA, GLOBAL …). These are eligibility, so a matcher should accept a user if their country is in `countries` or in any listed region.
5. **sponsors_visa**:
   - `False` on explicit "no sponsorship" phrasing, e.g. "unable to sponsor", "without sponsorship", "Visa sponsorship: No", "not currently sponsoring".
   - Otherwise `True` on "visa sponsorship available", "we sponsor visas", "visa support", "Visa sponsorship: Yes".
   - Otherwise `False` on weak phrasing: "must have the right to work", "must be authorized to work".
   - Otherwise null. Export-licence "sponsorship" boilerplate is stripped before matching.

## Dev eval (117,172 jobs, 2026-12-07)

Runtime is 11 s end to end on the dev sample (it was 180 s before the regexes were rewritten for the Rust DFA). Scaled linearly, the full 2.2M corpus takes about 3.5 min, well under the 30-min budget.

**Full corpus (2026-12-08, after the visa fix in `rules.py` of 02:00): 2,217,484 jobs in 149 s wall, peak 2.9 GB RSS; `job_location` 49 MB on disk.** Modes: onsite 80.9%, remote_region 10.5%, hybrid 6.8%, unknown 1.7%, remote_global 0.1%. sponsors_visa: 53,291 False, 4,818 True, rest null (97.4%).

| mode | jobs | share | ≥1 country | mean conf |
|---|---:|---:|---:|---:|
| onsite | 94,796 | 80.9% | 99.9% | 0.70 |
| remote_region | 12,595 | 10.7% | 95.8% | 0.79 |
| hybrid | 7,577 | 6.5% | 98.0% | 0.68 |
| unknown | 1,839 | 1.6% | 24.4% | 0.22 |
| remote_global | 365 | 0.3% | n/a (regions=[GLOBAL]) | 0.80 |

- **Coverage:**
  - 97.8% of jobs have at least one country, and 98.2% have a country or a region.
  - On the 61,295 rows where the corpus `country` field is empty, coverage is 95.8%.
- **sponsors_visa:** 2,558 False, 565 True, 114,049 null.

**Hand check:** one person (the author) judged each job from its title, location, flags and description snippets. Each sample was graded before fixing any errors it surfaced.

| sample | mode acc | country acc |
|---|---:|---:|
| 50 random dev jobs (seed 99) | 47/50 = **94%** | 48/50 = **96%** |
| 50 random from harder ATS sources (excl. eures/trudvsem/indeed/gupy; seed 11) | 44/50 = **88%** | 43/50 = **86%** |

The random sample is dominated by easy national-portal rows (EURES, trudvsem, Indeed India). The second sample is the more honest number for ATS jobs.

Errors found, with the fixes that followed:
- Fixed:
  - "full-time and hybrid at our London office" and "onsite 3 days a week" were missed. Both are now hybrid cues.
  - "Anywhere in Latin America" was marked global.
  - "Austin, TX | Lisbon | London" lost the US.
  - A US remote role with 401(k) was marked global.
  - Export-licence "sponsorship" was read as a visa refusal.
- Not fixed: unknown small towns (e.g. "Jesteburg" or "Aviemore, Highland" have no gazetteer entry) and empty-location iCIMS/BambooHR rows with no textual cue.

## Known gaps
- The city list is about 400 major cities, not GeoNames. Small German, UK and US towns without a state or country fall to `unknown` (Personio is the worst source: 39% unknown).
- The default of `onsite` for a bare city with no cues is a prior, not evidence. Many US tech "onsite" rows are really hybrid (confidence 0.6 to 0.65 marks these).
- The Ashby `remote=true` flag together with a city is treated as weak (hybrid, 0.45), because Ashby sets it for remote-friendly roles.
- Multi-location jobs that mix one remote option with offices ("London; Remote, Global") collapse to one mode.
- Visa detection is English plus a few German phrasings only, and has no precision measurement yet. It needs the 100-JD labeled set from ML_COMPONENTS.md C3.
