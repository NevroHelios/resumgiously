# ingest_jobs/salary — stated and estimated pay -> `job_pay_text`, `job_pay_est`, `job_salary_est`

Scope-only: every step reads the `job_emb_index` uids (421k), never the 2.2M corpus beyond cheap column scans.

```
uv run python -m ml.slices.ingest_jobs.salary.run        # 1. pay stated in descriptions  -> features/job_pay_text_<day>   (~2.5 min, 10 procs)
uv run python -m ml.slices.ingest_jobs.salary.model      # 2. GPU quantile model           -> features/job_pay_est_<day>    (~1 min on the RTX 3060)
uv run python -m ml.slices.ingest_jobs.salary.build      # 3. combine + company factor     -> features/job_salary_est_<day>
uv run python -m ml.slices.ingest_jobs.salary.evaluate --split test   # floor-rule precision on held-out companies
uv run python -m pytest -q ml/slices/ingest_jobs/salary/tests
```

Restart the web server after step 3; `daily_match/jobs.py` reads `job_salary_est` when it exists.

## 1. Pay stated in the description (`extract.py`, `run.py`) — posted pay, not an estimate

23.8% of in-scope jobs (100,147) have pay in the corpus fields. Greenhouse, Ashby, Lever, iCIMS, Amazon, EURES
give none in their API rows, but many JDs state it ("Base Salary Range: $117,000 — $157,000 USD", "Gehalt: 55.000 -
65.000 € brutto/Jahr", "CTC 6-9 LPA"). The extractor needs a pay word just before the amount in the same clause and
no money-but-not-pay word (funding, revenue, budget, bonus, sign-on, stipend for a perk, HSA, credit, trial ...);
it drops ranges wider than 4x, million-scale amounts, and bare small amounts with no unit. Several ranges (pay
zones, levels) give the lowest low and highest high; base ranges win over OTE.

- 41,919 more jobs get stated pay: field + description = 142k of 421k (33.7%).
- Precision, read by eye: about 96–98% across 3 samples of 100 hits (fixes after each sample). The misses that remain are
  rare perk / trial / allowance amounts. Gig rates ("researchers tend to pay up to $25/hr per task") are kept as
  stated but left out of model training.
- "Pay listed" (hide_no_salary) counts description-stated pay as listed.

## 2. Estimate for jobs that state none (`model.py`)

A quantile MLP on the GPU (torch): job embedding (multilingual-e5-small, 384) + country, source, level, work mode,
300 role-graph nodes -> log annual USD of the posted pay **top** (the number the floor compares with), quantiles
q05..q90 with monotone heads, pinball loss. 132k training rows (field 94k, description 38k; gigs and OTE-only out).
Split by company hash: train 80 / calib 10 / test 10, so a company's ladder never leaks into its own evaluation.
Held-out coverage: 5.0% of true tops fall below q05, 10.2% below q10, 49% below q50.

## 3. Company factor (`build.py`)

104k of the 289k unlisted jobs belong to a company that prices at least 3 other in-scope jobs. The company's mean
log residual vs the model (shrunk: sum / (n + 3)) shifts every quantile. On held-out companies (leave-one-out) it
cuts the floor-rule error by about half for those jobs.

## Floor rule (`daily_match` `CFG["pay_floor_unlisted"]`, default "estimate")

A job with stated pay passes a floor when its stated top reaches it (unchanged). A job with none passes only when
`est_lo` (company-adjusted q05) reaches it. Jobs with no estimate (outside the serving scope) still pass. "pass"
restores the old rule (every unlisted job passes every floor).

Held-out companies (test split), floors at each country's P25 / P50 / P75 posted top:

| floor | old rule: unlisted jobs that truly pay below | new rule: admitted that truly pay below | recall (truly above, admitted) |
|---|---|---|---|
| P25 | 26% | 1.1% (4,487 admitted) | 39% |
| P50 | 49% | 2.1% (937) | 11% |
| P75 | 73% | 5.8% (121) | 3% |

Caveat: measured on jobs that do post pay; jobs that don't may differ (e.g. by employer policy), which the source,
country and company features only partly cover.

Cards show an estimate as "Est. ~p30–p70" with a tooltip saying it is not posted pay; the job page says the same.
