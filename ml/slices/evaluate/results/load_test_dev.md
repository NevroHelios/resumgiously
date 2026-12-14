# Load test (2026-12-08 01:02:29)

Users: 100,000 from `users/synthetic_load_users_1000000.parquet`. Matcher: `ml.slices.evaluate.mock_matcher:match_group`. Machine: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD, 12 logical cores.

## Group stats

| key | groups | users/group mean | p50 | p90 | max | share of users in groups <10 |
|---|---|---|---|---|---|---|
| arch1\|level | 981 | 101.9 | 27 | 215 | 4,375 | 0.013 |
| arch1\|level\|region | 2,596 | 38.5 | 8 | 78 | 3,252 | 0.0527 |
| arch1\|level\|country | 14,315 | 7.0 | 2 | 13 | 800 | 0.2964 |

## Timing per group

| key | groups (timed/total) | workers | users/group mean / p50 / max | s/group p50 | p95 | max | fit a (s/group) | fit b (us/user) | wall s | sum of group s | process CPU s | users with 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arch1\|level | 981/981 | 8 (thread) | 101.9 / 27 / 4,375 | 0.0293 | 0.0924 | 0.308 | 0.0317 | 70.58 | 5.9 | 38.1 | 24.4 | 1.000 |

## Projections (key: arch1|level)

a = 0.03165 s/group, b = 7.06e-05 s/user (least-squares fit on timed groups).

| users | model | groups | users/group | worker h | wall h | USD | USD per 1000 users |
|---|---|---|---|---|---|---|---|
| 1e+05 | A_1_group_per_1000 | 100 | 1,000.0 | 0.00284 | 4.44e-05 | 0.000114 | 1.1e-06 |
| 1e+05 | B_this_key | 968 | 103.3 | 0.0105 | 0.000164 | 0.000419 | 4.2e-06 |
| 1e+06 | A_1_group_per_1000 | 1,000 | 1,000.0 | 0.0284 | 0.000444 | 0.00114 | 1.1e-06 |
| 1e+06 | B_this_key | 981 | 1,019.4 | 0.0282 | 0.000441 | 0.00113 | 1.1e-06 |
| 1e+08 | A_1_group_per_1000 | 100,000 | 1,000.0 | 2.84 | 0.0444 | 0.114 | 1.1e-06 |
| 1e+08 | B_this_key | 981 | 101,936.8 | 1.97 | 0.0308 | 0.0788 | 7.9e-07 |
| 1e+09 | A_1_group_per_1000 | 1,000,000 | 1,000.0 | 28.4 | 0.444 | 1.14 | 1.1e-06 |
| 1e+09 | B_this_key | 981 | 1,019,368.0 | 19.6 | 0.306 | 0.785 | 7.8e-07 |

## Notes

- Assumption A (ML_COMPONENTS): ~1 group per 1000 users. Measured on 100,000 users with key arch1|level: 981 groups = 1 group per 102 users.
- Key arch1|level has bounded cardinality, so model B saturates: at 1e8-1e9 users the group count stays near the key's cardinality and per-user work (coefficient b; in the mock: filters + jitter + top 3 over the group's 1000) dominates. This is a property of the cost model, extrapolated, not measured above 1e6.
- Mock matcher: random 117k x 64 job matrix, Polars top_k(1000) per group, numpy per-user filters and top 3. It validates plumbing and gives an order of magnitude; it has no BM25/ANN index, ranker features or I/O. Swap in the real C9/C11 with --matcher module:function.
- Times are elapsed seconds per group measured with all workers running at once (contention included). 'sum of group s' adds them up; 'process CPU s' is the measured CPU time of the whole run (all threads, including BLAS/Polars helper threads). Projections use the fitted elapsed times as worker-seconds.
- Cost: 0.04 USD per worker-hour, assuming 1 worker = 1 vCPU (on-demand compute, no storage/network); wall time assumes 64 workers with perfect scaling. Only the measured user count (100,000) is real; other scales are extrapolated.
- Per-group time with threads includes contention from other workers; use --workers 1 for clean per-group latency.
