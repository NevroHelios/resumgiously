# Load test (2026-12-08 01:01:29)

Users: 1,000,000 from `users/synthetic_load_users_1000000.parquet`. Matcher: `ml.slices.evaluate.mock_matcher:match_group`. Machine: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD, 12 logical cores.

## Group stats

| key | groups | users/group mean | p50 | p90 | max | share of users in groups <10 |
|---|---|---|---|---|---|---|
| arch1\|level | 1,008 | 992.1 | 244 | 2164 | 43,680 | 0.0001 |
| arch1\|level\|region | 2,988 | 334.7 | 57 | 649 | 31,859 | 0.0023 |
| arch1\|level\|country | 29,545 | 33.8 | 5 | 56 | 8,141 | 0.0614 |

## Timing per group

| key | groups (timed/total) | workers | users/group mean / p50 / max | s/group p50 | p95 | max | fit a (s/group) | fit b (us/user) | wall s | sum of group s | process CPU s | users with 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arch1\|level | 1,008/1,008 | 8 (thread) | 992.1 / 244 / 43,680 | 0.0440 | 0.3153 | 3.003 | 0.0261 | 66.44 | 12.2 | 92.7 | 77.5 | 1.000 |
| arch1\|level\|region | 2,988/2,988 | 8 (thread) | 334.7 / 57 / 31,859 | 0.0307 | 0.1202 | 2.077 | 0.0262 | 63.86 | 19.1 | 142.1 | 126.5 | 1.000 |
| arch1\|level\|country | 29,545/29,545 | 8 (thread) | 33.8 / 5 / 8,141 | 0.0316 | 0.0903 | 0.981 | 0.0372 | 82.79 | 169.7 | 1180.5 | 699.9 | 1.000 |

## Projections (key: arch1|level)

a = 0.0261 s/group, b = 6.64e-05 s/user (least-squares fit on timed groups).

| users | model | groups | users/group | worker h | wall h | USD | USD per 1000 users |
|---|---|---|---|---|---|---|---|
| 1e+05 | A_1_group_per_1000 | 100 | 1,000.0 | 0.00257 | 4.02e-05 | 0.000103 | 1e-06 |
| 1e+05 | B_this_key | 990 | 101.0 | 0.00902 | 0.000141 | 0.000361 | 3.6e-06 |
| 1e+06 | A_1_group_per_1000 | 1,000 | 1,000.0 | 0.0257 | 0.000402 | 0.00103 | 1e-06 |
| 1e+06 | B_this_key | 1,008 | 992.5 | 0.0258 | 0.000403 | 0.00103 | 1e-06 |
| 1e+08 | A_1_group_per_1000 | 100,000 | 1,000.0 | 2.57 | 0.0402 | 0.103 | 1e-06 |
| 1e+08 | B_this_key | 1,008 | 99,206.3 | 1.85 | 0.029 | 0.0741 | 7.4e-07 |
| 1e+09 | A_1_group_per_1000 | 1,000,000 | 1,000.0 | 25.7 | 0.402 | 1.03 | 1e-06 |
| 1e+09 | B_this_key | 1,008 | 992,063.5 | 18.5 | 0.289 | 0.739 | 7.4e-07 |

## Notes

- Assumption A (ML_COMPONENTS): ~1 group per 1000 users. Measured on 1,000,000 users with key arch1|level: 1,008 groups = 1 group per 992 users.
- Key arch1|level has bounded cardinality, so model B saturates: at 1e8-1e9 users the group count stays near the key's cardinality and per-user work (coefficient b; in the mock: filters + jitter + top 3 over the group's 1000) dominates. This is a property of the cost model, extrapolated, not measured above 1e6.
- Mock matcher: random 117k x 64 job matrix, Polars top_k(1000) per group, numpy per-user filters and top 3. It validates plumbing and gives an order of magnitude; it has no BM25/ANN index, ranker features or I/O. Swap in the real C9/C11 with --matcher module:function.
- Times are elapsed seconds per group measured with all workers running at once (contention included). 'sum of group s' adds them up; 'process CPU s' is the measured CPU time of the whole run (all threads, including BLAS/Polars helper threads). Projections use the fitted elapsed times as worker-seconds.
- Cost: 0.04 USD per worker-hour, assuming 1 worker = 1 vCPU (on-demand compute, no storage/network); wall time assumes 64 workers with perfect scaling. Only the measured user count (1,000,000) is real; other scales are extrapolated.
- Per-group time with threads includes contention from other workers; use --workers 1 for clean per-group latency.
