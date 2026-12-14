# label_pairs (C10): offline LLM labels for training the ranker (C11)

```
uv run python -m ml.slices.label_pairs.run users --n 400          # local LLM writes synthetic technical resumes -> eval/users/synthetic_tech/
uv run python -m ml.slices.label_pairs.run pairs                  # 60 stratified candidates per user -> cache/label_pairs/pairs.parquet (+ calib_pairs)
uv run python -m ml.slices.label_pairs.run calibrate --variant v1,v2,v3   # real:demo golden agreement -> eval/calib_demo_<v>.json
uv run python -m ml.slices.label_pairs.run label --variant v3     # all pairs -> features/pair_labels_2026-12-07.parquet
uv run pytest -q ml/slices/label_pairs/tests                      # CPU-only, 8 tests
```
Offline only: nothing here runs at match time. GPU for model inference only, capped at 10 GiB
(`torch.cuda.set_per_process_memory_fraction`). Progress and checkpoints: `logs/label_pairs.log`; `users` skips resumes
already on disk, `label` checkpoints every 10 users to `cache/label_pairs/ckpt_<variant>/` and resumes from there.

## Files
| file | role |
|---|---|
| `gen_users.py` | persona grid (stage x 13 technical archetypes x country), resume prompt, output cleaning, header rendering |
| `sample.py` | technical job table, e5-small + BM25 retrieval fused with RRF (k=60), per-user stratified sampling |
| `prompts.py` | rubric variants v1-v3, candidate and job text blocks |
| `llm.py` | model loading, batched generation, prefix-cached next-token grading |
| `metrics.py` | weighted kappa, Spearman, expected grade |
| `run.py` | CLI (`users`, `pairs`, `calibrate`, `label`) |

## Design
**Model.** `Qwen/Qwen3-4B-Instruct-2507`, bf16, about 7.5 GiB of weights, in `cache/models/`. Why this model:
- It is a strong instruct model that fits in 10 GiB without quantisation, so no bitsandbytes or accelerate is needed.
- An 8B model in 4-bit would be roughly 2x slower per pair (an estimate, not measured), and 24k pairs would not finish in 3 hours.
- `Qwen3.5-9B` was not tried. It is a hybrid linear-attention model and needs about 18 GB in bf16, so it would have to be quantised and would run on slow fallback kernels.

**Users (realistic tier).**
- 400 fictional technical resumes written by the same LLM from a persona spec: stage, archetype, anchor skills, target hint and an optional background twist. No real resume text goes into the prompt.
- Stages are weighted toward the core group (3rd year to 2-5 years).
- 13 archetypes: ML/AI, backend, frontend, full-stack, data engineering, DevOps/SRE, data science, data analyst, mobile, QA, security, embedded, cloud.
- Markets follow the technical job set's geography: US 47%, remote 15%, India 10%, DE, UK, and PL/ES/FR/NL with a 3% floor. Remote-market users live outside the hubs (BR, PT, RO, ...) and target remote roles only.
- 35% of users have a pivot target or a broad target.
- Files follow `eval/users/real_demo.txt` (header `user_id/stage/country/target/source`), with user_id `rsyn:NNNN`.

**Pairs.**
- Jobs: the technical job set (`job_emb_index`, `it` + `tech_sw`), minus restricted JobSpy rows, which are never shipped, and minus descriptions under 300 characters, which can't be graded. That leaves 187,534 jobs.
- Per user, the query is the target (twice), the skills lines, and the experience and project header lines.
- Retrieval is e5-small dense top-1000 plus BM25 top-1000, fused with RRF.
- Strata per user: `top20` is fused ranks 1-20, `mid21_200` is 25 random picks from ranks 21-200, and `random` is 15 uniform technical jobs. That makes 60 per user.

**Grading.**
- One forward pass per pair.
- The prompt is the system message, the rubric and the candidate (the per-user prefix), then the job and the question (the suffix). The JD is cut to 700 tokens.
- The prefix KV cache is computed once per user and repeated over a batch of 4 suffixes. The grade comes from the softmax over the logits of the tokens `0`-`3` at the last position.
- Outputs: `p0..p3`, `grade = argmax`, and the expected grade `Σ k·pk` (the soft label for LambdaRank).
- The digits carry almost all of the probability mass. In 12 of the 24k pairs it is below 0.9; the checkpoints keep it in a `mass` column.

## Results (2026-12-08, RTX 3060)
**Throughput.**
- Labeling: 2.9 pairs/s. The full 24,000 pairs took 2h19m, with VRAM at or below 10 GiB.
- Resume generation: about 95 tok/s at batch 10, so 400 resumes in 43 min. None failed the format check.

**Calibration on real:demo:** the 18 golden pairs plus the top 60 fused candidates that are not golden (`eval/calib_demo_<v>.json`).

| variant | Spearman (E[grade] vs golden) | kappa, quadratic | kappa, linear | exact | AUC golden vs top-60 | top-60 grades 0/1/2/3 |
|---|---|---|---|---|---|---|
| v1 base rubric | 0.48 | **0.39** | 0.23 | 0.39 | 0.881 | 26/16/7/11 |
| v2 + ordered caps | 0.54 | 0.28 | 0.18 | 0.39 | 0.876 | 22/19/7/12 |
| **v3** + "be strict" (frozen) | **0.59** | 0.28 | 0.18 | 0.39 | **0.897** | 23/17/9/11 |

- **Why v3 was frozen:** the ranker needs ordering. v3 has the best rank agreement, and its explicit seniority and location caps matter for the synthetic users, whose stages and countries vary.
- **Why the kappa gap is noise:** the kappa difference between v1 and v3 comes from a single pair out of 18. All golden jobs are hand-picked top fits graded 1-3, so kappa on them is noisy.
- **Overconfidence:** the model's probabilities are near one-hot, and it grades every golden 2 as a 3. It ranks well, but it is lenient at the top of the scale.
- **Seniority works:** Lead, Senior and Principal roles get 0-1 for a student.
- **Location does not:** v3 still gives 3 to some roles in another country for an India-based student (Toronto intern, Singapore, LATAM-only, Brazil). The ranker should get location eligibility from C3 or `job_location` features rather than learn it from these labels.

**Labels:** `features/pair_labels_2026-12-07.parquet`, 24,000 rows for 400 users, model `Qwen/Qwen3-4B-Instruct-2507|v3`.
- Grades: 0 = 11,250 (47%), 1 = 6,526 (27%), 2 = 3,299 (14%), 3 = 2,925 (12%).
- Mean grade by stratum: top20 1.29, mid21_200 1.09, random 0.11.

**Hand-off to onboard_user.** Its CLI supports `--real eval/users/synthetic_tech`. It was **not run**, because it overwrites the shared `user_profiles` file (`features/dev/` with `--dev`, otherwise the 1M-row full file). Calling `real_profiles()` in memory parsed all 400 resumes:
- median 19 skills per user
- 388 of 400 users flagged as engineering
- all 7 stages present
