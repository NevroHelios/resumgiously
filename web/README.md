# Web app: onboarding and matching

> **Front end:** the screens are the React app in [`ui/`](ui/README.md). Build it before starting the server
> (`cd web/ui && pnpm install && pnpm build`); `dist/` is not in git. There is no placeholder
> API: for UI work, run `pnpm dev` against this server (`--dev` loads faster).

```
uv run python -m web.cards              # once per corpus day: job-card sidecar (link + description snippet), ~20 s
uv run python -m web.server             # full corpus, http://127.0.0.1:8000 (ready in ~100 s)
uv run python -m web.server --dev       # 117k-job dev sample, ready in ~25 s
uv run python -m web.server --no-llm    # chat on rules and one-tap answers only
```

## Flow
1. **Work setup.** The user picks remote, hybrid and/or onsite. Each one they pick has its own salary range, plus a shared currency and per-year or per-month choice. They also give their country and city.
2. **Resume.** PDF, DOCX or TXT upload, or pasted text. `resume_text.py` turns it into plain text, then the C7 rule parser builds the profile (`onboard_user`): stage, level, evidence × recency skill weights, languages and C6 archetype mix.
3. **Assistant chat** (`onboarding.py`). It asks six questions: target roles, relocation (only if hybrid or onsite is picked), a level check, languages, companies to hide, and anything else.
   - Every question has one-tap answers and rule parsing.
   - Free text also goes to the local Qwen3-4B on the GPU (`llm.py`). It returns a small JSON patch, in 2-3 s.
   - Each reply says back what changed. The profile panel updates live.
   - Any fact in the panel can be fixed in place (`POST /api/session/{id}/profile`, `Onboarder.correct`). The fix
     goes straight into the profile and the matcher, not through the chat.
   - The model runs only on this low-volume onboarding path, never per job or at match time. Without a GPU the chat stays on rules; it never runs on CPU.
4. **Matches** (`engine.py`). The profile plus the stated preferences become one matcher user. That user goes through the same daily_match retrieval (BM25 + ANN, RRF), rescoring, filters, diversification and explore slot as the nightly run, as a personal group.
   - Speed: 0.2-0.6 s per match on the full 2.2M corpus.
   - Display: cards show the reasons (C14), the fit features, pay converted to the user's currency and period, and a description snippet.

## User preferences the matcher now understands (`daily_match/match.py` user_filter)
| key | effect |
|---|---|
| `work_modes` | job mode class must be one the user picked (remote modes = remote; unknown counts as onsite) |
| `pay_floor_usd` | per mode: a job whose posted top of range is below the floor is dropped; jobs with no salary stay |
| `cities` + `city_strict` | "stay near X": in-country onsite/hybrid jobs that name another city are dropped; city fit uses these names too |
| `avoid_keywords` | titles or company names containing them are dropped |

Pay is normalised in `daily_match/pay.py`:
- The period is inferred from the amount, per currency: hourly, monthly or annual.
- Amounts are converted with fixed approximate FX rates.
- Coverage: 590k of 2.2M jobs post a salary.

## Limits
- Sessions live in memory: a restart forgets users, and nothing is written to disk.
- No accounts and no daily re-send. The WhatsApp delivery loop is the nightly `daily_match` run.
- Restricted (JobSpy) rows are shown, labelled "Internal source", while `CFG["show_restricted"]` is True for testing. Turn it off before showing this to anyone outside.
- Resume parsing is rule-based. Scanned PDFs (images) give no text, and the user is asked for a DOCX or pasted text.
