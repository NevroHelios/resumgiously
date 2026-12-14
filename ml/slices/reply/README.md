# reply (C13): WhatsApp reply understanding, rules first

```
uv run python -m ml.slices.reply.run --eval                       # accuracy on both eval sets -> ml/slices/reply/eval/reply_eval.json
uv run python -m ml.slices.reply.run --dev --inbox inbox.jsonl    # inbound replies -> features/dev/replies_<day>.parquet
uv run python -m pytest -q ml/slices/reply/tests                  # 16 tests, ~1 s
```
No LLM runs. There is no cloud LLM, and the GPU is busy labelling, so C13 starts as rules. A local model can be
plugged in later behind the same interface.

## Interface
`parse.parse_reply(text, context=None) -> dict`
- `context` is the match being replied to (`{"company", "title"}`). WhatsApp keeps the quoted message, and this is
  how "never again" or "not that company" gets a company name.
- Output:
  - `intent`: `like | apply | not_interested | more_like_this | stop | question | other`
  - `reason`: `company | role | level | location | pay | other`; set only for `not_interested`
  - `targets`:
    - `company`
    - `archetype`: role hint words
    - `level`: `{direction: too_senior | too_junior}`
    - `location`: `{remote_only, place}`
    - `pay`: `{amount, unit}`
  - `sentiment` in [-1, 1], `confidence`, `source`
- **LLM fallback hook:** `set_llm_fallback(fn)` registers `fn(text, context, rules_result) -> dict`.
  - It is called only when the rules' confidence is below 0.5, which in practice means intent `other`.
  - Its answer is schema-checked. If it is invalid, the rules' answer stands.
  - `llm_prompt()` builds the strict-JSON prompt.

## Method
Cue lexicons are in `lexicon.py`: English, Hinglish (romanised Hindi) and basic German. Decisions are made in a fixed
order:
1. `more_like_this`
2. `question`: the reply ends in "?" or a Hindi question word, and it is not a negated reason ("15k stipend? no way" is
   a pay rejection, not a question).
3. `stop`, unless the reply names a company or a role ("Infosys mat bhejo" is a company rejection).
4. `apply`
5. `not_interested`, triggered by a negation or a self-negating reason cue such as "too far", "unpaid" or
   "overqualified".
6. `like`
7. `other`

**Reasons:**
- A self-negating cue counts 2.
- A plain reason word ("salary", "sales", "remote") counts 1, and only when the reply also has a negation.
- On a tie, priority is company > pay > level > location > role.

## Output table `replies` (added to `contracts.py`)
- Columns: `user_id, uid, date, intent, reason, company, raw`. It is append-only, and a re-run does not add duplicates.
- **Tying a reply to a job:**
  1. by `uid`, if the inbox row has one;
  2. else by `position`, looked up in that day's `impressions`;
  3. else to the user's most recent shown job whose company the reply names;
  4. else `uid` stays null. Stop and question replies need no job.

## Eval

| set | n | intent acc | intent + reason acc | abstain (`other`) | acc when answered | company extraction |
|---|---|---|---|---|---|---|
| `eval/replies/replies_eval.jsonl` (written first, rules built against it) | 116 (64 EN / 28 Hinglish / 24 DE) | 1.000 | 1.000 (0.983 on the first pass) | 0 | 1.000 | 15/15 |
| `eval/replies/replies_holdout.jsonl` (written after the rules, **not tuned on**) | 44 (22 / 11 / 11) | 0.659 | **0.636** | 0.295 | **0.903** | 2/4 |

- **Read the holdout row, not the dev row.**
  - I wrote both sets and the rules, so even the holdout is optimistic compared with real users.
  - Holdout errors: 13 of the 16 are abstentions (`other`), which is exactly the traffic the LLM hook is for. Examples:
    "I interviewed there and they ghosted me", "meh", "rehne do", "Passt perfekt", "aur bhejo aise jobs".
  - Holdout errors: 3 are wrong answers:
    - "ab mat bhejna, job mil gayi" is read as a role rejection instead of stop;
    - "these are good, keep them coming" is read as like instead of more;
    - "Führungsposition, zu hoch" is read as not_interested/other instead of level.
  - Holdout by language: DE 6/11, Hinglish 7/11, EN 15/22.
- Both eval sets have 9–15 examples per class, so per-class numbers are ±15 points.
- In the persona simulation, the parser reads the simulator's reply templates with 0.85 accuracy, and its misses
  propagate into the feedback loop.

## Gaps / next
- **Distill (P2):** once real replies exist, label about 500, train a small classifier (char n-gram LR) and keep the
  rules as features. Until then, route the abstentions to the local-LLM hook once the GPU is free.
- Company names that are not in `context` are not extracted, and neither are nicknames.
- **Not handled:** multi-intent replies ("applied to #1, #3 is too senior") and position references inside the text
  ("the second one").
- `targets` (level direction, remote_only, pay amount) are returned but not stored in `replies`. The contract has only
  `reason`. Feedback infers the direction from the job instead.
