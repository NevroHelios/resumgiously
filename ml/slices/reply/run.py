"""C13 reply understanding CLI (rules first, no LLM call).

  uv run python -m ml.slices.reply.run --eval                     # accuracy on eval/replies/{replies_eval,replies_holdout}.jsonl
  uv run python -m ml.slices.reply.run --dev --inbox inbox.jsonl  # parse inbound replies -> features/dev/replies_<day>.parquet

Inbox rows (JSONL or parquet): {"user_id", "text", "date"?, "uid"?, "position"?}. A reply is tied to a shown job by
`uid` if given, else by `position` (the n-th match shown to that user on that date, from `impressions`), else by the
user's most recent impression when the reply names its company. The job's company/title (corpus) is the parser's
context. Output rows are appended to `replies` (same (user_id, uid, raw, date) is not written twice).
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import date as _date

import polars as pl

from ml.core import contracts
from ml.slices.reply.parse import parse_reply

EVAL_FILES = {"dev (hand-written, rules built on it)": "eval/replies/replies_eval.jsonl",
              "holdout (written after the rules, untuned)": "eval/replies/replies_holdout.jsonl"}


# ---------------------------------------------------------------- eval
def evaluate(rows: list[dict]) -> dict:
    n = len(rows)
    c = Counter()
    per_lang, per_intent, confusion = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), Counter()
    for r in rows:
        p = parse_reply(r["text"], r.get("context"))
        it_ok = p["intent"] == r["intent"]
        full_ok = it_ok and (r["intent"] != "not_interested" or p["reason"] == r["reason"])
        c["intent"] += it_ok
        c["full"] += full_ok
        c["abstain"] += p["intent"] == "other"
        if p["intent"] != "other":
            c["answered"] += 1
            c["answered_ok"] += full_ok
        if r.get("company"):
            c["co_n"] += 1
            c["co_ok"] += (p["targets"]["company"] or "").lower() == r["company"].lower()
        per_lang[r.get("lang", "?")][0] += full_ok
        per_lang[r.get("lang", "?")][1] += 1
        per_intent[r["intent"]][0] += full_ok
        per_intent[r["intent"]][1] += 1
        if not full_ok:
            confusion[(f"{r['intent']}/{r['reason']}", f"{p['intent']}/{p['reason']}")] += 1
    return {"n": n, "intent_acc": round(c["intent"] / n, 3), "intent_reason_acc": round(c["full"] / n, 3),
            "abstain_rate": round(c["abstain"] / n, 3),
            "acc_when_answered": round(c["answered_ok"] / max(c["answered"], 1), 3),
            "company_extraction": f"{c['co_ok']}/{c['co_n']}",
            "per_lang": {k: f"{a}/{b}" for k, (a, b) in sorted(per_lang.items())},
            "per_intent": {k: f"{a}/{b}" for k, (a, b) in sorted(per_intent.items())},
            "errors": [f"{g} -> {p} x{k}" for (g, p), k in confusion.most_common()]}


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------- inbox -> replies
def job_context(uids: list[str], dev: bool) -> dict:
    if not uids:
        return {}
    j = (pl.scan_parquet(contracts.corpus_path(dev)).select("uid", "company", "title")
         .filter(pl.col("uid").is_in(list(set(uids)))).collect())
    return {u: {"company": c, "title": t} for u, c, t in j.iter_rows()}


def resolve_uids(inbox: pl.DataFrame, imp: pl.DataFrame | None) -> pl.DataFrame:
    """Fill uid from (user_id, date, position) via impressions; leaves null when not resolvable."""
    if "uid" not in inbox.columns:
        inbox = inbox.with_columns(pl.lit(None, pl.String).alias("uid"))
    if imp is None or imp.height == 0 or "position" not in inbox.columns:
        return inbox
    shown = imp.select("user_id", pl.col("shown_at").dt.date().cast(pl.String).alias("date"),
                       pl.col("position").cast(pl.Int64), pl.col("uid").alias("uid_imp"))
    shown = shown.unique(["user_id", "date", "position"], keep="last")
    return (inbox.with_columns(pl.col("position").cast(pl.Int64))
            .join(shown, on=["user_id", "date", "position"], how="left")
            .with_columns(pl.coalesce("uid", "uid_imp").alias("uid")).drop("uid_imp"))


def parse_inbox(inbox: pl.DataFrame, ctx: dict, last_shown: dict | None = None) -> pl.DataFrame:
    """inbox rows (user_id, text, date, uid) -> `replies` rows. last_shown: user_id -> [uid, ...] most recent first,
    used to tie a reply that names a company to the shown job of that company."""
    rows = []
    for r in inbox.iter_rows(named=True):
        uid = r.get("uid")
        if uid is None and last_shown:
            for cand in last_shown.get(r["user_id"], []):
                co = (ctx.get(cand) or {}).get("company")
                if co and co.lower() in (r["text"] or "").lower():
                    uid = cand
                    break
        p = parse_reply(r["text"], ctx.get(uid) if uid else None)
        rows.append({"user_id": str(r["user_id"]), "uid": uid, "date": r.get("date") or _date.today().isoformat(),
                     "intent": p["intent"], "reason": p["reason"], "company": p["targets"]["company"],
                     "raw": r["text"]})
    return pl.DataFrame(rows, schema=contracts.SCHEMAS["replies"])


def append_replies(new: pl.DataFrame, day=contracts.DAY, dev=False) -> tuple[str, int]:
    p = contracts.path("replies", day, dev)
    if os.path.exists(p):
        old = contracts.validate(pl.read_parquet(p), "replies")
        new = new.join(old.select("user_id", "uid", "raw", "date"), on=["user_id", "uid", "raw", "date"], how="anti",
                       nulls_equal=True)
        out = pl.concat([old, new])
    else:
        out = new
    contracts.write(out, "replies", day, dev)
    return p, new.height


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--day", default=contracts.DAY)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--inbox", help="JSONL or parquet of inbound replies")
    a = ap.parse_args(argv)
    if a.eval or not a.inbox:
        out = {name: evaluate(load_jsonl(p)) for name, p in EVAL_FILES.items() if os.path.exists(p)}
        print(json.dumps(out, indent=1, ensure_ascii=False))
        os.makedirs("ml/slices/reply/eval", exist_ok=True)
        with open("ml/slices/reply/eval/reply_eval.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
    if a.inbox:
        inbox = (pl.read_parquet(a.inbox) if a.inbox.endswith(".parquet")
                 else pl.DataFrame(load_jsonl(a.inbox), infer_schema_length=None))
        if "date" not in inbox.columns:
            inbox = inbox.with_columns(pl.lit(_date.today().isoformat()).alias("date"))
        ip = contracts.path("impressions", a.day, a.dev)
        imp = pl.read_parquet(ip) if os.path.exists(ip) else None
        inbox = resolve_uids(inbox.with_columns(pl.col("user_id").cast(pl.String)), imp)
        last = {}
        if imp is not None:
            for u, g in imp.sort("shown_at", descending=True).group_by("user_id", maintain_order=True):
                last[u[0]] = g["uid"].to_list()
        uids = [u for u in inbox["uid"].to_list() if u] + [x for v in last.values() for x in v]
        rep = parse_inbox(inbox, job_context(uids, a.dev), last)
        p, n = append_replies(rep, a.day, a.dev)
        print(f"[reply] wrote {p} (+{n} rows)")
        print(rep.group_by("intent", "reason").len().sort("len", descending=True))


if __name__ == "__main__":
    main()
