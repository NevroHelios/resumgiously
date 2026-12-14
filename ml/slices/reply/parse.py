"""C13 reply understanding, rules first: parse_reply(text, context=None) -> dict.

Output (stable interface; a future local-LLM path must return the same shape):
  {"intent":    like | apply | not_interested | more_like_this | stop | question | other,
   "reason":    company | role | level | location | pay | other | None   (only for not_interested),
   "targets":   {"company": str|None, "archetype": [hint words], "level": {"direction": "too_senior"|"too_junior"}|None,
                 "location": {"remote_only": bool, "place": str|None}|None, "pay": {"amount": float, "unit": str}|None},
   "sentiment": float in [-1, 1], "confidence": float in [0, 1], "source": "rules" | "llm"}

`context` is the match the user replied to (WhatsApp keeps the quoted message): {"company": ..., "title": ...}. It is
how "never again" or "not that company" gets a company name.

LLM fallback: no LLM runs here. `set_llm_fallback(fn)` registers fn(text, context, rules_result) -> dict (same shape);
it is called only when the rules' confidence is below LLM_MIN_CONF (mostly intent "other"). `llm_prompt()` builds the
strict-JSON prompt a local model would get. Without a registered fn, the rules' answer stands.
"""
import re
import unicodedata

from ml.slices.reply import lexicon as L

INTENTS = ("like", "apply", "not_interested", "more_like_this", "stop", "question", "other")
REASONS = ("company", "role", "level", "location", "pay", "other")
LLM_MIN_CONF = 0.5
_LLM = None


def set_llm_fallback(fn):
    """fn(text, context, rules_result) -> dict with the parse_reply shape, or None to keep the rules' answer."""
    global _LLM
    _LLM = fn


def llm_prompt(text: str, context: dict | None = None) -> str:
    """Prompt for a local instruction model with a strict JSON answer (for the fallback hook; not run here)."""
    ctx = context or {}
    return ("You classify a job seeker's WhatsApp reply to a job match. Languages: English, Hinglish, German.\n"
            f"Match: {ctx.get('title') or '?'} at {ctx.get('company') or '?'}\nReply: {text!r}\n"
            "Answer with JSON only: {\"intent\": one of " + "|".join(INTENTS) +
            ", \"reason\": one of " + "|".join(REASONS) + " or null (only when intent is not_interested), "
            "\"company\": string or null, \"sentiment\": number in [-1,1]}")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").replace("’", "'").replace("`", "'")
    return re.sub(r"\s+", " ", t).strip()


def _company_key(s: str) -> str:
    return re.sub(r"[^\w]+", "", (s or "").lower())


def _mentions(text: str, company: str | None) -> bool:
    if not company:
        return False
    k = _company_key(company)
    if len(k) < 2:
        return False
    return k in _company_key(text) or any(_company_key(w) == k for w in re.findall(r"[\w']+", text))


def _reasons(t: str, neg: bool, ctx_company: str | None) -> dict:
    """reason -> strength (2 = self-negating cue, 1 = plain word + negation present)."""
    out = {}
    named = _mentions(t, ctx_company)
    if L.COMPANY_SELF.search(t) or (named and neg):
        out["company"] = 2
    elif L.COMPANY_WORD.search(t) and neg:
        out["company"] = 1
    for name, self_rx, word_rx in (("pay", L.PAY_SELF, L.PAY_WORD), ("level", L.LEVEL_SELF, L.LEVEL_WORD),
                                   ("location", L.LOCATION_SELF, L.LOCATION_WORD), ("role", L.ROLE_SELF, L.ROLE_WORD)):
        if self_rx.search(t):
            out[name] = 2
        elif neg and word_rx.search(t):
            out[name] = 1
    return out


# when several reasons fire at the same strength: the more specific one wins ("sales job" says role, but
# "15k stipend? no way" is about pay even though "job" is a role word)
_PRIORITY = ("company", "pay", "level", "location", "role")


def _pick_reason(rs: dict) -> str:
    if not rs:
        return "other"
    best = max(rs.values())
    return next(r for r in _PRIORITY if rs.get(r) == best)


def _targets(t: str, ctx: dict, reason: str | None, named: bool) -> dict:
    tg = {"company": None, "archetype": [], "level": None, "location": None, "pay": None}
    if named or reason == "company":
        tg["company"] = ctx.get("company")
    tg["archetype"] = sorted({m.group(0).lower() for m in L.ARCH_HINT.finditer(t)})
    if reason == "level" or L.LEVEL_SELF.search(t):
        d = "too_junior" if L.LEVEL_DOWN.search(t) else ("too_senior" if L.LEVEL_UP.search(t) else None)
        tg["level"] = {"direction": d}
    if reason == "location" or L.LOCATION_SELF.search(t):
        p = L.PLACE.search(t)
        tg["location"] = {"remote_only": bool(L.REMOTE_ONLY.search(t)), "place": p.group(0).lower() if p else None}
    if reason == "pay" or L.PAY_WORD.search(t):
        m = next((m for m in L.PAY_AMOUNT.finditer(t) if m.group(1) or m.group(3)), None)
        if m:
            amt = float(m.group(2).replace(",", "."))
            unit = (m.group(3) or m.group(1) or "").lower()
            tg["pay"] = {"amount": amt * (1000 if unit == "k" else 1), "unit": "lpa" if unit in ("l", "lakh", "lakhs", "lpa")
                         else ("eur" if unit in ("€", "eur", "euro") else unit or None)}
    return tg


def _sentiment(t: str, intent: str) -> float:
    pos = len(L.LIKE.findall(t)) + len(L.APPLY.findall(t))
    neg = len(L.NEG.findall(t))
    base = {"like": 0.6, "apply": 0.8, "more_like_this": 0.7, "not_interested": -0.6, "stop": -0.2,
            "question": 0.1, "other": 0.0}[intent]
    return float(max(-1.0, min(1.0, base + 0.15 * (pos - neg))))


def parse_rules(text: str, context: dict | None = None) -> dict:
    ctx = context or {}
    t = normalize(text)
    tl = t.lower()
    neg = bool(L.NEG.search(tl)) and not L.MORE.search(tl)
    rs = _reasons(tl, neg, ctx.get("company"))
    named = _mentions(tl, ctx.get("company"))
    intent, reason, conf = "other", None, 0.3
    is_q = tl.endswith("?") or (bool(L.QWORD_HI_END.search(tl)))
    if not tl:
        pass
    elif L.MORE.search(tl):
        intent, conf = "more_like_this", 0.9
    elif is_q and not (neg and rs):
        intent, conf = "question", 0.85
    elif L.STOP.search(tl) and not ({"company", "role"} & set(rs)):
        intent, conf = "stop", 0.9
    elif L.APPLY.search(tl) and not L.APPLY_NEG.search(tl) and not (neg and rs):
        intent, conf = "apply", 0.9
    elif neg or rs:
        intent, reason = "not_interested", _pick_reason(rs)
        conf = 0.9 if rs else 0.7
    elif L.LIKE.search(tl):
        intent, conf = "like", 0.85
    elif L.QWORD_START.search(tl):
        intent, conf = "question", 0.6
    return {"intent": intent, "reason": reason, "targets": _targets(tl, ctx, reason, named),
            "sentiment": round(_sentiment(tl, intent), 2), "confidence": conf, "source": "rules"}


def _coerce(d: dict, fallback: dict) -> dict:
    """Validate an LLM answer against the schema; anything off -> keep the rules' answer."""
    try:
        intent = d["intent"]
        if intent not in INTENTS:
            return fallback
        reason = d.get("reason") if intent == "not_interested" else None
        if intent == "not_interested" and reason not in REASONS:
            reason = "other"
        out = dict(fallback, intent=intent, reason=reason, source="llm",
                   sentiment=float(max(-1, min(1, d.get("sentiment", fallback["sentiment"])))),
                   confidence=float(d.get("confidence", 0.7)))
        if d.get("company"):
            out["targets"] = dict(fallback["targets"], company=d["company"])
        return out
    except (KeyError, TypeError, ValueError):
        return fallback


def parse_reply(text: str, context: dict | None = None) -> dict:
    r = parse_rules(text, context)
    if _LLM is not None and r["confidence"] < LLM_MIN_CONF:
        ans = _LLM(text, context, r)
        if ans:
            return _coerce(ans, r)
    return r
