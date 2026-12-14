"""Pay stated in a job description's own text (not a model estimate): "Base Salary Range: $117,000 — $157,000 USD",
"$30.00 – $45.00 per hour", "Gehalt: 55.000 - 65.000 € brutto/Jahr", "CTC: 6-8 LPA".

Precision first. An amount is pay only when a pay word (salary, pay range, compensation, base, hourly rate, wage,
stipend, Gehalt, salaire, ...) sits in the same clause just before it, and no money-but-not-pay word (funding,
raised, revenue, valuation, bonus-only, sign-on, relocation, equipment / learning stipend, ...) is in that clause.
Ranges whose ends differ by more than 4x, and amounts outside sane yearly bounds, are dropped. When several ranges
are stated (pay zones by city, levels), the lowest low and highest high are kept, as the posting's full range.
"OTE" / "on target earnings" ranges are kept only when no base range is stated, and marked kind="ote".

extract(text, country) -> dict(lo, hi, currency, period, kind, snippet) or None. lo / hi are in the posted unit;
annual USD is computed by run.py with daily_match.pay (an explicit period, never guessed from the amount when stated).
"""
import re

_SYM = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "¥": "JPY", "₱": "PHP", "₩": "KRW", "zł": "PLN",
        "CA$": "CAD", "C$": "CAD", "A$": "AUD", "AU$": "AUD", "S$": "SGD", "SG$": "SGD", "NZ$": "NZD", "HK$": "HKD",
        "MX$": "MXN", "R$": "BRL", "US$": "USD", "USD$": "USD", "Rs.": "INR", "Rs": "INR", "R": "ZAR"}
_CODES = ("USD", "EUR", "GBP", "INR", "CAD", "AUD", "SGD", "CHF", "NZD", "PLN", "SEK", "NOK", "DKK", "JPY", "PHP",
          "AED", "MXN", "BRL", "ZAR", "HKD", "CZK", "HUF", "RON", "ILS", "MYR", "IDR", "KRW", "TRY", "SAR", "QAR")
# a plain "$" means the job country's dollar
_DOLLAR = {"CA": "CAD", "AU": "AUD", "SG": "SGD", "NZ": "NZD", "HK": "HKD", "MX": "MXN"}

_NUM = r"\d{1,3}(?:[,.  ' ]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?"
_CUR = (r"(?:CA\$|C\$|AU\$|A\$|SG\$|S\$|NZ\$|HK\$|MX\$|R\$|US\$|USD\$|\$|€|£|₹|¥|₱|₩|Rs\.?(?=\s?\d)|"
        r"\b(?:" + "|".join(_CODES) + r")\b)")
_MULT = r"(?:\s?(?:[kK]\b|K(?=\s|$|[^\w])|(?:thousand|million|mil|mn|M)\b|(?:lakhs?|lacs?|LPA|L\b|cr(?:ores?)?)))"
_AMT = r"(?:(?P<c@a>" + _CUR + r")\s?)?(?P<n@>" + _NUM + r")(?P<m@>" + _MULT + r")?(?:\s?(?P<c@b>" + _CUR + r"))?"
_SEP = r"[\s‑‐-]?(?:-|–|—|‑|‐|to|and|und|et|e|en|i|bis|à|a|y|tot|till|~)[\s‑‐-]?"
_RANGE = re.compile(_AMT.replace("@", "1") + r"(?:" + _SEP + _AMT.replace("@", "2") + r")?", re.I)

_PAY_CUE = re.compile(
    r"(?i)\b(?:salary|salaries|pay(?:\s+(?:range|rate|scale|band|transparency))?|compensation|comp\s+range|base|"
    r"wages?|hourly(?:\s+rate)?|rate\s+of\s+pay|pay\s+rate|stipend|remuneration|earn(?:ing)?s?|OTE|"
    r"on[-\s]target|ctc|package|annual(?:ly)?|per\s+(?:hour|annum|year|month)|starting\s+at|"
    r"gehalt|jahresgehalt|vergütung|bruttojahresgehalt|entgelt|salaire|rémunération|rémunéré|salario|"
    r"retribución|sueldo|salário|remuneração|stipendio|retribuzione|salaris|loon|wynagrodzenie|lön|lønn|løn|"
    r"palkka|plat|mzda|fizetés)\b")
_NOT_PAY = re.compile(
    r"(?i)\b(?:fund(?:ing|ed|raise)?|raised|series\s+[a-f]|invest(?:ors?|ment|ed)|valuation|valued|revenue|ARR|"
    r"GMV|AUM|assets|profit|budgets?|volume|costs?|spend(?:ing)?|benefits\s+of|savings|sales\s+of|turnover|market\s+cap|customers?|users|donat|grant(?:s|ed)?|"
    r"prize|award|sign[-\s]?on|signing|referral|relocation|equipment|learning|education(?:al)?|wellness|"
    r"home[-\s]office|internet|phone|gym|meal|lunch|travel|per\s+diem|reimburs|allowance|401\s?\(?k|"
    r"insurance|loan|fee|fees|price|pricing|deposit|cash\s+back|discount|tuition|bonus(?:es)?\s+of|"
    r"retention|spend|spent|worth|billion|bn|net\s+worth|portfolio|deals?|contracts?\s+worth|payments?|transactions|"
    r"utility|utilities|perks?|brex|card|coworking|co-working|commut\w*|remote[-\s]work|wifi|equity\s+of|additional|differential|contributions?|HSA|FSA|match(?:ing)?|"
    r"incentive|commission\s+of|bonus\s+(?:of|up\s+to)|credits?|waiv\w*|trial|test\s+task|paid\s+test)\b")
_OTE = re.compile(r"(?i)\b(?:OTE|on[-\s]target(?:\s+earnings)?|including\s+(?:bonus|commission)|total\s+(?:target\s+)?"
                  r"(?:cash|compensation)|variable)\b")
_PER = [("hour", re.compile(r"(?i)^\W{0,3}(?:/\s?h(?:ou)?r\b|/\s?hour|per\s+hour|an\s+hour|hourly|/hr|p/?h\b|"
                            r"pro\s+stunde|par\s+heure|por\s+hora|per\s+uur|i\s+timmen)")),
        ("day", re.compile(r"(?i)^\W{0,3}(?:/\s?day|per\s+day|a\s+day|daily|/\s?d\b|pro\s+tag|par\s+jour|day\s+rate)")),
        ("week", re.compile(r"(?i)^\W{0,3}(?:/\s?w(?:ee)?k|per\s+week|a\s+week|weekly)")),
        ("month", re.compile(r"(?i)^\W{0,3}(?:(?:gross|brutto|bruto|brut|net)\s+)?(?:/\s?mo(?:nth)?\b|per\s+month|a\s+month|monthly|p\.?\s?m\.?\b|"
                             r"pro\s*monat|im\s+monat|monatlich|/\s?monat|par\s+mois|mensuel|al\s+mes|por\s+mes|mensual|"
                             r"per\s+maand|miesięcznie|/\s?mies|i\s+månaden|kuukaudessa)")),
        ("year", re.compile(r"(?i)^\W{0,3}(?:/\s?y(?:ea)?r\b|/\s?year|per\s+(?:year|annum)|a\s+year|annual(?:ly)?|"
                            r"p\.?\s?a\.?\b|pa\b|yearly|/\s?jahr|pro\s+jahr|jährlich|(?:brutto\s*)?(?:pro\s*jahr|/\s*jahr|jährlich|p\.\s?a\.)|bruttojahres|"
                            r"par\s+an\b|annuel|brut\s+annuel|al\s+año|por\s+año|anual|per\s+jaar|rocznie|"
                            r"om\s+året|per\s+år|LPA|lpa|CTC)"))]
_PER_BEFORE = [("hour", re.compile(r"(?i)(?:hourly|per\s+hour|hour\s+rate|stundenlohn|taux\s+horaire)\W{0,30}$")),
               ("month", re.compile(r"(?i)(?:monthly|per\s+month|monatsgehalt|monatlich|mensuel|stipend)\W{0,30}$")),
               ("year", re.compile(r"(?i)(?:annual|yearly|per\s+year|jahresgehalt|bruttojahresgehalt|annuel|"
                                   r"\bctc\b|\bLPA\b)\W{0,30}$"))]
_CLAUSE_END = re.compile(r"(?<![A-Z])(?<!\d)[.!?;](?=\s+[A-Z])|\n|•|•|\s-\s(?=[A-Z])")
# sane yearly bounds per currency unit in USD terms are checked in run.py; here a coarse per-period check
_SANE = {"hour": (5, 1000), "day": (40, 5000), "week": (150, 20000), "month": (200, 2_000_000), "year": (3000, 5e9)}


def _num(s: str) -> float | None:
    s = s.replace(" ", "").replace(" ", "").replace("'", "").replace(" ", "")
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", s):          # thousands separators only
        return float(re.sub(r"[.,]", "", s))
    m = re.fullmatch(r"(\d{1,3}(?:[.,]\d{3})+)[.,](\d{1,2})", s)
    if m:                                                    # 55.000,00 / 55,000.00
        return float(re.sub(r"[.,]", "", m.group(1)) + "." + m.group(2))
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def _mult(m: str | None) -> float:
    if not m:
        return 1.0
    m = m.strip().lower()
    if m in ("k", "thousand"):
        return 1e3
    if m in ("m", "million", "mil", "mn"):
        return 1e6
    if m.startswith(("lakh", "lac", "lpa", "l")):
        return 1e5
    if m.startswith("cr"):
        return 1e7
    return 1.0


def _cur(tok: str | None, country: str | None) -> str | None:
    if not tok:
        return None
    t = tok.strip()
    if t.upper() in _CODES:
        return t.upper()
    if t == "$":
        return _DOLLAR.get(country or "", "USD")
    return _SYM.get(t) or _SYM.get(t.rstrip("."))


def _clause(text: str, a: int, b: int) -> tuple[str, str, str]:
    """(clause text before the match, the clause text after it) bounded by sentence / bullet / line ends."""
    left = text[max(0, a - 220):a]
    cut = [m.end() for m in _CLAUSE_END.finditer(left)]
    left = left[cut[-1]:] if cut else left
    right = text[b:b + 160]
    m = _CLAUSE_END.search(right)
    right = right[:m.start()] if m else right
    return left, right, left + text[a:b] + right


def candidates(text: str, country: str | None = None) -> list[dict]:
    out = []
    for m in _RANGE.finditer(text or ""):
        g = m.groupdict()
        c1 = g["c1a"] or g["c1b"]
        c2 = g["c2a"] or g["c2b"] if g.get("n2") else None
        codes = [x for x in (g["c1a"], g["c1b"], g.get("c2a"), g.get("c2b")) if x and x.strip().upper() in _CODES]
        cur = codes[0].strip().upper() if codes else _cur(c1 or c2, country)   # "$43,500 - $45,000 PLN" is PLN
        mul2 = _mult(g.get("m2")) if g.get("n2") else 1.0
        mul1 = _mult(g["m1"])
        lpa = any((x or "").strip().lower() in ("lpa", "l", "lakh", "lakhs", "lac", "lacs") for x in (g["m1"], g.get("m2")))
        if cur is None and lpa:
            cur = "INR"
        if cur is None:
            continue
        v1 = _num(g["n1"])
        v2 = _num(g["n2"]) if g.get("n2") else None
        if v1 is None:
            continue
        if v2 is not None and mul1 == 1.0 and mul2 > 1.0 and v1 < 1000:     # "$200-$220k"
            mul1 = mul2
        lo, hi = v1 * mul1, (v2 * mul2 if v2 is not None else None)
        left, right, clause = _clause(text, m.start(), m.end())
        if "$" in (c1 or c2 or ""):            # "CAD $94,500": the code before a bare dollar sign names it
            k = re.search(r"\b(" + "|".join(_CODES) + r")\s?$", left[-6:])
            if k:
                cur = k.group(1).upper()
        if max(mul1, mul2) >= 1e6 and cur != "INR":
            continue                           # "$14.2 million", "$1M budget": not a salary
        if cur in ("USD", "EUR", "GBP", "CHF", "CAD", "AUD", "SGD") and (hi or lo) > 2_000_000:
            continue
        if not _PAY_CUE.search(left[-140:] + " " + text[m.start():m.end()] + " " + right[:60]):
            continue
        if _NOT_PAY.search(left[-110:]) or _NOT_PAY.search(right[:40]):
            continue
        period = next((p for p, rx in _PER if rx.search(right)), None) or \
            next((p for p, rx in _PER_BEFORE if rx.search(left)), None)
        if lpa:
            period = "year"
        lm = left[-60:].lower()
        one = "up to" in lm or "bis zu" in lm or "jusqu" in lm or "hasta" in lm
        frm = re.search(r"(?i)(?:from|starting\s+(?:at|from)|ab|à\s+partir\s+de|a\s+partir\s+de|vanaf|desde|minimum|min\.?|at\s+least)\W*$",
                        left[-30:]) is not None or re.match(r"\s?\+", text[m.end():m.end() + 2] or "") is not None
        if hi is None:
            if one:
                lo, hi = None, lo
            elif frm:
                hi = None
            else:
                hi = lo
        if lo is not None and hi is not None and lo > hi:
            lo, hi = hi, lo
        if lo is not None and hi is not None and lo > 0 and hi / lo > 4:
            continue
        ref = hi if hi is not None else lo
        if not ref or ref <= 0:
            continue
        if re.search(r"(?i)stipend|allowance|budget", right[:60]) and _NOT_PAY.search(right[:60]):
            continue                  # "$100/month utility stipend", "$500 learning budget"
        if period is None:            # no stated unit: plausible yearly or hourly magnitudes only (pay.py rules later)
            if ref < 1000 and not re.search(r"(?i)\b(?:rate|hourly|hour|stunde|heure|hora|uur)\b", left[-80:]):
                continue              # a bare "$150": hourly? weekly? a perk? -- not precise enough
            period = "auto"
        else:
            a, b = _SANE[period]
            if period != "month" and not (a <= ref <= b * (1 if cur in ("USD", "EUR", "GBP", "CHF", "CAD", "AUD") else 1e4)):
                continue
        kind = "ote" if _OTE.search(clause) and not re.search(r"(?i)\bbase\b", left[-80:]) else "base"
        out.append({"lo": lo, "hi": hi, "currency": cur, "period": period, "kind": kind,
                    "snippet": (left[-80:] + "[[" + text[m.start():m.end()] + "]]" + right[:40]).replace("\n", " ")})
    return out


def extract(text: str, country: str | None = None) -> dict | None:
    """The posting's stated pay, or None. Several stated ranges (zones, levels) -> lowest low, highest high, in one
    currency and period (the first range's); base ranges win over OTE ones."""
    cs = candidates(text, country)
    if not cs:
        return None
    base = [c for c in cs if c["kind"] == "base"] or cs
    first = base[0]
    same = [c for c in base if c["currency"] == first["currency"] and c["period"] == first["period"]]
    los = [c["lo"] for c in same if c["lo"] is not None]
    his = [c["hi"] for c in same if c["hi"] is not None]
    return {"lo": min(los) if los else None, "hi": max(his) if his else None, "currency": first["currency"],
            "period": first["period"], "kind": first["kind"], "n": len(same), "snippet": first["snippet"]}
