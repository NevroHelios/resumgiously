"""C16 layer 2: per-domain override table (overrides.tsv) applied before the generic rules.

A row matches when its regex hits the title and its scope holds (domain from domains.py, or the company name matching
one of the COMPANY regexes below). First matching row wins.
  fixed -> the row's level is final.
  base  -> the matched words are cut out of the title and the generic rules (rules.py) run on the rest; if they find
           a cue it decides (so "Senior Account Manager" = senior, "Junior Account Manager" = entry), else row level.
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass

from . import rules

HERE = os.path.dirname(__file__)
TABLE = os.path.join(HERE, "overrides.tsv")

COMPANY = {
    "BANK": r"j\.?\s?p\.?\s?morgan|jpmorgan|goldman|morgan stanley|\bciti(group|bank)?\b|barclays|deutsche bank|\bubs\b|"
            r"credit suisse|\bbny\b|bank of new york|wells fargo|bank of america|\bbofa\b|hsbc|blackrock|state street|nomura|"
            r"jefferies|lazard|evercore|\brbc\b|^td\b|\btd (securities|bank)|\bbmo\b|scotiabank|bnp paribas|soci[ée]t[ée] g[ée]n[ée]rale|"
            r"natixis|macquarie|mizuho|\bsmbc\b|santander|lloyds|natwest|standard chartered|investment bank|\bbank\b|"
            r"\bbanque\b|bancorp|capital markets|\bsecurities\b|houlihan|moelis|piper sandler|raymond james|rothschild",
    "CONSULT": r"mckinsey|boston consulting|\bbcg\b|\bbain\b|deloitte|accenture|\bpwc\b|pricewaterhouse|\bkpmg\b|\bey\b|"
               r"ernst & young|oliver wyman|capgemini|kearney|roland berger|booz|strategy&|simon-kucher|alvarez|"
               r"guidehouse|protiviti|consult",
    "MBB": r"mckinsey|boston consulting|\bbcg\b|bain & company|bain and company",
    "LAW": r"\bllp\b|law (firm|group|office)|\blaw\b|solicitors|attorneys|rechtsanw|advoka|avocats|abogados|advogados|kanzlei",
}
COMPANY_RE = {k: re.compile(v, re.I) for k, v in COMPANY.items()}
_ROMAN = {"ii": 2, "iii": 3, "iv": 3}


@dataclass
class Row:
    id: str
    rx: re.Pattern
    mode: str
    level: int
    conf: float
    domains: frozenset
    companies: tuple
    any_scope: bool


def load(path: str = TABLE) -> list[Row]:
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith("#")]
    for r in csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE):
        scope = (r["scope"] or "*").strip()
        doms, comps = set(), []
        for s in scope.split("|"):
            if s.startswith("domain:"):
                doms.add(s[7:])
            elif s.startswith("company:"):
                comps.append(s[8:])
                if s[8:] not in COMPANY:
                    raise ValueError(f"override {r['id']}: unknown company key {s[8:]}")
        if r["mode"] not in ("fixed", "base"):
            raise ValueError(f"override {r['id']}: bad mode {r['mode']}")
        rows.append(Row(r["id"], re.compile(r["pattern"], re.I), r["mode"], int(r["level"]), float(r["conf"]),
                        frozenset(doms), tuple(comps), scope == "*"))
    return rows


def _in_scope(row: Row, domain: str | None, company: str | None) -> bool:
    if row.any_scope:
        return True
    if domain in row.domains:
        return True
    return any(COMPANY_RE[k].search(company or "") for k in row.companies)


def apply(title: str, domain: str | None, company: str | None, table: list[Row]):
    """-> (level, conf, row_id, masked_title) or None. `title` should already be rules.norm_title()'d."""
    for row in table:
        m = row.rx.search(title)
        if not m or not _in_scope(row, domain, company):
            continue
        level = row.level
        if row.id == "ladder_roman":
            level = _ROMAN.get(m.group(1).lower(), row.level)
        masked = title[:m.start()] + " " + title[m.end():]
        hits = rules.title_cues(masked)
        if row.mode == "fixed":
            low = [h for h in hits if h[0] in ("intern", "entry")]
            if low:     # "Trainee Store Manager": the trainee word still wins over a fixed ladder rung
                lv, c = rules.combine(low)
                return lv, min(c, row.conf), row.id, masked
            return level, row.conf, row.id, masked
        lv, c = rules.combine(hits)
        if lv is not None:
            return lv, min(c, max(row.conf, 0.75)), row.id, masked
        return level, row.conf, row.id, masked
    return None
