"""Rule-based resume parsing for eval/users/*.txt files (C7, no LLM).

File format: `key: value` header lines (user_id, stage, country, target, source) until the first blank line, then a
plain-text resume. Sections are found by heading words; inside a section, an entry starts on any non-bullet line and
bullets ("- ", "* ", "•") attach to the latest entry. Date ranges like "Oct 2026 – Present", "2025 – May 2026" or
"2023 – 2027" are parsed into (start, end) as fractional years.
"""
import re
from dataclasses import dataclass, field
from datetime import date

TODAY = date(2026, 12, 8)
TODAY_Y = TODAY.year + (TODAY.month - 1) / 12 + (TODAY.day - 1) / 365

SECTION_PATTERNS = [  # (section, heading regex); a heading is a short line that matches one of these
    ("education", r"education|academic"),
    ("skills", r"(technical )?skills|technologies|tech stack|competencies|tools"),
    ("experience", r"(work |professional )?experience|employment|work history|internships?|positions? of responsibility"),
    ("projects", r"projects?|selected work|portfolio"),
    ("achievements", r"achievements?|awards?|honou?rs|publications?|research|open source|certifications?|extracurricular"),
]
_HEAD_RE = [(s, re.compile(rf"^\s*({p})\s*:?\s*$", re.I)) for s, p in SECTION_PATTERNS]

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_POINT = rf"(?:{_MON}\s+)?(?:19|20)\d\d|present|current|now|ongoing|today"
DATE_RANGE_RE = re.compile(rf"(?P<a>{_POINT})\s*(?:–|—|-|to|until)\s*(?P<b>{_POINT})", re.I)
SINGLE_DATE_RE = re.compile(rf"(?P<a>(?:{_MON}\s+)?(?:19|20)\d\d)", re.I)
BULLET_RE = re.compile(r"^\s*(?:[-*•▪◦]|\d+\.)\s+")


def _point(s: str, is_end: bool) -> float:
    s = s.strip().lower()
    if s in ("present", "current", "now", "ongoing", "today"):
        return TODAY_Y
    m = re.match(rf"(?:({_MON})\s+)?((?:19|20)\d\d)", s)
    year = int(m.group(2))
    if m.group(1):
        return year + (MONTHS[m.group(1)[:3]] - 1) / 12 + (1 / 12 if is_end else 0)  # end month counts in full
    return year + 0.5  # year only: assume mid-year (unbiased for both starts and graduations)


def parse_dates(line: str):
    """Return (start, end, ongoing, span) in fractional years, or None if the line has no date."""
    m = DATE_RANGE_RE.search(line)
    if m:
        a, b = _point(m.group("a"), False), _point(m.group("b"), True)
        ongoing = m.group("b").strip().lower() in ("present", "current", "now", "ongoing", "today")
        return min(a, b), max(a, b), ongoing, m.span()
    m = SINGLE_DATE_RE.search(line)
    if m:
        a = _point(m.group("a"), False)
        return a, a, False, m.span()
    return None


@dataclass
class Entry:
    section: str
    header: str
    bullets: list = field(default_factory=list)
    start: float | None = None
    end: float | None = None
    ongoing: bool = False

    @property
    def text(self) -> str:
        return "\n".join([self.header] + self.bullets)

    @property
    def org(self) -> str:
        return re.split(r"[,|]", self.header, maxsplit=1)[0].strip()


@dataclass
class Resume:
    header: dict
    sections: dict          # section -> list[Entry]
    preamble: str = ""


def parse_header(lines):
    """`key: value   (comment)` lines until the first blank line. Comments in parentheses are kept separately."""
    hdr, i = {}, 0
    for i, ln in enumerate(lines):
        if not ln.strip():
            return hdr, i + 1
        m = re.match(r"^\s*([a-z_]+)\s*:\s*(.*)$", ln)
        if not m:
            return hdr, i
        key, val = m.group(1).lower(), m.group(2).strip()
        cm = re.match(r"^(.*?)\s{2,}\((.*)\)\s*$", val) or re.match(r"^(\S+)\s+\((.*)\)\s*$", val)
        if cm and key in ("stage", "country", "user_id"):
            val, hdr[key + "_note"] = cm.group(1).strip(), cm.group(2).strip()
        hdr[key] = val
    return hdr, len(lines)


def section_of(line: str):
    if len(line) > 40 or BULLET_RE.match(line):
        return None
    for s, rx in _HEAD_RE:
        if rx.match(line):
            return s
    return None


def parse_resume(text: str) -> Resume:
    lines = text.replace("\r\n", "\n").split("\n")
    hdr, start = parse_header(lines)
    sections: dict = {s: [] for s, _ in SECTION_PATTERNS}
    cur, pre = None, []
    for ln in lines[start:]:
        if not ln.strip():
            continue
        s = section_of(ln)
        if s:
            cur = s
            continue
        if cur is None:
            pre.append(ln)
            continue
        entries = sections[cur]
        if BULLET_RE.match(ln):
            if not entries:
                entries.append(Entry(cur, ""))
            entries[-1].bullets.append(BULLET_RE.sub("", ln).strip())
        elif cur in ("skills", "achievements"):
            entries.append(Entry(cur, ln.strip()))          # one line = one entry (category: items)
        else:
            e = Entry(cur, ln.strip())
            d = parse_dates(ln)
            if d:
                e.start, e.end, e.ongoing, _ = d
            entries.append(e)
    return Resume(hdr, sections, "\n".join(pre))


def load(path: str) -> Resume:
    with open(path, encoding="utf-8") as f:
        return parse_resume(f.read())
