"""Header-regex section splitter (C2 step 1).

split_sections(text) -> list[(start, end, section)] covering the whole text. Text before the first header is "other".
Works on newline-structured JDs (ATS, Indeed, Trudvsem, HRMOS) and on EURES-style glued text where headers are
bold (**Aufgaben**), end in a colon ("Wymagania: ...") or are glued to the next word ("atribuiçõesExecutar").
"""
import bisect
import re

from .lexicon import CJK, LATIN, NICE_HINT, SECTION_ORDER, STRICT
from .textutil import lower_same_len

_NOT_LOWER_AFTER = r"(?!(?-i:[a-zß-öø-ÿа-яё0-9]))"   # header may be glued to an Uppercase word, never to a lowercase one


def _group(sec):
    latin = "|".join(LATIN[sec])
    cjk = "|".join(CJK[sec])
    return f"(?P<{sec}>(?:{latin}){_NOT_LOWER_AFTER}|{cjk})"


HDR_RE = re.compile("(?i)" + "|".join(_group(s) for s in SECTION_ORDER))
# Fast variant for pre-lowercased text: no IGNORECASE; the "not glued to a lowercase word" check is done on the
# original text after the match (see find_headers).
HDR_LOW_RE = re.compile("|".join(f"(?P<{s}>{'|'.join(LATIN[s])}|{'|'.join(CJK[s])})" for s in SECTION_ORDER))
_LOWER_NEXT = re.compile(r"[a-zß-öø-ÿа-яё0-9]")
# Fallback when the first alternative is glued to a lowercase word: retry with the look-ahead inside the group so
# the regex backtracks to a longer alternative ("aufgaben" -> "aufgabenschwerpunkte").
HDR_LOW_BT_RE = re.compile("|".join(
    f"(?P<{s}>(?:{'|'.join(LATIN[s])})(?![a-zß-öø-ÿа-яё0-9])|{'|'.join(CJK[s])})" for s in SECTION_ORDER))
STRICT_RE = re.compile("(?i)(?:" + "|".join(STRICT) + ")")
CJK_RE = re.compile("(?:" + "|".join(p for v in CJK.values() for p in v) + ")")
NICE_HINT_RE = re.compile("(?i)" + NICE_HINT)
PREFIX_JUNK = re.compile(r"^[\s#*_>\-–—•·■□◆◇●○▼▶►▪◎★☆【\[<＜(（0-9０-９.)）:：、・|\\]*$")
BULLET = re.compile(r"^\s*(?:[-–•·▪◦]|\*(?!\*)|\d+[.)])\s")
REST_JUNK = re.compile(r"[\s*_:：】\]>＞)）#\\|]+")
COLON_NEXT = re.compile(r"^[\s*_\\】\]）)]*[:：?？]")   # "Requirements:" and "Was sind Ihre Aufgaben?"
SENT_END = ".!?;:)]*>》」】"
GLUE_NEXT = "-•*–·"


def _accept(text, m, strict, cjk):
    s, e = m.start(), m.end()
    first = text[s]
    prev = text[s - 1] if s > 0 else "\n"
    # word-boundary on the left: allow camel glue "WordSposób" (lower -> Upper), reject "prerequirements"
    if prev.isalnum() and not (prev.islower() and first.isupper()) and not cjk:
        return False
    ls = text.rfind("\n", 0, s) + 1
    le = text.find("\n", e)
    le = len(text) if le < 0 else le
    prefix, rest = text[ls:s], text[e:le]
    rest_clean = REST_JUNK.sub(" ", rest).strip()
    colon = bool(COLON_NEXT.match(rest))
    line_start = bool(PREFIX_JUNK.match(prefix))
    if cjk:
        if not line_start:
            return False
        return colon or len(rest_clean) <= 12 or rest.lstrip().startswith(("】", "]", "）", ")"))
    if line_start:
        if not rest_clean or colon:
            return True
        if strict:
            return False
        # "What you'll do as a Physical Therapist" -- short header line, no sentence end
        return len(rest_clean) <= 40 and not rest_clean.endswith((".", ",", ";")) and len(rest_clean.split()) <= 6
    # bold header in glued text:  **Aufgaben**  /  ...%**Voraussetzungen***
    if prefix.endswith("**") and (rest.startswith("**") or colon):
        return True
    # short line with up to 3 leading words: "Your Key Responsibilities", "Minimum Qualifications"
    if (not strict and not BULLET.match(prefix) and len(prefix.split()) <= 3 and len(prefix) <= 30
            and (not rest_clean or colon) and (le - ls) <= 70 and not prefix.rstrip().endswith((".", ","))):
        return True
    # inline header in run-on text
    if colon and first.isupper():
        p = prefix.rstrip()
        return (not p) or p[-1] in SENT_END or prev.islower() or not strict
    if strict:
        return False
    nxt = text[e] if e < len(text) else ""
    sent_before = (not prefix.strip()) or prefix.rstrip()[-1] in SENT_END or (prev.islower() and first.isupper())
    if sent_before and first.isupper() and (nxt.isupper() or nxt in GLUE_NEXT):
        return True  # "companhia.Responsabilidades e atribuiçõesExecutar"
    return False


# Candidate header starts. Running HDR_RE (hundreds of alternatives) at every character costs ~40 ms per JD; headers
# can only start at a few places, so HDR_RE.match is tried only there (same accept rules, ~10x faster):
#   line start after bullet/number junk, after "**", after a sentence end, at a lower->Upper camel glue,
#   any word start in the first 30 chars of a short line, and word starts up to 60 chars before a colon.
_CAND_RE = re.compile(
    r"(?m)^[\s#*_>\-–—•·■□◆◇●○▼▶►▪◎★☆【\[<＜(（0-9０-９.)）:：、・|\\]*"
    r"|\*\*"
    r"|(?<=[.!?;:)\]>》」】])[ \t]*(?=[^\W\d_])"
    r"|(?<=[a-zß-öø-ÿа-яё])(?=[A-ZÀ-ÖØ-ÞА-ЯЁ])"
)
_WORD_START = re.compile(r"(?<!\w)\w")
_COLON = re.compile(r"[:：]")


def _candidates(text):
    c = {m.end() for m in _CAND_RE.finditer(text)}
    n = len(text)
    ls = 0
    while ls < n:
        le = text.find("\n", ls)
        if le < 0:
            le = n
        if le - ls <= 80:
            for m in _WORD_START.finditer(text, ls, min(le, ls + 30)):
                c.add(m.start())
        ls = le + 1
    for m in _COLON.finditer(text):
        a = max(text.rfind("\n", 0, m.start()) + 1, m.start() - 60)
        for w in _WORD_START.finditer(text, a, m.start()):
            c.add(w.start())
    return sorted(c)


def _scan(text, matches):
    out = []
    last_line = -1
    last_end = 0
    has_nl = "\n" in text
    for m in matches:
        if m is None or m.end() == m.start() or m.start() < last_end:
            continue
        sec = m.lastgroup
        tok = m.group(0)
        cjk = bool(CJK_RE.fullmatch(tok))
        strict = cjk or bool(STRICT_RE.fullmatch(tok))
        if not _accept(text, m, strict, cjk):
            continue
        ls = text.rfind("\n", 0, m.start()) + 1
        if ls == last_line and has_nl:
            # one header per line in line-structured text (avoid "Requirements" + "Experience:" in one line)
            if out and m.start() - out[-1][1] < 40:
                continue
        le = text.find("\n", m.end())
        line = text[ls:(len(text) if le < 0 else le)]
        if sec in ("requirements", "other") and len(line) <= 80 and NICE_HINT_RE.search(line):
            sec = "nice_to_have"
        out.append((m.start(), m.end(), sec))
        last_line = ls
        last_end = m.end()
    return out


def find_headers(text, low=None):
    """Return [(start, end, section)] for accepted header matches, in order, one per line at most."""
    low = low if low is not None else lower_same_len(text)
    match, match_bt, cjk, lower_next = HDR_LOW_RE.match, HDR_LOW_BT_RE.match, CJK_RE.fullmatch, _LOWER_NEXT.match

    def gen():
        for p in _candidates(text):
            m = match(low, p)
            if m is not None and lower_next(text, m.end()) and not cjk(m.group()):
                m = match_bt(low, p)
            yield m
    return _scan(text, gen())


def find_headers_slow(text):
    """Reference: HDR_RE at every position (~10x slower). Tests check the fast path agrees with it."""
    return _scan(text, HDR_RE.finditer(text))


def split_sections(text, low=None):
    """Cover the text with [(start, end, section)]; the part before the first header is 'other'."""
    if not text:
        return []
    hs = find_headers(text, low)
    spans = []
    cur, cur_sec = 0, "other"
    for s, _e, sec in hs:
        if s > cur:
            spans.append((cur, s, cur_sec))
        cur, cur_sec = s, sec
    spans.append((cur, len(text), cur_sec))
    return spans


def sections_found(spans):
    seen = []
    for i, (_s, _e, sec) in enumerate(spans):
        if i == 0 and sec == "other":
            continue  # intro without a header
        if sec not in seen:
            seen.append(sec)
    return seen


class SectionIndex:
    """Fast position -> section lookup."""
    __slots__ = ("starts", "secs")

    def __init__(self, spans):
        self.starts = [s for s, _e, _x in spans]
        self.secs = [x for _s, _e, x in spans]

    def at(self, pos):
        if not self.starts:
            return "other"
        i = bisect.bisect_right(self.starts, pos) - 1
        return self.secs[max(i, 0)]
