"""Shared C1 skill matcher: dictionary lookup over free text (job descriptions, resumes).

    from ml.core.skill_matcher import SkillMatcher
    m = SkillMatcher.load(dev=True)              # reads the skills_dict contract table
    m.extract("Python, Go and C++ on AWS")       # -> [("m:python", "Python", 0), ("m:golang", "Go", 8), ...]
    m.name("m:python")                           # -> "python"

`extract(text) -> list[(skill_id, surface, char_pos)]`, sorted by char_pos. `surface` is the exact substring of
`text` and `char_pos` its start offset in `text`, so `text[pos:pos + len(surface)] == surface`. Every occurrence is
returned (no per-skill dedup); overlapping matches are resolved leftmost-longest ("machine learning" beats "learning").

Alias syntax in skills_dict.aliases (built by ml/slices/ingest_jobs/skills/build_dict.py):
    "react.js"   case-insensitive, word-boundary checked on both sides (boundary = neighbour is not a letter/digit/_)
    "=SAS"       case-sensitive: the text must have exactly this casing ("Excel" yes, "excel at" no)
    "~Go"        case-sensitive AND contextual: only kept if another programming-language hit (CONTEXT_SKILLS) lies
                 within CONTEXT_WINDOW characters and the match is not glued to "&+#-'" ("R&D", "C-level", "Go-live").
Matching is on a length-preserving case-fold of the text (whitespace variants -> " ", curly quotes -> "'").
"""
from __future__ import annotations

import bisect
import re

import ahocorasick
import polars as pl

CONTEXT_SKILLS = frozenset(f"m:{s}" for s in (
    "python", "java", "javascript", "typescript", "cpp", "csharp", "c_lang", "golang", "rust", "kotlin", "swift",
    "scala", "ruby", "php", "r_lang", "sql", "matlab", "bash", "perl", "haskell", "sas", "spss", "stata", "julia",
    "objective_c", "dart", "lua", "elixir", "fortran", "cobol", "dotnet", "nodejs"))
CONTEXT_WINDOW = 80
_CI, _CS, _CTX = 0, 1, 2
_TRANS = {ord(c): " " for c in "\n\r\t\v\f\xa0    "}
_TRANS.update({ord("’"): "'", ord("‘"): "'", ord("‐"): "-", ord("‑"): "-"})


def normalize(text: str) -> str:
    """Case-fold without changing length, so offsets in the folded text are offsets in the original."""
    low = text.lower()
    if len(low) != len(text):  # rare: chars like 'İ' expand when lowered
        low = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    return low.translate(_TRANS)


def _is_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


class SkillMatcher:
    def __init__(self, skills_dict: pl.DataFrame):
        """Build the automaton from a skills_dict-shaped frame (skill_id, name, aliases)."""
        self._names = dict(zip(skills_dict["skill_id"], skills_dict["name"]))
        table: dict[str, list] = {}
        ctx: dict[str, str] = {}
        for sid, aliases in zip(skills_dict["skill_id"].to_list(), skills_dict["aliases"].to_list()):
            for a in aliases or []:
                mode = _CTX if a[0] == "~" else _CS if a[0] == "=" else _CI
                raw = a[1:] if mode else a
                key = normalize(raw).strip()
                if len(key) < 1:
                    continue
                if mode == _CTX:  # short ambiguous tokens ("R", "C", "Go"): a regex is far cheaper than AC hits
                    ctx[raw] = sid
                    continue
                entries = table.setdefault(key, [])
                ent = (sid, mode, raw if mode else None)
                if ent not in entries:
                    entries.append(ent)
        self._A = ahocorasick.Automaton()
        for key, entries in table.items():
            self._A.add_word(key, (len(key), tuple(entries)))
        self._A.make_automaton()
        self._ctx = ctx
        self._ctx_re = re.compile(r"(?<![\w&+#'-])(" + "|".join(map(re.escape, sorted(ctx, key=len, reverse=True)))
                                  + r")(?![\w&+#'-])") if ctx else None
        self.n_aliases = len(table) + len(ctx)

    @classmethod
    def load(cls, dev: bool = False, day: str | None = None) -> "SkillMatcher":
        from ml.core import contracts
        return cls(contracts.read("skills_dict", day or contracts.DAY, dev, lazy=False))

    def name(self, skill_id: str) -> str | None:
        return self._names.get(skill_id)

    def extract(self, text: str | None) -> list[tuple[str, str, int]]:
        if not text:
            return []
        low = normalize(text)
        n = len(low)
        cands = []
        for end_idx, (length, entries) in self._A.iter(low):
            start, end = end_idx - length + 1, end_idx + 1
            if (start > 0 and _is_word(low[start - 1])) or (end < n and _is_word(low[end])):
                continue
            for sid, mode, raw in entries:
                if mode == _CI or text[start:end] == raw:
                    cands.append((start, -length, sid, mode))
                    break  # one skill per surface span
        if self._ctx_re is not None:
            for mt in self._ctx_re.finditer(text):
                cands.append((mt.start(), -(mt.end() - mt.start()), self._ctx[mt.group(1)], _CTX))
        if not cands:
            return []
        cands.sort()
        out, last_end = [], -1
        for start, neg_len, sid, mode in cands:
            if start >= last_end:
                out.append((start, -neg_len, sid, mode))
                last_end = start - neg_len
        if any(h[3] == _CTX for h in out):
            anchors = sorted(h[0] for h in out if h[3] != _CTX and h[2] in CONTEXT_SKILLS)
            kept = []
            for h in out:
                if h[3] == _CTX:
                    i = bisect.bisect_left(anchors, h[0] - CONTEXT_WINDOW)
                    if i == len(anchors) or anchors[i] > h[0] + CONTEXT_WINDOW:
                        continue
                kept.append(h)
            out = kept
        return [(sid, text[s:s + ln], s) for s, ln, sid, _ in out]


_default: SkillMatcher | None = None


def extract(text: str, dev: bool = False) -> list[tuple[str, str, int]]:
    """Convenience wrapper around a lazily loaded process-wide SkillMatcher."""
    global _default
    if _default is None:
        _default = SkillMatcher.load(dev=dev)
    return _default.extract(text)
