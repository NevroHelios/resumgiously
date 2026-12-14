"""Vectorised pre-screen: a Rust-regex (Polars) superset of each Python pattern tells which JDs can match at all,
so the slower Python `re` scan only runs where it may hit (most JDs have no degree / zero-experience phrase).

rust_superset() drops look-arounds (unsupported by Rust regex); removing a constraint only widens the match set, so
a False flag is always safe to skip.
"""
import polars as pl

from .experience import MENTION_RE, VAGUE_RE, ZERO_RE
from .qualification import QUAL_RE


def rust_superset(p: str) -> str:
    out, i, n = [], 0, len(p)
    while i < n:
        c = p[i]
        if c == "\\":
            # Unicode \b / \w make Rust fall back to a slow engine on big alternations: \b is dropped,
            # \w widened to \S and \W to any char (all supersets)
            e = p[i:i + 2]
            out.append({"\\b": "", "\\w": "\\S", "\\W": "[\\s\\S]"}.get(e, e))
            i += 2
            continue
        if c == "[":                          # copy a char class verbatim
            j = i + 1
            if j < n and p[j] == "^":
                j += 1
            if j < n and p[j] == "]":
                j += 1
            while j < n and p[j] != "]":
                j += 2 if p[j] == "\\" else 1
            out.append(p[i:j + 1].replace("\\w", "\\S"))
            i = j + 1
            continue
        if p.startswith(("(?=", "(?!", "(?<=", "(?<!"), i):
            depth, j = 0, i
            while j < n:
                if p[j] == "\\":
                    j += 2
                    continue
                if p[j] == "[":
                    j += 1
                    while j < n and p[j] != "]":
                        j += 2 if p[j] == "\\" else 1
                elif p[j] == "(":
                    depth += 1
                elif p[j] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            i = j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


PRE = {
    "mention": rust_superset(MENTION_RE.pattern),
    "qual": rust_superset(QUAL_RE.pattern),
    "zero": rust_superset(ZERO_RE.pattern),
    "vague": rust_superset(VAGUE_RE.pattern),
}


def flags(df: pl.DataFrame, col: str = "description") -> pl.DataFrame:
    low = pl.col(col).fill_null("").str.to_lowercase()
    return df.select(
        (low.str.contains(PRE["mention"]) | low.str.contains(r"\d\s*\+?\s*\[\s*\d")).alias("pre_mention"),
        low.str.contains(PRE["qual"]).alias("pre_qual"),
        low.str.contains(PRE["zero"]).alias("pre_zero"),
        low.str.contains(PRE["vague"]).alias("pre_vague"),
    )
