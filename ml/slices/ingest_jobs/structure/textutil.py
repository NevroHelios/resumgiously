"""Small text helpers shared by the C2 extractors.

Python's `re` is ~2-3x slower with IGNORECASE, and big alternations are tried at every character. The extractors
therefore lowercase each JD once (keeping offsets) and compile their lexicons without IGNORECASE, anchored to word
starts where the lexicon allows it.
"""
import re


def lower_same_len(text):
    """Lowercase without changing offsets (str.lower turns a few chars like 'İ' into two)."""
    low = text.lower()
    if len(low) != len(text):
        low = "".join(c if len(c.lower()) != 1 else c.lower() for c in text)
    return low


def lc_re(pattern):
    """Compile for pre-lowercased text: no IGNORECASE and only tried at word starts."""
    return re.compile(r"(?<!\w)(?:" + pattern + ")")


def ci(pattern):
    """A '(?i)...' pattern recompiled for pre-lowercased text (the lexicons are written in lowercase)."""
    return re.compile(pattern.removeprefix("(?i)"))
