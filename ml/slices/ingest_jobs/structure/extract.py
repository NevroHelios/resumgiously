"""Per-job C2 extraction: description (+ title) -> one job_structure row (dict)."""
import re

from .experience import extract_experience, lower_same_len
from .langs import extract_langs
from .must_haves import phrases
from .qualification import extract_qualification
from .sections import SectionIndex, sections_found, split_sections
from .signals import signals

MAX_CHARS = 20000          # a handful of JDs are scraped pages of 100k+ chars; their tail is boilerplate
_SENIOR = re.compile(r"(?i)\b(?:senior|sr\.?|lead|principal|staff|head of|director|vp|chief|architect|"
                     r"leiter|leitung|teamleiter|responsable|jefe|direct(?:eur|or)|старший|ведущий|руководитель)\b")
_HTML = re.compile(r"<(?:br|/p|/li|/h\d|/div)\s*/?>", re.I)
_TAG = re.compile(r"<[^>]{1,200}>")
_TIERED = re.compile(r"(\d{1,2}\s*\+?)\s*\[\s*\d{1,2}\s*\+?(?:\s*(?:/|,|or)\s*\d{1,2}\s*\+?){0,3}\s*\]")


def _prep(text):
    if not text:
        return ""
    if "<" in text and "</" in text:
        text = _TAG.sub(" ", _HTML.sub("\n", text))
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    # degree-tiered years, "6+ [4+ / 2+] years" (BS [MS / PhD]): keep the first (bachelor's) number
    text = _TIERED.sub(lambda m: m.group(1) + " ", text)
    return text[:MAX_CHARS]


def structure_one(uid, title, description, pre=None):
    """pre = (mention, qual, zero, vague) prefilter flags; None = scan everything."""
    pre = pre or (True, True, True, True)
    text = _prep(description)
    if not text.strip():
        lo, hi, kind = extract_experience("", None, title)
        return {"uid": uid, "exp_min": lo, "exp_max": hi, "qual_level": None, "sections_found": [],
                "must_haves": [], "must_have_w": [], "confidence": 0.1 if kind else 0.0, "langs_required": None,
                "exp_kind": kind, **signals(title, "")}
    low = lower_same_len(text)
    spans = split_sections(text, low)
    idx = SectionIndex(spans)
    found = sections_found(spans)
    lo, hi, kind = extract_experience(text, idx.at, title, low, (pre[0], pre[2], pre[3]))
    qual = extract_qualification(text, idx.at, low) if pre[1] else None
    ph, ws = phrases(text, spans)
    langs = extract_langs(text, low, idx.at)

    conf = 0.1
    if "requirements" in found or "responsibilities" in found:
        conf += 0.3
    elif found:
        conf += 0.15
    conf += {"explicit": 0.35, "zero": 0.3, "loose": 0.25, "vague": 0.15}.get(kind, 0.0)
    if qual is not None:
        conf += 0.15
    if ph:
        conf += 0.1
    if kind is None and title and _SENIOR.search(title):
        conf *= 0.5      # senior role with no experience found: the C2 LLM-fallback case
    return {"uid": uid, "exp_min": lo, "exp_max": hi, "qual_level": qual, "sections_found": found,
            "must_haves": ph, "must_have_w": ws, "confidence": min(conf, 1.0), "langs_required": langs,
            "exp_kind": kind, **signals(title, text)}
