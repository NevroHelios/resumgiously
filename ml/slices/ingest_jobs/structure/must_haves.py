"""C2 step 4: must-have phrases with weights.

Phrases are the lines (bullets) of requirements / nice_to_have sections; a long run-on line is split into sentences.
w = section_weight x emphasis (ML_COMPONENTS.md C2): requirements 2, nice_to_have 0.5;
emphasis 1.5 for must/required/strong/... , 0.5 for preferred/plus/bonus/... (weak wins when both appear), else 1.
The skill-level weight (x idf, per skill) is computed downstream by joining job_skills hits to these spans; here we
keep the top MAX_PHRASES phrases by weight (stable by position).
"""
import re

from .lexicon import EMPH_STRONG, EMPH_WEAK

SECTION_W = {"requirements": 2.0, "nice_to_have": 0.5}
MAX_PHRASES = 12
MAX_LEN = 160

STRONG_RE = re.compile(EMPH_STRONG)          # applied to lowercased phrases (IGNORECASE is ~2x slower)
WEAK_RE = re.compile(EMPH_WEAK + r"|nice to have|would be a plus|is a plus|\bpref\.")
_BULLET = re.compile(r"^(?:[\s\-–—•·▪◦*_#>■□◆◇●○▶►★☆✓✔→:：、・|]+|\(?\d{1,2}[.)](?!\d)|\(?[a-zA-Z][)])+")
_SPLIT = re.compile(r"(?<=[.;!?])\s+(?=[^\W\d_])|\s+[•·▪]\s+|\s+-\s+(?=[A-ZÀ-Þ])")
_LETTER = re.compile(r"[^\W\d_]")


def _clean(s):
    s = _BULLET.sub("", s).replace("**", "").strip(" \t\r*_-–:;,.")
    s = re.sub(r"\s+", " ", s)
    return s


def phrases(text, spans):
    """spans: [(start, end, section)] from split_sections; the header token itself is skipped."""
    out = []
    pos = 0
    for i, (s, e, sec) in enumerate(spans):
        sw = SECTION_W.get(sec)
        if sw is None or (i == 0 and sec == "other"):
            continue
        body = text[s:e]
        # drop the header line (or, in glued text, the header word up to a colon)
        nl = body.find("\n")
        if nl >= 0 and nl <= 120:
            body = body[nl + 1:]
        else:
            c = body.find(":")
            body = body[c + 1:] if 0 <= c <= 80 else body[min(len(body), 40):]
        for line in body.split("\n"):
            parts = _SPLIT.split(line) if len(line) > 220 else [line]
            for p in parts:
                p = _clean(p)
                if len(p) < 4 or not _LETTER.search(p):
                    continue
                if len(p) <= 40 and p.endswith(("?",)):
                    continue
                if len(p) > MAX_LEN:
                    p = p[:MAX_LEN].rsplit(" ", 1)[0]
                pl_ = p.lower()
                if WEAK_RE.search(pl_):
                    emph = 0.5
                elif STRONG_RE.search(pl_):
                    emph = 1.5
                else:
                    emph = 1.0
                out.append((sw * emph, pos, p))
                pos += 1
    out.sort(key=lambda x: (-x[0], x[1]))
    seen, ph, ws = set(), [], []
    for w, _p, s in out:
        k = s.lower()
        if k in seen:
            continue
        seen.add(k)
        ph.append(s)
        ws.append(w)
        if len(ph) >= MAX_PHRASES:
            break
    return ph, ws
