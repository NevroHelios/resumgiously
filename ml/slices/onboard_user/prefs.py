"""C7 round-1 profile fields from what the user STATES (C15: stated preferences are user-owned, so parsing explicit
statements is allowed; nothing here is inferred from history):

  languages        ISO-639-1 codes the user can WORK in. Source: a resume line "Languages: English (fluent), German (B1)"
                   (any section; a "Languages:" line that names no human language, e.g. "Languages: Python, SQL", is
                   skipped) and language mentions in the header notes ("based in Berlin; German B1, English fluent").
                   Working level = native / fluent / bilingual / professional / business / advanced / B2 / C1 / C2, or
                   no level given. A1-B1 / basic / beginner / intermediate / conversational do not count.
                   Default: ["en"]. The country's own language is added only when it is stated. English is dropped only
                   when the user states it below working level.
  remote_only      True for "remote US only", "wants fully remote within the US", "remote-only", "100% remote", ...
                   unless the same text also accepts an office ("Amsterdam or remote EU", "hybrid", "onsite", relocation).
  countries_ok     countries where the user accepts onsite/hybrid work: [country] + countries named as a place they
                   would work or relocate to ("Berlin or remote Germany", "open to relocating to the Netherlands").
                   "relocation within the EU" adds the EU/EEA list.
  open_to_relocate True for "open to relocation / willing to relocate / relocating", False for "not open to relocation",
                   else None (not stated).
Text read: the header's target and every header note / preference-like key (country note, stage note, location,
preferences, relocation, remote); the resume body only for the Languages line.
"""
import re

# ---------------------------------------------------------------- languages
LANG_NAMES = {
    "en": "english|englisch|anglais|inglés|ingles|inglês|engels|angielski",
    "de": "german|deutsch|allemand|alemán|alemão|duits|niemiecki",
    "fr": "french|französisch|français|francais|francés|frans|francuski",
    "nl": "dutch|nederlands|niederländisch|flemish|vlaams",
    "es": "spanish|español|espanol|castellano|spanisch",
    "it": "italian|italiano|italienisch",
    "pt": "portuguese|português|portugues|portugiesisch",
    "pl": "polish|polski|polnisch",
    "sv": "swedish|svenska|schwedisch",
    "da": "danish|dansk|dänisch",
    "no": "norwegian|norsk|norwegisch",
    "fi": "finnish|suomi|finnisch",
    "cs": "czech|čeština|tschechisch",
    "sk": "slovak|slovenčina",
    "hu": "hungarian|magyar",
    "ro": "romanian|română",
    "ru": "russian|русский|russisch",
    "uk": "ukrainian|українська",
    "tr": "turkish|türkçe",
    "el": "greek",
    "ar": "arabic",
    "he": "hebrew",
    "hi": "hindi",
    "bn": "bengali|bangla",
    "ta": "tamil",
    "te": "telugu",
    "mr": "marathi",
    "kn": "kannada",
    "ml": "malayalam",
    "gu": "gujarati",
    "pa": "punjabi",
    "ur": "urdu",
    "zh": "mandarin|chinese|cantonese|中文",
    "ja": "japanese|日本語",
    "ko": "korean|한국어",
    "vi": "vietnamese",
    "id": "indonesian|bahasa indonesia",
    "ms": "malay|bahasa melayu",
    "th": "thai",
    "fa": "persian|farsi",
}
_LANG_RE = re.compile(r"(?i)(?<![\w-])(?:" + "|".join(f"(?P<{k}>{v})" for k, v in LANG_NAMES.items()) + r")(?![\w])")
_LOW_LEVEL = re.compile(r"(?i)\b(?:a1|a2|b1|basic|basics|beginner|elementary|intermediate|conversational|limited|"
                        r"learning|grundkenntnisse)\b")
_UPPER_INT = re.compile(r"(?i)upper[- ]intermediate")
_LANG_LINE = re.compile(r"(?im)^\s*(?:[-*•]\s*)?(?:spoken\s+)?languages?(?:\s+spoken)?\s*(?:\([^)]*\))?\s*:\s*(.+)$")


def _lang_items(text):
    """-> [(code, working_level: bool)] for each human-language mention; the level is read from the text up to the
    next mention (or 40 chars)."""
    ms = list(_LANG_RE.finditer(text))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else min(len(text), m.end() + 40)
        start = max(m.start() - 25, ms[i - 1].end() if i else 0)
        ctx = text[m.end():end]
        before = text[start:m.start()]
        # "German B1, English fluent" / "English (fluent)" / "B1 German": level after the name, else just before it
        lvl_ctx = re.split(r"[,;/]", ctx, maxsplit=1)[0] or before
        low = bool(_LOW_LEVEL.search(lvl_ctx)) and not _UPPER_INT.search(lvl_ctx)
        out.append((m.lastgroup, not low))
    return out


def languages(resume, header_text):
    stated = {}
    for m in _LANG_LINE.finditer(_body(resume)):
        items = _lang_items(m.group(1))
        for code, ok in items:
            stated[code] = stated.get(code, False) or ok
    for code, ok in _lang_items(header_text):
        stated.setdefault(code, ok)
    langs = {"en"} if stated.get("en", True) else set()
    langs |= {c for c, ok in stated.items() if ok}
    return sorted(langs)


def _body(resume):
    lines = [resume.preamble]
    for entries in resume.sections.values():
        for e in entries:
            lines.append(e.header)
            lines.extend(e.bullets)
    return "\n".join(lines)


# ---------------------------------------------------------------- location preferences
COUNTRIES = {   # names, demonym-free; cities only for the big job hubs
    "US": r"u\.?s\.?a?\.?|united states|america|new york|san francisco|seattle|austin|boston|chicago|columbus|ohio",
    "GB": r"u\.?k\.?|united kingdom|great britain|britain|england|scotland|london|manchester|edinburgh|cambridge",
    "DE": r"germany|deutschland|berlin|munich|münchen|hamburg|frankfurt|cologne|köln|stuttgart|dresden",
    "NL": r"netherlands|holland|nederland|amsterdam|rotterdam|utrecht|eindhoven|the hague",
    "IN": r"india|bengaluru|bangalore|hyderabad|pune|mumbai|delhi|chennai|gurugram|gurgaon|noida|kolkata",
    "PL": r"poland|polska|krak[oó]w|warsaw|warszawa|wroc[lł]aw|gda[nń]sk|pozna[nń]",
    "FR": r"france|paris|lyon",
    "ES": r"spain|madrid|barcelona",
    "IE": r"ireland|dublin",
    "CH": r"switzerland|zurich|zürich|geneva",
    "AT": r"austria|vienna|wien",
    "SE": r"sweden|stockholm",
    "DK": r"denmark|copenhagen",
    "PT": r"portugal|lisbon",
    "IT": r"italy|milan|rome",
    "BE": r"belgium|brussels",
    "CA": r"canada|toronto|vancouver|montreal",
    "SG": r"singapore",
    "AE": r"uae|dubai|abu dhabi|united arab emirates",
    "AU": r"australia|sydney|melbourne",
    "JP": r"japan|tokyo",
}
_COUNTRY_RE = re.compile(r"(?i)(?<![\w])(?:" + "|".join(f"(?P<{k}>{v})" for k, v in COUNTRIES.items()) + r")(?![\w])")
EU_EEA = ["AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV", "LT", "LU",
          "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE", "NO", "IS", "LI", "CH"]
_EU = re.compile(r"(?i)\b(?:eu|europe|european union|eea|emea)\b")
_REMOTE_ONLY = re.compile(r"(?i)\bremote[- ]only\b|\bonly remote\b|\bremote\s+\(?[a-z .]{0,20}\)?\s*only\b|"
                          r"\b(?:fully|100\s*%|exclusively|strictly)\s+remote\b|\bremote\s+jobs?\s+only\b")
_OFFICE_OK = re.compile(r"(?i)\bhybrid\b|\bon-?site\b|\bin[- ]office\b|\boffice\b|\brelocat\w*|\bor remote\b|"
                        r"\bremote or\b|\bor in[- ]person\b")
_RELOC_NO = re.compile(r"(?i)\b(?:not|no|never|un(?:able|willing))\b[^.;]{0,25}\breloca\w*|\bno relocation\b")
_RELOC_YES = re.compile(r"(?i)\b(?:open to|willing to|happy to|can|ready to|plan(?:s|ning)? to|looking to|considering)\s+"
                        r"(?:a\s+)?reloca\w*|\breloca(?:tion|ting)\b[^.;]{0,15}\b(?:ok|okay|fine|possible|welcome)\b|"
                        r"\bopen to (?:moving|move)\b|\brelocating to\b")
_RELOC_TARGET = re.compile(r"(?i)reloca\w*\s+(?:to|within|across|in(?:side)?)\s+([^.;()]{1,60})")
_PLACE_CTX = re.compile(r"(?i)(?:\bor\b|\bin\b|\bnear\b|,|;|^)\s*$")


def _countries(text):
    return [m.lastgroup for m in _COUNTRY_RE.finditer(text)]


def location_prefs(header: dict, country: str | None):
    """-> dict(remote_only, countries_ok, open_to_relocate) from the header's stated preferences."""
    text = header_pref_text(header)
    remote_only = bool(_REMOTE_ONLY.search(text)) and not _OFFICE_OK.search(_REMOTE_ONLY.sub(" ", text))
    reloc = None
    if _RELOC_NO.search(text):
        reloc = False
    elif _RELOC_YES.search(text):
        reloc = True
    ok = [country] if country else []
    if not remote_only:
        # places the user names as somewhere to work: "Berlin or remote Germany", "Bengaluru or remote India"
        tgt = header.get("target", "") or ""
        for m in _COUNTRY_RE.finditer(tgt):
            after = tgt[m.end():m.end() + 3]
            before = tgt[max(0, m.start() - 12):m.start()].lower()
            if "remote" in before and not re.search(r"\bor\b", tgt[max(0, m.start() - 30):m.start()].lower()):
                continue                           # "remote US" alone: a remote region, not an onsite place
            ok.append(m.lastgroup)
            _ = after
    if reloc:
        for m in _RELOC_TARGET.finditer(text):
            tgt_txt = m.group(1)
            ok += _countries(tgt_txt)
            if _EU.search(tgt_txt):
                ok += EU_EEA
    return dict(remote_only=remote_only, countries_ok=list(dict.fromkeys(c for c in ok if c)), open_to_relocate=reloc)


PREF_KEYS = ("target", "location", "locations", "preferences", "prefs", "relocation", "remote", "work_mode")


def header_pref_text(header: dict) -> str:
    parts = [header.get(k, "") for k in PREF_KEYS]
    parts += [v for k, v in header.items() if k.endswith("_note")]
    return " ; ".join(p for p in parts if p)


def header_lang_text(header: dict) -> str:
    parts = [v for k, v in header.items() if k.endswith("_note")] + [header.get("languages", "")]
    return " ; ".join(p for p in parts if p)
