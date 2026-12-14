"""C3 rules: structured fields -> location string -> title -> description cues -> source defaults.

`desc_flags(lf)` adds boolean cue columns computed with Polars regex (Rust, vectorized).
`decide(row)` is a pure function that turns one row of signals into (mode, countries, regions, sponsors_visa, confidence).
"""
from __future__ import annotations

import re

import polars as pl

from .geo import REGION_COUNTRIES, SOURCE_COUNTRY, parse_location

# ------------------------------------------------------------------ description cues (Rust regex, case-insensitive)
REMOTE_STRONG = (
    r"(?i)\b(fully[- ]remote|100 ?% remote|remote[- ]first|remote[- ]only|full[- ]remote|work from anywhere|"
    r"(this|the) (role|position|job|opportunity) is (a )?(fully |100% |completely )?remote|"
    r"this is a (fully |100% )?remote (role|position|job|opportunity)|"
    r"(fully|completely|entirely|100%) (remote|distributed)|remote[- ]based|"
    r"work location: remote|location: remote|remote position|remote role\b|remote opportunity|"
    r"vollständig remote|komplett remote|100 ?% (homeoffice|home office|home-office|mobil)|"
    r"100 ?% (télétravail|teletravail)|full télétravail|télétravail (total|complet|à 100)|"
    r"100 ?% (teletrabajo|remoto)|teletrabajo (total|completo|100)|trabajo (100% )?remoto|"
    r"100 ?% remoto|lavoro da remoto|totalmente remoto|volledig (remote|thuis)|100 ?% thuis|"
    r"(fully|100 ?%) (teleworking|telework|work from home|wfh)|work from home 100 ?%)"
    r"|удал[её]нн(ая|ой|ую) работ|удал[её]нно|フルリモート|完全リモート|フルリモ"
)
HYBRID = (
    r"(?i)(\bhybrid (work|working|role|position|model|schedule|setup|set-up|arrangement|environment|policy|job|opportunity)|"
    r"\b(role|position|job) is hybrid|\bhybrid remote|work location: hybrid|\bhybrid\)|\(hybrid|"
    r"\b[1-4](-[2-4])? days? (a|per|each) week (in|at) (the|our) (office|studio|hub)|"
    r"\b[1-4](-[2-4])? days? in[- ](the |our )?(office|person)|in[- ]office [1-4] days|"
    r"hybride[sn]? (arbeit|arbeiten|arbeitsmodell|arbeitszeit|work)|mobiles? arbeiten|mobile work|"
    r"\b(one|two|three|four|[1-4]) days? ?(/|a|per|each)? ?week (in[- ]office|in (the|our) office|on-?site)|"
    r"\b(on-?site|in[- ]office|in (the )?office) [1-4](-[2-4])? days? (a|per|each|/) ?week|"
    r"\b(full-time|part-time|permanent),? and hybrid|\bhybrid (at|in|from) (our|the)\b|"
    r"\b(offer|offers|offering) hybrid|tage? (home ?office|mobil)|home ?office (ist )?möglich|"
    r"home ?office[- \\]*(möglichkeit|anteil|tage|option|regelung|lösung)|möglichkeit (zum|zu|für) (home ?office|mobile)|"
    r"teilweise (home ?office|remote|mobil)|anteilig (home ?office|remote|mobil)|"
    r"télétravail (partiel|possible|hybride|\d)|jours? de télétravail|travail hybride|mode hybride|"
    r"teletrabajo parcial|modelo h[ií]brido|trabajo h[ií]brido|modalidad h[ií]brida|h[ií]brido\b|"
    r"lavoro ibrido|smart working|thuiswerk(en)? (mogelijk|dagen|vergoeding)|hybride werken|deels thuis|"
    r"remote work (is )?(possible|option|allowed)|flexible (working|work) from home|work from home (option|days|up to)|"
    r"\bflexible (hybrid|remote))"
    r"|リモートワーク可|リモート可|在宅勤務|гибридн|частично удал"
)
ONSITE = (
    r"(?i)(\b(on-?site|in[- ]office|in[- ]person|office[- ]based) (role|position|job|work|only)|"
    r"(this|the) (role|position|job) is (100% |fully |an |a )?(on-?site|in[- ]office|in[- ]person|office[- ]based)|"
    r"work location: in person|location: on-?site|\bnot (a )?remote|\bno remote|\b100 ?% (on-?site|in[- ]office)|"
    r"(must|required to|expected to) (work|be|report) (on-?site|in (the|our) office|in person)|fully on-?site|"
    r"\bpresencial\b|en présentiel|100 ?% présentiel|präsenz(tätigkeit|pflicht)|kein homeoffice|keine? remote)"
)
MAJOR = {"US", "GB", "IN", "DE", "CA", "FR"}
GLOBAL_DESC = (
    r"(?i)(work from anywhere|anywhere in the world|from anywhere in the world|worldwide|globally distributed|"
    r"fully distributed|location[- ]independent|any (country|timezone|time zone)|remote[,]? global|global remote|"
    r"remote \(global\)|hire (talent )?(from )?anywhere|no matter where you live)"
)
VISA_NEG = (
    r"(?i)(visa sponsorship[^a-z0-9]{0,3}:[^a-z0-9]{0,3}(no|none|not)\b|"
    # "Visa sponsorship available: No", "Sponsorship offered? N/A"
    r"(visa |immigration )?sponsorship (is )?(available|offered|provided|possible)[^a-z0-9]{0,3}[:?-][^a-z0-9]{0,3}"
    r"(no|none|not|n/a)\b|"
    # "No immigration support/sponsorship offered", "no visa or relocation support"
    r"\bno (visa|immigration|work permit)( (or|and) (visa|immigration|relocation|work permit))? "
    r"(support|sponsorship|assistance)|"
    r"\bno (visa|immigration|work permit) (support|assistance) ?/ ?sponsorship|(unable|not able|are not able|is not able|cannot|can ?not|can't|won't|will not|do not|does not|don't|"
    r"doesn't|not in a position) to (provide |offer |support )?(visa |employment |immigration )?sponsor|"
    r"(do|does|will|can|are) not (currently )?(provide |offer |support )?(visa |employment |immigration )?sponsor|"
    r"\bnot (currently )?sponsoring|"
    r"without (the need for |requiring |needing |requiring current or future |need for )?(current or future |future )?"
    r"(visa |employer |employment |immigration |company )?sponsorship|"
    r"sponsorship (is |will )?not (be )?(available|provided|offered|possible)|not (be )?eligible for (visa )?sponsorship|"
    r"no (visa|immigration|work permit) sponsorship|not offer(ing)? (visa )?sponsorship|"
    r"(visa|immigration) sponsorship (is )?(not|unavailable)|now or in the future require sponsorship|"
    r"(need|require)s? (visa |employment )?sponsorship (now or in the future|to work)? ?(is|are)? not eligible)"
)
VISA_POS = (
    r"(?i)(visa sponsorship (is |will be )?(available|provided|offered|possible|considered)|"
    r"visa sponsorship[^a-z0-9]{0,3}:[^a-z0-9]{0,3}yes|"
    r"\b(we|will|can|able to|happy to|do|does) (also )?(offer |provide )?(visa )?sponsor(ship)? (visas|work visas|work permits|for)|"
    r"\bwe (can |will |do )?sponsor (visas|work visas|work permits|h-?1b)|(offer|provide|including|includes|with) visa sponsorship|"
    r"sponsor(ship)? (is )?available|relocation and visa|visa (support|assistance)|immigration support|"
    r"support (with|for) (your )?(work )?visa|confirmed visas|open to sponsoring|sponsorship (is )?(provided|offered))"
)
SCOPE = (
    r"(?i)(?:must be (?:based|located|residing) in|(?:candidates|applicants) (?:must be )?(?:based|located|residing) in|"
    r"based (?:anywhere )?in|located (?:anywhere )?in|reside in|residing in|resident of|living in|"
    r"authori[sz]ed to work in|eligible to work in|right to work in|work authori[sz]ation (?:in|for)|"
    r"remote (?:within|in|from|across)|anywhere (?:with)?in|open to candidates (?:in|from)|hiring (?:in|from)|"
    r"(?:must|need to) (?:be|live) in)\s+(?:the\s+)?([^.;:\n]{2,70})"
)
TZ_NA = (r"\b(EST|EDT|PST|PDT|CST|MST|ET|PT|Eastern|Pacific|Central|Mountain) ?(time|timezone|time zone|hours|business hours)\b|\bU\.?S\.? time ?zones?"
         r"|(\+/-|±) ?\d+ ?hours? (of|from) (EST|EDT|PST|PDT|CST|MST|ET|PT)\b")
TZ_EU = (r"\b(CET|CEST|GMT|BST|WET|EET|UTC ?[+]? ?[0-3]|European) ?(time|timezone|time zone|hours|business hours|\+/-|±)"
         r"|(\+/-|±) ?\d+ ?hours? (of|from) (CET|CEST|GMT|BST|WET|EET|UTC)\b")
TZ_IN = r"\bIST\b ?(time|timezone|time zone|hours|shift)|India(n)? (Standard )?time"
BASED = r"\b(US|U\.S\.|USA|UK|EU|EMEA|APAC|LATAM|India|Canada|Europe|Germany|Brazil|Mexico|Spain|Poland)[- ]based\b"

CURRENCY_CC = {"USD": "US", "INR": "IN", "GBP": "GB", "CAD": "CA", "AUD": "AU", "BRL": "BR", "JPY": "JP", "SGD": "SG",
               "MXN": "MX", "CHF": "CH", "PLN": "PL", "SEK": "SE", "NOK": "NO", "DKK": "DK", "NZD": "NZ", "ZAR": "ZA",
               "PHP": "PH", "AED": "AE", "RUB": "RU", "CZK": "CZ", "HUF": "HU", "RON": "RO", "ILS": "IL", "KRW": "KR"}

REMOTE_BOARDS = {"himalayas", "weworkremotely", "remoteok", "remotive", "jobicy", "workingnomads"}
ONSITE_DEFAULT = {"eures", "trudvsem"}       # national portals: onsite in their country unless stated

STRUCT_MAP = {
    "onsite": "onsite", "on-site": "onsite", "in_office": "onsite", "in-office": "onsite", "on-site/hub": "onsite",
    "sur site": "onsite", "100% in-office": "onsite", "this is an in-office position": "onsite", "office": "onsite",
    "onsite only": "onsite", "site based": "onsite", "office worker (not remote)": "onsite",
    "remote": "remote", "remote (sales)": "remote", "this is a remote position": "remote", "fully virtual": "remote",
    "remote - sales / field services position": "remote",
    "hybrid": "hybrid", "hybride": "hybrid", "hybrid/club": "hybrid", "hybrid (office/remote)": "hybrid", "하이브리드": "hybrid",
    "on-site with flexibility": "hybrid", "hybrid working": "hybrid", "office - flexible": "hybrid",
    "office tech-flexible": "hybrid", "office flex": "hybrid", "partially remote/hybrid": "hybrid",
    "hybrid (onsite/wfa)": "hybrid", "primarily on-site / occasionally from home": "hybrid",
    "commutable (hybrid/remote/in-office)": "hybrid", "remote or hybrid or on-site": "hybrid",
    "community sites (3-5 days per week)": "hybrid",
}


VISA_WEAK_NEG = (
    r"(?i)(must (already )?(have|hold|possess) (the |a |full |an? )?(legal |existing |current |valid |unrestricted )?"
    r"(right to work|work authori[sz]ation|work permit)|"
    r"must be (legally )?(authori[sz]ed|eligible|entitled) to work|"
    r"(proof of|valid|existing) right to work|right to work in the [a-z]+ (is )?(required|essential|mandatory))"
)
TITLE_REMOTE = r"\bremote\b|\bwfh\b|work from home|homeoffice|home office|télétravail|teletrabajo|thuiswerk|удал[её]нн|リモート"
TITLE_HYBRID = r"\bhybrid\b|hybride|h[ií]brido"
TITLE_ONSITE = r"\bon-?site\b|\bin[- ]office\b"


def _fast(p: str) -> str:
    """Pattern for a pre-lowercased haystack: drop (?i) and use ASCII word boundaries.

    Unicode-aware case folding and Unicode \b force Rust's regex off its DFA: on the dev sample this
    takes the six description patterns from ~90 s to <1 s with identical hit counts."""
    return p.replace("(?i)", "").replace(r"\b", r"(?-u:\b)").lower()


def desc_flags(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Boolean cue columns, all vectorised (Rust regex over lowercased text)."""
    d = (pl.col("description").fill_null("").str.to_lowercase()
         .str.replace_all("sponsorship for an export licen", "export licen", literal=True))   # US export-control boilerplate
    t = pl.col("title").fill_null("").str.to_lowercase()
    return lf.with_columns(
        d_remote=d.str.contains(_fast(REMOTE_STRONG)),
        d_hybrid=d.str.contains(_fast(HYBRID)),
        d_onsite=d.str.contains(_fast(ONSITE)),
        d_global=d.str.contains(_fast(GLOBAL_DESC)),
        visa_neg=d.str.contains(_fast(VISA_NEG)),
        visa_weak=d.str.contains(_fast(VISA_WEAK_NEG)),
        visa_pos=d.str.contains(_fast(VISA_POS)) | pl.col("location").fill_null("").str.contains("(?i)confirmed visas"),
        t_remote=t.str.contains(_fast(TITLE_REMOTE)),
        t_hybrid=t.str.contains(_fast(TITLE_HYBRID)),
        t_onsite=t.str.contains(_fast(TITLE_ONSITE)),
    )


_SCOPE_LOW = re.compile(SCOPE.replace("(?i)", "").lower())
_SCOPE_I = re.compile(SCOPE)
_US_BENEFITS = re.compile(r"\b401\(?k\)?")           # US payroll boilerplate: a US employer, whatever the hours
_TZ_US = re.compile(r"\b(PST|EST|CST|MST) (hours|time ?zone)")   # US-only abbreviations: US rather than NA
_TZ_NA, _TZ_EU, _TZ_IN, _BASED = re.compile(TZ_NA), re.compile(TZ_EU), re.compile(TZ_IN, re.I), re.compile(BASED)
# A time zone narrows the scope only when the clause states it as a condition. Preferences, overlap wishes and
# multi-zone collaboration ("we prefer ET", "some overlap with PT", "our team spans GMT-8 to GMT+1", "comfortable
# across US and EU time zones", "night shifts aligned to US time zones") say nothing about where the hire may live.
_TZ_SOFT = re.compile(
    r"(?i)\b(prefer\w*|ideal(ly)?|nice[- ]to[- ]have|good[- ]to[- ]have|(is |are |a |an )plus|bonus|advantage\w*|"
    r"desir(ed|able)|open to|flexib\w*|overlap\w*|align(ed|ing) (with|to)|spans?|spanning|across|both|"
    r"attend (meetings|calls)|comfortable|experience|occasional\w*|when needed|as needed|if needed|"
    r"where possible|if possible|willing\w*|proximity|close to|near|considered|welcome)\b")
_TZ_HARD = re.compile(
    r"(?i)(\b(must|required?|requires|requirement|need(s|ed)? to|have to|has to|mandatory|essential|necessary|only|"
    r"located|based|reside\w*|living|live in|within|work(s|ing)?|availab\w*|location|hours)\b|[±]|\+/-)")
# clause ends: sentence ends ("e.g." and "St." are not), bullets, line breaks
_CLAUSE_END = re.compile(r"(?<=\w\w)[.!?](?=\s)|[;\n•]|\s[-–—*]\s")
_SENT_END = re.compile(r"(?<=[a-z]{3})\.\s")
# (office *access* is optional; "travel to our Bristol office" does say where the hire lives, so it is not a cue)
_LOC_CUT = re.compile(r"(?i)\b(access to|office space|co-?working|time ?zones?|prefer\w*|proximity|overlap\w*|"
                      r"ideal(ly)?)\b")
# "We're hiring remotely across the UK, Ireland, and European time zones": a hiring scope, whatever words follow
_TZ_HIRING = re.compile(r"(?i)\b(hiring|hire|recruiting) (remotely |only )?(in|across|from|within)\b[^.]*$")


def _tz_clause(desc: str, m: re.Match) -> tuple[str, str]:
    """The sentence or bullet around a time-zone match, as (text before, text after) the match (<=250 chars each)."""
    lo = max(0, m.start() - 250)
    before = desc[lo:m.start()]
    cut = [x.end() for x in _CLAUSE_END.finditer(before)]
    after = desc[m.end():m.end() + 250]
    e = _CLAUSE_END.search(after)
    return before[cut[-1] if cut else 0:], after[:e.start() if e else len(after)]


def _tz_required(desc: str, rx: re.Pattern) -> bool:
    """True when some mention of this time-zone family is stated as a requirement, not a preference. The match itself
    ("ET business hours") is left out of the test: the requirement cue must come from the rest of the clause."""
    for m in rx.finditer(desc):
        pre, post = _tz_clause(desc, m)
        c = pre + " " + post
        if (_TZ_HARD.search(c) and not _TZ_SOFT.search(c)) or _TZ_HIRING.search(pre):
            return True
    return False


def scope_from_text(desc: str | None) -> tuple[list[str], list[str], bool]:
    """For remote jobs without a location country: countries/regions from 'must be based in X' style phrases."""
    if not desc:
        return [], [], False
    countries, regions = [], []
    low = desc.lower()
    # matching the lowercased text without re.I is ~5x faster; spans map back to the original (case matters
    # for "US"/"UK") as long as lowercasing kept the length
    it = _SCOPE_LOW.finditer(low) if len(low) == len(desc) else _SCOPE_I.finditer(desc)
    for m in it:
        p = parse_location(desc[m.start(1):m.end(1)])
        countries += [c for c in p["countries"] if c not in countries]
        regions += [r for r in p["regions"] if r not in regions]
        if len(countries) + len(regions) > 12:
            break
    for m in _BASED.finditer(desc):
        p = parse_location(m.group(1))
        countries += [c for c in p["countries"] if c not in countries]
        regions += [r for r in p["regions"] if r not in regions]
    tz = False
    if not countries and not regions:
        if _US_BENEFITS.search(desc) or _tz_required(desc, _TZ_US):    # 401(k); "must work PST hours"
            countries.append("US"); tz = True
        elif _tz_required(desc, _TZ_NA):
            regions.append("NA"); tz = True
        elif _tz_required(desc, _TZ_EU):
            regions.append("EUROPE"); tz = True
        elif _tz_required(desc, _TZ_IN):
            countries.append("IN"); tz = True
    return countries, regions, tz


LOC_LINE = re.compile(
    r"(?im)(?:^[\s*\-•#>]*|\b)(?:job |work |office |primary )?(?:location|locations|standort|arbeitsort|einsatzort|"
    r"lieu de travail|localisation|ubicaci[oó]n|locatie|werklocatie|sede)\s*\**\s*:\s*\**\s*([^\n]{2,80})"
)


def desc_location(desc: str | None, remote: bool = False) -> tuple[list[str], list[str]]:
    """Countries/regions from the description when the location fields are empty or unparseable."""
    if not desc:
        return [], []
    for m in LOC_LINE.finditer(desc[:20000]):
        v = m.group(1)
        if remote:
            # for a remote job, places after an office-access / time-zone / preference cue are not where the hire
            # may live: "This is a remote role. We provide access to office space in San Francisco" -> nothing,
            # "Remote (US). You'll work US hours, Pacific time preferred" -> US, "Proximity to US time zones would be
            # ideal" -> nothing. Each sentence is cut at its first cue.
            v = ". ".join(_LOC_CUT.split(s, 1)[0] for s in _SENT_END.split(v))
        p = parse_location(v)
        if p["countries"] or p["regions"]:
            return p["countries"], [x for x in p["regions"] if x != "GLOBAL"]
    sc, sr, tz = scope_from_text(desc[:20000])
    if tz:                                   # a time zone alone does not place an onsite job
        return [], []
    return sc, sr


def struct_mode(source: str, remote: str | None, workplace: str | None, hybrid: bool | None) -> str | None:
    """Mode from ATS-structured fields only (Lever/Gem/Gupy/Oracle workplace, SmartRecruiters/Recruitee hybrid flag,
    Workday free-text remoteType, UKG JobLocationType)."""
    if workplace:
        m = STRUCT_MAP.get(workplace.strip().lower())
        if m:
            return m
    if hybrid is True:
        return "hybrid"
    if remote is None:
        return None
    r = remote.strip().lower()
    if source == "ukg":
        return {"1": "onsite", "2": "remote"}.get(r)
    if r in ("true", "false", "0", "1", "2", "", "not applicable", "not specified"):
        return None
    return STRUCT_MAP.get(r)


def _covers(countries: list[str], region: str, frac: float = 0.8) -> bool:
    rs = REGION_COUNTRIES[region]
    return len(rs & set(countries)) >= frac * len(rs)


def decide(r: dict) -> tuple[str, list[str], list[str], bool | None, float]:
    """One job -> (mode, countries, regions, sponsors_visa, confidence).

    r keys: source, remote, workplace, hybrid, loc (parse_location output), country_col (list), currency,
            d_remote, d_hybrid, d_onsite, d_global, visa_neg, visa_pos, t_remote, t_hybrid, t_onsite, scope (lazy fn)
    """
    src = r["source"]
    loc = r["loc"]
    lmodes = loc["modes"]
    countries = list(loc["countries"])
    regions = list(loc["regions"])
    # country column is reliable for national portals and Amazon/Google; elsewhere only a fallback
    if r["country_col"]:
        if src in ONSITE_DEFAULT:
            countries = list(r["country_col"])          # national portals: the country field is authoritative
        elif not countries:
            countries = list(r["country_col"])

    rem = (r["remote"] or "").strip().lower()
    sm = struct_mode(src, r["remote"], r["workplace"], r["hybrid"])
    mode, conf = None, 0.0
    if sm:
        mode, conf = sm, 0.9
    elif lmodes - {"onsite"}:
        mode = "remote" if "remote" in lmodes else "hybrid"
        conf = 0.85
    elif r["t_remote"] and not r["t_hybrid"]:
        mode, conf = "remote", 0.8
    elif r["t_hybrid"]:
        mode, conf = "hybrid", 0.8
    elif src in REMOTE_BOARDS:
        mode, conf = "remote", 0.85
    elif regions and not countries:
        # "Remote, Global"-like strings are caught above; a bare region ("Europe", "APAC") with remote flag
        mode, conf = ("remote", 0.7) if rem == "true" else (None, 0.0)
    if mode is None:
        # description cues; hybrid beats a bare remote mention, explicit full-remote beats hybrid
        if r["d_remote"] and not r["d_hybrid"] and not r["d_onsite"]:
            mode, conf = "remote", 0.7
        elif r["d_hybrid"] and not r["d_onsite"]:
            mode, conf = "hybrid", 0.65
        elif r["d_onsite"]:
            mode, conf = "onsite", 0.7
        elif rem in ("true",) and src not in ("ashby",):
            mode, conf = "remote", 0.7
        elif rem == "true" and src == "ashby":
            mode, conf = ("remote", 0.5) if not countries or "remote" in (r["title"] or "").lower() else ("hybrid", 0.45)
        elif r["d_remote"]:
            mode, conf = "hybrid", 0.5
        elif "onsite" in lmodes or r["t_onsite"]:
            mode, conf = "onsite", 0.8
        elif countries or regions:
            mode = "onsite"
            conf = 0.75 if src in ONSITE_DEFAULT else (0.65 if rem in ("false", "0") else 0.6)
        else:
            mode, conf = "unknown", 0.2

    # ---- remote scope
    if mode == "remote":
        # a long explicit country list is global only when it names the big markets: board exports such as
        # "Afghanistan, Albania, ... (no United States)" list ~200 countries and still exclude the US
        if ("GLOBAL" in regions and not countries) or (len(countries) >= 150 and MAJOR <= set(countries)):
            mode, countries, regions = "remote_global", [], ["GLOBAL"]
        elif countries or regions:
            mode = "remote_region"          # "Anywhere in France", "Remote (US only)", "Remote - EMEA"
            regions = [x for x in regions if x != "GLOBAL"]
            # a list that covers (almost) a whole region names that region explicitly
            for reg in ("LATAM", "EUROPE", "EU", "APAC", "AFRICA", "MENA"):
                if len(countries) >= 5 and _covers(countries, reg) and reg not in regions:
                    regions.append(reg)
        else:
            sc, sr, tz = r["scope"]()
            if r["d_global"] and not sc:
                mode, regions, conf = "remote_global", ["GLOBAL"], min(conf, 0.6)
            elif sc or sr:
                mode, countries, regions = "remote_region", sc, sr
                conf = min(conf, 0.5 if tz else 0.6)
            elif r["currency"] in CURRENCY_CC and r["currency"] != "USD":   # USD is a global default on remote boards
                mode, countries, conf = "remote_region", [CURRENCY_CC[r["currency"]]], min(conf, 0.4)
            else:
                mode, conf = "remote_region", 0.3       # remote, scope unknown: empty lists
    if mode in ("onsite", "hybrid", "unknown") and "GLOBAL" in regions:
        regions = [x for x in regions if x != "GLOBAL"]
    if mode != "remote_global" and not countries and not regions and "desc" in r:
        # description fallback: a "Location: ..." line, then "must be based in / authorized to work in X"
        dc, dr = desc_location(r["desc"](), remote=mode == "remote_region")
        if dc or dr:
            countries, regions = dc, dr
            conf = min(conf, 0.45) if mode != "unknown" else 0.3
    if mode != "remote_global" and not countries and not regions:
        # last resorts: a place in the title ("AI Trainer (Freelance - Edinburgh)"), then single-country sources
        tp = parse_location(r.get("title"), codes=False)
        countries = tp["countries"][:3] or ([SOURCE_COUNTRY[src]] if src in SOURCE_COUNTRY else [])
        if countries:
            conf = min(conf, 0.4) if mode != "unknown" else 0.25

    visa = None
    if r["visa_neg"]:
        visa = False                     # explicit "no sponsorship" wins over boilerplate positives
    elif r["visa_pos"]:
        visa = True
    elif r.get("visa_weak"):
        visa = False                     # "must have the right to work in X"
    return mode, countries, regions, visa, conf
