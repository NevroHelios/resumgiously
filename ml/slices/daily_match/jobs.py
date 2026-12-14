"""Per-job match features: age, level, location mode + countries, company key.

Upstream tables (C3 job_location, C16 job_level, C2 job_structure) are used when they exist; otherwise each feature has a
documented regex fallback that lives only here. Row order == corpus row order == BM25 doc id.
"""
import os
import re
from datetime import date

import polars as pl

from ml.core import contracts
from ml.slices.daily_match import pay

# ---------------------------------------------------------------- dates
def age_days_expr(day: str) -> pl.Expr:
    """posted -> age in days relative to `day`. Formats seen: epoch s, epoch ms, ISO (with T/space/Z/offset/UTC),
    'October 16, 2026'. Unparseable/missing -> null (treated as 'date unknown', not as stale)."""
    p = pl.col("posted").str.strip_chars()
    d = (
        pl.when(p.str.contains(r"^\d{13}$")).then(pl.from_epoch(p.cast(pl.Int64, strict=False), time_unit="ms").dt.date())
        .when(p.str.contains(r"^\d{10}$")).then(pl.from_epoch(p.cast(pl.Int64, strict=False), time_unit="s").dt.date())
        .when(p.str.contains(r"^\d{4}-\d{2}-\d{2}")).then(p.str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False))
        .otherwise(p.str.to_date("%B %d, %Y", strict=False))
    )
    ref = date.fromisoformat(day)
    return (pl.lit(ref) - d).dt.total_days().clip(lower_bound=0).cast(pl.Float32).alias("age_days")


# ---------------------------------------------------------------- level (C16 fallback: generic ladder on title words)
_LEVEL_RULES = [  # first match wins; order matters (e.g. "associate director" -> director)
    (0, r"\b(intern|internship|trainee|apprentice|praktikant\w*|werkstudent\w*|stagiaire|stage|becari[oa]|pasante|estagi[aá]ri[oa]|стаж[её]р\w*|практикант\w*)\b"),
    (6, r"\b(director|vp|vice president|chief|cto|ceo|cfo|coo|head of|direktor\w*|директор\w*|geschäftsführer\w*)\b"),
    (5, r"\b(manager|head|leiter\w*|руководител\w*|начальник\w*|jefe|gerente|responsable)\b"),
    (4, r"\b(lead|staff|principal|architect|ведущ\w*)\b"),
    (3, r"\b(senior|sr|snr|sde ?(3|iii)|старш\w*)\b"),
    (1, r"\b(junior|jr|entry|graduate|new grad|associate|assistant|fresher|младш\w*)\b"),
]
_LEVEL_RES = [(lvl, re.compile(rx, re.I)) for lvl, rx in _LEVEL_RULES]


RULE_CONF, PLAIN_CONF = 0.8, 0.3   # explicit seniority word vs plain title ("GenAI Engineer": seniority not stated)


def level_from_title(title: str | None) -> tuple[int, float]:
    """-> (level, confidence). A plain title is a weak guess of mid (2): the hard level band skips it, the score
    only nudges it (see rank.level_fit)."""
    t = title or ""
    for lvl, rx in _LEVEL_RES:
        if rx.search(t):
            return lvl, RULE_CONF
    return 2, PLAIN_CONF


# ---------------------------------------------------------------- location (C3 fallback)
from ml.slices.daily_match.iso_countries import ISO2_NAME, ISO3_TO_2, NAME_TO_2 as ISO_NAME_TO_2  # noqa: E402

COUNTRY_ALIASES = {
    "IN": ["india", "ind", "bharat"], "US": ["united states", "united states of america", "usa", "us", "u.s."],
    "GB": ["united kingdom", "uk", "gbr", "great britain", "england", "scotland", "wales"], "DE": ["germany", "deutschland", "deu"],
    "RU": ["russia", "russian federation", "rus", "россия"], "FR": ["france", "fra"], "ES": ["spain", "españa", "esp"],
    "IT": ["italy", "italia", "ita"], "NL": ["netherlands", "the netherlands", "nld", "holland"], "BE": ["belgium", "bel"],
    "AT": ["austria", "österreich", "aut"], "CH": ["switzerland", "schweiz", "che"], "SE": ["sweden", "swe"],
    "NO": ["norway", "nor"], "DK": ["denmark", "dnk"], "FI": ["finland", "fin"], "PL": ["poland", "polska", "pol"],
    "CZ": ["czechia", "czech republic", "cze"], "SK": ["slovakia", "svk"], "HU": ["hungary", "hun"], "RO": ["romania", "rou"],
    "BG": ["bulgaria", "bgr"], "HR": ["croatia", "hrv"], "SI": ["slovenia", "svn"], "PT": ["portugal", "prt"],
    "IE": ["ireland", "irl"], "LU": ["luxembourg", "lux"], "GR": ["greece", "grc"], "EE": ["estonia", "est"],
    "LV": ["latvia", "lva"], "LT": ["lithuania", "ltu"], "MT": ["malta", "mlt"], "CY": ["cyprus", "cyp"],
    "CA": ["canada", "can"], "MX": ["mexico", "méxico", "mex"], "BR": ["brazil", "brasil", "bra"], "AR": ["argentina", "arg"],
    "CO": ["colombia", "col"], "CL": ["chile", "chl"], "PE": ["peru", "per"], "CR": ["costa rica", "cri"],
    "AU": ["australia", "aus"], "NZ": ["new zealand", "nzl"], "SG": ["singapore", "sgp"], "MY": ["malaysia", "mys"],
    "ID": ["indonesia", "idn"], "PH": ["philippines", "phl"], "TH": ["thailand", "tha"], "VN": ["vietnam", "viet nam", "vnm"],
    "JP": ["japan", "jpn", "東京都", "日本"], "KR": ["south korea", "korea", "kor"], "CN": ["china", "chn"], "HK": ["hong kong", "hkg"],
    "TW": ["taiwan", "twn"], "AE": ["united arab emirates", "uae", "are", "dubai", "abu dhabi"], "SA": ["saudi arabia", "sau"],
    "IL": ["israel", "isr"], "TR": ["turkey", "türkiye", "tur"], "EG": ["egypt", "egy"], "ZA": ["south africa", "zaf"],
    "NG": ["nigeria", "nga"], "KE": ["kenya", "ken"], "PK": ["pakistan", "pak"], "BD": ["bangladesh", "bgd"],
    "LK": ["sri lanka", "lka"], "NP": ["nepal", "npl"], "UA": ["ukraine", "ukr"], "QA": ["qatar", "qat"],
}
CITY_COUNTRY = {
    "IN": ["bengaluru", "bangalore", "pune", "mumbai", "bombay", "hyderabad", "hyderābād", "delhi", "new delhi", "gurgaon",
           "gurugram", "noida", "chennai", "kolkata", "calcutta", "ahmedabad", "kochi", "cochin", "coimbatore", "indore",
           "jaipur", "lucknow", "chandigarh", "thiruvananthapuram", "trivandrum", "nagpur", "vadodara", "surat",
           "visakhapatnam", "bhubaneswar", "mysore", "mysuru", "mangalore", "navi mumbai", "thane", "bhopal", "patna",
           "maharashtra", "mahārāshtra", "karnataka", "telangana", "tamil nadu", "kerala", "gujarat", "uttar pradesh",
           "haryana", "west bengal", "rajasthan"],
    "US": ["san francisco", "new york", "nyc", "seattle", "boston", "austin", "chicago", "los angeles", "palo alto",
           "mountain view", "menlo park", "sunnyvale", "san jose", "washington, dc", "denver", "atlanta", "bay area"],
    "GB": ["london", "manchester", "edinburgh", "cambridge, uk", "oxford, uk"],
    "DE": ["berlin", "munich", "münchen", "hamburg", "frankfurt", "cologne", "köln", "stuttgart"],
    "FR": ["paris"], "NL": ["amsterdam", "rotterdam"], "CA": ["toronto", "vancouver", "montreal", "ottawa"],
    "SG": ["singapore"], "AU": ["sydney", "melbourne"], "JP": ["tokyo"], "IE": ["dublin"], "ES": ["madrid", "barcelona"],
    "PL": ["warsaw", "kraków", "krakow"], "RU": ["moscow", "москва", "санкт-петербург", "область", "край"],
}
# metro areas a user can name in their target ("Hyderabad or Bengaluru", "Austin hybrid"): aliases matched in the job's
# location text (lowercase, word bounded). Indian state names/codes stand in for their capital metro, since many Indian
# postings give only "TS, India" / "KA, India"; Paris includes the Île-de-France suburbs and the "A8" region code.
METROS = {
    "bengaluru": ["bengaluru", "bangalore", "karnataka", "ka, india", "ka, ind"],
    "hyderabad": ["hyderabad", "hyderābād", "secunderabad", "telangana", "ts, india"],
    "pune": ["pune"], "mumbai": ["mumbai", "bombay", "navi mumbai", "thane"],
    "delhi ncr": ["delhi", "new delhi", "gurgaon", "gurugram", "noida", "ncr", "dl, india", "hr, india"],
    "chennai": ["chennai", "tn, india", "tamil nadu"], "kolkata": ["kolkata", "calcutta", "wb, india"],
    "austin": ["austin"], "san francisco": ["san francisco", "bay area", "palo alto", "mountain view", "menlo park",
                                           "sunnyvale", "san jose", "redwood city", "san mateo", "oakland"],
    "new york": ["new york", "nyc", "brooklyn"], "seattle": ["seattle", "bellevue", "redmond"],
    "boston": ["boston", "cambridge, ma"], "london": ["london"], "berlin": ["berlin"], "munich": ["munich", "münchen"],
    "hamburg": ["hamburg"], "amsterdam": ["amsterdam"], "warsaw": ["warsaw", "warszawa"],
    "krakow": ["kraków", "krakow"], "paris": ["paris", "île-de-france", "ile-de-france", "idf", "a8", "courbevoie",
                                             "puteaux", "nanterre", "la défense", "la defense", "boulogne", "issy",
                                             "levallois", "saint-denis", "noisy-le-grand", "montrouge", "neuilly"],
    "toronto": ["toronto"], "singapore": ["singapore"], "dublin": ["dublin"],
}
US_STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA "
                "RI SC SD TN TX UT VT VA WA WV WI WY DC".split())

_NAME2ISO = {}
for iso, names in {**COUNTRY_ALIASES}.items():
    for n in names:
        _NAME2ISO[n] = iso
_CITY2ISO = {c: iso for iso, cs in CITY_COUNTRY.items() for c in cs}
_ALL_NAMES = sorted(set(_NAME2ISO) | set(_CITY2ISO), key=lambda n: (-len(n), n))   # deterministic order
_NAME_RE = re.compile(r"(?<![\w.])(" + "|".join(re.escape(n) for n in _ALL_NAMES if len(n) > 3 or n in ("uk", "uae"))
                      + r")(?!\w)", re.I)
_SHORT_RE = re.compile(r"(?:^|[\s,(/-])([A-Z]{2,3})(?=$|[\s,)/-])")  # ISO2/ISO3 codes in their usual capitals
_REMOTE_RE = re.compile(r"\b(remote|anywhere|worldwide|work from home|wfh|fully virtual|distributed|telecommute)\b", re.I)
_REMOTE_LIKE_RE = re.compile(r"remote|anywhere|worldwide|home ?office|work from home|wfh|virtual|distributed|"
                             r"telecommut|teletrabajo|remoto|télétravail|fernarbeit|mobiles arbeiten|удал[её]н", re.I)
_GLOBAL_RE = re.compile(r"\b(global|worldwide|anywhere|international)\b", re.I)
_HYBRID_RE = re.compile(r"\bhybrid\b", re.I)
_ONSITE_RE = re.compile(r"\b(on-?site|in[- ]office|office)\b", re.I)


def normalize_country(code: str | None) -> str | None:
    """A country code or name -> ISO 3166 alpha-2, for every country (iso_countries); None when not a country."""
    if not code:
        return None
    c = code.strip()
    if len(c) == 2 and c.isalpha():
        c = c.upper()
        c = "GB" if c == "UK" else c
        return c if c in COUNTRY_ALIASES or c in ISO2_NAME else None
    if len(c) == 3 and c.isalpha() and c.upper() in ISO3_TO_2:
        return ISO3_TO_2[c.upper()]
    return _NAME2ISO.get(c.lower()) or ISO_NAME_TO_2.get(c.lower())


def _text_code(code: str) -> str | None:
    """A 2-3 letter capitalised code seen in free text: only the main job markets (COUNTRY_ALIASES), so "AI", "ML",
    "BI" or "PM" in a title are not read as Anguilla, Mali, Burundi or Saint Pierre."""
    iso = normalize_country(code)
    return iso if iso in COUNTRY_ALIASES else None


def countries_from_text(text: str | None) -> list[str]:
    if not text:
        return []
    out = []
    for m in _NAME_RE.finditer(text):
        n = m.group(1).lower()
        out.append(_NAME2ISO.get(n) or _CITY2ISO.get(n))
    if out:                          # short codes only when no name/city matched ("TN, India" is Tamil Nadu, not Tennessee)
        return sorted({c for c in out if c})
    for m in _SHORT_RE.finditer(text):
        code = m.group(1)
        if code == "IN":            # Indiana vs India: India only via cities/names (caught above)
            continue
        if len(code) == 2 and code in US_STATES and code not in ("CH",):
            out.append("US")
        else:
            iso = _text_code(code) if len(code) == 2 else _NAME2ISO.get(code.lower())
            if iso:
                out.append(iso)
    return sorted({c for c in out if c})


def location_fallback(location, country, remote, workplace) -> tuple[str, list[str]]:
    """-> (mode, countries). Modes: onsite | hybrid | remote_global | remote_region | remote_unspecified | unknown.
    'remote_unspecified' (not in the C3 contract) = says remote, no geography: eligible everywhere with a lower fit."""
    cs = set()
    for part in re.split(r"[,;]", country or ""):
        iso = normalize_country(part)
        if iso:
            cs.add(iso)
    cs.update(countries_from_text(location))
    loc = location or ""
    rem = (remote or "").strip().lower()
    wp = (workplace or "").strip().lower()
    is_remote = (rem in ("true", "remote", "fully virtual", "this is a remote position") or wp == "remote"
                 or bool(_REMOTE_RE.search(loc)))
    is_hybrid = "hybrid" in rem or "hybrid" in wp or bool(_HYBRID_RE.search(loc))
    if is_remote and not is_hybrid:
        if _GLOBAL_RE.search(loc) or len(cs) >= 10:
            return "remote_global", sorted(cs)
        return ("remote_region" if cs else "remote_unspecified"), sorted(cs)
    if cs:
        return ("hybrid" if is_hybrid else "onsite"), sorted(cs)
    return "unknown", []


# world regions -> countries, for remote_region jobs scoped by region only (C3 writes the region codes; same sets as
# ingest_jobs/location/geo.py, copied because slices do not import each other)
_EU = "AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split()
_EUROPE = _EU + "GB CH NO IS LI AL BA ME MK RS XK UA MD BY GE AM AZ AD MC SM VA GI GG JE IM FO AX TR RU".split()
_NA = ["US", "CA"]
_LATAM = ("MX GT BZ SV HN NI CR PA CU DO HT JM PR BS BB TT AG DM GD KN LC VC AW CW BQ SX KY TC VG VI AI MS BM GP MQ "
          "BL MF CO VE EC PE BO CL AR UY PY BR GY SR GF FK").split()
_MENA = "DZ BH EG IR IQ IL JO KW LB LY MA OM PS QA SA SY TN AE YE EH".split()
_AFRICA = ("DZ AO BJ BW BF BI CV CM CF TD KM CG CD CI DJ EG GQ ER SZ ET GA GM GH GN GW KE LS LR LY MG MW ML MR MU YT MA "
           "MZ NA NE NG RE RW SH ST SN SC SL SO ZA SS SD TZ TG TN UG EH ZM ZW").split()
_APAC = ("AU NZ CN HK MO TW JP KR KP MN SG MY ID TH VN PH KH LA MM BN TL IN PK BD LK NP BT MV PG FJ SB VU NC PF WS TO "
         "KI TV NR PW FM MH GU MP AS CK NU TK WF NF CX CC KZ KG TJ TM UZ").split()
REGION_COUNTRIES = {"EU": _EU, "EUROPE": _EUROPE, "NA": _NA, "LATAM": _LATAM, "AMERICAS": _NA + _LATAM, "MENA": _MENA,
                    "AFRICA": _AFRICA, "APAC": _APAC, "EMEA": sorted(set(_EUROPE + _MENA + _AFRICA))}


# ---------------------------------------------------------------- title key (duplicate postings)
# words that do not change which job it is: seniority, gender tags, contract words, filler
TITLE_NOISE = set("""senior sr snr junior jr mid level lead staff principal associate intern internship trainee entry
    graduate m w d f x h mwd mfd all gender genders diverse divers mensch remote hybrid onsite site full time part
    contract permanent fte temporary vollzeit teilzeit role position job opening opportunity hiring urgent new
    i ii iii iv 1 2 3""".split())
_TITLE_TOK = re.compile(r"(?u)[^\W_]+")


def title_key(title: str | None, company: str | None) -> str:
    """Normalised title for duplicate detection: lowercase word set minus TITLE_NOISE and minus the company's own words
    ("Research Scientist, Interpretability, DeepMind" at "Google DeepMind" == "Research Scientist, Interpretability")."""
    comp = set(_TITLE_TOK.findall((company or "").lower()))
    toks = {t for t in _TITLE_TOK.findall((title or "").lower()) if t not in TITLE_NOISE and t not in comp}
    return " ".join(sorted(toks))


# ---------------------------------------------------------------- company key
def company_key_expr() -> pl.Expr:
    return (pl.col("company").fill_null("").str.to_lowercase()
            .str.replace_all(r"[^\w]+", " ")
            .str.replace_all(r"\b(inc|llc|ltd|limited|gmbh|pvt|private|corp|corporation|co|plc|ag|sa|bv)\b", "")
            .str.replace_all(r"\s+", "").alias("company_key"))


# ---------------------------------------------------------------- unpaid trial (C15)
def unpaid_trial_expr() -> pl.Expr:
    return (pl.col("description").fill_null("").str.slice(0, 3000)
            .str.contains(r"(?i)\bunpaid\b|trial (month|period)|first month (is )?(a )?trial").alias("unpaid_trial"))


# an unpaid posting: the board's own paid/unpaid field (Unstop) or the JD says so. Its pay counts as 0, so any salary
# floor the user sets drops it (a job that simply doesn't state pay still passes a floor)
UNPAID_DESC_RE = (r"(?i)\bunpaid\s+(internship|position|role|opportunity|work|basis|apprenticeship)\b|"
                  r"\b(internship|position|role|opportunity) is (an? )?unpaid\b|\bno stipend\b|\bwithout (any )?stipend\b|"
                  r"\bstipend\s*[:\-]?\s*(nil|none|n/a|not (provided|applicable|offered))\b|\bvolunteer (basis|position|role)\b")
UNPAID_EXTRA_RE = r'"paid"\s*:\s*("unpaid"|false)|"stipend"\s*:\s*"?0"?[,}]'


def unpaid_expr() -> pl.Expr:
    return pl.col("description").fill_null("").str.slice(0, 4000).str.contains(UNPAID_DESC_RE).alias("unpaid_desc")


# ---------------------------------------------------------------- round 7: what kind of engagement the posting is
# gig: data labelling / rating / "talent hub" contributor work sold as AI jobs (not engineering employment)
GIG_TITLE_RE = (r"(?i)\b(annotat\w*|data label+\w*|label+ers?|rater|raters|ai trainer|ai tutor|"
                r"talent (hub|community|pool|network)|contributors?|transcri\w+|translation validator|linguists?|"
                r"data quality (analyst|specialist|associate|rater)|prompt writer|freelance tasker|ai evaluators?|"
                r"evaluators?,|prize|competition|hackathon)\b")
# (not "join our talent community" (careers-site boilerplate) nor "review AI-generated code" (normal engineering))
# evaluating AI output, labelling tooling and "no coding required" all occur in real engineering JDs: not cues
GIG_DESC_RE = (r"(?i)\b(join our (contributor|expert) (community|network|pool)|join our talent hub|"
               r"(paid|pay) (per|by the) task|flexible,? remote tasks|work on your own schedule|"
               r"(this|it) is a non-?technical (role|position|job)|non-?technical (role|position))\b")
# sales / client-acquisition work under an AI title: >= 3 of these in the JD head
SALES_DESC_RE = (r"(?i)\b(sales (quota|targets?)|quota|commissions?|cold[- ]call\w*|lead generation|generate leads|"
                 r"client acquisition|business development|closing deals|close deals|inbound calls|outbound calls|"
                 r"upsell\w*|cross-sell\w*|revenue targets?|pipeline of (clients|customers|prospects))\b")
TYPE_DESC_RE = r"(?i)\b(?:job|employment|position|engagement) type\s*[:\-]\s*([a-z ,/()-]{3,40})"
JOB_TYPES = ("full_time", "part_time", "contract", "temporary", "volunteer", "internship")
_TYPE_RE = {
    "full_time": r"full[\s_-]?time|permanent|\bregular\b|\bcdi\b|vollzeit",
    "part_time": r"part[\s_-]?time|teilzeit|temps partiel",
    "contract": r"\bcontract\b|contractor|freelanc|\bcdd\b",
    "temporary": r"temporar|fixed[\s-]?term|seasonal|befristet|\b\d{1,2}(?:\s*-\s*\d{1,2})?[\s-]?months?\b",
    "volunteer": r"volunteer|pro[\s-]?bono",
    "internship": r"\bintern\b|internship|trainee|apprentice|werkstudent|working student|praktik|\bstage\b|stagiaire",
}
# years asked in the title: "4+ Years", "(3-5 yrs)", "5 years exp"; a bare "1 year" (contract length) is not read
TITLE_YRS_RE = (r"(?i)(\d{1,2})\s*(?:\+|(?:-|–|to)\s*\d{1,2})\s*(?:years?|yrs?)\b",
                r"(?i)(\d{1,2})\s*(?:years?|yrs?)\s*(?:of\s*)?(?:exp|experience)\b")


def engagement_exprs() -> list[pl.Expr]:
    """From the description (streamed): its length, the gig flag's JD half, and a stated 'Job type:' line."""
    d = pl.col("description").fill_null("")
    head = d.str.slice(0, 6000)
    return [d.str.len_chars().alias("desc_n"),
            (head.str.contains(GIG_DESC_RE) | (head.str.count_matches(SALES_DESC_RE) >= 3)).alias("gig_desc"),
            d.str.slice(0, 6000).str.extract(TYPE_DESC_RE, 1).str.to_lowercase().alias("type_desc")]


def job_types_expr() -> pl.Expr:
    s = pl.concat_str([pl.col("employment_type").cast(pl.String).fill_null(""), pl.col("type_desc").fill_null(""),
                       pl.col("title").fill_null("")], separator=" | ").str.to_lowercase()
    return pl.concat_list([pl.when(s.str.contains(rx)).then(pl.lit(k)) for k, rx in _TYPE_RE.items()]
                          ).list.drop_nulls().alias("job_types")


def title_years_expr() -> pl.Expr:
    t = pl.col("title").fill_null("")
    return pl.coalesce([t.str.extract(rx, 1) for rx in TITLE_YRS_RE]).cast(pl.Float32, strict=False).alias("title_years")


# ---------------------------------------------------------------- seniority from years asked (C2 exp_min)
STRUCT_EXTRA = {"jd_level_min": pl.Int8, "jd_level_cues": pl.List(pl.String), "program_kind": pl.String,
                "scam_cues": pl.List(pl.String)}
# a posting is from a real employer channel when it comes from the employer's own ATS / careers site, a public
# employment service, an intergovernmental body or a curated impact board, or links to a known ATS
VERIFIED_TYPES = ("employer_ats", "employer_site", "org_career_page", "public_employment_portal", "intergovernmental",
                  "impact_job_board")
ATS_HOST_RE = (r"(?i)://[^/]*(?:greenhouse\.io|lever\.co|ashbyhq\.com|workable\.com|smartrecruiters\.com|"
               r"myworkdayjobs\.com|recruitee\.com|personio\.|teamtailor\.com|bamboohr\.com|jobvite\.com|icims\.com|"
               r"keka\.com|zohorecruit\.|freshteam\.com|darwinbox\.|breezy\.hr|jazzhr\.com|rippling\.com|"
               r"successfactors\.|oraclecloud\.com|taleo\.net)")


def verified_rows(jobs: pl.DataFrame) -> pl.DataFrame:
    """idx -> verified_src: this posting itself comes from a verified channel (see VERIFIED_TYPES / ATS_HOST_RE)."""
    e = pl.lit(False)
    if "source_type" in jobs.columns:
        e = e | pl.col("source_type").is_in(VERIFIED_TYPES).fill_null(False)
    for c in ("url", "apply_url"):
        if c in jobs.columns:
            e = e | pl.col(c).fill_null("").str.contains(ATS_HOST_RE)
    return jobs.select("idx", e.alias("verified_src"))


def skill_lists(js: pl.DataFrame) -> pl.DataFrame:
    """uid -> skill_ids (all), must_ids (named in requirements or the title, never only under nice-to-have),
    nice_ids (named only under nice-to-have)."""
    g = js.group_by("uid", "skill_id").agg(
        pl.col("section").is_in(["requirements", "title"]).any().alias("req"),
        (pl.col("section") == "nice_to_have").any().alias("nice"))
    return g.group_by("uid").agg(
        pl.col("skill_id").alias("skill_ids"),
        pl.col("skill_id").filter(pl.col("req")).alias("must_ids"),
        pl.col("skill_id").filter(pl.col("nice") & ~pl.col("req")).alias("nice_ids"))


def bump_level_by_jd(df: pl.DataFrame) -> pl.DataFrame:
    """C2 jd_level_min (ownership / lead / sole-engineer cues in the JD) raises a level the title only guessed:
    a plain "AI Platform Engineer" that must "own the infrastructure end to end" is not entry level. Only upward,
    only when the level is a weak guess (level_conf < level_bump_max_conf) and not an explicit intern title."""
    from ml.slices.daily_match.config import CFG
    up = (pl.col("jd_level_min").is_not_null() & (pl.col("jd_level_min") > pl.col("level"))
          & (pl.col("level_conf") < CFG["level_bump_max_conf"]) & (pl.col("level") >= 1))
    return df.with_columns(
        pl.when(up).then(pl.col("jd_level_min")).otherwise("level").cast(pl.Int8).alias("level"),
        pl.when(up).then(pl.lit(CFG["exp_level_conf"], pl.Float32)).otherwise("level_conf").alias("level_conf"),
        pl.when(up).then(pl.col("level_src") + "+jd").otherwise("level_src").alias("level_src"))


def bump_level_by_exp(df: pl.DataFrame) -> pl.DataFrame:
    """When C16 is unsure of a job's level (level_conf < level_hard_min_conf), a stated minimum experience raises it:
    "5-10 yrs" on a plain "Data Engineer" title is a senior job, not a weak mid guess. Only upward, and the raised
    level gets exp_level_conf. level_src becomes '<src>+exp'."""
    from ml.slices.daily_match.config import CFG
    e = pl.col("exp_min")
    lv = pl.lit(None, pl.Int8)
    for y, l in reversed(CFG["exp_level"]):          # ascending thresholds: the last one that holds wins
        lv = pl.when(e >= y).then(pl.lit(l, pl.Int8)).otherwise(lv)
    up = e.is_not_null() & (pl.col("level_conf") < CFG["level_bump_max_conf"]) & (lv > pl.col("level"))
    return df.with_columns(lv.alias("_lv")).with_columns(
        pl.when(up).then(pl.col("_lv")).otherwise("level").cast(pl.Int8).alias("level"),
        pl.when(up).then(pl.lit(CFG["exp_level_conf"], pl.Float32)).otherwise("level_conf").alias("level_conf"),
        pl.when(up).then(pl.col("level_src") + "+exp").otherwise("level_src").alias("level_src"),
    ).drop("_lv")


# ---------------------------------------------------------------- assemble
def _maybe(table, day, dev, columns=None):
    p = contracts.path(table, day, dev)
    if not os.path.exists(p):
        return None
    if columns is not None:
        have = pl.read_parquet_schema(p)
        columns = [c for c in columns if c in have]
    df = pl.read_parquet(p, columns=columns)
    if table != "job_skills" and "uid" in df.columns:      # one row per job: a duplicate would shift every doc id
        df = df.unique("uid", keep="first", maintain_order=True)
    return df


def build_job_features(dev=False, day=contracts.DAY, jobs: pl.DataFrame | None = None) -> tuple[pl.DataFrame, dict]:
    """One row per corpus row (same order). Returns (features, provenance) where provenance says which tables were used."""
    if jobs is None:
        # the description column is 7 GB on the full corpus: only its unpaid-trial flag is needed, computed in a
        # streaming scan so the text is never held in memory
        src = contracts.corpus_path(dev)
        cols = ["uid", "company", "title", "location", "country", "remote", "posted", "salary_min", "salary_max",
                "salary_currency", "extra", "restricted", "source_type", "url", "apply_url", "employment_type"]
        have = set(pl.read_parquet_schema(src))
        jobs = pl.read_parquet(src, columns=[c for c in cols if c in have])
        # description flags per uid, cached: only rows never seen (or all rows after these regexes change) are scanned
        from ml.core.rowcache import by_key, code_version
        def _desc(miss):
            return (pl.scan_parquet(src).filter(pl.col("uid").is_in(miss["uid"].implode()))
                    .select("uid", unpaid_trial_expr(), unpaid_expr(), *engagement_exprs()).collect(engine="streaming"))
        fl = by_key("desc_flags", jobs.select("uid"), _desc,
                    code_version(unpaid_trial_expr, unpaid_expr, engagement_exprs), dev)
        jobs = jobs.join(fl, on="uid", how="left", maintain_order="left")
    df = jobs.with_row_index("idx").select(
        "idx", "uid", "company", "title", "location", "country", "remote",
        pl.col("extra").cast(pl.String).str.json_path_match("$.workplace").alias("workplace") if "extra" in jobs.columns
        else pl.lit(None, pl.String).alias("workplace"),
        age_days_expr(day),
        company_key_expr(),
        (pl.col("salary_min").is_not_null() | pl.col("salary_max").is_not_null()).alias("has_salary")
        if "salary_min" in jobs.columns else pl.lit(False).alias("has_salary"),
        *([pl.col("salary_min"), pl.col("salary_max"), pl.col("salary_currency")] if "salary_currency" in jobs.columns
          else [pl.lit(None, pl.String).alias(c) for c in ("salary_min", "salary_max", "salary_currency")]),
        unpaid_trial_expr() if "description" in jobs.columns
        else (pl.col("unpaid_trial") if "unpaid_trial" in jobs.columns else pl.lit(False).alias("unpaid_trial")),
        ((unpaid_expr() if "description" in jobs.columns else
          pl.col("unpaid_desc") if "unpaid_desc" in jobs.columns else pl.lit(False))
         | (pl.col("extra").cast(pl.String).fill_null("").str.contains(UNPAID_EXTRA_RE) if "extra" in jobs.columns
            else pl.lit(False))).fill_null(False).alias("unpaid"),
        # JobSpy rows (Indeed, LinkedIn, Glassdoor, Naukri) are internal-use only: never shown to a user
        pl.col("restricted").fill_null(False).alias("restricted") if "restricted" in jobs.columns
        else pl.lit(False).alias("restricted"),
        *(engagement_exprs() if "description" in jobs.columns else
          [pl.col(c) if c in jobs.columns else pl.lit(v, t).alias(c)
           for c, v, t in (("desc_n", None, pl.UInt32), ("gig_desc", False, pl.Boolean), ("type_desc", None, pl.String))]),
        pl.col("employment_type").cast(pl.String) if "employment_type" in jobs.columns
        else pl.lit(None, pl.String).alias("employment_type"),
    )
    df = df.with_columns(job_types_expr(), title_years_expr(),
                         (pl.col("title").fill_null("").str.contains(GIG_TITLE_RE) | pl.col("gig_desc").fill_null(False)).alias("gig"))
    prov = {}
    df = df.join(verified_rows(jobs.with_row_index("idx")), on="idx", how="left")
    df = df.with_columns(pl.col("verified_src").fill_null(False).any().over("company_key").alias("verified"))
    # ---- level
    lv = _maybe("job_level", day, dev)
    from ml.core.rowcache import by_key, code_version
    def _lv(m):
        res = [level_from_title(t) for t in m["title"].to_list()]
        return m.with_columns(pl.Series("level_rx", [r[0] for r in res], pl.Int8),
                              pl.Series("conf_rx", [r[1] for r in res], pl.Float32))
    titles = by_key("level_rx", df.select("title"), _lv, code_version(level_from_title), dev)
    df = df.join(titles, on="title", how="left", nulls_equal=True)
    if lv is not None:
        df = df.join(lv.select("uid", pl.col("level").cast(pl.Int8).alias("level_up"),
                               pl.col("confidence").cast(pl.Float32).fill_null(0.5).alias("conf_up")), on="uid", how="left")
        up = pl.col("level_up").is_not_null()
        df = df.with_columns(pl.when(up).then("level_up").otherwise("level_rx").alias("level"),
                             pl.when(up).then("conf_up").otherwise("conf_rx").alias("level_conf"),
                             pl.when(up).then(pl.lit("job_level")).otherwise(pl.lit("title_regex")).alias("level_src"))
        prov["job_level"] = f"used ({lv.height} rows)"
    else:
        df = df.with_columns(pl.col("level_rx").alias("level"), pl.col("conf_rx").alias("level_conf"),
                             pl.lit("title_regex").alias("level_src"))
        prov["job_level"] = "missing -> title regex"
    # ---- location
    def _loc(m):
        res = [location_fallback(*r) for r in m.iter_rows()]
        return m.with_columns(pl.Series("loc_mode", [x for x, _ in res], pl.String),
                              pl.Series("countries", [c for _, c in res], pl.List(pl.String)))
    keys = by_key("loc_fallback", df.select("location", "country", "remote", "workplace"), _loc,
                  code_version(location_fallback, normalize_country, extra=len(ISO2_NAME)), dev)
    df = df.join(keys, on=["location", "country", "remote", "workplace"], how="left", nulls_equal=True)
    jl = _maybe("job_location", day, dev)
    if jl is not None:
        has_visa = "sponsors_visa" in jl.columns
        has_reg = "regions" in jl.columns
        jl = jl.select("uid", pl.col("mode").alias("mode_up"),
                       (pl.col("sponsors_visa") if has_visa else pl.lit(None, pl.Boolean)).alias("sponsors_visa"),
                       (pl.col("regions") if has_reg else pl.lit([], pl.List(pl.String))).alias("regions_up"),
                       pl.col("countries").list.eval(pl.element().map_elements(lambda c: normalize_country(c) or c,
                                                                              return_dtype=pl.String)).alias("countries_up"))
        df = df.join(jl, on="uid", how="left")
        use = pl.col("mode_up").is_not_null() & (pl.col("mode_up") != "unknown")
        df = df.with_columns(pl.when(use).then("mode_up").otherwise("loc_mode").alias("loc_mode"),
                             pl.when(use).then("countries_up").otherwise("countries").alias("countries"),
                             pl.when(use).then("regions_up").otherwise(pl.lit([], pl.List(pl.String))).alias("regions"),
                             pl.when(use).then(pl.lit("job_location")).otherwise(pl.lit("regex")).alias("loc_src")
                             ).drop("mode_up", "countries_up", "regions_up")
        prov["job_location"] = f"used ({jl.height} rows; regex fallback where mode unknown/missing)"
    else:
        df = df.with_columns(pl.lit("regex").alias("loc_src"), pl.lit(None, pl.Boolean).alias("sponsors_visa"),
                             pl.lit([], pl.List(pl.String)).alias("regions"))
        prov["job_location"] = "missing -> location-text regex"
    df = df.with_columns(pl.col("countries").fill_null([]), pl.col("regions").fill_null([]))
    # remote scope: C3 writes remote jobs without a found scope as remote_region with empty lists. Those are shown to
    # everyone with the lower remote_unspecified fit; a GLOBAL region is remote_global; a named region (EUROPE, NA,
    # APAC ...) with no country list makes every country of that region eligible (elig_countries, used for masks, not
    # for display). When C3 lists countries they are authoritative (e.g. "Europe" minus sanctioned countries).
    regionless = pl.col("regions").list.set_difference(pl.lit(["GLOBAL"])).list.len() == 0
    df = df.with_columns(
        pl.when((pl.col("loc_mode") == "remote_region") & pl.col("regions").list.contains("GLOBAL")
                & (pl.col("countries").list.len() == 0)).then(pl.lit("remote_global"))
        .when((pl.col("loc_mode") == "remote_region") & (pl.col("countries").list.len() == 0) & regionless)
        .then(pl.lit("remote_unspecified")).otherwise("loc_mode").alias("loc_mode"))
    # audit (round 1): "remote, no scope" whose location text names a place and never says remote ("San Mateo" with an
    # ATS remote flag) is not remote-anywhere: a place we can read -> remote within that country (remote_region), a
    # place we cannot -> unknown (not shown). Empty/null location text keeps remote_unspecified.
    loc_txt = pl.col("location").fill_null("").str.strip_chars()
    suspect = ((pl.col("loc_mode") == "remote_unspecified") & (loc_txt != "")
               & ~loc_txt.str.contains(_REMOTE_LIKE_RE.pattern.join(["(?i)(", ")"])))
    if df.select(suspect.any()).item():
        places = df.filter(suspect).select("location").unique()
        places = places.with_columns(pl.Series("cs_txt", [countries_from_text(t) for t in places["location"].to_list()],
                                               pl.List(pl.String)))
        df = (df.join(places, on="location", how="left", nulls_equal=True)
              .with_columns(pl.when(suspect & (pl.col("cs_txt").list.len() > 0)).then(pl.lit("remote_region"))
                            .when(suspect).then(pl.lit("unknown")).otherwise("loc_mode").alias("loc_mode"),
                            pl.when(suspect & (pl.col("cs_txt").list.len() > 0)).then("cs_txt")
                            .otherwise("countries").alias("countries"))
              .drop("cs_txt"))
    df = df.with_columns(
        pl.when((pl.col("loc_mode") == "remote_region") & (pl.col("countries").list.len() == 0))
        .then(pl.concat_list("countries", pl.col("regions").list.eval(
            pl.element().replace_strict(REGION_COUNTRIES, default=[], return_dtype=pl.List(pl.String))).list.eval(
            pl.element().explode()).list.drop_nulls()).list.unique())
        .otherwise("countries").alias("elig_countries"))
    # ---- must-haves (C2)
    st = _maybe("job_structure", day, dev, ["uid", "must_haves", "must_have_w", "exp_min", "langs_required",
                                            "jd_level_min", "jd_level_cues", "program_kind", "scam_cues"])
    if st is not None:
        if "exp_min" not in st.columns:
            st = st.with_columns(pl.lit(None, pl.Float32).alias("exp_min"))
        if "langs_required" not in st.columns:
            st = st.with_columns(pl.lit(None, pl.List(pl.String)).alias("langs_required"))
        for c, t in STRUCT_EXTRA.items():
            if c not in st.columns:
                st = st.with_columns(pl.lit(None, t).alias(c))
        df = df.join(st.select("uid", "must_haves", "must_have_w", pl.col("exp_min").cast(pl.Float32),
                               pl.col("langs_required").cast(pl.List(pl.String)),
                               *[pl.col(c).cast(t) for c, t in STRUCT_EXTRA.items()]), on="uid", how="left")
        prov["job_structure"] = (f"used ({st.height} rows; exp_min {st['exp_min'].is_not_null().sum()}, "
                                 f"langs_required {st['langs_required'].is_not_null().sum()})")
    else:
        df = df.with_columns(pl.lit(None, pl.List(pl.String)).alias("must_haves"),
                             pl.lit(None, pl.List(pl.Float32)).alias("must_have_w"),
                             pl.lit(None, pl.Float32).alias("exp_min"), pl.lit(None, pl.List(pl.String)).alias("langs_required"),
                             *[pl.lit(None, t).alias(c) for c, t in STRUCT_EXTRA.items()])
        prov["job_structure"] = "missing -> no must-haves in BM25 text; coverage = core-skill hits in job text"
    df = df.with_columns(pl.col("langs_required").list.eval(pl.element().str.to_lowercase().str.slice(0, 2)))
    df = df.with_columns(pl.max_horizontal(pl.col("exp_min").cast(pl.Float32), "title_years").alias("exp_min"))
    df = bump_level_by_jd(bump_level_by_exp(df))
    # ---- skills (C1): per-job skill-id list, for exact coverage when user profiles share the skills_dict ids
    js = _maybe("job_skills", day, dev, ["uid", "skill_id", "section"])
    if js is not None:
        df = df.join(skill_lists(js), on="uid", how="left")
        prov["job_skills"] = f"used ({js.height} rows)"
    else:
        df = df.with_columns(*[pl.lit(None, pl.List(pl.String)).alias(c) for c in ("skill_ids", "must_ids", "nice_ids")])
        prov["job_skills"] = "missing -> core-skill coverage by alias match in title + description head"
    df = df.sort("idx")
    lo, hi = pay.annual_usd_cols(df["salary_min"].cast(pl.String), df["salary_max"].cast(pl.String),
                                 df["salary_currency"].cast(pl.String))
    df = df.with_columns(pl.Series("pay_lo_usd", lo), pl.Series("pay_hi_usd", hi))
    df = df.with_columns(*[pl.when(pl.col("unpaid") & pl.col(c).is_nan().fill_null(True)).then(0.0)
                           .otherwise(pl.col(c)).alias(c) for c in ("pay_lo_usd", "pay_hi_usd")],
                         (pl.col("unpaid_trial") | pl.col("unpaid")).alias("unpaid_trial"))
    # pay stated in the description (counts as posted) and the model's estimate (floors only, labelled as estimated):
    # ingest_jobs/salary -> job_salary_est. A one-sided stated range fills both ends, like the corpus fields.
    se = _maybe("job_salary_est", day, dev, ["uid", "text_lo", "text_hi", "est_lo", "est_p30", "est_p70"])
    if se is not None:
        df = df.join(se, on="uid", how="left").sort("idx")
        t_lo = pl.coalesce("text_lo", "text_hi").cast(pl.Float32)
        t_hi = pl.coalesce("text_hi", "text_lo").cast(pl.Float32)
        no_pay = pl.col("pay_hi_usd").is_nan().fill_null(True)
        df = df.with_columns(
            pl.when(no_pay & t_lo.is_not_null()).then(pl.lit("description")).when(~no_pay).then(pl.lit("posted"))
            .otherwise(None).alias("pay_src"),
            pl.when(no_pay & t_lo.is_not_null()).then(t_lo).otherwise(pl.col("pay_lo_usd")).alias("pay_lo_usd"),
            pl.when(no_pay & t_hi.is_not_null()).then(t_hi).otherwise(pl.col("pay_hi_usd")).alias("pay_hi_usd"),
            (pl.col("has_salary") | t_lo.is_not_null()).alias("has_salary"),
            pl.col("est_lo").cast(pl.Float32).alias("pay_est_lo_usd"), pl.col("est_p30").cast(pl.Float32).alias("pay_est_p30_usd"),
            pl.col("est_p70").cast(pl.Float32).alias("pay_est_p70_usd"))
        # no estimate for stipend-paid places (internships, trainees, fellowships, programs): held-out India
        # internships ran 1.4x high with q05 above the true pay 18% of the time (few priced examples to learn from)
        stipend = (pl.col("title").fill_null("").str.contains(
            r"(?i)\b(intern|internship|trainee|apprentice\w*|fellow\w*|stipend|grants|(seed|research|travel|career|transition)\s+grant|scholarship\w*|(training|graduate|summer|research|fellowship|international|leadership|accelerator|mentorship|apprenticeship)\s+programs?|programmes?\s+(on|in|for)|course|bootcamp|cohort|residency|ph\.?\s?d|doctoral|post-?doc\w*)\b")
            | pl.col("program_kind").is_not_null())
        df = df.with_columns([pl.when(stipend).then(None).otherwise(pl.col(c)).alias(c)
                              for c in ("pay_est_lo_usd", "pay_est_p30_usd", "pay_est_p70_usd")])
        prov["job_salary_est"] = f"used ({se.height} rows)"
    else:
        df = df.with_columns(pl.when(pl.col("pay_hi_usd").is_nan().fill_null(True)).then(None).otherwise(pl.lit("posted"))
                             .alias("pay_src"),
                             *[pl.lit(None, pl.Float32).alias(c) for c in ("pay_est_lo_usd", "pay_est_p30_usd",
                                                                          "pay_est_p70_usd")])
        prov["job_salary_est"] = "missing -> pay from corpus fields only; unlisted pay passes floors"
    # employer type (ingest_jobs/company): jobs with no row (outside the scope, or the table missing) are "unknown"
    co = _maybe("job_company", day, dev, ["uid", "company_type", "company_group", "company_tags"])
    if co is not None:
        df = df.join(co, on="uid", how="left").sort("idx")
        prov["job_company"] = f"used ({co.height} rows)"
    else:
        df = df.with_columns(pl.lit(None, pl.String).alias("company_type"), pl.lit(None, pl.String).alias("company_group"),
                             pl.lit(None, pl.List(pl.String)).alias("company_tags"))
        prov["job_company"] = "missing -> every company type unknown"
    df = df.with_columns(pl.col("company_type").fill_null("unknown"), pl.col("company_group").fill_null("unknown"))
    tk = by_key("title_key", df.select("title", "company"),
                lambda m: m.with_columns(pl.Series("title_key", [title_key(t, c) for t, c in m.iter_rows()], pl.String)),
                code_version(title_key), dev)
    df = df.join(tk, on=["title", "company"], how="left", nulls_equal=True).sort("idx")
    return df.select("idx", "uid", "company", "company_key", "title", "title_key", "location", "age_days", "level",
                     "level_conf", "level_src", "loc_mode", "countries", "regions", "elig_countries", "sponsors_visa",
                     "loc_src", "has_salary", "pay_lo_usd", "pay_hi_usd", "pay_src", "pay_est_lo_usd", "pay_est_p30_usd",
                     "pay_est_p70_usd", "unpaid_trial", "unpaid", "restricted", "must_haves", "must_have_w", "skill_ids",
                     "exp_min", "langs_required", "must_ids", "nice_ids", "verified", "program_kind", "scam_cues",
                     "jd_level_cues", "desc_n", "gig", "job_types", "title_years", "company_type", "company_group",
                     "company_tags"), prov
