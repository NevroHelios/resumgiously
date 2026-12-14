"""Company type from the company name and the JD's own words about the employer (regex only, no LLM).

Patterns read self-descriptions ("X is a ...", "we are a ..."): a JD that names Fortune 500 *customers*, SME
*clients* or "the foundation for ..." says nothing about the employer, and the first-pass patterns that matched such
text were dropped (2026-12-10 audit, 10 sampled matches per bucket). One type per job, by PRIORITY order; a company's
postings without a cue take the type its other postings carry when at least COMPANY_VOTE of them carry it.
"""
import re

import polars as pl


def _names(*xs):
    return r"^(?:" + "|".join(xs) + r")(?:\b|$)"


# company-name lists, matched on the lower-cased, stripped company field
NAMES = {
    "frontier_ai_lab": _names("anthropic", "openai", "google deepmind", "deepmind", "mistral", "cohere", "xai",
                              "inflection", "perplexity", "scale ai", "hugging ?face", "adept", "sakana"),
    "faang": _names("google", "alphabet", "meta platforms", "meta", "facebook", "apple", "netflix", "microsoft",
                    r"amazon(?:\.com)?(?: [a-z ]*(?:services|llc|inc|development|data))*", "aws", "amazon web services"),
    "big_tech": _names("nvidia", "salesforce", "oracle", "adobe", "ibm", "intel", "cisco", "uber", "airbnb", "linkedin",
                       "x corp", "twitter", "tesla", "spotify", "stripe", "shopify", "atlassian", "servicenow", "sap",
                       "samsung", "qualcomm", "amd", "paypal", "bytedance", "tiktok", "snowflake", "databricks",
                       "palantir", "workday", "intuit", "vmware", "broadcom", "dell", "hp", "hewlett", "booking",
                       "zalando", "flipkart", "swiggy", "zomato", "paytm", "razorpay"),
    "it_services": _names("tata consultancy", "tcs", "infosys", "wipro", "hcl", "tech mahindra", "cognizant",
                          "ltimindtree", "lti", "mphasis", "persistent", "hexaware", "coforge", "zensar", "birlasoft",
                          "l&t technology", "ust", "virtusa", "capgemini", "accenture", "ntt data", "dxc", "atos",
                          "kyndryl", "genpact", "epam", "globant", "endava", "thoughtworks"),
    "big4_strategy": _names("deloitte", "pwc", "pricewaterhouse", "ernst & young", "ey", "kpmg", "mckinsey",
                            "boston consulting", "bcg", "bain", "oliver wyman", "kearney", "booz allen"),
}
GOV_NAME = (r"^(?:city of|county of|state of|commonwealth of|department of|ministry|ministerium|bundes|landes|stadt |"
            r"landkreis|police|u\.?s\.? (?:army|navy|air force|department)|nhs\b|government|gouvernement)|"
            r"\b(?:police department|county government|city council|municipality|gemeinde|bundesamt|landesamt)\b")

_SELF = r"(?:we(?:'re| are)|(?:is|as) (?:an?|the)|join (?:an?|the|our))"
# JD-text cues, matched on the lower-cased description
CUES = {
    "startup": rf"{_SELF} (?:\w+,?[ -]){{0,4}}start[- ]?up\b|{_SELF} early[- ]stage\b"
               r"|\bearly[- ]stage (?:start[- ]?up|company|team|venture)\b"
               r"|\bfounding (?:engineer|team member|member of)|\bwe(?:'re| are) a small team\b|\bstealth[- ]mode\b",
    "seed": r"\bpre[- ]seed\b|\bseed[- ](?:stage|round|funded|funding)\b|\bseed round\b|\(seed\)",
    "series_ab": r"\bseries [ab]\b",
    "series_c_plus": r"\bseries [c-h]\b|\bunicorn\b|\bpre[- ]ipo\b",
    "vc_backed": r"\bvc[- ]backed\b|\bventure[- ](?:backed|funded)\b|\bbacked by (?:top|leading|world[- ]class|some of)"
                 r"|\bsequoia\b|\ba16z\b|andreessen|\baccel\b|lightspeed|index ventures|general catalyst|founders fund|khosla",
    "yc": r"\by ?combinator\b|\(yc [swfx]\d{2}\)|\byc[- ]backed\b",
    "scaleup": r"\bhyper[- ]?growth\b|\bfast[- ]growing (?:\w+[ -]){0,3}(?:company|startup|start-up|scale[- ]?up|firm|business)\b"
               r"|\brapidly growing (?:\w+[ -]){0,3}(?:company|startup|firm|business)\b",
    "pe_backed": r"\bprivate[- ]equity[- ]backed\b|\bpe[- ]backed\b|\bportfolio company of\b"
                 r"|\bbacked by .{0,40}(?:capital|partners|equity)\b",
    "bootstrapped": r"\bbootstrapped\b|\bself[- ]funded\b|\bprofitable (?:and|since|company|business|from)",
    "listed": r"\bnyse\b|\bnasdaq\b|\bpublicly[- ]traded\b|\blisted on the\b|\bs&p 500\b|\bftse\b|\bdax[- ]listed\b|börsennotiert",
    "fortune": r"\b(?:a|an|is a|are a|of a) fortune (?:global )?(?:50|100|500|1000) (?:company|corporation|organi[sz]ation|employer|firm|leader)\b",
    "mnc": r"\bmultinational (?:company|corporation|group|organi[sz]ation|firm|enterprise|bank|conglomerate)\b|\bmnc\b"
           r"|\b(?:offices|presence|operations|employees) in (?:over |more than )?\d+ countries"
           r"|\bweltweit tätige[rn]? (?:konzern|unternehmen)|\bgrand groupe\b",
    "gcc": r"\bglobal capability cent(?:er|re)\b|\bglobal (?:delivery|technology|innovation|development) cent(?:er|re)\b"
           r"|\bcaptive cent(?:er|re)\b|\bgcc (?:in|at|of|for|based)\b",
    "staffing": r"\bour client,? (?:a|an|is|one of)\b|\bon behalf of (?:our|a) (?:client|partner)\b|\bposition is listed on behalf\b"
                r"|\b(?:recruitment|staffing|recruiting) (?:agency|firm|company)\b|\bunser kunde,? (?:ein|ist)\b"
                r"|\bnotre client,? (?:un|une|est)\b|\bcorp[- ]to[- ]corp\b|\bc2c\b",
    "consultancy": rf"{_SELF} (?:\w+[ -]){{0,3}}(?:consulting firm|consultancy|digital agency|software house|development agency"
                   r"|it services (?:company|provider|firm)|outsourcing (?:company|partner|provider))\b",
    "government": r"\btv-l\b|\btvöd\b|\bcivil service title\b|\böffentlichen dienst\b|\bfonction publique\b"
                  r"|\bbeamt(?:e|in|enverhältnis)\b",
    "nonprofit": rf"{_SELF} (?:\w+[ -]){{0,3}}(?:non[- ]?profit|not[- ]for[- ]profit|charit(?:y|able organi[sz]ation)|ngo)\b"
                 r"|\b501\(c\)\(3\)|\bgemeinnützige",
    "academic": r"\buniversity\b.{0,40}\b(?:seeks|is hiring|invites)|\bpostdoc|\bresearch institute\b|\bfaculty position\b"
                r"|\bnational laborator|\bmax[- ]planck|\bfraunhofer\b|\bhelmholtz\b",
    "family_sme": r"\bfamily[- ](?:owned|run) (?:company|business|firm)\b|\bfamilienunternehmen\b"
                  r"|\bmittelständische[snr]? (?:unternehmen|familienunternehmen|betrieb)\b|\bwir sind ein (?:\w+ ){0,3}mittelständ",
    # tags (across types)
    "clearance": r"\bsecurity clearance\b|\bts/sci\b|\btop secret\b|\bitar\b|\bdepartment of defense\b|\bdod\b",
    "remote_first": r"\bremote[- ]first\b|\bfully (?:remote|distributed) (?:company|team)\b",
    "public_benefit": r"\bb[- ]corp\b|\bcertified b corporation\b|\bpublic benefit corporation\b",
}
TAGS = ("clearance", "remote_first", "public_benefit")
SIZE = (r"(\d{1,3}(?:[,.]\d{3})+|\d+)\s*(?:k\+?|\+)?\s*(?:employees|people|team members|colleagues"
        r"|mitarbeiter(?:innen|ende|\*innen)?|collaborateurs|staff)\b")

# fine type -> conditions, first true wins (names before JD cues; middlemen before everything the JD says)
PRIORITY = [
    ("frontier_ai_lab", ["frontier_ai_lab"]), ("faang", ["faang"]), ("big_tech", ["big_tech"]),
    ("staffing", ["staffing"]), ("big4_strategy", ["big4_strategy"]), ("it_services", ["it_services"]),
    ("gcc", ["gcc"]), ("government", ["government", "gov_name"]), ("intergovernmental", ["intergov_src"]),
    ("academic", ["academic"]), ("nonprofit", ["nonprofit", "impact_src"]),
    ("early_startup", ["seed", "series_ab", "yc", "yc_list", "startup", "size_small"]),
    ("scaleup", ["series_c_plus", "vc_backed", "scaleup", "pe_backed"]),
    ("enterprise", ["listed", "fortune", "mnc", "size_big"]),
    ("consultancy", ["consultancy"]), ("family_sme", ["family_sme"]), ("bootstrapped", ["bootstrapped"]),
    ("midsize", ["size_mid"]),
]
TYPES = [t for t, _ in PRIORITY] + ["unknown"]
# what a user picks: fine type -> group (staffing is its own switch, never a group)
GROUPS = {
    "early_startup": "early_startup", "scaleup": "scaleup", "faang": "big_tech", "big_tech": "big_tech",
    "frontier_ai_lab": "ai_lab", "enterprise": "enterprise", "gcc": "enterprise",
    "big4_strategy": "consulting", "it_services": "consulting", "consultancy": "consulting",
    "government": "public_nonprofit", "intergovernmental": "public_nonprofit", "nonprofit": "public_nonprofit",
    "academic": "public_nonprofit", "family_sme": "small_business", "bootstrapped": "small_business",
    "midsize": "small_business", "staffing": "staffing", "unknown": "unknown",
}
GROUP_LABEL = {"early_startup": "Early startup", "scaleup": "Scale-up", "big_tech": "Big Tech", "ai_lab": "AI lab",
               "enterprise": "Large company", "consulting": "Consulting / IT services",
               "public_nonprofit": "Public sector / nonprofit", "small_business": "Small business",
               "staffing": "Recruiter / staffing"}
COMPANY_VOTE = 0.25


def size_expr(col="d") -> pl.Expr:
    """Largest head count the JD states (people, employees, Mitarbeiter ...), or null."""
    n = (pl.col(col).str.extract_all(SIZE).list.eval(
        pl.element().str.extract(r"^(\d{1,3}(?:[,.]\d{3})+|\d+)").str.replace_all(r"[,.]", "").cast(pl.Int64, strict=False)
        * pl.when(pl.element().str.contains(r"\d\s*k\b")).then(1000).otherwise(1))
         .list.eval(pl.element().filter(pl.element().is_between(2, 3_000_000))).list.max())
    return n


def classify(df: pl.DataFrame, yc_names: set[str] | None = None) -> pl.DataFrame:
    """df: uid, company, description, source_type -> uid, company_type, company_group, headcount, company_tags."""
    yc = sorted(c for c in (yc_names or ()) if len(c) >= 5 and c not in {"agency", "remote", "health", "labs", "pilot"})
    d = df.with_columns(d=pl.col("description").fill_null("").str.to_lowercase(),
                        co=pl.col("company").fill_null("").str.to_lowercase().str.strip_chars())
    d = d.with_columns(
        *[pl.col("co").str.contains(p).alias(k) for k, p in NAMES.items()],
        *[pl.col("d").str.contains(p).alias(k) for k, p in CUES.items()],
        gov_name=pl.col("co").str.contains(GOV_NAME),
        yc_list=pl.col("co").is_in(yc) & (pl.col("co") != ""),
        intergov_src=pl.col("source_type").fill_null("") == "intergovernmental",
        impact_src=pl.col("source_type").fill_null("") == "impact_job_board",
        headcount=size_expr(),
    ).with_columns(size_small=pl.col("headcount").fill_null(0).is_between(1, 50),
                   size_mid=pl.col("headcount").fill_null(0).is_between(51, 1000),
                   size_big=pl.col("headcount").fill_null(0) > 10_000)
    t = pl.lit("unknown")
    for typ, conds in reversed(PRIORITY):
        t = pl.when(pl.any_horizontal(conds)).then(pl.lit(typ)).otherwise(t)
    d = d.with_columns(company_type=t)
    # company vote: postings with no cue take the type at least COMPANY_VOTE of the company's postings carry
    tot = d.group_by("co").len("tot")
    vote = (d.filter(pl.col("company_type") != "unknown").group_by("co", "company_type").len()
            .sort("len", descending=True).unique("co", keep="first").join(tot, on="co")
            .filter((pl.col("len") >= COMPANY_VOTE * pl.col("tot")) & (pl.col("co") != ""))
            .select("co", vote="company_type"))
    d = d.join(vote, on="co", how="left").with_columns(
        company_type=pl.when(pl.col("company_type") == "unknown").then(pl.col("vote").fill_null("unknown"))
        .otherwise(pl.col("company_type")))
    return d.select(
        "uid", "company_type",
        pl.col("company_type").replace_strict(GROUPS, return_dtype=pl.String).alias("company_group"),
        pl.col("headcount").cast(pl.Int32),
        pl.concat_list([pl.when(pl.col(k)).then(pl.lit(k)).otherwise(None) for k in TAGS]).list.drop_nulls()
        .alias("company_tags"))


def classify_one(company: str, description: str, source_type: str | None = None) -> str:
    """Single-row helper (tests): the fine type, without the company vote."""
    return classify(pl.DataFrame({"uid": ["x"], "company": [company], "description": [description],
                                  "source_type": [source_type]}))["company_type"][0]


assert all(re.compile(p) for p in list(NAMES.values()) + list(CUES.values()))   # every pattern compiles (Python re)
