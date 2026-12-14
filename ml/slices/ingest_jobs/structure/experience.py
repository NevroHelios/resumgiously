"""C2 step 2: years-of-experience extraction (multilingual, rule based).

extract_experience(text, sec_at) -> (exp_min, exp_max, kind) or (None, None, None)
  sec_at: callable pos -> section name (SectionIndex.at); mentions in about/benefits are ignored.
  kind:   "explicit" (number + unit + experience word), "loose" (EN "5+ years in/of/working ..." in a requirements
          section), "zero" ("no experience required", "graduates welcome", "0-2 years"), "vague" ("several years",
          "mehrjährige Berufserfahrung" -> 2).

Aggregation: required mentions (not in nice_to_have, no "preferred/plus" cue on the same line) win over optional ones;
exp_min is the largest minimum among them (a JD asking "5+ years of engineering, 2+ years of Go" requires 5).
A zero phrase only wins when no numeric mention exists.

Company-age false positives ("founded 20 years ago", "for over 10 years we ...", "with 25 years of experience in the
market, Acme ...") are rejected by: section (about/benefits), hard negative words around the mention, and a company
subject ("we/our/wir/nous/...") before the mention without any candidate cue ("you/candidate/mindestens/...").
"""
import re


from .textutil import ci, lc_re as _lc_re, lower_same_len  # noqa: F401  (re-exported)

# ---- numbers ------------------------------------------------------------------------------------------------------
NUM_WORDS = {
    # en
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15,
    # de
    "ein": 1, "einem": 1, "einen": 1, "eine": 1, "einer": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sechs": 6,
    "sieben": 7, "acht": 8, "neun": 9, "zehn": 10,
    # fr
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "sept": 7, "huit": 8, "neuf": 9, "dix": 10,
    # nl
    "één": 1, "twee": 2, "drie": 3, "vijf": 5, "zes": 6, "zeven": 7, "negen": 9, "tien": 10,
    # es / pt / it
    "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "diez": 10,
    "dois": 2, "duas": 2, "três": 3, "quatro": 4,
    "due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sei": 6, "dieci": 10,
    # nordic
    "två": 2, "fyra": 4, "fem": 5, "fire": 4, "seks": 6,
}
_NUMW = "|".join(sorted(NUM_WORDS, key=len, reverse=True))
NUM = rf"(?:\d{{1,2}}(?:[.,]5)?|(?:{_NUMW})(?:\s*\(\d{{1,2}}\))?|an?(?=\s+(?:full\s+)?year))"   # "five (5)", "a year"

UNIT_Y = (r"years?|yrs?\.?|jahren?|jahre|jahr|jährige[rn]?|ans|années?|an|jaar|jaren|años?|anni|anno|anos?|år|åren|"
          r"vuo(?:tta|den|si)|let|lat|lata|roky|rokov|roků|rok[ua]?|года?|год|лет|години|godin[aeu]|metų|metai|metus|"
          r"gad[auiī]|aasta(?:t|ne)?|ani|anul|év(?:es)?")
UNIT_M = r"months?|monate?n?|monatige[rn]?|mois|maanden|meses|mesi|månader|måneder|месяц(?:а|ев)?|měsíců|miesięcy|kuukautta"
UNIT = rf"(?P<unit>{UNIT_Y}|{UNIT_M})"
_MONTH_RE = ci(rf"(?i)^(?:{UNIT_M})$")

SEP = r"\s*(?:-|–|—|/|to|or|bis|à|a|au|tot|y|e|og|och|till|až|do|до|–)\s*"
PLUS = r"(?P<plus>\s*\+|\s*\(\+\)|\s+(?:or more|oder mehr|und mehr|ou plus|of meer|o más|ou mais|o più|eller mer|или более))?"

# "2-4 years", "3+ years", "3 years", "от 1 года до 3 лет", "1 Jahr bis 3 Jahre"
MENTION_RE = ci(
    rf"(?i)(?<![\w.,/])(?P<a>{NUM})(?:\s*(?:{UNIT_Y}))?(?:{SEP}(?P<b>{NUM}))?{PLUS}\s*(?:-\s*)?{UNIT}(?![\w])"
)
_PREFIX_MAX = ci(r"(?i)(?:up to|bis zu|jusqu'à|jusqu’à|hasta|até|fino a|tot|до)\s*$")

EXP_WORD = ci(
    r"(?i)exp[eé]ri[eê]n|erfahrung|praxis|ervaring|esperienz|erfarenhet|erfaring|kokemus|zkušenost|skúsenost|doświadcz|"
    r"опыт|опит|стаж|iskustv|izkušnj|patirt|pieredz|kogemus|tapasztalat|experiență|experienta|praktyk|\bpqe\b|"
    r"post[- ]qualification|track record|in (?:a |the )?(?:similar|related|relevant)|anos de atua|"
    r"professional|industry|hands[- ]on|work(?:ing)? (?:history|in|as|with)|employment|stáž|praktijk")

# English "5+ years in/of/working ..." without an experience word -> loose (accepted in requirements sections only)
LOOSE_AFTER = ci(r"(?i)^\W{0,3}(?:of|in|as|with|post|within|on|at|\w+ing)\b")
# Japanese / Chinese: "5年以上の経験", "経験3年以上", "3年以上工作经验"
CJK_MENTION_RE = re.compile(r"(?<!\d)(\d{1,2})\s*年(?:間)?\s*(?:以上)?(?=[^\n。]{0,25}?(?:経験|经验|経歴))|"
                            r"(?:経験|经验)[^\n。\d]{0,15}?(?<!\d)(\d{1,2})\s*年")
CJK_WEAK = re.compile(r"歓迎|尚可|優遇|望ましい|优先")
# "Bachelor's and 5 years ... or Master's and 3 years": alternative paths; the job's minimum is the smallest of them
DEGREE_BEFORE = ci(r"(?i)(?:bachelor|master|ph\.?\s?d|degree|diploma|high school|\bged\b|doctorate|associate)\S*\s*"
                   r"(?:[\w'’-]+\s+){0,5}(?:and|plus|with|\+|&)\s*(?:a\s+)?(?:minimum of\s+|at least\s+)?$")
DEGREE_AFTER = ci(r"(?i)^\s*(?:[\w'’-]+\s+){0,4}(?:with|and|plus)\s+(?:an?\s+)?(?:[\w'’-]+\s+)?(?:bachelor|master|"
                  r"ph\.?\s?d|degree|doctorate|high school|associate|juris)")
PAREN_BEFORE = ci(r"(?i)\(\s*(?:about|around|approx\.?|approximately|~|ca\.?|min\.?|minimum|at least)?\s*$")
PAREN_AFTER = ci(r"(?i)^\s*\)")
# Indeed's structured block: "Experience: * Sales: 1 year (Preferred)" / "Design: 3 years (Required)"
TAGGED_AFTER = ci(r"(?i)^\s*\((?:required|preferred)\)")
REQ_CUE_BEFORE = ci(r"(?i)(?:requires?|required|minimum(?: of)?|at least|must have|mindestens|minimaal|au moins|"
                    r"al menos|almeno|minst|vähintään|minimálně|co najmniej|не менее)\W*$")

HARD_NEG_BEFORE = ci(
    r"(?i)\b(?:founded|established|since|history|heritage|anniversary|celebrat|gegründet|seit über|seit mehr als|"
    r"seit\s*$|tradition|depuis|fondée?|sinds|opgericht|desde hace|fundad[ao]|fondat[ao]|grundad|grundlagt|"
    r"perustettu|založen|założon|основан|на рынке|age[sd]?\b|\bold\b|alter\b|âge|edad|возраст|leeftijd|"
    r"warranty|garantie|guarantee|contract|vertrag|befristet|lease|probation|retention|within|innerhalb|every|"
    r"after|nach|children|kinder|enfants|kids|students|pupils|schüler|für die dauer|for a period|duration|dauer|durée|"
    r"term of|period of|commit(?:ment)? (?:of|for)|sign[- ]on|bonus|vesting|over the (?:past|last|next)|"
    r"in den letzten|in the (?:past|last|next)|for the (?:past|last|next)|ces dernières|les dernières|"
    r"ultimi|últimos|laatste|senaste|последние)\W*(?:\w+\W+){0,4}$")
HARD_NEG_AFTER = ci(
    r"(?i)^\W{0,3}(?:ago|old|alt\b|de edad|d'âge|of age|warranty|contract|anniversary|history|of (?:growth|success|"
    r"history|tradition|innovation|excellence|existence|operation|service|business)|on the market|in business|"
    r"am markt|auf dem markt|sur le marché|en el mercado|no mercado|sul mercato|op de markt|på marknaden|"
    r"на рынке|zurück|her|plus tard|later|später|from now|from today|lang\b|long\b|guarantee|garantie|"
    r"befristet|contract|vertrag|contrat|contrato|warranty|of (?:age)|en arrière|alter|jung|young|"
    r"(?:of )?(?:our|their|its) |we |nous |wir |ago\b)")
COMPANY_CTX = ci(
    r"(?i)\b(?:we|we've|we're|our|us|company|firm|business|wir|unser\w*|unternehmen|firma|nous|notre|nos|entreprise|"
    r"société|wij|onze|ons|bedrijf|organisatie|nosotros|nuestr\w+|empresa|noi|nostr\w+|azienda|società|vi|vår|vårt|"
    r"våra|företag|selskap|virksomhed|nasz\w*|мы|наш\w*|компани\w+|naše|společnost|yritys|olemme|group|groupe|gruppe)\b")
CAND_CTX = ci(
    r"(?i)\b(?:you|your|you'll|you’ll|candidate|applicant|ideal|ideally|required|requires|requirement|minimum|min\.?|"
    r"at least|must|need|needed|seeking|looking for|qualif\w*|du|dein\w*|sie|ihr\w*|bewerber\w*|mindestens|"
    r"vorausgesetzt|erforderlich|vous|votre|candidat\w*|exigé\w*|requis|souhaité\w*|je|jij|jouw|kandidaat|minimaal|"
    r"ten ?minste|usted|tu|tú|candidato|mínimo|requisito\w*|tuo|almeno|você|seu|sua|din|minst|kandidat\w*|"
    r"vähintään|sinulla|kandydat\w*|co najmniej|wymagan\w*|вы|ваш\w*|кандидат\w*|не менее|требуется|ты|uchazeč\w*|"
    r"minimálně|alespoň|požadujeme|profil|profile|perfil|anforderung\w*|requirements?)\b")
WEAK_LINE = ci(
    r"(?i)\bpreferred\b|\bpreferably\b|\bplus\b|\bbonus\b|\bnice to have\b|\bideally\b|\bdesirable\b|\bdesired\b|"
    r"\badvantage|wünschenswert|von vorteil|idealerweise|atout|apprécié|souhaitable|un plus|valorará|valorable|"
    r"deseable|desejáve|diferencial|gradit|preferenziale|\bpré\b|mile widzian|meriterande|ønskelig|fordel|"
    r"výhodou|плюсом|преимуществ|желательн|приветств")

ZERO_RE = _lc_re(
    r"\bno (?:prior |previous |professional |work |formal |relevant )?experience (?:is |is not |necessary|"
    r"required|needed|neccessary|nécessaire)|\bno experience (?:required|necessary|needed)|"
    # only a general statement ("Experience is not required"), not "prior ML experience is not required"
    r"(?:^|(?<=[.!:;\n•*-]))\s*(?:(?:prior|previous|professional|work|relevant)\s+)?experience (?:is )?not "
    r"(?:required|necessary|needed|essential)|(?:recent |new )?graduates (?:are )?welcome|"
    r"\bnew grads?\b|\brecent graduates?\b|\bgraduate (?:programme|program|scheme)|\bentry[- ]level\b|"
    r"\bno previous experience\b|\bwithout (?:prior )?experience\b|career (?:starters?|changers?) welcome|"
    r"keine (?:berufs)?erfahrung (?:erforderlich|notwendig|nötig|vorausgesetzt)|ohne (?:berufs)?erfahrung|"
    r"(?:berufs|quer)einsteiger(?:[*_:/]?innen|\(?in(?:nen)?\)?)? (?:sind )?(?:auch )?(?:willkommen|herzlich willkommen)|"
    r"berufseinsteiger|berufsanfänger|absolvent(?:en|innen)? willkommen|"
    r"débutants? (?:acceptés?|bienvenus?)|sans expérience|aucune expérience (?:n'est )?(?:requise|exigée|nécessaire)|"
    r"jeune diplômé|première expérience bienvenue|"
    r"geen (?:werk)?ervaring (?:nodig|vereist|nodig)|starters? (?:zijn )?welkom|ook voor starters|"
    r"sin experiencia|no se requiere experiencia|no (?:es )?necesaria experiencia|recién (?:titulad|egresad)|"
    r"senza esperienza|anche prima esperienza|neolaureat|sem experiência|não é necessári[ao] experiência|sem necessidade de experiência|"
    r"ingen (?:tidigare )?erfarenhet (?:krävs|behövs)|ingen erfaring (?:kreves|nødvendig|påkrævet)|"
    r"ei vaadita kokemusta|bez (?:praxe|zkušeností|doświadczenia|skúseností)|"
    r"без опыта|без (?:предъявления )?требований к (?:стажу|опыту)|\binexperienced (?:individuals|candidates|applicants)|"
    r"no experience necessary|опыт (?:работы )?не (?:требуется|обязателен)|опыт не нужен|nije potrebno iskustvo|bez iskustva|"
    r"bez pieredzes|be patirties|kogemus pole vajalik|fără experiență|nem szükséges tapasztalat")
_ZERO_NEG = ci(r"(?i)(?:not|nicht|pas|no es|isn't|is not)\s+(?:an?\s+)?$")

VAGUE_RE = _lc_re(
    r"\bseveral years\b|\bmultiple years\b|mehrjährige|langjährige|plusieurs années|meerdere jaren|meerjarige|"
    r"varios años|vários anos|diversi anni|flera års|flerårig|flere års|useamman vuoden|víceletá|kilkuletnie|"
    r"многолетний|несколько лет")


def _num(s):
    s = s.lower().replace(",", ".").split("(")[0].strip()
    if s in ("a", "an"):
        return 1.0
    if s in NUM_WORDS:
        return float(NUM_WORDS[s])
    try:
        return float(s)
    except ValueError:
        return None


def _line_bounds(text, s, e):
    ls = text.rfind("\n", 0, s) + 1
    le = text.find("\n", e)
    return ls, (len(text) if le < 0 else le)


def mentions(text, sec_at=None, base_sec="other", low=None):
    """(lo, hi, kind, required, pos, degree_conditional) for every accepted numeric mention. All regexes run on the lowercased text."""
    out = []
    if not text:
        return out
    text = low if low is not None else lower_same_len(text)
    for m in MENTION_RE.finditer(text):
        s, e = m.start(), m.end()
        sec = sec_at(s) if sec_at else base_sec
        if sec in ("about", "benefits"):
            continue
        a, b = _num(m.group("a")), _num(m.group("b")) if m.group("b") else None
        if a is None:
            continue
        unit = m.group("unit")
        months = bool(_MONTH_RE.match(unit))
        if months:
            a = a / 12.0
            b = b / 12.0 if b is not None else None
        before = text[max(0, s - 60):s]
        after = text[e:e + 60]
        if HARD_NEG_BEFORE.search(before[-45:]) or HARD_NEG_AFTER.match(after):
            continue
        # word-numbers are only trusted with a unit right after and an experience word close by
        is_word = not m.group("a")[0].isdigit()
        ctx_after = after[:60]
        ctx_before = before[-35:]
        exp_near = bool(EXP_WORD.search(ctx_after) or EXP_WORD.search(ctx_before))
        ls, le = _line_bounds(text, s, e)
        line = text[max(ls, s - 50):min(le, e + 90)]   # the bullet / clause around the mention
        cand = bool(CAND_CTX.search(before) or CAND_CTX.search(after[:30]))
        if COMPANY_CTX.search(before) and not cand and sec not in ("requirements", "nice_to_have"):
            continue
        if exp_near:
            kind = "explicit"
        elif TAGGED_AFTER.match(after):
            kind = "explicit"
        elif not is_word and a < 15 and PAREN_BEFORE.search(ctx_before) and PAREN_AFTER.match(after) and \
                sec in ("requirements", "title", "responsibilities", "other"):
            kind = "loose"     # "AI/ML Engineer (about 3–6 years)": a role line with its years in brackets
        elif not is_word and a < 15 and LOOSE_AFTER.match(after) and (
                sec in ("requirements", "nice_to_have", "title") or m.group("plus")
                or REQ_CUE_BEFORE.search(ctx_before)):
            kind = "loose"     # "5+ years in product management", "Requires 5+ years leading operations"
        else:
            continue
        hi = b
        lo = a
        if b is not None and b < a:      # "5 or 3 years" / garbage: keep the smaller as min
            lo, hi = b, a
        if b is None and _PREFIX_MAX.search(before[-12:]):
            lo, hi = 0.0, a              # "up to 2 years", "до 3 лет"
        if lo > 25 or (hi is not None and hi > 40):
            continue
        if lo >= 15 and not cand:
            continue
        required = sec != "nice_to_have" and not WEAK_LINE.search(line)
        cond = bool(DEGREE_BEFORE.search(before[-60:]) or DEGREE_AFTER.match(after))
        out.append((lo, hi, kind, required, s, cond))
    if "年" in text:
        for m in CJK_MENTION_RE.finditer(text):
            s = m.start()
            sec = sec_at(s) if sec_at else base_sec
            if sec in ("about", "benefits"):
                continue
            v = float(m.group(1) or m.group(2))
            ls, le = _line_bounds(text, s, m.end())
            required = sec != "nice_to_have" and not CJK_WEAK.search(text[ls:le])
            out.append((v, None, "explicit", required, s, False))
    return out


def extract_experience(text, sec_at=None, title=None, low=None, pre=(True, True, True)):
    """-> (exp_min, exp_max, kind). `low` = lower_same_len(text) if the caller already has it.
    pre = (may_mention, may_zero, may_vague) from prefilter.flags; False skips that scan."""
    ms = mentions(title, None, "title") if title else []
    if pre[0]:
        ms += mentions(text, sec_at, low=low)
    if ms:
        req = [x for x in ms if x[3]] or ms
        exp = [x for x in req if x[2] == "explicit"] or req     # explicit beats loose
        plain = [x for x in exp if not x[5]]
        if plain:   # largest required minimum ("5+ years of engineering, 2+ years of Go" -> 5)
            lo, hi, kind, _r, _p, _c = max(plain, key=lambda x: (x[0], -x[4]))
        else:       # only degree-conditional paths ("BS + 5 years or MS + 3 years") -> the easiest path
            lo, hi, kind, _r, _p, _c = min(exp, key=lambda x: (x[0], x[4]))
        if hi is None:
            same = [x[1] for x in exp if x[0] == lo and x[1] is not None]
            hi = max(same) if same else None
        if lo == 0:
            kind = "zero"
        return lo, hi, kind
    if text:
        low = low if low is not None else lower_same_len(text)
        for z in (ZERO_RE.finditer(low) if pre[1] else ()):
            if _ZERO_NEG.search(low[max(0, z.start() - 15):z.start()]):
                continue
            if sec_at and sec_at(z.start()) == "benefits":
                continue
            return 0.0, None, "zero"
        for v in (VAGUE_RE.finditer(low) if pre[2] else ()):
            if sec_at and sec_at(v.start()) in ("about", "benefits"):
                continue
            if EXP_WORD.search(low[v.start():v.end() + 60]):
                return 2.0, None, "vague"
    if title and ZERO_RE.search(lower_same_len(title)):
        return 0.0, None, "zero"
    return None, None, None
