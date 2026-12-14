"""C16 layer 1: generic, multilingual seniority rules.

Three cue sources, strongest first:
  1. title words (intern / junior / senior / lead / manager / director ... in ~15 languages)  conf 0.75-0.9
  2. structured ATS fields: Himalayas `seniority`, trudvsem / naukri `experience` (years)     conf 0.6-0.8
  3. experience years in the description ("5+ years of experience", "опыт работы от 3 лет")  conf 0.65

Levels: 0 intern, 1 entry, 2 mid, 3 senior, 4 lead_staff, 5 manager, 6 director_plus (contracts.LEVELS).
`title_cues()` also returns the matched character spans so the layer-3 model can mask them out of the title
(otherwise it would learn "senior -> 3" from rule labels and then never see that word on the rows it must label).
"""
from __future__ import annotations

import re

# --------------------------------------------------------------------------------------------------------------------
# title cues: (group, level, conf, regex). Group decides how cues combine (see combine()).
# --------------------------------------------------------------------------------------------------------------------
_W = r"(?<![\w-])"   # word start that also treats '-' as a joiner ("Senior-Entwickler" ok, "Non-Senior" rare)
_E = r"(?![\w])"

CUES: list[tuple[str, int, float, str]] = [
    # ---- 0 intern / apprentice / working student ----
    ("intern", 0, 0.9, r"\bgraduate (research|teaching) assistant\b|\b(gra|gta)\b"),
    ("intern", 0, 0.9, r"\binterns?(hip)?\b|\bco-?op\b|\bapprentice(ship)?s?\b|\bsummer (analyst|associate|student)\b|"
                       r"\bworking student\b|\bplacement (year|student)\b|\bstudent (assistant|worker|job|employee|helper|trainee)s?\b"),
    ("intern", 0, 0.9, r"werkstudent|praktikant|praktikum|\bpraktika\b|ausbildung|auszubildende|\bazubi|duales? studium|dualer? student|"
                       r"studentische|\bstagiaire|\bstagiair|\balternan(ce|t|te)\b|\bapprenti(e|\(e\))?\b|apprentissage|"
                       r"\bbecari[oa]|\bpr[áa]cticas\b|\bpracticante|\bpasant[ei]|\bpasant[íi]a|\bestagi[áa]ri[oa]|\best[áa]gio\b|"
                       r"\b(jovem )?aprendiz\b|\bstagista|\btirocin|\bpraktykant|\bstaż|\bstażyst|\bharjoittelij|\bl[æäa]rling|"
                       r"\bst[áa][žz](ista|istka)?\b|\bстаж[её]р|\bпрактикант|\bстажант|インターン"),
    ("intern", 0, 0.8, r"\bstage\b(?! ?(manager|hand|crew|door|technician|tech|electrician|carpenter|rigger|director|lighting))"),
    # ---- 1 entry ----
    ("entry", 1, 0.9, r"\bjunior\b|\bjúnior\b|\bjr\b\.?|\bjun\.|\bjunior-|\bmłodsz\w*|\bмладш\w*|\bмладши\b"),
    ("entry", 1, 0.9, r"\bnew[- ]?grad(uate)?s?\b|\bgrad(uate)?s?\b|\bentry[- ]level\b|\bearly[- ]career\b|\bearly[- ]in[- ]career\b|"
                      r"\bfreshers?\b|\btrainees?\b|\bcampus (hire|recruit\w*)\b|\b(university|college|recent) grad\w*\b|"
                      r"\bnewly qualified\b|\bnqt\b|\b(19|20)\d\d batch\b|\bbatch (of )?(19|20)\d\d\b|"
                      r"berufseinsteiger|berufsanf[äa]nger|\babsolvent|\bd[ée]butant|\bnyutdannet|\bnyexaminerad|"
                      r"\bvastavalmistun|\bschoolverlater|\bstarter\b|新卒|未経験|\d\d卒|\d+期"),
    ("entry_weak", 1, 0.7, r"\bassociate\b"),
    ("entry_weak", 1, 0.65, r"\banalyst\b|\banalyste\b|\banalista\b"),
    # ---- 2 mid ----
    ("mid", 2, 0.85, r"\bmid[- ]?(level|weight|career)\b|\bmid\b(?=\s*([/,)|(]|$|-?\s*(to|or)\s))|\bintermediate\b|\bmedior\b|\bpleno\b|\bsemi[- ]?s[eê]nior\b|"
                     r"\bssr\b|\bconfirm[ée]e?\b|\bprofessional (ii|2)\b"),
    ("mid", 2, 0.7, r"\bexperienced\b|\berfahren(e|er|en)?\b|\bervaren\b"),
    ("mid", 2, 0.8, r"\b(2|ii|второй) категори|\b[34][- ]?(го )?разряд"),
    # ---- 3 senior ----
    ("senior", 3, 0.9, r"\bmid[- ]senior\b"),
    ("senior", 3, 0.9, r"\bsenior(?!en|in\b|\w*(heim|zentr|resid|betreu|pfleg|wohn|haus))(?! (living|care|citizens?|services|"
                       r"cent(er|re)|homes?|housing|community|apartments?)\b)|\bsr\b\.?|\bsnr\b|\bs[êé]nior\b|"
                       r"\bstarsz\w*|\bстарш\w*|\bстарши\b|\bvanhempi\b|シニア|主任"),
    ("senior", 3, 0.8, r"\bведущ\w*|\b(1|i|первой) категори|\b[56][- ]?(го )?разряд"),
    # ---- 4 lead / staff / principal / first-line supervisor ----
    ("lead", 4, 0.85, r"\b(team|tech|technical|engineering|project|shift|group|section|squad|area) ?lead(er)?s?\b|"
                      r"\blead\b(?! (generation|gen|generator|qualification|abatement|paint|inspector|testing|hazard))|"
                      r"\bstaff (\w+ ){0,2}(engineer|developer|scientist|designer|researcher|architect|swe|sre)\b|"
                      r"\bprincipal\b|\bdistinguished\b"),
    ("lead", 4, 0.8, r"\bsupervis(or|eur|ora)\b|\bforem(a|e)n\b|\bforewoman\b|\bforeperson\b|\bvorarbeiter|\bpolier\b|"
                     r"\bteamleit\w*|\bteamleider|\bteamleder|\bteamledare|\bchef d['’ ]?[ée]quipe|\bchef de chantier|"
                     r"\bjefe de (equipo|turno|obra)|\bencargad[oa]\b|\bcoordenador|\bl[íi]der\b|\btiiminvet[äa]j|"
                     r"\bschichtleit\w*|\b(industrie|schicht|werk|elektro|kfz|bau)meister|\bсупервайзер|\bбригадир|\bпрораб|"
                     r"\bпроизводитель работ|\bмастер (участка|смены|цеха)|\bсменный мастер|\bглавный специалист|"
                     r"リーダー|係長"),
    # ---- 5 manager / people lead ----
    ("mgr", 5, 0.85, r"\bmanag(er|ers|erin)\b|\bmgr\b|\bmanažer\w*|\bmened[żz]er\w*|\bмениджър|"
                     r"\w*(?<!beg)leit(er|erin|ung)\b|\bresponsable\b|\bresponsabile\b|\bgerente\b|\bjef[ea]\b|\bkierownik\w*|"
                     r"\bvedouc[íi]\b|\bna[čc]eln[íi]k|\bначальник\w*|\bруководител\w*|\bзаведующ\w*|\bуправляющ\w*|\bуправител|"
                     r"\bглавный (бухгалтер|инженер|механик|энергетик|технолог)|\bзаместитель (директора|руководителя)|"
                     r"\bp[äa][äa]llikk|\besimies|\besihenkil|\bleder\b|\bledare\b|\b\w{3,}chef\b|\bsjef\b|\bleidinggevende|"
                     r"マネージャー|マネジャー|課長|店長|責任者"),
    # ---- 6 director / head / VP / C-level ----
    ("dir", 6, 0.9, r"\bdirect(or|ora|eur|rice)\b|\bdirettore|\bdiretor(a)?\b|\bdirekt(or|ør|ör)\w*|\bdyrektor|\b[řr]editel|\bдиректор|"
                    r"\bhead of\b|\bhead\b|\bvp\b|\bsvp\b|\bevp\b|\bvice[- ]president|\bchief\b|\bpresident\b|"
                    r"\b(ceo|cto|cfo|coo|cmo|cio|ciso|cpo|cdo)\b|gesch[äa]ftsf[üu]hr|\bmanaging director\b|"
                    r"\bhoofd\b|\b\w*johtaja\b|\bdaglig leder|\bvd\b|部長|本部長|執行役員"),
]
CUES_RE = [(g, lv, c, re.compile(p, re.I)) for g, lv, c, p in CUES]

# an intern/entry word that names the *subject* of the job, not its level ("Manager, Graduate Recruitment")
_SUBJECT_AFTER = re.compile(r"^\W*(program|programme|recruit|talent|relations|outreach|hiring|admission|school|studies|"
                            r"students|services|career|affairs|development|attraction|coordinator|engagement|scheme|"
                            r"pipeline|partner)", re.I)
_SUBJECT_BEFORE = re.compile(r"\b(of|for|with|to|and)\s+(the\s+)?(\w+\s+)?$", re.I)
_GENDER = re.compile(r"\(?\b(m|w|f|h|d|x|g|div|all genders?)\s*[/|,]\s*(m|w|f|h|d|x|g|div)(\s*[/|,]\s*(m|w|f|h|d|x|g|div))?\b\)?|"
                     r"\(\s*(all genders?|gn|mwd|fmx)\s*\)", re.I)


def norm_title(t: str | None) -> str:
    return _GENDER.sub(" ", t or "").strip()


def title_cues(title: str) -> list[tuple[str, int, float, tuple[int, int]]]:
    """All seniority cue hits in a (normalised) title: (group, level, conf, span)."""
    hits = []
    for g, lv, c, rx in CUES_RE:
        for m in rx.finditer(title):
            s, e = m.span()
            if g in ("intern", "entry") and m.group(0).strip():
                if _SUBJECT_AFTER.match(title[e:]) or _SUBJECT_BEFORE.search(title[:s]):
                    continue
            hits.append((g, lv, c, (s, e)))
    return hits


def combine(hits) -> tuple[int | None, float]:
    """Turn cue hits into one (level, conf).

    - intern beats everything except a director cue ("Intern" wins over "Engineering").
    - strong entry words (junior, trainee, graduate) beat senior/lead/manager: "Junior Project Manager" = entry,
      "Trainee Store Manager" = entry. Directors are kept ("Graduate Director" is rare; "Head of Graduates" is dropped
      upstream as a subject).
    - weak entry words (associate, analyst) only count when nothing else fires.
    - otherwise the highest role cue wins ("Senior Manager" -> manager); several seniority modifiers inside 1..3
      without a role cue ("Junior/Mid", "Mid-Senior") take the lower one at reduced confidence.
    """
    if not hits:
        return None, 0.0
    by = {}
    for g, lv, c, _ in hits:
        if g not in by or c > by[g][1]:
            by[g] = (lv, c)
    if "dir" in by:
        first = {g: min(h[3][0] for h in hits if h[0] == g) for g in by}
        low = [g for g in ("intern", "entry") if g in by and first[g] < first["dir"]]
        if not low:          # "Director, Graduate Hiring": the director word comes first
            return by["dir"]
        return by[low[0]][0], 0.7   # "Intern - Office of the CEO"
    if "intern" in by:
        return by["intern"]
    if "entry" in by:
        lv, c = by["entry"]
        return lv, (c if not ({"senior", "mid"} & by.keys()) else 0.7)
    strong = [by[g] for g in ("mgr", "lead") if g in by]
    if strong:
        return max(strong)
    mods = [by[g] for g in ("mid", "senior") if g in by]
    if len(mods) == 2:
        return 2, 0.7
    if mods:
        return mods[0]
    return by["entry_weak"]


# --------------------------------------------------------------------------------------------------------------------
# experience years
# --------------------------------------------------------------------------------------------------------------------
_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "ein": 1, "einem": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "un": 1, "deux": 2, "trois": 3, "quatre": 4,
         "cinq": 5, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "um": 1, "dois": 2, "três": 3}
_NUM = r"(\d{1,2}(?:[.,]5)?|" + "|".join(sorted(_NUMW, key=len, reverse=True)) + r")"
_UNIT = (r"(?:years?|yrs?|yoe|jahre?n?|ans?|años?|anos?|jaar|års?|år|лет|года?|год|vuo\w*|lat[a]?|rok\w*|roky|let|ani|"
         r"anni|anno|年)")
# number (+ optional range / plus) directly followed by a year unit
_YEARS = re.compile(_NUM + r"\s*\+?\s*(?:(?:-|–|—|to|bis|à|a|até|á|до|-х)\s*" + _NUM + r"\s*\+?\s*)?" + _UNIT +
                    r"(?:(?<=年)|(?![\w]))")
# a word that says "experience" in the window around the number
_EXPKW = re.compile(r"experi[eê]nc|exp\b|erfahrung|exp[ée]rience|ervaring|erfarenhet|erfaring|do[śs]wiadczen|опыт|prax|"
                    r"kokemu|経験|tapasztalat|ervarin|esperienza|experien[tț]")
_NOEXP = re.compile(r"\bno (prior |previous |work |professional )?experience (is )?(required|necessary|needed)|"
                    r"\bno experience\b|\bfreshers? (can |may )?(apply|welcome)|\bkeine (berufs)?erfahrung|\bohne (berufs)?erfahrung|"
                    r"\bquereinsteiger|\bd[ée]butants? accept|\bsin experiencia|\bsem experi[eê]ncia|\bgeen (werk)?ervaring|"
                    r"\bбез опыта|\bопыт работы:? не требуется|未経験(者)?(歓迎|可|ok)|\bincepator")
_NOEXP_HINTS = ("no ", "fresher", "keine", "ohne", "quereinsteiger", "butant", "sin experiencia", "sem experi", "geen",
                "без опыта", "не требуется", "未経験", "incepator")   # cheap substring gate: _NOEXP is slow
_SEVERAL = re.compile(r"\bmehrj[äa]hrig\w* (\w+ )?(berufs)?erfahrung|\bseveral years\b|\bmultiple years\b|\bmeerdere jaren\b|"
                      r"\bplusieurs ann[ée]es\b|\bvarios años\b|\bвários anos\b|\bнесколько лет\b")
_LONG = re.compile(r"\blangj[äa]hrig\w* (\w+ )?(berufs)?erfahrung|\bмноголетн\w* опыт|\bextensive experience\b")
_SKIP_BEFORE = re.compile(r"\b(we|we've|we have|our|company|firm|business|since|founded|established|history|brings|"
                          r"wir|unser|nous|notre|nuestra|nossa|мы|наш|компания)\b[^.]{0,40}$|"
                          r"\b(age|aged|alter|âge|edad|idade|возраст|leeftijd|ålder)\b\W{0,3}$")
_SKIP_AFTER = re.compile(r"^\s*(old|of age|and (above|older)|or (above|older)|alt|и старше|jahre alt)")


def _num(s: str) -> float:
    s = s.lower().replace(",", ".")
    return float(_NUMW[s]) if s in _NUMW else float(s)


def years_required(text: str | None, window: int = 90) -> float | None:
    """Minimum years of experience the posting asks for, or None.

    Only numbers directly followed by a year unit AND within `window` chars of an "experience" word count, so the
    first number in a description ("Founded in 1998", "200 employees", "2026 graduates") is never read as years.
    Company boasts ("our 25 years of experience") and ages ("Age: 30 years or above") are skipped.
    Several mentions: the largest lower bound (<= 20) wins. "No experience required" -> 0.
    """
    if not text:
        return None
    t = text[:8000].lower()   # lowercase once; the patterns below are lowercase and case-sensitive (much faster)
    best = None
    spans = []      # merged windows around "experience" words, each scanned once
    for k in _EXPKW.finditer(t):
        a, b = max(0, k.start() - window), min(len(t), k.end() + window)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    for a, b in spans:
        for m in _YEARS.finditer(t, a, b):
            if _SKIP_BEFORE.search(t[max(0, m.start() - 50):m.start()]) or _SKIP_AFTER.match(t[m.end():m.end() + 15]):
                continue
            try:
                lo = _num(m.group(1))
            except (KeyError, ValueError):
                continue
            if lo > 20:
                continue
            best = lo if best is None else max(best, lo)
    if best is not None:
        return best
    if _LONG.search(t):
        return 5.0
    if _SEVERAL.search(t):
        return 3.0
    if any(w in t for w in _NOEXP_HINTS) and _NOEXP.search(t):
        return 0.0
    return None


def years_to_level(y: float | None) -> int | None:
    if y is None:
        return None
    if y < 2:
        return 1
    if y < 5:
        return 2
    if y < 10:
        return 3
    return 4


# --------------------------------------------------------------------------------------------------------------------
# structured ATS fields
# --------------------------------------------------------------------------------------------------------------------
HIMALAYAS = {"entry-level": 1, "mid-level": 2, "senior": 3, "manager": 5, "director": 6, "executive": 6}
_NAUKRI = re.compile(r"(\d+)\s*-\s*(\d+)\s*yrs", re.I)


def ats_level(source: str | None, seniority: str | None, experience: str | None) -> tuple[int | None, float]:
    """(level, conf) from Himalayas seniority (JSON list) or trudvsem / naukri experience fields."""
    if source == "himalayas" and seniority:
        lv = [HIMALAYAS[s.lower()] for s in re.findall(r'"([^"]+)"', seniority) if s.lower() in HIMALAYAS]
        if lv:
            return min(lv), (0.8 if len(set(lv)) == 1 else 0.7)
    if source == "trudvsem" and experience is not None:
        m = re.search(r"\d+", experience)
        if m:
            y = int(m.group(0))
            # trudvsem uses hh.ru-style buckets: 0 none | 1 = 1-3 y | 3 = 3-6 y | 6 = 6+ y. 0 is also the form's
            # default, so it is weak evidence (the run uses it only as a model feature, not as a label).
            lv = 1 if y == 0 else 2 if y < 5 else 3 if y < 10 else 4
            return lv, (0.5 if y == 0 else 0.75)
    if source == "naukri" and experience:
        m = _NAUKRI.search(experience)
        if m:
            return years_to_level(float(m.group(1))), 0.8
    return None, 0.0
