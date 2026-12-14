"""C2 step 3: qualification level from degree mentions.

Levels (contract): none | highschool | diploma | bachelor | master | phd | null.
  diploma = vocational / associate / apprenticeship level (Ausbildung, MBO, BTS/DUT, среднее профессиональное ...).
Rule: the LOWEST level among required mentions ("Bachelor's required, Master's preferred" -> bachelor;
"PhD or Master's" -> master). Mentions in nice_to_have, or with a "preferred/plus" cue on the same line, only count
when nothing required is found. An explicit "no degree required" gives "none".
"""
import re

from .experience import WEAK_LINE
from .textutil import lc_re as _lc_re, lower_same_len

ORDER = ["none", "highschool", "diploma", "bachelor", "master", "phd"]
RANK = {k: i for i, k in enumerate(ORDER)}

_PATTERNS = [
    ("none", r"no (?:formal )?(?:degree|qualifications?|diploma)s? (?:is |are )?(?:required|necessary|needed)|"
             r"(?:degree|diploma) (?:is )?not (?:required|necessary)|kein(?:e|en)? (?:\w+ )?(?:abschluss|ausbildung) "
             r"(?:erforderlich|notwendig|nötig|vorausgesetzt)|sans diplôme|aucun diplôme (?:n'est )?(?:requis|exigé)|"
             r"geen diploma (?:nodig|vereist)|sin (?:estudios|titulación) (?:mínimos|requeridos?)|без образования"),
    ("phd", r"ph\.?\s?d\b|\bd\.?phil\b|doctorate|doctoral degree|abgeschlossene promotion|promoviert|"
            r"doctorat|doctorado|dottorato|doutorado|kandidat nauk|кандидат\w* наук|doktorgrad|tohtorin tutkinto"),
    ("master", r"master(?:'|’)?s?(?=\s*(?:degree|of|in|\(|abschluss|studium|oder|or|/|\)|-?abschluss|-?studium|"
               r"diplom|program|niveau|level|en |em |di |i ))|masterabschluss|masterstudium|"
               r"\bm\.\s?sc\b|\bmsc\b|\bm\.s\.|\bms (?:degree|in)\b|\bmba\b|\bm\.?eng\b|\bma (?:degree|in)\b|"
               r"graduate degree|advanced degree|post-?graduate degree|diplom-?(?:ingenieur|kaufmann|informatiker|"
               r"physiker|mathematiker|wirtschafts)|\bdipl\.-|universitätsdiplom|bac ?\+ ?[45]|máster|mestrado|"
               r"laurea magistrale|magisterium|magistr\w*|maîtrise universitaire|diplôme d'ingénieur|ingénieur diplômé|"
               r"wo[- ](?:niveau|opleiding|werk- en denkniveau)|universitair (?:master|niveau)|"
               r"civilingenjör|kandidatgrad|diplomstudium|filosofian maisteri|специалитет|магистр\w*"),
    ("bachelor", r"bachelor(?:'|’)?s?|\bb\.\s?sc\b|\bbsc\b|\bb\.s\.|\bbs (?:degree|in)\b|\bb\.a\.|\bba (?:degree|in)\b|"
                 r"\bb\.?tech\b|\bb\.e\.|\bbeng\b|undergraduate degree|(?:university|college|4-year|four-year|"
                 r"academic) degree|degree in|(?:a |relevant |related |technical )degree\b(?! of)|degree (?:required|preferred)|"
                 r"hochschulabschluss|hochschulstudium|(?:abgeschlossenes|erfolgreich abgeschlossenes) (?:[\wäöüß-]+ )?"
                 r"(?:studium|hochschulstudium|fachhochschulstudium)|studium (?:der|im bereich|in|als)|"
                 r"universitätsabschluss|fh-abschluss|fachhochschul|licence (?:en|pro\w*|universitaire|générale)|niveau licence|bac ?\+ ?3|diplôme universitaire|"
                 r"diplôme de niveau bac|licenciatura|grado universitario|grado en|titulación universitaria|"
                 r"estudios universitarios|formación universitaria|ensino superior|graduação|curso superior|"
                 r"laurea|hbo[- ]?(?:niveau|opleiding|werk- en denkniveau|diploma)?\b|wo-?(?:niveau|opleiding)|universitaire opleiding|"
                 r"hogeschool|kandidaatin tutkinto|korkeakoulututkinto|amk-tutkinto|vysokoškolsk\w*|wyższe|"
                 r"высше\w* образовани\w*|висше образование|fakultet\w*|kandidatexamen|högskoleexamen|"
                 r"universitetsutdanning|høgskole|universitets?- eller högskole\w*|bachelorgrad|"
                 r"visokoškol\w*|aukštasis|augstākā izglītība|kõrgharidus|felsőfokú|studii superioare|"
                 r"univerzitn\w*"),
    ("highschool", r"high[- ]school diploma|high[- ]school|secondary school|\bged\b|secondary education|\bgcses?\b|"
                   r"a-levels?\b|fachabitur|abitur|hochschulreife|\bmatura\b|maturita|baccalauréat|\bbac\b(?! ?\+)|"
                   r"bachillerato|ensino médio|diploma di maturità|scuola superiore|\bhavo\b|\bvwo\b|\bmavo\b|"
                   r"\bvmbo\b|gymnasie\w*|lukio|ylioppilas|středoškolsk\w*|średnie|"
                   r"(?:полное )?среднее (?:общее )?образование|mittlere reife|realschulabschluss|"
                   r"hauptschulabschluss|schulabschluss|srednja (?:škola|stručna)|vidurinis|vidējā izglītība|"
                   r"keskharidus|középfokú|studii medii"),
    ("diploma", r"associate(?:'|’)?s? degree|associate degree|vocational|apprenticeship|trade certificate|"
                r"journeyman|\bhnd\b|\bhnc\b|\bnvq\b|\bbtec\b|diploma\b|"
                r"(?:abgeschlossene[nr]?|erfolgreich abgeschlossene[nr]?) (?:[\wäöüß/-]+ ){0,3}(?:berufs)?ausbildung|"
                r"berufsausbildung|staatlich geprüfte[rn]? \w+|meisterbrief|meisterprüfung|techniker(?:ausbildung)|"
                r"fachwirt|gesellenbrief|\bbts\b|\bdut\b|bac ?\+ ?2|\bmbo\b|mbo[- ]?(?:niveau|diploma)|"
                r"formación profesional|ciclo formativo|\bfp ?(?:i|ii|1|2)\b|curso técnico|ensino técnico|"
                r"ammattitutkinto|yrkesutbildning|fagbrev|svendebrev|vyučení|výuční list|zawodowe|"
                r"среднее профессиональное|среднее специальное|средно специално"),
]
QUAL_RE = _lc_re("|".join(f"(?P<{k}>{p})" for k, p in _PATTERNS))   # run on lowercased text


def extract_qualification(text, sec_at=None, low=None):
    """-> level string or None. `low` = lower_same_len(text) if the caller already has it."""
    if not text:
        return None
    low = low if low is not None else lower_same_len(text)
    req, opt = [], []
    for m in QUAL_RE.finditer(low):
        lvl = m.lastgroup
        if lvl == "none":
            return "none"
        sec = sec_at(m.start()) if sec_at else "other"
        if sec in ("about", "benefits"):
            continue
        ls = low.rfind("\n", 0, m.start()) + 1
        le = low.find("\n", m.end())
        le = len(low) if le < 0 else le
        line = low[max(ls, m.start() - 120):min(le, m.end() + 120)]
        (opt if sec == "nice_to_have" or WEAK_LINE.search(line) else req).append(lvl)
    pool = req or opt
    if not pool:
        return None
    return min(pool, key=RANK.__getitem__)
