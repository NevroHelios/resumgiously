"""C2 step 5: required working languages -> job_structure.langs_required (ISO-639-1 codes, null = none stated).

Two sources, union:
  explicit  a language name (about 25 languages, names written in ~15 languages: "German", "Deutsch(kenntnisse)",
            "allemand", "Nederlands", "języka angielskiego", "日本語" ...) with a requirement cue for that mention.
  implied   the JD body is written in a non-English language (stopword / script vote, English nearly absent):
            a German-language JD implies German, a Japanese one Japanese. English is never implied.

A mention counts as REQUIRED when, inside its clause (line / sentence, cut at 160 chars):
  - a language-specific cue is nearby (fluent, native, bilingual, proficiency, B2/C1/C2, verhandlungssicher, fließend,
    in Wort und Schrift, courant, vloeiend, flytande, biegły ...), or
  - a generic requirement cue (required, must, excellent, very good, gute, vereist, imprescindible ...) AND the clause
    is about language (language/Sprache/kenntnisse/spoken/written/level/idioma/taal/język ...), or
  - the mention sits in a requirements section and the clause is about language or is a short line ("- German").
It is NOT required when its clause cue is soft (plus, advantage, von Vorteil, wünschenswert, nice to have, basic,
Grundkenntnisse, A1-B1, conversational, is een pré, souhaité ...) or negated (not required, keine ... erforderlich,
geen, no se requiere ...), when it sits in a nice_to_have / about / benefits section, or when it is one side of an
"or" ("English or German": either suffices, so neither is a hard requirement).
Cues are attached to the NEAREST mention in the clause ("Fluent English, German is a plus" -> en required, de soft);
a mention with no cue of its own inherits from a mention it is coordinated with ("fluent German and English").
Working level means B2 or better: "German B1" is not a requirement a B1 speaker fails, so it is not listed.
"""
import re

from .textutil import lower_same_len

# ---------------------------------------------------------------- language names (lowercase, matched at word starts)
_W = r"[a-zà-ÿąćęłńóśźżčďěňřšťůžőűа-яё]*"     # word tail (compounds: deutschkenntnisse, englischen)
NAMES = {
    "en": rf"english(?:-speaking)?|englisch{_W}|anglais{_W}|ingl[eéê]s{_W}|inglese|engels{_W}|angielsk{_W}|engelsk{_W}|"
          rf"englanni{_W}|английск{_W}|angličtin{_W}|anglick{_W}|angol(?:ul|nyelv{_W})?|englez{_W}|engleză",
    "de": rf"german(?![a-z])|deutsch(?:kenntniss{_W}|sprachig{_W}|e[nr]? sprache)?(?![a-zß])|allemand{_W}|alem[aá]n{_W}|"
          rf"alemão|tedesc[oa]|duits(?:e taal)?(?![a-z])|niemieck{_W}|tysk(?:a)?(?![a-z])|saksa{_W}|немецк{_W}|"
          rf"němčin{_W}|německ{_W}|német{_W}|german[aă]",
    "fr": rf"french(?![a-z])|französisch{_W}|fran[cç]ais{_W}|franc[eé]s{_W}|francês|frances[ea]|franse taal|frans(?![a-z])|"
          rf"francusk{_W}|fransk(?:a)?(?![a-z])|ranska{_W}|французск{_W}|francouzštin{_W}",
    "nl": rf"dutch(?![a-z])|niederländisch{_W}|holländisch{_W}|néerlandais{_W}|neerland[eé]s{_W}|olandese|"
          rf"nederlands(?:e|talig{_W})?(?![a-z])|holendersk{_W}|nederländska|hollandsk|нидерландск{_W}|flemish|vlaams",
    "es": rf"spanish(?![a-z])|spanisch{_W}|espagnol{_W}|español(?:a)?(?![a-z])|castellano|espanhol|spagnolo|"
          rf"spaans(?:e taal)?(?![a-z])|hiszpańsk{_W}|spanska|spansk(?![a-z])|испанск{_W}|španělštin{_W}",
    "it": rf"italian(?![a-z])|italienisch{_W}|italien(?:ne)?(?![a-z])|italiano(?![a-z])|italiaans{_W}|włosk{_W}|"
          rf"italienska|итальянск{_W}|italštin{_W}",
    "pt": rf"portuguese|portugiesisch{_W}|portugais{_W}|portugu[eé]s(?:a)?(?![a-z])|português|portoghese|portugees|"
          rf"portugalsk{_W}|португальск{_W}",
    "pl": rf"polish(?![a-z])|polnisch{_W}|polonais{_W}|polaco|polsk(?:i|iego|im|a)(?![a-z])|poolse taal|польск{_W}",
    "sv": rf"swedish|schwedisch{_W}|suédois{_W}|sueco|svenska(?![a-z])|zweeds{_W}|шведск{_W}",
    "da": rf"danish|dänisch{_W}|danois{_W}|danés|dansk(?![a-z])|deens(?:e taal)?(?![a-z])",
    "no": rf"norwegian|norwegisch{_W}|norvégien{_W}|noruego|norsk(?![a-z])|noors(?:e taal)?(?![a-z])",
    "fi": rf"finnish|finnisch{_W}|finnois{_W}|finlandés|suomen kiel{_W}|suomi(?![a-z])",
    "cs": rf"czech(?! republic)(?![a-z])|tschechisch{_W}|tchèque|checo|češtin{_W}|český jazyk|czesk{_W}",
    "sk": rf"slovak(?!ia)(?![a-z])|slowakisch{_W}|slovenčin{_W}",
    "hu": rf"hungarian|ungarisch{_W}|magyar(?:ul| nyelv{_W})(?![a-z])",
    "ro": rf"romanian|rumänisch{_W}|roumain{_W}|rumano|limba română",
    "ru": rf"russian(?![a-z])|russisch{_W}|russe(?![a-z])|ruso(?![a-z])|русск{_W} язык{_W}|rosyjsk{_W}",
    "uk": rf"ukrainian|ukrainisch{_W}|українськ{_W}|украинск{_W}",
    "ja": rf"japanese|japanisch{_W}|japonais{_W}|japonés|japonês",
    "zh": rf"mandarin|cantonese|chinese(?![a-z])|chinesisch{_W}|chinois{_W}|chino(?![a-z])",
    "ko": rf"korean(?![a-z])|koreanisch{_W}",
    "ar": rf"arabic|arabisch{_W}|arabe(?![a-z])|árabe",
    "tr": rf"turkish|türkisch{_W}|turco(?![a-z])|türkçe",
    "el": rf"greek(?![a-z])|griechisch{_W}",
    "he": rf"hebrew|hebräisch{_W}",
    "hi": rf"hindi(?![a-z])",
    "bg": rf"bulgarian|bulgarisch{_W}",
    "hr": rf"croatian|kroatisch{_W}|hrvatsk{_W} jezik",
    "sr": rf"serbian(?![a-z])|serbisch{_W}",
}
NAME_RE = re.compile(r"(?<!\w)(?<!non-)(?:" + "|".join(f"(?P<{k}>{p})" for k, p in NAMES.items()) + ")")
CJK_NAME_RE = re.compile(r"(?P<ja>日本語)|(?P<zh>中文|普通话|普通話)|(?P<ko>한국어)")

# ---------------------------------------------------------------- cues (lowercase)
LANG_CUE = re.compile(
    r"(?<!\w)(?:fluen\w*|native|mother tongue|first language|bilingual|proficien\w*|business[- ](?:level|fluent|fluency|proficiency)|"
    r"full professional|upper[- ]intermediate|machtig|tal och skrift|behärska\w*|"
    r"kommuniserer godt|(?:skriftlig\w*|muntlig\w*) (?:og|och) (?:skriftlig\w*|muntlig\w*)|(?:written|spoken|verbal|oral) and (?:written|spoken|verbal|oral)|speak\w*|communicate (?:in|fluently)|"
    r"working language|company language|(?:b2|c1|c2)(?![\w])|"
    r"fließend|fliessend|verhandlungs\w*|tweetalig\w*|muttersprach\w*|in wort und schrift|(?:mündlich|schriftlich) und (?:mündlich|schriftlich)|"
    r"arbeitssprache|unternehmenssprache|sprichst|sprechen|"
    r"courant\w*|couramment|bilingue|langue maternelle|parl\w*|"
    r"vloeiend\w*|moedertaal|spreek\w*|werktaal|in woord en geschrift|"
    r"fluid[oa]|fluente|nativ[oa]|madrelingua|lengua materna|língua materna|"
    r"biegł\w*|komunikatywn\w*|flytande|obehindrat\w*|i tal och skrift|flydende|i tale og skrift|flytende|sujuva\w*|"
    r"свободн\w*|plynul\w*|ビジネスレベル|ネイティブ|流暢|流利)")
GEN_CUE = re.compile(
    r"(?<!\w)(?:required|requirement|requires|must|mandatory|essential|necessary|needed|expected|excellent|strong|"
    r"advanced|very good|good|command of|"
    r"erforderlich|vorausgesetzt|voraussetzung|zwingend|notwendig|unabdingbar|sehr gut\w*|gut\w*|ausgezeichnet\w*|"
    r"exzellent\w*|einwandfrei\w*|hervorragend\w*|sicher\w*|beherrsch\w*|"
    r"maîtris\w*|impérati\w*|obligatoire|indispensable|exig\w*|requis\w*|très bon\w*|bon(?:ne)? (?:niveau|maîtrise|connaissance)|"
    r"vereist|beheers\w*|goede|uitstekende|noodzakelijk|verplicht|een must|"
    r"dominio|domínio|imprescindible|requerid[oa]|obligatori[oa]|obrigatóri[oa]|avanzad[oa]|avançad[oa]|ottima|buona|"
    r"padronanza|richiest[oa]|excelente|necesari[oa]|necessári[oa]|"
    r"hyvä\w*|bardzo dobr\w*|dobr[aą]|wymagan\w*|znajomość|mycket god\w*|goda|krav|god|erinomai\w*|"
    r"отличн\w*|хорош\w*|уверенн\w*|обязательн\w*|výborn\w*|nutn\w*|必須)")
SOFT_CUE = re.compile(
    r"(?<!\w)(?:preferred|preferably|plus|bonus|nice[- ]to[- ]have|ideally|desirable|desired|advantage\w*|asset|beneficial|"
    r"helpful|optional|good to have|would be|basic|elementary|élémentaire|básic[oa]|basico|beginner|conversational|(?<!upper-)(?<!upper )intermediate|(?:a1|a2|b1)(?![\w+])|"
    r"wünschenswert|gerne|von vorteil|vorteilhaft|idealerweise|grundkenntnisse|grundlegende|wäre schön|"
    r"atout|apprécié\w*|souhaitable|souhaité\w*|un plus|"
    r"is een pré|pré(?!\w)|pluspunt|gewenst|"
    r"valorar\w*|valorable|deseable|desejáve\w*|diferencial|gradit\w*|preferenziale|"
    r"mile widzian\w*|meriterande|meritoriskt|ønskelig|fordel\w*|výhodou|плюсом|преимуществ\w*|желательн\w*|"
    r"базов\w*|разговорн\w*|歓迎|尚可)")
NEG_CUE = re.compile(
    r"(?<!\w)(?:języki aplikowania|application languages?|languages? of application|bewerbungssprache\w*|not (?:required|necessary|needed|mandatory|a must|a requirement|essential)|no need|"
    r"(?:don't|do not|doesn't|does not|won't|will not) (?:need|have to|require)|without|"
    r"kein\w* (?:voraussetzung|pflicht|muss)|nicht (?:erforderlich|notwendig|nötig|zwingend|vorausgesetzt|verpflichtend|unbedingt)|"
    r"pas (?:nécessaire|requis|obligatoire|indispensable|exigé)|"
    r"niet (?:vereist|nodig|noodzakelijk|verplicht)|geen (?:vereiste|vereist|must)|"
    r"no (?:es |se )?(?:necesari[oa]|requiere|requerid[oa]|imprescindible|obligatori[oa])|"
    r"não (?:é )?(?:necessári[oa]|obrigatóri[oa]|exigid[oa])|"
    r"не требуется|не обязательн\w*|ei vaadita|inte (?:nödvändigt|ett krav|krav)|ikke (?:nødvendig|et krav|krav))")
NO_BEFORE = re.compile(r"(?:^|\W)(?:no|kein\w*|geen|sin|aucun\w*|ohne|without|sans|bez)\W{1,3}$")
TOPIC = re.compile(
    r"(?<!\w)(?:languages?|language skills|sprach\w*|\w*kenntniss\w*|skills?|spoken|written|verbal|oral|level|niveau|nivel|"
    r"livello|poziom\w*|langue\w*|idioma\w*|lengua\w*|língua\w*|lingua\w*|taal\w*|język\w*|språk\w*|sprog\w*|kiel\w*|"
    r"язык\w*|jazyk\w*|nyelv\w*|command|communicat\w*|kommuni\w*|writing|reading|proficien\w*|knowledge|connaissance\w*|conocimiento\w*|"
    r"conhecimento\w*|conoscenza|kennis|kunskap\w*|знани\w*|cefr|wort und schrift)")
OR_LINK = re.compile(r"^[\s,()-]*(?:and/or|en/of|or|oder|ou|o|of|lub|albo|eller|или|nebo|vagy|und/oder|et/ou|y/o|e/ou)[\s,()]*$")
AND_LINK = re.compile(r"^[\s,()&+/-]*(?:and|und|et|y|e|en|i|oraz|och|og|и|a|as well as|sowie)?[\s,()&+/-]*$")
# a strict coordination (a conjunction or "/", not a bare comma): soft / negated cues spread along it
# ("Bilingual (Spanish/Portuguese) is a plus"), but not across "Fluent English, German is a plus"
STRICT_AND = re.compile(r"^[\s()-]*(?:/|&|\+|and|und|et|y|e|en|i|oraz|och|og|и|a|as well as|sowie)[\s()-]*$")
# clause ends; run on the ORIGINAL text: also glued EURES bullets ("Blazor- Sehr gute", "Belastbarkeit * Gute") and
# camel glue ("VerantwortungsbewusstseinGrundkenntnisse"); "Deutsch- und Englisch" is a compound, not a boundary
CLAUSE_END = re.compile(r"[\n•;!?]|\.(?:\s|$)|:\s*\n|(?<=\w)- (?!und |oder |sowie |bzw|u\. |&)|\s\*\s|(?<=[a-zäöüß])(?=[A-ZÄÖÜ][a-zäöüß])")
MAX_CLAUSE = 160
_SEP = re.compile(r"[,;(]| - ")
SECTION_SKIP = {"about", "benefits"}
_POLISH_VERB = re.compile(r" (?:your|up|off|the|my|our|their|it|them|and|existing|every|each|all|its|his|her)(?!\w)")
_WORDS = re.compile(r"[^\W\d_]+")
_FILLER = set("and or und oder et ou y o e en i och og a is are be in of the language languages sprache sprachen "
              "kenntnisse langue langues idioma idiomas taal talen języki språk sprog both sowie as well".split())

# ---------------------------------------------------------------- document language (implied requirement)
_STOP = {
    "en": "the and of to in for with you our we are is will on as be your this that have",
    "de": "und der die das mit für wir sie ist ein eine zu von den im auf du ihre ihr bei sich",
    "fr": "et la le les des pour vous un une du dans nous est sur avec votre au aux",
    "nl": "het van een voor je met wij jij zijn op te ons naar bij jouw ook",
    "es": "y el los para con las una del por que su tu nuestro como al",
    "pt": "da do em para com os uma que no na você das seu ao dos",
    "it": "di il la per con una che del della un sono nel le alla",
    "sv": "och att för med som du en på är vi av till det har",
    "no": "og for med som du en på er vi av til det har ikke",
    "da": "og at for med som du en på er vi af til det har",
    "pl": "w na z do oraz się dla jest od pracy przez",
    "cs": "a v na s se pro je k do o z práce nebo",
    "fi": "ja on että sekä tai sinä me olemme työ kanssa",
}
_STOP = {k: set(v.split()) for k, v in _STOP.items()}
_WORD = re.compile(r"[^\W\d_]+")
_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[一-鿿]")
_HANGUL = re.compile(r"[가-힯]")
_CYR = re.compile(r"[а-яёіїєґъ]")
_UKR = re.compile(r"[іїєґ]")
MIN_STOP = 12          # stopword hits needed to call the document's language
EN_MAX_SHARE = 0.2     # English stopwords may be at most this share of the winner's (a bilingual JD implies nothing)


def doc_lang(low):
    """Language the JD body is written in, from lowercased text: ISO code, or None when unclear / mixed with English."""
    t = low if len(low) <= 8000 else low[:4000] + " " + low[-4000:]
    if len(_KANA.findall(t[:3000])) > 30:
        return "ja"
    if len(_HANGUL.findall(t[:3000])) > 50:
        return "ko"
    if len(_HAN.findall(t[:3000])) > 80:
        return "zh"
    cyr = len(_CYR.findall(t[:3000]))
    if cyr > 150:
        if len(_UKR.findall(t[:3000])) > cyr * 0.02:
            return "uk"
        return "bg" if t.count("ъ") > cyr * 0.01 and " за " in t else "ru"
    c = dict.fromkeys(_STOP, 0)
    for w in _WORD.findall(t):
        for k, s in _STOP.items():
            if w in s:
                c[k] += 1
    best = max((k for k in c if k != "en"), key=c.get)
    if c[best] < MIN_STOP or c["en"] > EN_MAX_SHARE * c[best]:
        return None
    if best in ("da", "no"):            # Danish and Norwegian share most stopwords: tell them apart by spelling
        best = "da" if (low.count(" af ") + low.count("æ") * 0.2) > low.count(" av ") else "no"
    return best


# ---------------------------------------------------------------- explicit mentions
def _clause(text, s, e):
    a = max(0, s - MAX_CLAUSE)
    seg = text[a:s]
    ends = [m.end() for m in CLAUSE_END.finditer(seg)]
    cs = a + ends[-1] if ends else a
    m = CLAUSE_END.search(text, e, min(len(text), e + MAX_CLAUSE))
    ce = m.start() if m else min(len(text), e + MAX_CLAUSE)
    return cs, ce


def _cues(rx, low, cs, ce, kind):
    return [(m.start(), m.end(), kind) for m in rx.finditer(low, cs, ce)]


def mentions(text, low=None, sec_at=None):
    """-> list of (code, required: bool, start). One entry per language-name mention outside about/benefits."""
    low = low if low is not None else lower_same_len(text)
    ms = []
    for m in NAME_RE.finditer(low):
        code = m.lastgroup
        if code == "pl" and low.startswith("polish", m.start()) and (
                text[m.start()] != "P" or _POLISH_VERB.match(low, m.end())):
            continue                                   # "polish your skills" (verb), not "Polish"
        ms.append((m.start(), m.end(), code))
    for m in CJK_NAME_RE.finditer(text):
        ms.append((m.start(), m.end(), m.lastgroup))
    if not ms:
        return []
    ms.sort()
    out = []
    # group mentions by clause
    groups, cur, cur_span = [], [], None
    for s, e, code in ms:
        cs, ce = _clause(text, s, e)
        if cur and s < cur_span[1]:
            cur.append((s, e, code))
            cur_span = (cs, max(cur_span[1], ce))
        else:
            if cur:
                groups.append((cur_span, cur))
            cur, cur_span = [(s, e, code)], (cs, ce)
    groups.append((cur_span, cur))

    for (cs, ce), g in groups:
        cues = (_cues(NEG_CUE, low, cs, ce, "neg") + _cues(SOFT_CUE, low, cs, ce, "soft") +
                _cues(LANG_CUE, low, cs, ce, "lang") + _cues(GEN_CUE, low, cs, ce, "gen"))
        # a cue that overlaps a language name (e.g. "native" inside "alternative"? no: word-anchored) is dropped
        cues = [c for c in cues if not any(s <= c[0] < e for s, e, _ in g)]
        topic = (bool(TOPIC.search(low, cs, ce)) or any(len(low[s:e]) > 12 for s, e, _ in g)   # deutschkenntnisse
                 or any(k == "lang" for *_x, k in cues))
        own = [set() for _ in g]
        for c0, c1, kind in cues:            # each cue belongs to its nearest mention ...
            d = [max(0, s - c1, c0 - e) for s, e, _ in g]
            j = min(range(len(g)), key=d.__getitem__)
            # ... unless it sits between two mentions and a separator cuts it from the nearer one
            # ("Deutsch auf Niveau B2, Englisch ..." -> B2 belongs to Deutsch)
            prev = max((i for i in range(len(g)) if g[i][1] <= c0), default=None)
            nxt = min((i for i in range(len(g)) if g[i][0] >= c1), default=None)
            if prev is not None and nxt is not None:
                sep_prev = bool(_SEP.search(low, g[prev][1], c0))
                sep_next = bool(_SEP.search(low, c1, g[nxt][0]))
                if sep_next and not sep_prev:
                    j = prev
                elif sep_prev and not sep_next:
                    j = nxt
            own[j].add(kind)
        for i, (s, e, _c) in enumerate(g):
            if NO_BEFORE.search(low[max(cs, s - 12):s]):
                own[i].add("neg")
        # coordination: links between consecutive mentions
        alt = [False] * len(g)
        for i in range(len(g) - 1):
            between = low[g[i][1]:g[i + 1][0]]
            if OR_LINK.match(between):
                alt[i] = alt[i + 1] = True
        for _ in range(2):                    # inherit cues along "and" links, both directions
            for i in range(len(g) - 1):
                between = low[g[i][1]:g[i + 1][0]]
                if AND_LINK.match(between) or OR_LINK.match(between):
                    if not own[i + 1]:
                        own[i + 1] = set(own[i])
                    if not own[i]:
                        own[i] = set(own[i + 1])
        for i in range(len(g) - 1):           # soft / negated spreads along strict "and" chains, both directions
            if STRICT_AND.match(low[g[i][1]:g[i + 1][0]]):
                for k in ("soft", "neg"):
                    if k in own[i + 1]:
                        own[i].add(k)
        for i in range(len(g) - 1):
            if STRICT_AND.match(low[g[i][1]:g[i + 1][0]]):
                for k in ("soft", "neg"):
                    if k in own[i]:
                        own[i + 1].add(k)
        # a bare line: nothing but language names, cues and connectives ("- German", "English required",
        # "Sprachen: Deutsch, Englisch"), unlike "Experience with German customers"
        rest = list(low[cs:ce])
        for s0, e0, _ in g:
            rest[s0 - cs:e0 - cs] = " " * (e0 - s0)
        for c0, c1, _k in cues:
            rest[c0 - cs:c1 - cs] = " " * (c1 - c0)
        others = [w for w in _WORDS.findall("".join(rest)) if w not in _FILLER]
        short_line = len(others) <= 1
        for i, (s, e, code) in enumerate(g):
            sec = sec_at(s) if sec_at else "other"
            if sec in SECTION_SKIP:
                continue
            k = own[i]
            if "neg" in k or "soft" in k or alt[i] or sec == "nice_to_have":
                req = False
            elif "lang" in k or ("gen" in k and (topic or short_line)):
                req = True
            else:
                req = sec == "requirements" and (topic or short_line)
            out.append((code, req, s))
    return out


def extract_langs(text, low=None, sec_at=None):
    """-> sorted list of ISO codes the JD requires at working level, or None when none is found."""
    if not text:
        return None
    low = low if low is not None else lower_same_len(text)
    req = {c for c, r, _ in mentions(text, low, sec_at) if r}
    d = doc_lang(low)
    if d:
        req.add(d)
    return sorted(req) or None
