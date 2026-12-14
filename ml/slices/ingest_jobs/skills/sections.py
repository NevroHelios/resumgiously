"""Cheap heading-based section guess for a job description (values from contracts.SECTIONS).

A heading is either a short line (<= 80 chars, optionally markdown "#"/"**"/bullet-wrapped, optionally ending in ":")
that starts with a known keyword, or an inline "Keyword:" (EURES/one-line descriptions). Text before the first
heading, or under an unrecognised heading, is "other". The C2 structure slice does the careful version.
"""
import bisect
import re

# order matters: nice_to_have before requirements ("preferred qualifications"), about before responsibilities
_KW = {
    "nice_to_have": [
        "nice to have", "nice-to-have", "bonus points", "bonus", "preferred qualifications", "preferred skills",
        "preferred experience", "desired qualifications", "desirable", "it would be great", "pluspunkte",
        "wünschenswert", "von vorteil", "atouts", "un plus", "deseable", "valorable", "se valorará", "mile widziane",
        "pluspunten", "будет плюсом", "meriterande", "pluspunkter"],
    "requirements": [
        "requirements", "minimum qualifications", "basic qualifications", "required qualifications", "qualifications",
        "what you bring", "what you'll bring", "what you will bring", "what we're looking for",
        "what we are looking for", "who you are", "your profile", "about you", "you have", "you are", "must have",
        "required skills", "skills", "experience", "profile", "dein profil", "ihr profil", "profil", "anforderungen",
        "was du mitbringst", "was sie mitbringen", "das bringst du mit", "das bringen sie mit", "qualifikation",
        "qualifikationen", "voraussetzungen", "votre profil", "profil recherché", "compétences", "exigences",
        "requisitos", "perfil", "requerimientos", "functie-eisen", "functie eisen", "wat vragen wij", "wat vraag",
        "jouw profiel", "wie ben jij", "eisen", "wymagania", "требования", "vi söker dig som", "krav", "kvalifikationer",
        "vaatimukset", "požadavky", "požadujeme", "kompetencer", "requisiti", "kvalifikasjoner"],
    "about": [
        "about us", "about the company", "who we are", "company description", "our company", "our mission",
        "über uns", "wer wir sind", "das unternehmen", "unternehmen", "qui sommes-nous", "qui sommes nous",
        "à propos", "l'entreprise", "quiénes somos", "sobre nosotros", "over ons", "wie zijn wij", "wie wij zijn",
        "o nas", "о компании", "om oss", "om os", "o společnosti"],
    "responsibilities": [
        "responsibilities", "key responsibilities", "what you'll do", "what you will do", "what you'll be doing",
        "your role", "the role", "about the role", "role description", "job description", "your tasks", "duties",
        "in this role", "your mission", "the job", "tasks", "deine aufgaben", "ihre aufgaben", "aufgaben",
        "tätigkeiten", "ihr aufgabengebiet", "vos missions", "missions", "vos responsabilités", "le poste",
        "responsabilidades", "funciones", "tareas", "wat ga je doen", "taken", "werkzaamheden", "functieomschrijving",
        "obowiązki", "zakres obowiązków", "обязанности", "arbetsuppgifter", "tehtävät", "náplň práce", "mansioni",
        "arbeidsoppgaver", "dine opgaver"],
    "benefits": [
        "benefits", "what we offer", "we offer", "perks", "compensation", "why join", "why you'll love",
        "salary", "pay range", "wir bieten", "was wir bieten", "unser angebot", "deine vorteile", "ihre vorteile",
        "das bieten wir", "nous offrons", "avantages", "ce que nous offrons", "ofrecemos", "beneficios",
        "wat bieden wij", "wij bieden", "arbeidsvoorwaarden", "oferujemy", "условия", "мы предлагаем",
        "vi erbjuder", "tarjoamme", "nabízíme", "vi tilbyr", "vi tilbyder"],
}
_alts = sorted(((kw, sec) for sec, kws in _KW.items() for kw in kws), key=lambda t: -len(t[0]))
_SEC_OF = {kw: sec for kw, sec in _alts}
_ALT = "|".join(re.escape(kw) for kw, _ in _alts)
# heading line: optional markdown / bullets, keyword at start, short tail, optional colon / closing **
_LINE = re.compile(r"(?im)^[ \t]*(?:#{1,6}[ \t]*|[*_]{1,3}|[-•·▪►]\s*)?(" + _ALT + r")\b[^\n.!?]{0,50}?[ \t]*[:*_]*[ \t]*$")
_INLINE = re.compile(r"(?i)(?:^|(?<=[.!?\n*]) ?)\s*\**(" + _ALT + r")\**\s*:")
_STRIP = re.compile(r"[\s*#_:\-•·▪►]+")


def split_sections(text: str):
    """Return (starts, labels): sorted heading offsets and their section; use section_at() to look up."""
    marks = {}
    if not text:
        return [], []
    for rx in (_LINE, _INLINE):
        for m in rx.finditer(text):
            if len(m.group(0).strip()) > 80:
                continue
            marks.setdefault(m.start(1), _SEC_OF[m.group(1).lower()])
    starts = sorted(marks)
    return starts, [marks[s] for s in starts]


def section_at(starts, labels, pos: int) -> str:
    i = bisect.bisect_right(starts, pos) - 1
    return labels[i] if i >= 0 else "other"
