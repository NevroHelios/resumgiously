"""C2 extra signals read from the JD text (rules, no LLM):

  jd_level_min  seniority the JD's own wording implies, when the title doesn't say: owning a system end to end,
                being the sole / first / founding engineer, architecting, leading or mentoring engineers. One cue -> at
                least mid (2); two or more distinct cues -> at least senior (3). null = no cue.
  jd_level_cues the cue names found (for reasons and audits)
  program_kind  bootcamp | fellowship | residency | graduate_program | training | competition | null: the posting is a
                program, not a job (a separate class in matching)
  scam_cues     red flags of a non-genuine posting: fees or deposits asked of the applicant, pay-per-day hooks,
                contact only over WhatsApp / Telegram / a personal mailbox
"""
import re

_CUES = [
    ("sole_engineer", r"\b(?:sole|only|solo|single|lone)\s+(?:\w+\s+){0,2}(?:engineer|developer|data scientist|technical (?:person|hire))"),
    ("first_hire", r"\b(?:first|founding)\s+(?:\w+\s+){0,2}(?:engineer|developer|hire|technical hire|ml engineer|data scientist)"),
    ("own_end_to_end", r"\bown(?:s|ing|ership of)?\b[^.\n]{0,60}\bend[- ]to[- ]end\b"),
    ("architect", r"\b(?:architect(?:ing)?\s+(?:and|the|our|a|new|scalable|robust|distributed|systems?|solutions?|"
                  r"services?|platforms?|data|ml|ai)|you(?:'ll| will)\s+architect|architectural (?:decisions|ownership))"),
    ("tech_lead", r"\b(?:tech(?:nical)?\s+lead(?:ership)?|lead\s+(?:the\s+)?(?:design|architecture|development|"
                  r"engineering|technical|team|a team|engineers|developers|projects?))\b"),
    ("mentor", r"\bmentor(?:ing|ship)?\s+(?:\w+\s+){0,2}(?:junior|other|engineers|developers|team(?:mates)?)"),
    ("tech_direction", r"\b(?:set|define|drive|shape)\s+(?:the\s+)?(?:technical|engineering|architectural)\s+"
                       r"(?:direction|strategy|vision|roadmap)"),
    ("proven_track", r"\b(?:proven|strong|demonstrated)\s+track record|\bseasoned\b|\bextensive (?:hands-on )?experience\b|"
                     r"\bdeep (?:technical )?expertise\b"),
]
CUE_RE = [(n, re.compile(p, re.I)) for n, p in _CUES]

_PROG_TITLE = [   # a program, not a job; graduate schemes ARE jobs (salaried) and stay out
    ("bootcamp", r"boot\s?camp"),
    ("fellowship", r"(?<!post)(?<!postdoctoral )(?<!research )(?<!senior )(?<!faculty )\bfellow(?:ship)?s?\b(?!\s*,?\s*(?:engineer|scientist))"),
    ("residency", r"\bresidency\b|\b(?:research|ml|ai|modell?ing|engineering|data|science|safety|policy)\s+resident\b"),
    ("training", r"\b(?:training|trainee)\s+program(?:me)?\b(?!\s*(?:manager|lead|specialist|coordinator|director|"
                 r"designer|developer|analyst))"),
    ("competition", r"\bhackathon\b|\b(?:coding|data science|ml|ai|kaggle|case)\s+(?:competition|challenge)\b"),
]
PROG_TITLE_RE = [(k, re.compile(p, re.I)) for k, p in _PROG_TITLE]
PROG_DESC_RE = re.compile(
    r"(?i)\b(?:this|our|the)\s+(?:\d+[- ](?:week|month)\s+)?(boot\s?camp|fellowship|residency|cohort|training program(?:me)?)"
    r"\b[^.\n]{0,40}\b(?:is|will|runs|offers|starts|begins)\b|\b(?:program|course|tuition)\s+fee\b|\bfees? (?:of|is) (?:rs\.?|₹|inr|\$)")
_PROG_DESC_KIND = {"bootcamp": "bootcamp", "boot camp": "bootcamp", "fellowship": "fellowship", "residency": "residency",
                   "cohort": "training", "training program": "training", "training programme": "training"}

_SCAM = [
    ("fee_or_deposit", r"\b(?:registration|security|joining|training|processing|onboarding|kit)\s+(?:fee|deposit|charges?)\b|"
                       r"\brefundable (?:fee|deposit|amount)\b|\bpay\s+(?:a\s+|an\s+)?(?:one[- ]time\s+)?(?:fee|deposit)\b"),
    ("pay_per_day", r"\bearn\s+(?:up\s+to\s+)?(?:rs\.?|₹|inr|\$|usd)?\s?\d[\d,]*\s*(?:/-)?\s*(?:per|a|/)\s*(?:day|hour)\b"),
    ("chat_contact", r"\b(?:whatsapp|telegram)\b[^.\n]{0,30}(?:\+?\d[\d -]{8,}|@\w{4,}|us\b|me\b|only\b)"),
    ("personal_mailbox", r"\b(?:send|mail|email|share)\b[^.\n]{0,40}[\w.+-]+@(?:gmail|yahoo|hotmail|outlook|rediffmail)\.com\b"),
]
SCAM_RE = [(n, re.compile(p, re.I)) for n, p in _SCAM]


def jd_level(text: str) -> tuple[int | None, list[str]]:
    cues = [n for n, rx in CUE_RE if rx.search(text)]
    if not cues:
        return None, []
    strong = [c for c in cues if c != "proven_track"]
    lvl = 3 if len(cues) >= 2 and strong else 2
    return lvl, cues


def program_kind(title: str | None, text: str) -> str | None:
    t = title or ""
    if re.search(r"(?i)post-?doc", t):          # a postdoctoral fellowship is a salaried research job
        return None
    for k, rx in PROG_TITLE_RE:
        if rx.search(t):
            return k
    m = PROG_DESC_RE.search(text[:4000])
    if m:
        w = (m.group(1) or "").lower()
        return _PROG_DESC_KIND.get(w, "training")
    return None


def scam_cues(text: str) -> list[str]:
    return [n for n, rx in SCAM_RE if rx.search(text)]


def signals(title: str | None, text: str) -> dict:
    lvl, cues = jd_level(text)
    return {"jd_level_min": lvl, "jd_level_cues": cues, "program_kind": program_kind(title, text),
            "scam_cues": scam_cues(text)}
