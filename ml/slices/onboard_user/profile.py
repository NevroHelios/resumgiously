"""C7 user profile from a parsed resume: stage, level, evidence- and recency-weighted skills, query text, default prefs.

Weighting (see README for the reasoning):
  contribution c = evidence x recency, per (skill, entry) hit
    evidence  1.0 experience header/bullets and project bullets, 0.7 project tech-stack line and achievements,
              0.5 stated target (anchor), 0.3 skills list only
    recency   exp(-age / tau); age = years from the entry's midpoint to today (undated projects/achievements: 0.5 y,
              skills list and target: 0). tau: students with more than 2 years of study left blend (tau 8 y);
              everyone else gets tau = 2 / ln 5 ~ 1.24 y, so a 2-year-old entry counts 20%.
  skill weight w = 1 - prod(1 - min(c, 0.9))   (noisy-OR: bounded in [0, 1], repeated evidence ranks higher)
"""
import math
import re

from ml.core.contracts import STAGES, canon_stage, stage_for_years
from . import prefs
from .parse import Resume, TODAY_Y

TAU_BLEND = 8.0
TAU_FOCUSED = 2 / math.log(5)                  # exp(-2 / tau) = 0.2
UNDATED_AGE = 0.5
EVIDENCE = {"bullet": 1.0, "exp_header": 1.0, "proj_stack": 0.7, "achievement": 0.7, "target": 0.5, "skills_list": 0.3}
C_CAP = 0.9
# stages with no step up in the level band (= daily_match CFG["strict_stages"], tests assert equal). Empty since the
# 2026-12-09 merge: the 0-2 years stage gets (-1, +1) like early-career users always had (dev eval: exp_0_2 0.988 vs
# new_grad 0.984 top-k precision), so a new grad already working somewhere sees that employer's next-level roles
STRICT_STAGES = ()
STAGE_LEVEL = {"exp_0_2": 1, "exp_2_5": 2, "exp_5_10": 3, "exp_10_plus": 4}
STUDENT_BLEND_YEARS = 2.0      # students with more study left than this: level 0 and blended recency
NON_PRO = re.compile(r"(?i)\bintern(s|ship)?\b|trainee|secretary|council|club|society|volunteer|student|"
                     r"teaching assistant")
# a title's level needs at least the years that 9 in 10 employers ask for it: the 10th percentile of the years asked
# (exp_min) by in-scope jobs whose title rule gives that level (2026-12-09: senior 3, lead/staff 4, manager 2,
# director+ 3). Below it the level drops to the highest one the years meet ("Director" with a year of work). The 25th
# percentile (5, 5, 3, 5) was tried on blind grades of 18 users and lost as much as it won (a 4-year senior blockchain
# developer -0.4, a 4.4-year IT director -0.3, a 4.3-year senior tester +0.5). Levels 0-1 need no years.
# 2026-12-10: mid (2) too, at its own 10th percentile (2 years): "Product Manager" after 9 months read as mid, and a
# 0-2 years user got mid "Applied AI Engineer" roles (real resume); the cap now steps down to entry
TITLE_LEVEL_MIN_YEARS = {2: 2.0, 3: 3.0, 4: 4.0, 5: 2.0, 6: 3.0}
TITLE_LEVEL = [  # first match wins, checked on the latest experience's title (working users only)
    (6, r"\b(director|vp|vice president|head of|chief|cto|ceo)\b"), (5, r"\bmanager\b"),
    (4, r"\b(lead|staff|principal|architect)\b"), (3, r"\bsenior|\bsr\.?\b"),
    (1, r"\b(junior|jr\.?|associate|analyst|graduate|entry)\b"), (0, r"\b(intern|trainee|apprentice)\b"),
]
ENG_RE = re.compile(r"(?i)engineer|developer|software|programm|computer science|data scien|machine learning|\bml\b|\bai\b|"
                    r"\bllm|devops|backend|frontend|full.?stack|data engineer|robotics|electronics|mechanical|electrical")
NON_ENG_RE = re.compile(r"(?i)marketing|sales|finance|accounting|\bhr\b|human resources|recruit|consult|operations|"
                        r"legal|teacher|nurse|design(er)?\b|product manager|customer|admin")
N_QUERY_SKILLS = 12
N_QUERY_BULLETS = 3


def pro_months(resume: Resume) -> float:
    m = 0.0
    for e in resume.sections["experience"]:
        if e.start is not None and not NON_PRO.search(e.header):
            m += (e.end - e.start) * 12
    return m


def study_years_left(resume: Resume) -> float:
    """Years until the latest education entry ends (0 when it has ended or no end is known)."""
    edu_end = max((e.end for e in resume.sections["education"] if e.end is not None), default=None)
    return max(0.0, edu_end - TODAY_Y) if edu_end is not None else 0.0


def tau_for(resume: Resume) -> float:
    return TAU_BLEND if study_years_left(resume) > STUDENT_BLEND_YEARS else TAU_FOCUSED


def infer_stage(resume: Resume) -> str:
    """exp_0_2 (students, new graduates and up to 2 years of work), exp_2_5, exp_5_10 or exp_10_plus, from the same
    count as exp_years (so the stage and the years shown never disagree). It used to count only work after the latest
    degree, so a 20-year career followed by a recent degree read as 0-2 years. A stage in the header (a user's own
    correction, or an eval file's) wins; old ids map to the current ones."""
    st = canon_stage(resume.header.get("stage", "").strip())
    if st in STAGES:
        return st
    return stage_for_years(exp_years(resume) or 0.0)


STUDENT_ROLE = re.compile(r"(?i)secretary|council|club|society|volunteer|student|teaching assistant")
INTERN_ROLE = re.compile(r"(?i)\bintern(ship)?\b|trainee|apprentic|\bapprenti|alternan|work[- ]study|werkstudent"
                         r"|praktikant|stagiaire|\bstagi")
# months of evidence per month in a role: real jobs (incl. contract and founding roles) count fully, industry
# internships half (real work, but scoped and supervised), student-body roles a quarter (can be real production work)
WORK_EVIDENCE_W = {"job": 1.0, "intern": 0.5, "student_role": 0.25}
STUDENT_ENTRY_MONTHS = 12      # a final-year student with >= 12 evidence-months of work is entry level (1), not intern


def work_evidence_months(resume: Resume) -> float:
    """Evidence-weighted months of work experience (dated experience entries only; overlaps count twice, as evidence)."""
    m = 0.0
    for e in resume.sections["experience"]:
        if e.start is None or e.end is None:
            continue
        kind = ("student_role" if STUDENT_ROLE.search(e.header) else "intern" if INTERN_ROLE.search(e.header)
                else "job")
        m += max(0.0, e.end - e.start) * 12 * WORK_EVIDENCE_W[kind]
    return m


PHD_ROLE = re.compile(r"(?i)\bph\.?\s?d\b|doctoral|doktorand")
PHD_W = 0.5
STUDY_W = 0.5           # a job held while studying for a degree: part-time, or the research of a PhD itself


def study_spans(resume: Resume) -> list[tuple[float, float]]:
    """(start, end) of each dated degree that lasted (a single-date entry is a graduation, not a study period)."""
    return [(e.start, e.end) for e in resume.sections["education"]
            if e.start is not None and e.end is not None and e.end - e.start >= 0.5]


def exp_years(resume: Resume):
    """Real work experience in years, evidence-weighted like work_evidence_months (job 1, internship 0.5, student-body
    role 0.25) but on a month timeline, so overlapping entries count once (at the highest weight that month). Work
    before or after a degree counts in full (a career, then back to school); a job held while studying counts
    STUDY_W (internships and student roles already count less). Undated resumes fall back to a stated "N years" in the
    stage note; None when nothing is known."""
    spans = [(round(a * 12), round(b * 12)) for a, b in study_spans(resume)]
    months = {}
    for e in resume.sections["experience"]:
        if e.start is None or e.end is None or e.end <= e.start:
            continue
        kind = ("student_role" if STUDENT_ROLE.search(e.header) else "intern" if INTERN_ROLE.search(e.header)
                else "job")
        w = WORK_EVIDENCE_W[kind]
        if kind == "job" and PHD_ROLE.search(e.header):
            w = PHD_W                       # doctoral research: real work, but counted half toward "N years required"
        for m in range(int(round(e.start * 12)), int(round(e.end * 12))):
            wm = min(w, STUDY_W) if any(a <= m < b for a, b in spans) else w
            months[m] = max(months.get(m, 0.0), wm)
    if months:
        return round(sum(months.values()) / 12, 2)
    m = re.search(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs)", resume.header.get("stage_note", ""), re.I)
    return float(m.group(1)) if m else None


def infer_level(resume: Resume, stage: str) -> int:
    """C16 user level: students from their study and work evidence (intern, or entry level with ~1+ year of real
    work); the latest role's title words for working users, else the stage default."""
    left = study_years_left(resume)
    if left > STUDENT_BLEND_YEARS and stage == "exp_0_2":
        return 0
    if left > 0 and stage == "exp_0_2":   # internships, contract and founding roles add up: ~1+ year of real work = entry
        return 1 if work_evidence_months(resume) >= STUDENT_ENTRY_MONTHS else 0
    dated = [e for e in resume.sections["experience"] if e.end is not None]
    if dated:
        latest = max(dated, key=lambda e: (e.end, e.start))
        title = title_part(latest.header)
        for lv, rx in TITLE_LEVEL:
            if re.search(rx, title, re.I):
                if lv <= 0:
                    return STAGE_LEVEL[stage]       # an internship after graduation does not mean level 0
                if lv == 1 and STAGE_LEVEL[stage] >= 3:
                    return STAGE_LEVEL[stage]       # "Business Analyst" / "Associate" after 5+ years is not entry level
                return cap_title_level(lv, exp_years(resume))
    return STAGE_LEVEL[stage]


def title_part(header: str) -> str:
    """The job title of an experience header "Org, Title[, place]" (the Claude parse writes the org first, with its
    own commas replaced), so words in the company name ("Principal Financial Group") don't set the level."""
    parts = [x.strip(" ,|-") for x in re.split(r"[,|]", header) if x.strip(" ,|-")]
    return parts[1] if len(parts) > 1 else (parts[0] if parts else header)


def cap_title_level(lv: int, years) -> int:
    """A title's level, lowered to the highest level the years meet (TITLE_LEVEL_MIN_YEARS). Unknown years: kept."""
    if years is None:
        return lv
    while lv > 1 and years < TITLE_LEVEL_MIN_YEARS.get(lv, 0.0):
        lv -= 1
    return lv


def infer_engineering(resume: Resume) -> bool:
    tgt = resume.header.get("target", "")
    e, n = len(ENG_RE.findall(tgt)), len(NON_ENG_RE.findall(tgt))
    if e or n:
        return e >= n
    hist = " ".join(x.header for s in ("education", "experience") for x in resume.sections[s])
    return len(ENG_RE.findall(hist)) >= len(NON_ENG_RE.findall(hist))


def entry_age(e) -> float:
    if e.start is None:
        return UNDATED_AGE
    return max(0.0, TODAY_Y - (e.start + e.end) / 2)


def weighted_skills(resume: Resume, matcher, stage: str = None):
    """Return (skills sorted by weight desc as [(skill_id, w)], per-entry recency list for inspection)."""
    tau = tau_for(resume)
    contrib: dict = {}
    entries_info = []

    def add(text, evidence, recency):
        for sid in {sid for sid, _, _ in matcher.match(text)}:   # one hit per skill per line, aliases don't stack
            contrib.setdefault(sid, []).append(min(C_CAP, evidence * recency))

    for e in resume.sections["experience"]:
        r = math.exp(-entry_age(e) / tau)
        entries_info.append(dict(section="experience", org=e.org, header=e.header, start=e.start, end=e.end, recency=r))
        add(e.header, EVIDENCE["exp_header"], r)
        for b in e.bullets:
            add(b, EVIDENCE["bullet"], r)
    for e in resume.sections["projects"]:
        r = math.exp(-entry_age(e) / tau)
        entries_info.append(dict(section="projects", org=e.org, header=e.header, start=e.start, end=e.end, recency=r))
        add(e.header, EVIDENCE["proj_stack"], r)
        for b in e.bullets:
            add(b, EVIDENCE["bullet"], r)
    for e in resume.sections["achievements"]:
        add(e.text, EVIDENCE["achievement"], math.exp(-entry_age(e) / tau))
    for e in resume.sections["skills"]:
        add(e.text, EVIDENCE["skills_list"], 1.0)
    if resume.header.get("target"):
        add(resume.header["target"], EVIDENCE["target"], 1.0)

    w = {sid: 1 - math.prod(1 - c for c in cs) for sid, cs in contrib.items()}
    ranked = sorted(w.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked, entries_info


def recent_bullets(resume: Resume, stage: str = None, n=N_QUERY_BULLETS, max_chars=220):
    tau = tau_for(resume)
    ents = [e for e in resume.sections["experience"] + resume.sections["projects"] if e.bullets]
    ents.sort(key=lambda e: -math.exp(-entry_age(e) / tau))   # stable: resume order breaks ties
    return [e.bullets[0][:max_chars] for e in ents[:n]]


def anchor_text(resume: Resume):
    """Text that anchors the dominant archetype (user_mix): the stated target, else the latest role's header with
    its dates removed."""
    if resume.header.get("target"):
        return resume.header["target"]
    dated = [e for e in resume.sections["experience"] if e.end is not None]
    if not dated:
        return None
    from .parse import DATE_RANGE_RE
    latest = max(dated, key=lambda e: (e.end, e.start))
    return DATE_RANGE_RE.sub(" ", latest.header).strip(" ,|") or None


def build_profile(resume: Resume, matcher, user_id=None):
    """Return (row matching the user_profiles contract, debug dict)."""
    stage = infer_stage(resume)
    level = infer_level(resume, stage)
    ranked, entries = weighted_skills(resume, matcher, stage)
    target = resume.header.get("target") or None
    top_names = [matcher.name(s) for s, _ in ranked[:N_QUERY_SKILLS]]
    bullets = recent_bullets(resume, stage)
    query = " . ".join(p for p in [target or "", ", ".join(top_names), *bullets] if p)
    country = (resume.header.get("country") or "").strip().upper() or None
    loc = prefs.location_prefs(resume.header, country)
    row = dict(
        user_id=user_id or resume.header.get("user_id"), stage=stage, engineering=infer_engineering(resume),
        country=country, level=level,
        skill_ids=[s for s, _ in ranked], skill_w=[round(w, 4) for _, w in ranked],
        arch_ids=[], arch_w=[],                     # user_mix: filled once C6 (archetypes) exists
        target_text=target, query_text=query,
        remote_only=loc["remote_only"], min_pay_pctile=None, hide_unpaid_trial=False, hide_no_salary=False,
        level_lo=-1, level_hi=0 if stage in STRICT_STAGES else 1, never_companies=[],  # C16 window (offsets);
        # STRICT_STAGES (none since the stage merge) would get no step up unless they opt in to stretch roles
        stretch=False,
        exp_years=exp_years(resume), languages=prefs.languages(resume, prefs.header_lang_text(resume.header)),
        countries_ok=loc["countries_ok"], open_to_relocate=loc["open_to_relocate"],
    )   # C15 prefs are user-owned: only explicit statements (prefs.py) turn them on, everything else stays off
    debug = dict(entries=entries, tau=tau_for(resume), top_skills=list(zip(top_names, [w for _, w in ranked[:N_QUERY_SKILLS]])),
                 pro_months=round(pro_months(resume), 1), matcher=matcher.source, anchor_text=anchor_text(resume))
    return row, debug
