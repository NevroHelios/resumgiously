"""Grading prompts (rubric variants) and text formatting for candidates and jobs. Pure functions, no model."""
import re

STAGE_TEXT = {
    "year_1": "1st-2nd year university student (no degree yet, graduates in 2-3+ years)",
    "year_3_4": "final or pre-final year university student, graduating within ~1 year",
    "new_grad": "fresh graduate (graduated 2026), little or no full-time experience",
    "exp_0_2": "early-career professional with 0-2 years of full-time experience",
    "exp_2_5": "professional with 2-5 years of full-time experience",
    "exp_5_10": "experienced professional with 5-10 years of experience",
    "exp_10_plus": "very experienced professional with 10+ years of experience",
}

SYSTEM = "You are an expert technical recruiter. You grade how well a job posting fits one specific candidate."

RUBRIC_V1 = """Grade how good a match the job below is for this candidate, on a 0-3 scale, from the candidate's point of view: is this a job they should apply to now, with a real chance of getting it?

3 = strong fit: the role's core requirements match the candidate's recent hands-on skills; the seniority is right for them (internships, trainee or entry roles for students and new graduates; a level matching their years for experienced people); they are eligible for the location (their own country, or remote open to their region); and it is the kind of role they target.
2 = good fit with one notable gap: e.g. seniority one step above them, partial overlap with the required stack, a role adjacent to their target, or a location that needs a move.
1 = weak fit: same broad field but a major gap: clearly too senior (or far too junior), a different specialisation than their recent work, or the location is not realistic for them.
0 = not a fit: a different field or function, or they are not eligible (onsite in another country with no remote option, citizenship or clearance they lack), or a level far off.
Ignore company prestige, pay and how well the posting is written."""

RUBRIC_V2 = RUBRIC_V1 + """

Check in this order and cap the grade at the first failing check:
1. Function: is it the same kind of work as their target and recent experience? Otherwise at most 1, or 0 for a different field.
2. Seniority: compare the years of experience the job asks for with the candidate's stage. A student or new graduate applying to a role asking 3+ years, or a senior/staff/lead/manager title, is at most 1. An experienced professional applying to an internship or junior role is at most 1.
3. Location: onsite or hybrid in a country other than the candidate's, without remote, is at most 1. Remote roles restricted to another region are at most 1.
4. Skills: grade 3 needs most must-have skills to appear in their recent work; partial overlap is 2."""

RUBRIC_V3 = RUBRIC_V2 + """

Be strict: grade 3 is rare and reserved for jobs that pass all four checks with a near-complete skills match; most related jobs are 1 or 2."""

RUBRICS = {"v1": RUBRIC_V1, "v2": RUBRIC_V2, "v3": RUBRIC_V3}

QUESTION = "Answer with a single digit (0, 1, 2 or 3): the grade."

_HDR = re.compile(r"^\s*(user_id|stage|country|target|source)\s*:\s*(.*)$")


def candidate_block(resume_text: str) -> str:
    """Resume as the labeler sees it: stage decoded to words, ids and provenance lines dropped."""
    lines = resume_text.replace("\r\n", "\n").split("\n")
    head, body, in_hdr = {}, [], True
    for ln in lines:
        m = _HDR.match(ln) if in_hdr else None
        if m:
            head[m.group(1)] = m.group(2).strip()
            continue
        in_hdr = False
        body.append(ln)
    out = []
    stage = re.split(r"\s{2,}|\s\(", head.get("stage", ""))[0].strip()
    if stage:
        out.append(f"Career stage: {STAGE_TEXT.get(stage, stage)}" + (f" ({head['stage'].split('(', 1)[1].rstrip(')')})"
                                                                       if "(" in head.get("stage", "") else ""))
    if head.get("country"):
        out.append(f"Based in: {head['country']}")
    if head.get("target"):
        out.append(f"Target roles: {head['target']}")
    out.append("")
    out.append("\n".join(body).strip())
    return "\n".join(out).strip()


def job_block(row: dict, desc: str) -> str:
    def g(k):
        v = row.get(k)
        return str(v).strip() if v not in (None, "") else None
    parts = [f"Title: {g('title') or '?'}", f"Company: {g('company') or '?'}"]
    loc = g("location")
    if loc:
        parts.append(f"Location: {loc}")
    if g("country"):
        parts.append(f"Country: {g('country')}")
    if g("remote"):
        parts.append(f"Remote: {g('remote')}")
    if g("employment_type"):
        parts.append(f"Employment type: {g('employment_type')}")
    parts.append("Description:\n" + (desc or "").strip())
    return "\n".join(parts)


def user_prefix(variant: str, resume_text: str) -> str:
    return f"{RUBRICS[variant]}\n\nCANDIDATE\n{candidate_block(resume_text)}\n\n"


def job_suffix(job_text: str) -> str:
    return f"JOB POSTING\n{job_text}\n\n{QUESTION}"
