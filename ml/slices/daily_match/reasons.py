"""C14 match reasons: short templates from the features already computed. No ML, no LLM.

  "Matches 4 of your 8 core skills (RAG, LLM evaluation, Agents) · intern role, at your level · Bengaluru (IN) · posted 3d ago"
"""
import math

from ml.core.contracts import LEVELS

SEP = " · "


def skills_reason(hit_ids: list[str], core: list[str], name) -> str | None:
    if not core:
        return None
    if not hit_ids:
        return "Matches your target role keywords"
    names = ", ".join(name(s) for s in hit_ids[:3])
    return f"Matches {len(hit_ids)} of your {len(core)} core skills ({names})"


def must_reason(n_must: int, missing: list[str], min_n: int) -> str | None:
    """The job's own must-have skills: "has all 4 must-haves" / "has 3 of 5 must-haves, missing Kubernetes"."""
    if n_must == 0:
        return "no must-have skills listed"
    if n_must < min_n:
        return f"must-haves: {'missing ' + missing[0] if missing else 'has it'} (only {n_must} listed)"
    if not missing:
        return f"has all {n_must} must-haves"
    more = f" +{len(missing) - 2}" if len(missing) > 2 else ""
    return f"has {n_must - len(missing)} of {n_must} must-haves, missing {', '.join(missing[:2])}{more}"


def level_reason(job_level: int, conf: float, user_level: int, sure_min: float, span=None) -> str:
    if conf < sure_min:
        return "seniority not stated"
    lvl = LEVELS.get(job_level, str(job_level))
    if span:        # the user's chosen experience range
        lo, hi = span
        if lo <= job_level <= hi:
            return f"{lvl} role, in your range"
        g = job_level - hi if job_level > hi else job_level - lo
        return (f"{lvl} role, {g} step{'s' if g > 1 else ''} above your range" if g > 0 else
                f"{lvl} role, {-g} step{'s' if g < -1 else ''} below your range")
    g = job_level - user_level
    if g == 0:
        return f"{lvl} role, at your level"
    if g > 0:
        return f"{lvl} role, {g} step{'s' if g > 1 else ''} up"
    return f"{lvl} role, {-g} step{'s' if g < -1 else ''} below your level"


def location_reason(mode: str, countries: list[str], location: str | None, user_country: str | None,
                    loc_fit: float) -> str:
    if mode == "remote_global":
        return "Remote (global)"
    if mode == "remote_unspecified":
        return "Remote (region not stated)"
    if mode == "remote_region":
        return f"Remote ({', '.join(countries[:3])})"
    first = (location or "").split(",")[0].strip()
    place = first if len(first) > 3 else ((location or "").strip()[:40] or ", ".join(countries[:2]))
    if user_country and user_country in (countries or []):
        return f"{place} ({user_country}){', hybrid' if mode == 'hybrid' else ''}"
    if loc_fit > 0:
        return f"{place}, sponsors visa"
    return place


def age_reason(age_days: float) -> str | None:
    if age_days is None or math.isnan(age_days):
        return None
    a = int(age_days)
    if a <= 0:
        return "posted today"
    if a < 14:
        return f"posted {a}d ago"
    if a < 90:
        return f"posted {a // 7}w ago"
    return f"posted {a // 30}mo ago"


def reasons(m, u: dict, d: int, hit_ids: list[str], core: list[str], loc_fit: float) -> str:
    """m: Matcher (job arrays), u: user row, d: doc id."""
    from ml.slices.daily_match.config import CFG
    import numpy as np
    row = m.jobs.row(d, named=True)
    _, nm, miss = m.must_fit(u, np.array([d]))
    inv = {c: s for s, c in m.skill_code.items()}
    parts = [
        skills_reason(hit_ids, core, m.skills.name),
        must_reason(int(nm[0]), [m.skills.name(inv[c]) for c in miss[0] if c in inv], CFG["must_min_n"]),
        level_reason(int(m.level[d]), float(m.level_conf[d]), int(u["level"]), CFG["level_hard_min_conf"],
                     u.get("level_span")),
        location_reason(row["loc_mode"], row["countries"] or [], row["location"], u.get("country"), loc_fit),
        age_reason(float(m.age[d])),
    ]
    return SEP.join(p for p in parts if p)
