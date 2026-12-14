"""Web onboarding: work setup + resume -> C7 profile, then a short assistant chat that fills what the resume can't say.

Flow (one Session per browser):
  1. setup   onsite / hybrid / remote, a salary range for each one picked, currency + period, where they live
  2. resume  upload -> text -> the C7 rule parser (onboard_user) -> profile (stage, level, weighted skills, languages)
  3. chat    target roles, relocation, level check, languages, companies to avoid, anything else.
             Every question has one-tap answers and rule parsing; free text also goes through the local model
             (web/llm.py) when it is loaded.
  4. match   the profile + the stated preferences become one matcher user (engine.py)
Nothing is inferred behind the user's back: what the chat changes is echoed back in its reply.
"""
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

import polars as pl

from ml.core import contracts
from ml.core.contracts import LEVELS
from ml.slices.daily_match import pay
from ml.slices.daily_match import profiles as P
from ml.slices.daily_match.jobs import JOB_TYPES, normalize_country
from ml.slices.onboard_user import parse, prefs, profile, skills, user_mix
from web import claude_llm, llm

MODES = ("remote", "hybrid", "onsite")
def _clean_role(t: str | None) -> str:
    """'Software Engineer Intern (Student role)' -> 'Software Engineer'."""
    t = re.sub(r"\([^)]*\)", " ", t or "")
    t = re.sub(r"(?i)\b(intern(ship)?|trainee|summer|part[- ]time|contractor|senior|sr\.?|junior|jr\.?|lead)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" -,/|")
    return t if ROLE_NOUN.search(t) else ""


ROLE_NOUN = re.compile(r"(?i)\b(engineer|developer|scientist|analyst|architect|researcher|designer|programmer|"
                       r"administrator|consultant|specialist|manager|sre|devops)s?\s*$")


ROLE_SPLIT = re.compile(r"\s+/\s+|\s*;\s*")      # "AI Engineer / ML Engineer; Backend" ("AI/ML" stays whole)


# a word that makes a phrase a role or a field of work (a resume's own target line is free text)
ROLE_WORD = re.compile(
    r"(?i)\b(engineer|engineering|developer|development|scientist|science|analyst|analytics|architect|researcher|"
    r"research|designer|design|programmer|administrator|consultant|consulting|specialist|manager|management|sre|"
    r"devops|mlops|lead|director|officer|coordinator|associate|recruiter|recruiting|generalist|operations|product|"
    r"marketing|sales|writer|teacher|accountant|accounting|technician|strategist|strategy|executive|representative|"
    r"partner|head|founder|tester|testing|qa|support|assistant|advisor|counsel|instructor|trainer|fellow|agent|"
    r"planner|producer|editor|economist|auditor|controller|banker|buyer|clerk|policy|governance|safety|security|hr|"
    r"finance|legal|nurse|organizer|organising|organizing|steward|owner|investigator|talent|acquisition|people|"
    r"growth|community|partnerships|relations|success)s?\b")
# objective sentences and dated asides are not roles ("To obtain a rewarding position", "data scientist starting
# January 2024", "seeking opportunity to contribute to X's mission")
_NOT_ROLE = re.compile(r"(?i)^(to|seeking|looking|objective|i am|i'm|a|an|interested|my)\b|\b(obtain|rewarding|"
                       r"opportunit\w*|mission|contribute|starting|beginning|where i|seeking|looking for)\b|\d{4}")
_ROLE_TRAIL = re.compile(r"(?i)\s+(roles?|positions?|jobs?|opportunities|work)$")
_ROLE_LEAD = re.compile(r"(?i)^(open to|also|and|or|plus|e\.g\.)\s+")
MAX_RESUME_ROLES = 5
_BARE_ROLE = re.compile(r"(?i)^(engineer|developer|consultant|director|manager|analyst|specialist|lead|head|"
                        r"associate|executive|officer|assistant)s?$")       # a bare noun says nothing about the field


def clean_roles(text: str | None) -> list[str]:
    """A resume's target text ("A / B; open to C, D", Claude's roles appended) -> up to MAX_RESUME_ROLES short role
    titles: split on ; / , "or" and "open to"; role-graph names kept whole and in the graph's spelling, and put
    first; fragments that are sentences, run-ons ("x and y"), longer than 60 characters or name no role are dropped."""
    names = {n.lower(): n for n in claude_llm.graph_role_names()}
    graph, free = [], []
    # graph names that contain a separator ("Business Analyst (IT / Functional)", "Recruiting, Talent & People") are
    # found whole first and held out of the split, longest first
    text, held = _hold_graph_names(text or "", names)
    for chunk in re.split(r"\s*;\s*|\s+/\s+", text):
        chunk = chunk.strip(" .")
        # commas inside brackets stay ("System Administrator (Linux, Windows)")
        pieces = re.split(r"\s*,\s*(?![^()]*\))|\s+or\s+|\s*\bopen to\b\s*", chunk, flags=re.I)
        for x in pieces:
            x = _ROLE_TRAIL.sub("", _ROLE_LEAD.sub("", x.strip(" .-:"))).strip(" .-:")
            k = x.lower()
            if x in held:
                graph.append(held[x])
                continue
            for tok, name in held.items():          # a graph name inside a longer phrase: put the text back
                x = x.replace(tok, name)
            k = x.lower()
            if k in names:
                graph.append(names[k])
            elif (x and len(x) <= 60 and not _NOT_ROLE.search(x) and " and " not in k and ROLE_WORD.search(x)
                  and not _BARE_ROLE.match(x)):
                free.append(x)
    seen, out = set(), []
    for x in graph + free:
        if x.lower() not in seen:
            seen.add(x.lower())
            out.append(x)
    return out[:MAX_RESUME_ROLES]


_SEP_IN_NAME = re.compile(r"\s/\s|;|,|\bor\b|\bopen to\b", re.I)


def _hold_graph_names(text: str, names: dict) -> tuple[str, dict]:
    """Replace each whole graph name that contains a separator with a placeholder. -> (text, placeholder -> name)."""
    held = {}
    multi = sorted((n for n in names if _SEP_IN_NAME.search(n)), key=len, reverse=True)
    low = text.lower()
    for n in multi:
        i = low.find(n)
        while i >= 0:
            j = i + len(n)
            left_ok = i == 0 or not (low[i - 1].isalnum() or low[i - 1] in "(")
            right_ok = j == len(low) or not (low[j].isalnum() or low[j] == ")")
            if left_ok and right_ok:
                tok = f"\x00{len(held)}\x00"
                held[tok] = names[n]
                text, low = text[:i] + tok + text[j:], low[:i] + tok + low[j:]
                i = low.find(n, i + len(tok))
            else:
                i = low.find(n, i + 1)
    return text, held


def home_country(st: dict) -> tuple[str | None, bool]:
    """The setup's country -> (ISO code, recognised). An unrecognised value is kept upper-cased, never dropped: the
    matcher then finds no jobs in it and shows only jobs open worldwide, instead of switching the location filter off
    (a Serbian user once got US-only remote jobs that way)."""
    raw = (st.get("country") or "").strip()
    if not raw:
        return None, True
    iso = normalize_country(raw)
    return (iso, True) if iso else (raw.upper(), False)


def split_roles(t: str) -> list[str]:
    """Role list from target text. The role picker joins roles with ';' (a role name may contain ' / ': "Product /
    Founding Engineer"), so text with ';' splits only there; free text from chat splits on ' / ' too."""
    t = t or ""
    parts = re.split(r"\s*;\s*", t) if ";" in t else ROLE_SPLIT.split(t)
    return [r for r in dict.fromkeys(x.strip() for x in parts) if r]


COMMON_ROLES = ("Software Engineer", "Backend Engineer", "Frontend Engineer", "Full Stack Engineer", "Mobile Engineer",
                "iOS Engineer", "Android Engineer", "Machine Learning Engineer", "AI Engineer", "LLM Engineer",
                "Applied Scientist", "Research Engineer", "Data Scientist", "Data Engineer", "Data Analyst",
                "Analytics Engineer", "MLOps Engineer", "DevOps Engineer", "Site Reliability Engineer",
                "Cloud Engineer", "Platform Engineer", "Security Engineer", "Embedded Software Engineer",
                "QA Engineer", "Solutions Engineer", "Forward Deployed Engineer", "Product Engineer")
DEFAULT_JOB_TYPES = ("full_time", "internship")    # contract / part-time / temporary / volunteer are opt-in
# experience range stages (a user can pick a span, e.g. new grad -> 0-2 years); "new_grad" exists only as a range
RANGE_LABEL = {"new_grad": "Student / new grad", "exp_0_2": "0-2 years", "exp_2_5": "2-5 years", "exp_5_10": "5-10 years",
               "exp_10_plus": "10+ years"}
COMPANY_GROUPS = ("early_startup", "scaleup", "big_tech", "ai_lab", "enterprise", "consulting", "public_nonprofit",
                  "small_business")
STAGE_LABEL = {"exp_0_2": "0-2 years' experience", "exp_2_5": "2-5 years' experience",
               "exp_5_10": "5-10 years' experience", "exp_10_plus": "10+ years' experience"}
LEVEL_LABEL = {0: "Intern", 1: "Entry level", 2: "Mid level", 3: "Senior", 4: "Lead / Staff", 5: "Manager",
               6: "Director+"}
LANG_NAME = {k: v.split("|")[0].title() for k, v in prefs.LANG_NAMES.items()}
COUNTRY_NAME_FIX = {"US": "the US", "GB": "the UK", "NL": "the Netherlands", "AE": "the UAE"}


@dataclass
class Session:
    id: str
    created: float = field(default_factory=time.time)
    setup: dict = field(default_factory=dict)       # modes, currency, period, country, city
    resume_name: str | None = None
    resume_text: str | None = None
    answers: dict = field(default_factory=lambda: {"target": None, "relocate": None, "reloc_countries": [], "reloc_cities": [],
                                                   "level_shift": 0, "stretch": False, "languages": [], "avoid": [], "keywords": [],
                                                   "avoid_keywords": [], "visa_needed": None,
                                                   "exp_range": None, "company_groups": [], "hide_staffing": False})
    chat: list = field(default_factory=list)
    asked: list = field(default_factory=list)
    pending: str | None = None
    row: dict | None = None
    debug: dict | None = None
    parsed: tuple | None = None                     # (hash of resume text, Claude-parsed Resume or None)
    done: bool = False
    # job feedback from the matches page (session only, nothing written to disk): uid -> card / reason / application
    saved: dict = field(default_factory=dict)
    dismissed: dict = field(default_factory=dict)
    applications: dict = field(default_factory=dict)
    events: list = field(default_factory=list)       # (ts, uid, action, detail): apply clicks and answers
    lock: threading.Lock = field(default_factory=threading.Lock)


class Onboarder:
    """Loads the C7 skill matcher and the C6 archetype model once."""

    def __init__(self):
        self.matcher = skills.get_matcher(dev=True)
        self.arch = user_mix.ArchModel()
        self.sessions: dict[str, Session] = {}

    def new(self) -> Session:
        s = Session(id=uuid.uuid4().hex[:16])
        self.sessions[s.id] = s
        return s

    # ------------------------------------------------------------------ profile
    def rebuild(self, s: Session):
        st, a = s.setup, s.answers
        country = normalize_country(st.get("country")) or None      # profile: recognised countries only
        hdr = [f"user_id: web:{s.id}", f"country: {country or ''}"]
        if a["target"]:
            hdr.append(f"target: {a['target']}")
        r = None
        if claude_llm.ready() and s.resume_text:           # one Claude call per resume text, cached on the session
            key = hash(s.resume_text)
            if s.parsed is None or s.parsed[0] != key:
                s.parsed = (key, claude_llm.parse_resume(s.resume_text, {}))
            if s.parsed[1] is not None:
                h = dict(s.parsed[1].header)
                h.update(user_id=f"web:{s.id}", country=country or "")
                if a["target"]:
                    h["target"] = a["target"]
                elif a.get("roles_cleared"):
                    h["target"] = ""
                elif h.get("target"):                       # the resume's own roles: short titles only
                    h["target"] = "; ".join(clean_roles(h["target"]))
                r = parse.Resume(h, s.parsed[1].sections, "")
        if r is None:                                       # no API / API failed: the rule parser
            r = parse.parse_resume("\n".join(hdr) + "\n" + (s.resume_text or ""))
            if a.get("roles_cleared"):
                r.header["target"] = ""
            elif r.header.get("target") and not a["target"]:
                r.header["target"] = "; ".join(clean_roles(r.header["target"]))
            if not r.header.get("target") and not a.get("roles_cleared"):
                own = [_clean_role(_title_of(e.header)) for e in r.sections["experience"][:3]]
                own = [t for t in dict.fromkeys(own) if t]
                if own:
                    r.header["target"] = " / ".join(own)
        # the stage and the years are one fact: a stage they picked (or the stage their stated years fall in) is
        # built into the profile, so the level, level band and years gate all follow it, not only the label
        stage = a.get("stage") or (contracts.stage_for_years(a["exp_years"]) if a.get("exp_years") is not None else None)
        if stage:
            r.header["stage"] = stage
        row, dbg = profile.build_profile(r, self.matcher, f"web:{s.id}")
        if a.get("exp_years") is not None:                  # corrections from the profile panel win over the resume
            row["exp_years"] = a["exp_years"]
        elif a.get("stage") and row.get("exp_years") is not None:   # a picked stage moves the years into its range
            lo, hi = contracts.STAGE_YEARS[row["stage"]]
            row["exp_years"] = min(max(row["exp_years"], lo), hi)
        if a.get("skills_removed"):
            gone = {n.lower() for n in a["skills_removed"]}
            keep = [(i, w) for i, w in zip(row["skill_ids"], row["skill_w"]) if self.matcher.name(i).lower() not in gone]
            row["skill_ids"], row["skill_w"] = [i for i, _ in keep], [w for _, w in keep]
        row["arch_ids"], row["arch_w"] = self.arch.mix(row["skill_ids"], row["skill_w"], row["target_text"],
                                                       anchor_text=dbg["anchor_text"])
        dbg["resume"] = r
        s.row, s.debug = row, dbg

    def matcher_user(self, s: Session) -> dict:
        """Profile row + stated preferences -> the dict the daily_match Matcher ranks for."""
        st, a = s.setup, s.answers
        row = dict(s.row)
        modes = [m for m in MODES if st.get("modes", {}).get(m, {}).get("on")] or list(MODES)
        office = [m for m in modes if m != "remote"]
        city = (st.get("city") or "").strip()
        tgt = row.get("target_text") or ""
        near = list(dict.fromkeys(([city] if city else []) + (a["reloc_cities"] if a["relocate"] == "cities" else [])))
        if office and near and a["relocate"] in (None, "no", "cities"):   # stay near these cities: fit + metro aliases
            tgt = f"{tgt}; {', '.join(near)}" if tgt else ", ".join(near)
        row["target_text"] = tgt or None
        if a["keywords"]:
            row["query_text"] = (row.get("query_text") or "") + " . " + ", ".join(a["keywords"])
        row["remote_only"] = modes == ["remote"]
        c, _ = home_country(st)
        row["country"] = c
        oks = [c] if c else []
        abroad = a["relocate"] in ("abroad", "abroad_only")
        if abroad:
            oks += [x for x in a["reloc_countries"] if x]
        row["countries_ok"] = list(dict.fromkeys(oks))
        row["open_to_relocate"] = True if abroad else False if a["relocate"] else None
        row["languages"] = _langs(row, a)
        row["never_companies"] = list(a["avoid"])
        row["level"] = int(max(0, min(6, (row.get("level") or 0) + a["level_shift"])))
        row["stretch"] = bool(a["stretch"])
        df = pl.DataFrame([{k: row.get(k) for k in contracts.SCHEMAS["user_profiles"]}],
                          schema=contracts.SCHEMAS["user_profiles"])
        u = P.normalize_users(df).to_dicts()[0]
        u["work_modes"] = modes
        # "no relocation": abroad applies to remote jobs only (remote picked, abroad chosen); onsite / hybrid stay home
        u["remote_abroad"] = bool(a.get("no_relocation")) and "remote" in modes and a["relocate"] in ("abroad", "abroad_only")
        if u["remote_abroad"]:
            u["open_to_relocate"] = False
            u["countries_ok"] = [c] if c else []
        u["cities"] = near if (office and near and a["relocate"] in (None, "no", "cities")) else []
        u["city_strict"] = bool(u["cities"]) and a["relocate"] in ("no", "cities")
        u["abroad_only"] = a["relocate"] == "abroad_only"      # drop onsite/hybrid jobs in the home country
        cur, per = st.get("currency", "USD"), st.get("period", "year")
        u["pay_floor_usd"] = {m: pay.to_annual_usd(st["modes"][m]["min"], cur, per)
                              for m in modes if st.get("modes", {}).get(m, {}).get("min")}
        u["avoid_keywords"] = list(a["avoid_keywords"])
        u["max_age_days"] = st.get("max_age_days", 14)           # default: posted in the last 2 weeks
        u["include_undated"] = bool(st.get("include_undated", False))
        u["hide_no_salary"] = bool(st.get("hide_no_salary", False))      # matches page: "pay listed" only
        u["job_types"] = st.get("job_types") or list(DEFAULT_JOB_TYPES)
        u["roles_strict"] = bool(st.get("roles_strict")) and bool(self.roles(s)[0])
        # every role shown as a chip counts as the user's (picked, said in chat, or guessed from the resume and left
        # in place): precise title fit, learned field fit, role fetch, title x2 (x5 for product / growth roles).
        # Round 11 blind eval for resume-guessed engineering roles: -0.03 [-0.13, +0.07], noise
        u["roles_explicit"] = bool(u.get("target_text"))
        if a.get("level_set"):
            u["level_lo"] = 0
        roles, src = self.roles(s)
        # 0-2 years: the step up only for roles the user picked (blind A/B 2026-12-09, eval/ab_1209: with roles read
        # from the resume, mid-level PM / AI-engineer jobs pushed out associate roles and internships, 1.25 vs 1.30;
        # with picked roles the step up brings in the roles asked for). Stretch keeps its one level up.
        if u["stage"] == "exp_0_2" and src != "you" and not u.get("stretch") and not a.get("level_set"):
            u["level_hi"] = min(u["level_hi"], 0)
        if a.get("exp_range"):          # the user's own range wins over the band and the 0-2 cap above
            u["exp_range"] = list(a["exp_range"])
            P.apply_exp_range(u)
        u["company_groups"] = list(a.get("company_groups") or [])
        u["hide_staffing"] = bool(a.get("hide_staffing"))
        u["role_aliases"] = ([t for ts in claude_llm.expand_roles(roles).values() for t in ts]
                             if roles and claude_llm.ready() else [])
        return u

    def roles(self, s: Session) -> tuple[list[str], str]:  # noqa: D401
        """(the roles matched for, where they came from: "you" when set in chat or the role picker, else "resume")."""
        t = s.answers["target"]
        if not t and s.answers.get("roles_cleared"):     # the user removed every role: none, not the resume's guess
            return [], "none"
        src = "you" if t else "resume"
        if not t and s.row is not None:
            t = s.row.get("target_text") or ""
        return split_roles(t), src

    def graph_view(self, s: Session, roles: list[str], dm=None) -> dict:
        """Role-graph view of this resume and these roles: what the resume reads as (nodes from the job titles held,
        most recent first, and the skills), how ready it is for the roles' scope (share of the scope's key skills it
        lists), the graph roles to suggest, and every graph role name (for the picker). {} without the graph."""
        # dm: the daily_match Matcher (holds the graph); self.matcher is the onboarding skill matcher
        rg = dm.role_graph() if dm is not None and hasattr(dm, "role_graph") and s.debug is not None             and s.row is not None else None
        if rg is None:
            return {}
        g = rg[0]
        titles = [_title_of(e.header) for e in s.debug["resume"].sections["experience"]]
        skills = [self.matcher.name(i) for i in (s.row.get("skill_ids") or [])[:60]]
        prof = g.resume_nodes(titles, skills)
        reads = [g.nodes[i]["name"] for i in prof if g.nodes[i].get("kind") == "role"][:3]
        out = {"reads_as": reads, "all_roles": sorted({n["name"] for n in g.nodes.values() if n.get("kind") == "role"})}
        _, info = dm.graph_scope({"target_text": "; ".join(roles)}) if roles else (None, None)
        if info:
            out["readiness"] = round(g.readiness_skills(skills, info["scope"]), 2)
            out["role_nodes"] = [g.nodes[i]["name"] for i in info["seeds"]]
            near = [i for i in info["scope"] if i not in info["seeds"] and g.nodes[i].get("kind") == "role"]
        else:
            near = []
        low = {r.lower() for r in roles}
        sug = [g.nodes[i]["name"] for i in list(prof)[:6] if g.nodes[i].get("kind") == "role"] +               [g.nodes[i]["name"] for i in near[:4]]
        out["suggestions"] = [x for x in dict.fromkeys(sug) if x.lower() not in low][:6]
        return out

    def role_suggestions(self, s: Session, have: list[str]) -> list[str]:
        """Titles from the resume's experience, then common roles sharing a word with them, minus roles already set."""
        if s.debug is None:
            return []
        low = {h.lower() for h in have}
        own = [_title_of(e.header) for e in s.debug["resume"].sections["experience"]]
        own = [_clean_role(t) for t in own]
        words = {w for t in own + have for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 2} - {"engineer", "senior"}
        near = [r for r in COMMON_ROLES if words & set(re.findall(r"[a-z]+", r.lower()))]
        return [r for r in dict.fromkeys(own + near) if r and r.lower() not in low][:8]

    def summary(self, s: Session) -> dict | None:
        if s.row is None:
            return None
        row, dbg = s.row, s.debug
        names = dict(dbg["top_skills"])
        skills_out = [{"name": self.matcher.name(sid), "w": round(float(w), 3)}
                      for sid, w in zip(row["skill_ids"][:18], row["skill_w"][:18])]
        r = dbg["resume"]
        exp = [{"org": e.org, "title": _title_of(e.header), "start": e.start, "end": e.end, "ongoing": e.ongoing}
               for e in r.sections["experience"]][:6]
        edu = [{"org": e.org, "title": _title_of(e.header), "end": e.end} for e in r.sections["education"]][:3]
        level = int(max(0, min(6, (row["level"] or 0) + s.answers["level_shift"])))
        _ = names
        rng = s.answers.get("exp_range")
        ng = rng == ["new_grad", "new_grad"]
        return {
            "stage": "new_grad" if ng else row["stage"],
            "stage_label": "Student / new grad" if ng else STAGE_LABEL.get(row["stage"], row["stage"]),
            "exp_range": rng, "exp_range_label": (RANGE_LABEL[rng[0]] if rng and rng[0] == rng[1] else
                                                  f"{RANGE_LABEL[rng[0]]} to {RANGE_LABEL[rng[1]]}" if rng else None),
            "level": level, "level_label": LEVEL_LABEL.get(level, str(level)), "stretch": s.answers["stretch"],
            "strict": row["stage"] in profile.STRICT_STAGES,
            "exp_years": row.get("exp_years"), "engineering": row["engineering"],
            "target": s.answers["target"], "anchor": dbg.get("anchor_text"),
            "skills": skills_out, "n_skills": len(row["skill_ids"]),
            "languages": [LANG_NAME.get(c, c) for c in _langs(row, s.answers)],
            "experience": exp, "education": edu,
            "avoid": s.answers["avoid"], "keywords": s.answers["keywords"], "avoid_keywords": s.answers["avoid_keywords"],
            "language_codes": _langs(row, s.answers),
            "base_level": int(row["level"] or 0), "level_set": bool(s.answers.get("level_set")),
            "relocate": s.answers["relocate"], "reloc_countries": s.answers["reloc_countries"],
            "sections": {k: len(v) for k, v in r.sections.items()},
        }

    # ------------------------------------------------------------------ corrections
    def correct(self, s: Session, fld: str, value) -> None:
        """One fact fixed in the profile panel. Raises ValueError on a value we can't use; rebuilds the profile."""
        a = s.answers
        items = [x.strip() for x in (value if isinstance(value, list) else str(value or "").split(","))
                 if isinstance(x, str) and x.strip()][:50]
        if fld == "target":
            t = str(value or "").strip()[:200]
            a["target"], a["roles_cleared"] = t or None, not t
        elif fld == "level":
            lv = int(value)
            if lv not in LEVEL_LABEL:
                raise ValueError("unknown level")
            a["level_shift"], a["level_set"] = lv - int(s.row["level"] or 0), True
            a["exp_range"] = None           # a level they pick replaces any experience range
        elif fld == "exp_years":
            y = float(value)
            if not 0 <= y <= 60:
                raise ValueError("years must be between 0 and 60")
            a["exp_years"] = y
        elif fld == "stage":
            if value == "new_grad":     # students and new grads: the 0-2 years stage, shown only new-grad-level jobs
                a["stage"], a["exp_range"] = "exp_0_2", ["new_grad", "new_grad"]
            else:
                value = contracts.canon_stage(value)    # old clients may still send year_1 / year_3_4
                if value not in STAGE_LABEL:
                    raise ValueError("unknown stage")
                a["stage"], a["exp_range"] = value, None
        elif fld == "languages":
            by_name = {v.lower(): k for k, v in LANG_NAME.items()}
            codes = [by_name.get(x.lower()) or (x.lower() if x.lower() in LANG_NAME else None) for x in items]
            if not items or None in codes:
                raise ValueError("unknown language: " + ", ".join(x for x, c in zip(items, codes) if c is None))
            a["languages_set"] = sorted(set(codes))
        elif fld == "skills_removed":
            a["skills_removed"] = list(dict.fromkeys(items))
        elif fld == "avoid":
            a["avoid"] = list(dict.fromkeys(items))
        elif fld == "reloc_countries":
            cs = [normalize_country(x) for x in items]
            if None in cs:
                raise ValueError("unknown country: " + ", ".join(x for x, c in zip(items, cs) if c is None))
            a["reloc_countries"] = list(dict.fromkeys(cs))
            if cs and a["relocate"] not in ("abroad", "abroad_only"):
                a["relocate"] = "abroad"
        else:
            raise ValueError("unknown field")
        self.rebuild(s)

    # ------------------------------------------------------------------ filters
    def apply_filters(self, s: Session, b: dict) -> None:
        """Set any of the search filters (the filter panel's fields; keys left out keep their value) and rebuild.
        Raises ValueError, before changing anything, on a value that can't be used. Used by POST /filters and by
        the chat's edit tools."""
        if "period" in b and b["period"] not in ("year", "month", "hour"):
            raise ValueError("period must be year, month or hour")
        if "relocate" in b and b["relocate"] not in ("no", "within_country", "abroad", "abroad_only"):
            raise ValueError("relocate must be no, within_country, abroad or abroad_only")
        if "job_types" in b and (not b["job_types"] or any(x not in JOB_TYPES for x in b["job_types"])):
            raise ValueError(f"job_types must be a non-empty subset of {', '.join(JOB_TYPES)}")
        if "max_age_days" in b and not 0 <= b["max_age_days"] <= 365:
            raise ValueError("max_age_days must be between 0 and 365")
        if b.get("exp_range") and (len(b["exp_range"]) != 2 or any(x not in RANGE_LABEL for x in b["exp_range"])):
            raise ValueError(f"exp_range must be [from, to] with values from {', '.join(RANGE_LABEL)}")
        if "company_groups" in b and any(x not in COMPANY_GROUPS for x in b["company_groups"]):
            raise ValueError(f"company_groups must be a subset of {', '.join(COMPANY_GROUPS)}")
        modes = None
        if "modes" in b:
            modes = {m: {"on": False, "min": None, "max": None, **(b["modes"].get(m) or {})} for m in MODES}
            if not any(v["on"] for v in modes.values()):
                raise ValueError("Pick at least one way of working.")
            for m, v in modes.items():
                if v["on"] and v["min"] and v["max"] and v["min"] > v["max"]:
                    raise ValueError(f"{m.title()}: the minimum is above the maximum.")
        clean = lambda xs: list(dict.fromkeys(x.strip() for x in xs if x and x.strip()))   # noqa: E731
        st, a = s.setup, s.answers
        if modes is not None:
            st["modes"] = modes
        if "currency" in b:
            st["currency"] = b["currency"].upper()
        for k in ("period", "max_age_days", "include_undated", "hide_no_salary"):
            if k in b:
                st[k] = b[k]
        if "country" in b:
            st["country"] = normalize_country(b["country"]) or b["country"].strip().upper() or None
        if "city" in b:
            st["city"] = b["city"].strip() or None
        if "job_types" in b:
            st["job_types"] = clean(b["job_types"])
        if "roles_strict" in b:
            st["roles_strict"] = b["roles_strict"]
        if "roles" in b:
            a["target"] = "; ".join(clean(r[:80] for r in b["roles"])[:10]) or None
            a["roles_cleared"] = not a["target"]
        if "stretch" in b:
            a["stretch"] = b["stretch"]
        if "relocate" in b:
            a["relocate"] = b["relocate"]
        if "no_relocation" in b:
            a["no_relocation"] = b["no_relocation"]
        for k in ("reloc_countries", "languages"):
            if k in b:
                a[k] = [x.upper() if k == "reloc_countries" else x.lower() for x in clean(b[k])]
        for k in ("avoid", "avoid_keywords", "keywords"):
            if k in b:
                a[k] = clean(b[k])
        if "level" in b and s.row is not None:
            base = int(s.row["level"] or 0)
            a["level_shift"] = max(0, min(6, b["level"])) - base
            a["level_set"] = True
            a["exp_range"] = None
        if "exp_range" in b:            # [] or null clears it (back to the profile's own level band)
            a["exp_range"] = sorted(b["exp_range"], key=P.RANGE_STAGES.index) if b["exp_range"] else None
        if "company_groups" in b:
            a["company_groups"] = clean(b["company_groups"])
        if "hide_staffing" in b:
            a["hide_staffing"] = bool(b["hide_staffing"])
        if s.row is not None:
            self.rebuild(s)

    # ------------------------------------------------------------------ chat edit tools
    def state_text(self, s: Session) -> str:
        """The profile and search settings, as the chat's edit tools see them."""
        st, a = s.setup, s.answers
        sm = self.summary(s) or {}
        roles, src = self.roles(s)
        per = st.get("period", "year")
        modes = "; ".join(f"{m}: " + ("on" if v.get("on") else "off")
                          + (f", pay {v.get('min') or 'any'}-{v.get('max') or 'any'} {st.get('currency', '')}/{per}"
                             if v.get("on") else "")
                          for m, v in (st.get("modes") or {}).items())
        win = st.get("max_age_days", 14)
        lines = [
            f"roles ({'set by the user' if src == 'you' else 'read from the resume'}): {'; '.join(roles) or 'none'}"
            + (" (title must match)" if st.get("roles_strict") else ""),
            f"level: {sm.get('level_label')}" + (" + stretch roles one level up" if a.get("stretch") else ""),
            f"experience: {sm.get('exp_years')} years ({sm.get('stage_label')})"
            + (f"; jobs shown for: {sm['exp_range_label']}" if sm.get("exp_range_label") else ""),
            f"company types: {', '.join(a.get('company_groups') or []).replace('_', ' ') or 'any'}"
            + ("; recruiter posts hidden" if a.get("hide_staffing") else ""),
            f"ways of working: {modes}",
            f"based in: {st.get('country') or 'unknown'}" + (f", {st['city']}" if st.get("city") else ""),
            f"relocation: {a.get('relocate') or 'not asked yet'}; other countries: {', '.join(a['reloc_countries']) or 'none'}"
            + ("; abroad for remote jobs only" if a.get("no_relocation") else ""),
            f"posting window: {'any age' if not win else f'last {win} days'}"
            + ("; undated jobs included" if st.get("include_undated") else ""),
            f"job types: {', '.join(st.get('job_types') or DEFAULT_JOB_TYPES)}",
            f"more of: {', '.join(a['keywords']) or 'none'}; less of: {', '.join(a['avoid_keywords']) or 'none'}; "
            f"hidden companies: {', '.join(a['avoid']) or 'none'}",
            f"languages: {', '.join(sm.get('languages') or [])}; visa needed: {a.get('visa_needed')}",
        ]
        return "\n".join(lines)

    def apply_edits(self, s: Session, calls: list[dict]) -> tuple[list[str], list[str]]:
        """Claude's edit tool calls -> one filters change (+ direct profile fixes). -> (what changed, problems)."""
        st, a = s.setup, s.answers
        b, said, bad, notes = {}, [], [], []
        lists = lambda v: [x.strip() for x in (v or []) if isinstance(x, str) and x.strip()]   # noqa: E731
        low = lambda xs: {x.lower() for x in xs}                                            # noqa: E731
        for c in calls:
            n, x = c.get("name"), c.get("input") or {}
            if n == "set_roles":
                cur = b.get("roles", self.roles(s)[0])
                rs, mode = lists(x.get("roles")), x.get("mode") or "replace"
                new = rs if mode == "replace" else (cur + [r for r in rs if r.lower() not in low(cur)] if mode == "add"
                                                    else [r for r in cur if r.lower() not in low(rs)])
                b["roles"] = new
                said.append("roles: " + ("; ".join(new) if new else "none (back to your resume)"))
                if x.get("title_must_match") is not None:
                    b["roles_strict"] = bool(x["title_must_match"])
                    said.append("titles must match a role" if b["roles_strict"] else "titles need not match a role")
            elif n == "set_level":
                inv = {v: k for k, v in LEVEL_LABEL.items()}
                if x.get("level") in inv:
                    b["level"] = inv[x["level"]]
                    said.append(f"level: {x['level'].lower()}")
                if x.get("include_stretch") is not None:
                    b["stretch"] = bool(x["include_stretch"])
                    said.append("stretch roles one level up: " + ("on" if b["stretch"] else "off"))
            elif n == "set_experience_range":
                if x.get("clear"):
                    b["exp_range"] = []
                    said.append("experience: back to your profile's level")
                elif x.get("from_stage") in RANGE_LABEL or x.get("to_stage") in RANGE_LABEL:
                    lo = x.get("from_stage") if x.get("from_stage") in RANGE_LABEL else x.get("to_stage")
                    hi = x.get("to_stage") if x.get("to_stage") in RANGE_LABEL else lo
                    b["exp_range"] = sorted([lo, hi], key=P.RANGE_STAGES.index)
                    lo, hi = b["exp_range"]
                    said.append("experience: " + (RANGE_LABEL[lo] if lo == hi else f"{RANGE_LABEL[lo]} to {RANGE_LABEL[hi]}"))
            elif n == "set_company_types":
                if x.get("groups") is not None:
                    b["company_groups"] = [g for g in x["groups"] if g in COMPANY_GROUPS]
                    said.append("company types: " + (", ".join(b["company_groups"]).replace("_", " ") or "any"))
                if x.get("hide_recruiters") is not None:
                    b["hide_staffing"] = bool(x["hide_recruiters"])
                    said.append("recruiter posts: " + ("hidden" if b["hide_staffing"] else "shown"))
            elif n == "set_experience":
                try:
                    self.correct(s, "exp_years", x.get("years"))
                    said.append(f"experience: {x.get('years')} years")
                except (ValueError, TypeError) as e:
                    bad.append(f"experience ({e})")
            elif n == "set_work_mode":
                m = x.get("mode")
                if m not in MODES:
                    continue
                ms = b.setdefault("modes", {k: dict(v) for k, v in (st.get("modes") or {}).items()})
                v = ms.setdefault(m, {"on": False, "min": None, "max": None})
                if x.get("on") is not None:
                    v["on"] = bool(x["on"])
                cur, per = st.get("currency") or "USD", st.get("period", "year")
                said_cur = (x.get("pay_currency") or "").strip().upper()[:3] or cur
                for k in ("min", "max"):
                    if x.get(k + "_pay") is not None:
                        amt = float(x[k + "_pay"])
                        if amt and said_cur != cur:          # "$80k" with pay shown in INR: convert to the display currency
                            usd = pay.to_annual_usd(amt, said_cur, per)
                            amt = pay.from_annual_usd(usd, cur, per) if usd else 0
                            if not usd:
                                bad.append(f"currency {said_cur} not recognised")
                        v[k] = int(round(amt)) or None
                        usd_y = pay.to_annual_usd(amt, cur, per) if amt else None
                        if usd_y and usd_y < 5000 and not x.get("pay_currency") and cur != "USD":
                            notes.append(f"{int(amt):,} {cur} a {per} is about ${usd_y:,.0f}; if you meant US dollars, "
                                       f"say \"${int(amt) // 1000}k\" and I'll convert it")
                money = lambda a: f"{a:,} {cur}" if a else "any"                         # noqa: E731
                said.append(f"{m}: " + ("on" if v["on"] else "off")
                            + (f", pay {money(v['min'])} to {money(v['max'])} per {per}"
                               if v["on"] and (v["min"] or v["max"]) else ""))
            elif n == "set_pay_display":
                if x.get("currency"):
                    b["currency"] = x["currency"].strip().upper()[:3]
                    said.append(f"currency: {b['currency']}")
                if x.get("period"):
                    b["period"] = x["period"]
                    said.append(f"pay shown per {x['period']}")
            elif n == "set_location":
                if x.get("country"):
                    c2 = normalize_country(x["country"])
                    if c2:
                        b["country"] = c2
                        said.append(f"based in: {_country_name(c2) or c2}")
                    else:
                        bad.append(f"country {x['country']!r} not recognised")
                if x.get("city"):
                    b["city"] = x["city"]
                    said.append(f"city: {x['city']}")
                if x.get("relocate"):
                    b["relocate"] = x["relocate"]
                    said.append("relocation: " + x["relocate"].replace("_", " "))
                add, rm = lists(x.get("add_countries")), lists(x.get("remove_countries"))
                if add or rm:
                    cs = [normalize_country(y) for y in add]
                    bad += [f"country {y!r} not recognised" for y, c2 in zip(add, cs) if not c2]
                    gone = {normalize_country(y) for y in rm}
                    cur = b.get("reloc_countries", list(a["reloc_countries"]))
                    b["reloc_countries"] = [y for y in dict.fromkeys(cur + [c2 for c2 in cs if c2]) if y not in gone]
                    if b["reloc_countries"] and a["relocate"] not in ("abroad", "abroad_only") and "relocate" not in b:
                        b["relocate"] = "abroad"
                    said.append("other countries: " + (", ".join(b["reloc_countries"]) or "none"))
                if x.get("remote_jobs_abroad_only") is not None:
                    b["no_relocation"] = bool(x["remote_jobs_abroad_only"])
                    said.append("abroad for remote jobs only" if b["no_relocation"] else "abroad for any job")
            elif n == "set_posting_window":
                d = max(0, min(365, int(x.get("days") or 0)))
                b["max_age_days"] = d
                said.append("posted within: " + (f"{d} days" if d else "any time"))
                if x.get("include_undated") is not None:
                    b["include_undated"] = bool(x["include_undated"])
                    said.append("undated jobs: " + ("shown" if b["include_undated"] else "hidden"))
            elif n == "set_job_types":
                ts = [y for y in lists(x.get("types")) if y in JOB_TYPES]
                if ts:
                    b["job_types"] = ts
                    said.append("job types: " + ", ".join(y.replace("_", " ") for y in ts))
            elif n == "set_preferences":
                for key, k_add, k_rm, label in (("keywords", "more_of_add", "more_of_remove", "more of"),
                                                ("avoid_keywords", "less_of_add", "less_of_remove", "less of"),
                                                ("avoid", "hide_companies_add", "hide_companies_remove", "hidden")):
                    add, rm = lists(x.get(k_add)), lists(x.get(k_rm))
                    if add or rm:
                        cur = b.get(key, list(a[key]))
                        b[key] = [y for y in dict.fromkeys(cur + add) if y.lower() not in low(rm)]
                        said.append(f"{label}: " + (", ".join(b[key]) or "none"))
                if x.get("visa_needed") is not None:
                    a["visa_needed"] = bool(x["visa_needed"])
                    said.append("visa sponsorship " + ("needed" if a["visa_needed"] else "not needed"))
            elif n == "set_languages":
                by_name = {v.lower(): k for k, v in LANG_NAME.items()}
                codes = [y.lower() if y.lower() in LANG_NAME else by_name.get(y.lower()) for y in lists(x.get("languages"))]
                codes = [y for y in codes if y]
                if codes:
                    cur = _langs(s.row, a) if s.row is not None else []
                    a["languages_set"] = sorted(set(codes) | (set() if x.get("mode") == "replace" else set(cur)))
                    said.append("languages: " + ", ".join(LANG_NAME.get(y, y) for y in a["languages_set"]))
        if b:
            try:
                self.apply_filters(s, b)
            except ValueError as e:
                bad.append(str(e))
                said = []
        elif said and s.row is not None:
            self.rebuild(s)
        return said + [f"note: {n}" for n in notes if said], bad

    def _edit_turn(self, s: Session, text: str, slot: str | None) -> list[dict] | None:
        """A typed message through Claude's edit tools. -> the reply messages, or None to fall back to the slot
        parser (no Claude, or no change asked for while a question is pending)."""
        if not text or not claude_llm.ready() or s.row is None:
            return None
        q = next((m["text"] for m in reversed(s.chat) if m.get("slot") == slot), None) if slot else None
        d = claude_llm.edit_turn(self.state_text(s), q, text, list(JOB_TYPES))
        if d is None:
            return None
        if not d["calls"]:
            # a question ("what roles am I matched for?") gets Claude's answer, and a pending question stays open;
            # anything else ("no", "that's all") goes to the slot parser as an answer
            if not d["text"] or (slot is not None and not text.rstrip().endswith("?")):
                return None
            m = {"role": "assistant", "text": d["text"]}
            if slot is None:
                m["chips"] = [{"label": "Find my matches", "action": "match"}]
            s.chat.append(m)
            return [m]
        said, bad = self.apply_edits(s, d["calls"])
        # questions this edit already settled are not asked again
        covers = {"set_roles": "target", "set_level": "level", "set_languages": "languages"}
        for c in d["calls"]:
            sl = covers.get(c.get("name"))
            if c.get("name") == "set_location" and ((c.get("input") or {}).get("relocate")
                                                    or (c.get("input") or {}).get("add_countries")):
                sl = "relocate"
            if c.get("name") == "set_preferences" and (c.get("input") or {}).get("hide_companies_add"):
                sl = "avoid"
            if sl and sl not in s.asked:
                s.asked.append(sl)
        parts = (["Done. " + "; ".join(said) + "."] if said else []) + \
                (["I couldn't apply: " + "; ".join(bad) + "."] if bad else [])
        m = {"role": "assistant", "text": " ".join(parts) or "I didn't find anything to change.", "edited": bool(said)}
        out = [m]
        s.chat.append(m)
        if slot is None or not said:
            m["chips"] = [{"label": "Find my matches", "action": "match"}]
            return out
        return out + self._ask_next(s)          # the pending question counts as answered

    # ------------------------------------------------------------------ chat
    def start_chat(self, s: Session) -> list[dict]:
        sm = self.summary(s)
        n_sk = sm["n_skills"]
        first = (f"I've read your resume. I count **{n_sk} skills** and "
                 f"**{_yrs(sm['exp_years'])}** of work experience, so I'd place you at **{sm['level_label'].lower()}**. "
                 f"A few quick questions so your matches fit.")
        if n_sk < 5:
            first = ("I could only pick out a few skills from that file, so your answers here matter more than usual. "
                     "(A text-based PDF or DOCX usually reads better than a scanned one.)")
        home, known = home_country(s.setup)
        if not known:
            first += (f" One thing first: I don't recognise **{home}** as a country, so until you pick your country in "
                      "setup I'll only show jobs that are open worldwide.")
        s.chat = [{"role": "assistant", "text": first}]
        s.asked, s.pending, s.done = [], None, False
        return self._ask_next(s)

    def _ask_next(self, s: Session) -> list[dict]:
        for slot in ("target", "relocate", "level", "languages", "avoid", "extra"):
            if slot in s.asked or not self._needed(s, slot):
                continue
            s.asked.append(slot)
            s.pending = slot
            msg = self._question(s, slot)
            s.chat.append(msg)
            return [msg]
        s.pending, s.done = None, True
        msg = {"role": "assistant", "text": "That's everything I need. Check the profile on the right, then find "
               "your matches. You can change any answer later.", "chips": [{"label": "Find my matches",
                                                                              "action": "match"}]}
        s.chat.append(msg)
        return [msg]

    def _needed(self, s: Session, slot: str) -> bool:
        on = [m for m in MODES if s.setup.get("modes", {}).get(m, {}).get("on")]
        if slot == "relocate":
            return any(m != "remote" for m in on) or not on
        return True

    def _question(self, s: Session, slot: str) -> dict:
        sm = self.summary(s)
        st = s.setup
        city = (st.get("city") or "").strip()
        cn = _country_name(st.get("country"))
        if slot == "target":
            sugg = _role_suggestions(s)
            latest = sm["experience"][0]["title"] if sm.get("experience") else None
            lead = f"Your most recent role is **{latest}**. " if latest else ""
            return {"role": "assistant", "slot": slot, "text": lead + "What kind of role do you want next? "
                    "Name one or more titles, or tap a suggestion.",
                    "chips": [{"label": x, "value": x} for x in sugg]}
        if slot == "relocate":
            where = city or cn or "where you are"
            return {"role": "assistant", "slot": slot,
                    "text": f"For onsite and hybrid roles: should I stay close to **{where}**, or would you move? "
                            "Abroad means roles that sponsor a visa, unless you tell me countries you can already work in.",
                    "chips": [{"label": f"Stay near {where}", "value": "no"},
                              {"label": f"Only in {cn}" if cn else "Only in my country", "value": "within_country"},
                              {"label": f"{cn} and abroad" if cn else "My country and abroad", "value": "abroad"},
                              {"label": "Abroad only", "value": "abroad_only"}]}
        if slot == "level":
            yrs = _yrs(sm["exp_years"])
            if not sm["strict"]:
                return {"role": "assistant", "slot": slot,
                        "text": f"With {yrs} of experience I'll focus on **{sm['level_label'].lower()}** roles, plus one "
                                "step either side, and skip jobs asking for well over your years. Does that sound right?",
                        "chips": [{"label": "Sounds right", "value": "0"}, {"label": "Go more junior", "value": "-1"},
                                  {"label": "Go more senior", "value": "1"}]}
            return {"role": "assistant", "slot": slot,
                    "text": f"With {yrs} of experience I'll show **{sm['level_label'].lower()}** roles (and the level "
                            "below), and skip jobs that ask for more years than you have. Want me to also include "
                            "**stretch roles**, one level up?",
                    "chips": [{"label": "Just my level", "value": "0"},
                              {"label": "Include stretch roles", "value": "stretch"},
                              {"label": "Go more junior", "value": "-1"}, {"label": "Go more senior", "value": "1"}]}
        if slot == "languages":
            ls = ", ".join(sm["languages"]) or "English"
            return {"role": "assistant", "slot": slot,
                    "text": f"I'll only show jobs in languages you can work in. From your resume that's **{ls}**. "
                            "Any others you speak at a professional level?",
                    "chips": [{"label": "That's all", "value": "none"}]}
        if slot == "avoid":
            return {"role": "assistant", "slot": slot,
                    "text": "Any companies you'd rather not see, such as your current employer or places you've "
                            "already applied to?",
                    "chips": [{"label": "No one", "value": "none"}]}
        return {"role": "assistant", "slot": "extra",
                "text": "Last one: anything else I should know? For example industries you love or want to avoid, "
                        "technologies you want more of, or whether you need visa sponsorship.",
                "chips": [{"label": "Nothing else, find my matches", "value": "none"}]}

    def answer(self, s: Session, text: str, value: str | None = None) -> list[dict]:
        """One user turn: parse it for the pending slot, update answers, reply with an ack + the next question."""
        text = (text or "").strip()
        s.chat.append({"role": "user", "text": text or value or ""})
        slot = s.pending
        if not value and text:                  # typed: Claude's edit tools first ("switch my roles to AI safety")
            out = self._edit_turn(s, text, slot)
            if out is not None:
                return out
        if slot is None:
            return self._free(s, text)
        ack = self._apply(s, slot, text, value)
        self.rebuild(s)
        out = []
        if ack:
            m = {"role": "assistant", "text": ack}
            s.chat.append(m)
            out.append(m)
        return out + self._ask_next(s)

    def _free(self, s: Session, text: str) -> list[dict]:
        """Text after the last question: treat it like 'anything else'."""
        ack = self._apply(s, "extra", text, None)
        self.rebuild(s)
        m = {"role": "assistant", "text": (ack or "Noted.") + " Ready when you are.",
             "chips": [{"label": "Find my matches", "action": "match"}]}
        s.chat.append(m)
        return [m]

    def _apply(self, s: Session, slot: str, text: str, value: str | None) -> str:
        a = s.answers
        q = next((m["text"] for m in reversed(s.chat) if m.get("slot") == slot), "")
        none = value == "none" or re.fullmatch(r"(?i)\s*(no|none|nope|nothing|n/?a|no one|nobody|that'?s all|skip)"
                                               r"([,.! ]+(that'?s all|thanks?|thank you|nothing( else)?|all good))*"
                                               r"[.! ]*", text or "") is not None
        if slot == "target":
            t = value or text
            if not t or none:
                return "No problem. I'll go by your resume."
            roles = None
            if not value and len(t.split()) > 2 and llm.ready():
                d = llm.extract(q, t)
                roles = d.get("target_roles") or None
                self._merge_extra(s, d, skip=("target_roles",))
            a["target"] = "; ".join(roles) if roles else t
            return f"Got it. I'll look for **{a['target']}**."
        if slot == "relocate":
            v = value
            home = normalize_country(s.setup.get("country"))
            if not v:
                low = text.lower()
                cities = _home_cities(text, home)
                cs = [c for c in prefs._countries(text) if c != home]
                no_abroad = re.search(r"(?i)\b(not|no|never|don'?t|won'?t|wouldn'?t|can'?t)\b[^.;]{0,25}"
                                      r"\b(abroad|overseas|international|other countr|outside)", low)
                if llm.ready():
                    d = llm.extract(q, text, f"They live in {s.setup.get('city') or ''}, "
                                             f"{_country_name(home) or home or ''}.")
                    v = d.get("relocate")
                    cs = [c for c in (normalize_country(x) for x in d.get("countries") or []) if c and c != home] or cs
                    own = (s.setup.get("city") or "").lower()
                    cities = list(dict.fromkeys(cities + [c.strip().title() for c in d.get("cities") or []
                                                          if isinstance(c, str) and c.strip() and c.strip().lower() != own
                                                          and normalize_country(c) is None]))
                both = re.search(r"(?i)\bboth\b|\beither\b|as well|\band abroad|abroad (too|also|as well)|"
                                 r"(home|here|india|my country)\b[^.;]{0,20}\b(and|or|plus)\b[^.;]{0,20}\b(abroad|overseas)", low)
                only_abroad = re.search(r"(?i)\b(only|just)\b[^.;]{0,12}\b(abroad|overseas|outside)|"
                                        r"(abroad|overseas)[^.;]{0,6}\bonly\b|\bnot in (my country|here|"
                                        + re.escape((_country_name(home) or "xx").lower()) + r")\b", low)
                if only_abroad and not no_abroad and not both:
                    v = "abroad_only"
                elif both and not no_abroad and v != "abroad_only":
                    v = "abroad"
                if v not in ("no", "within_country", "abroad", "abroad_only"):
                    if prefs._RELOC_NO.search(text) or re.match(r"(?i)\s*(no|nope|stay)\b", low):
                        v = "no"
                    elif cs and not no_abroad:
                        v = "abroad"
                    elif re.search(r"(?i)abroad|international|overseas|other countr", low) and not no_abroad:
                        v = "abroad"
                    elif cities or re.search(r"(?i)within|in (my|the) country|nationally|anywhere", low):
                        v = "within_country"
                if no_abroad and v in (None, "abroad", "abroad_only"):
                    v = "within_country"
                if cities and v in ("no", "within_country"):
                    v = "cities"
                    a["reloc_cities"] = cities
                if v in ("abroad", "abroad_only"):
                    a["reloc_countries"] = list(dict.fromkeys(cs))
                    if _EU_RE.search(text):
                        a["reloc_countries"] = list(dict.fromkeys(a["reloc_countries"] + prefs.EU_EEA))
            if v not in ("no", "within_country", "abroad", "abroad_only", "cities"):
                return "I didn't quite catch that, so I'll keep to your country for now. You can tap an option above."
            a["relocate"] = v
            if v == "no":
                return f"Okay, I'll favour jobs around **{s.setup.get('city') or 'your city'}** and remote ones."
            if v == "cities":
                where = [s.setup.get("city")] if s.setup.get("city") else []
                return "Okay, onsite and hybrid roles in **" + ", ".join(dict.fromkeys(where + a["reloc_cities"])) + \
                       "**, plus remote ones."
            if v == "within_country":
                return f"Okay, anywhere in **{_country_name(home) or 'your country'}**."
            extra = (" Focusing on " + ", ".join(a["reloc_countries"][:6]) + ("…" if len(a["reloc_countries"]) > 6
                                                                               else "") + ".") if a["reloc_countries"] else ""
            hn = _country_name(home) or "your country"
            if v == "abroad_only":
                return f"Okay, only onsite and hybrid roles **outside {hn}** (ones that sponsor visas), plus remote." + extra
            return f"Okay, roles in **{hn}** and **abroad** (abroad: ones that sponsor visas)." + extra
        if slot == "level":
            v = value
            if v is None and llm.ready():           # model first; the rules below are the fallback
                d = llm.extract(q, text)
                if d.get("stretch") is True:
                    v = "stretch"
                elif d.get("level_shift") in (-1, 0, 1):
                    v = str(d["level_shift"])
            if v is None:
                low = text.lower()
                if re.search(r"stretch|reach|one (level|step) up|a bit (above|higher)|include (more )?senior|"
                             r"slightly (above|senior)|also (show )?(the )?(next|higher)", low):
                    v = "stretch"
                elif re.search(r"junior|lower|entry|less senior|too senior", low):
                    v = "-1"
                elif re.search(r"senior|higher|more senior|lead|staff|too junior", low):
                    v = "1"
                elif re.search(r"(?i)\b(yes|yep|right|correct|sounds|good|fine|ok)\b", low):
                    v = "0"
                else:
                    v = "0"
            if v == "stretch":
                a["stretch"] = True
                up = LEVEL_LABEL[int(max(0, min(6, s.row["level"] + a["level_shift"] + 1)))]
                return (f"Okay, I'll add stretch roles: **{up.lower()}** jobs, and ones asking up to about two years "
                        "more than you have. You can switch this off on the matches page.")
            a["level_shift"] = max(-2, min(2, int(v))) if re.fullmatch(r"-?\d", str(v)) else 0
            a["level_set"] = True           # a level they chose is the floor (no roles a level below)
            lvl = LEVEL_LABEL[int(max(0, min(6, s.row["level"] + a["level_shift"])))]
            return ("Great, just your level then." if a["level_shift"] == 0
                    else f"Okay, I'll aim at **{lvl.lower()}** roles.")
        if slot == "languages":
            if none:
                return ""
            codes = [c for c in llm.extract(q, text).get("languages") or [] if c in LANG_NAME] if llm.ready() else []
            if not codes:
                codes = [c for c, ok in prefs._lang_items(text) if ok]
            a["languages"] = sorted(set(a["languages"]) | set(codes))
            return ("Added " + ", ".join(LANG_NAME.get(c, c) for c in codes) + ".") if codes else \
                "I couldn't spot a language there, so I'm keeping the list as it is."
        if slot == "avoid":
            if none:
                return ""
            if llm.ready():                       # companies vs kinds of work: the model tells them apart
                d = llm.extract(q, text)
                if d.get("avoid_companies") or d.get("avoid_keywords"):
                    return self._merge_extra(s, d)
            names = [x.strip(" .") for x in re.split(r",|;|\band\b|\n", text) if x.strip(" .")]
            a["avoid"] = list(dict.fromkeys(a["avoid"] + names))[:50]
            return "Okay, I'll hide " + ", ".join(f"**{n}**" for n in names[:6]) + "."
        # extra
        if none:
            return ""
        d = llm.extract(q, text) if llm.ready() else _extra_rules(text)
        return self._merge_extra(s, d) or "Noted, thanks."

    def _merge_extra(self, s: Session, d: dict, skip=()) -> str:
        a, said = s.answers, []
        if d.get("target_roles") and "target_roles" not in skip:
            add = [r for r in d["target_roles"] if isinstance(r, str)]
            a["target"] = " / ".join(dict.fromkeys(([a["target"]] if a["target"] else []) + add))
            said.append("roles: " + ", ".join(add))
        if d.get("keywords"):
            kw = [k for k in d["keywords"] if isinstance(k, str)]
            a["keywords"] = list(dict.fromkeys(a["keywords"] + kw))
            said.append("more of: " + ", ".join(kw))
        if d.get("avoid_companies"):
            av = [k for k in d["avoid_companies"] if isinstance(k, str)]
            a["avoid"] = list(dict.fromkeys(a["avoid"] + av))
            said.append("hiding: " + ", ".join(av))
        if d.get("avoid_keywords"):
            ak = [k for k in d["avoid_keywords"] if isinstance(k, str)]
            a["avoid_keywords"] = list(dict.fromkeys(a["avoid_keywords"] + ak))
            said.append("less of: " + ", ".join(ak))
        if d.get("visa_needed") is True:
            a["visa_needed"] = True
            if a["relocate"] not in ("abroad", "abroad_only"):
                said.append("visa sponsorship needed (I'll keep to places you can already work in)")
        if d.get("languages"):
            ls = [c for c in d["languages"] if c in LANG_NAME]
            a["languages"] = sorted(set(a["languages"]) | set(ls))
            if ls:
                said.append("languages: " + ", ".join(LANG_NAME[c] for c in ls))
        return ("Got it. " + "; ".join(said) + ".") if said else ""


def _langs(row: dict, a: dict) -> list[str]:
    """Language codes: a list fixed in the profile panel, else the resume's plus any added in chat."""
    if a.get("languages_set"):
        return list(a["languages_set"])
    return sorted(set(row.get("languages") or ["en"]) | set(a["languages"]))


_EU_RE = re.compile(r"(?i)\b(eu|europe|european union|eea)\b")


def _extra_rules(text: str) -> dict:
    """Rule fallback for 'anything else' when the model is not loaded: visa + 'no X' / 'avoid X' + 'more X'."""
    d = {}
    if re.search(r"(?i)\b(need|require)s?\b[^.]{0,20}\bvisa|sponsorship", text):
        d["visa_needed"] = not re.search(r"(?i)\b(no|don'?t|do not)\b[^.]{0,15}(need|require)", text)
    av = re.findall(r"(?i)\b(?:no|avoid|not|hate|without)\s+([a-z][\w+#.\- ]{1,25}?)(?=[,.;!]|\s+please\b|\band\b|$)", text)
    if av:
        d["avoid_keywords"] = [x.strip() for x in av]
    kw = re.findall(r"(?i)\b(?:love|like|into|interested in|more|prefer|focus on)\s+([a-z][\w+#.\- ]{1,25}?)(?=[,.;!]|\s+please\b|\band\b|$)",
                    text)
    if kw:
        d["keywords"] = [x.strip() for x in kw]
    return d


def _home_cities(text: str, home: str | None) -> list[str]:
    """Cities in the user's own country named in a free answer ("Hyderabad or Pune")."""
    from ml.slices.daily_match.jobs import METROS, _CITY2ISO
    out = []
    low = text.lower()
    names = {**{c: iso for c, iso in _CITY2ISO.items()}}
    for m, al in METROS.items():
        for x in [m] + al[:3]:
            if re.search(r"(?<![\w])" + re.escape(x) + r"(?![\w])", low):
                out.append(m)
    for c, iso in names.items():
        if iso == home and len(c) > 3 and re.search(r"(?<![\w])" + re.escape(c) + r"(?![\w])", low):
            out.append(c)
    seen, res = set(), []
    for c in out:
        k = c.lower()
        if k not in seen:
            seen.add(k)
            res.append(c.title())
    return res


def _title_of(header: str) -> str:
    h = parse.DATE_RANGE_RE.sub(" ", header)
    parts = [p.strip(" ,|–-") for p in re.split(r"[,|]", h) if p.strip(" ,|–-")]
    return parts[1] if len(parts) > 1 else (parts[0] if parts else header)


def _yrs(y) -> str:
    if y is None:
        return "no dated"
    if y < 1:
        return "under a year"
    return f"{y:.0f} year{'s' if round(y) != 1 else ''}" if y >= 1.5 else "about a year"


def _country_name(code) -> str:
    c = normalize_country(code)
    if not c:
        return ""
    if c in COUNTRY_NAME_FIX:
        return COUNTRY_NAME_FIX[c]
    from web.countries import NAMES
    return NAMES.get(c, c)


def _role_suggestions(s: Session) -> list[str]:
    """Up to 4 one-tap target roles: the roles Claude read from the whole resume, then the latest title, then
    titles implied by the top skills."""
    out = []
    dbg = s.debug or {}
    r = dbg.get("resume")
    if r is not None and r.header.get("target"):            # "A / B / C" from Claude (or the resume's own target)
        out += [x for x in split_roles(r.header["target"]) if 2 < len(x) < 60][:3]
    if r is not None and len(out) < 4:
        dated = [e for e in r.sections["experience"] if e.end is not None]
        if dated:
            t = _title_of(max(dated, key=lambda e: (e.end, e.start)).header)
            t = re.sub(r"(?i)\b(intern(ship)?|trainee|ii|iii|i)\b|\(.*?\)", "", t).strip(" -,")
            if 2 < len(t) < 50:
                out.append(t)
    names = [x.lower() for x, _ in dbg.get("top_skills", [])[:12]]
    rules = [("Backend engineer", r"\b(go|golang|java|spring|django|fastapi|node|postgres|kafka|grpc|rest)"),
             ("Frontend engineer", r"\b(react|vue|angular|typescript|css|next)"),
             ("Full-stack engineer", r"\b(react|node|next)"),
             ("Data scientist", r"\b(statistic|scikit|pandas|machine learning|regression|a/b)"),
             ("ML engineer", r"\b(pytorch|tensorflow|machine learning|deep learning|llm|large language)"),
             ("AI engineer", r"\b(llm|large language|rag|retrieval|agent|langchain)"),
             ("Data engineer", r"\b(spark|airflow|dbt|etl|data pipeline|snowflake|kafka)"),
             ("Data analyst", r"\b(sql|tableau|power bi|excel|looker|analytics)"),
             ("DevOps / SRE", r"\b(kubernetes|terraform|docker|ci/cd|prometheus|ansible|aws)"),
             ("iOS engineer", r"\b(swift|ios|swiftui|xcode)"), ("Android engineer", r"\b(kotlin|android)"),
             ("QA automation engineer", r"\b(selenium|cypress|playwright|test automation|qa)"),
             ("Security engineer", r"\b(security|siem|penetration|soc|vulnerab)")]
    joined = " | ".join(names)
    for role, rx in rules:
        if len(out) >= 4:
            break
        if re.search(rx, joined) and role.lower() not in (o.lower() for o in out):
            out.append(role)
    return out[:4]
