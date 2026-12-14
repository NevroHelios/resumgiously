"""Claude on the onboarding path: resume -> structured sections, and one free-text chat answer -> a JSON patch.

Low volume only (one call per resume upload, one per typed chat answer); never per job or at match time.
Reads ANTHROPIC_API_KEY and ANTHROPIC_MODEL from the repo's .env. Any failure (no key, network, refusal, bad JSON)
returns None and the caller falls back to the rule parsers, so onboarding never breaks on the API.
"""
import json
import os
import threading
import time

from ml.slices.onboard_user.parse import Entry, Resume, SECTION_PATTERNS

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STATE = {"client": None, "model": None, "status": "not configured", "last_ms": None, "error": None}
_LOCK = threading.Lock()
BETAS = ["server-side-fallback-2026-07-01"]      # on a policy decline the API retries on a fallback model


def _fallback_args() -> dict:
    """Server-side fallback on a refusal (Sonnet / Opus). Haiku 5.5 has none: a fallbacks value there either does
    nothing or returns a 400, so its requests go without it."""
    return {} if "haiku" in (_STATE["model"] or "") else {"betas": BETAS, "fallbacks": "default"}
# every successful call's JSON, keyed by sha256(model, system, user, schema, effort): the same resume or chat answer
# never costs a second call, across server restarts. Any prompt or schema change is a new key (no stale answers).
# Local only (cache/ is gitignored): it holds resume text-derived data. Delete the file to clear it.
CACHE_DB = os.path.join(_ROOT, "cache", "llm_cache.sqlite")


def _cache_db():
    import sqlite3
    os.makedirs(os.path.dirname(CACHE_DB), exist_ok=True)
    c = sqlite3.connect(CACHE_DB, timeout=10)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, model TEXT, kind TEXT, result TEXT, "
              "created REAL, hits INTEGER DEFAULT 0)")
    return c


def _cache_key(system, user, schema, effort) -> str:
    import hashlib
    blob = json.dumps([_STATE["model"], system, user, schema, effort], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_stats() -> dict:
    try:
        with _cache_db() as c:
            n, h = c.execute("SELECT count(*), coalesce(sum(hits), 0) FROM calls").fetchone()
        return {"entries": n, "hits": h}
    except Exception as e:                       # noqa: BLE001 - stats are informational
        return {"error": str(e)}


def _model_id(name: str | None) -> str:
    m = (name or "claude-sonnet-5-5").strip()
    return m if m.startswith("claude-") else "claude-" + m          # .env says "sonnet-5-5"


def init() -> bool:
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(_ROOT, ".env"))
    except ImportError:
        pass
    if not os.environ.get("ANTHROPIC_API_KEY"):
        _STATE["status"] = "no ANTHROPIC_API_KEY"
        return False
    import anthropic
    _STATE.update(client=anthropic.Anthropic(timeout=60.0, max_retries=2),
                  model=_model_id(os.environ.get("ANTHROPIC_MODEL")))
    _STATE["status"] = f"Claude ({_STATE['model']})"
    return True


def ready() -> bool:
    return _STATE["client"] is not None


def status() -> str:
    return _STATE["status"]


def _call(system: str, user: str, schema: dict, effort: str = "low", max_tokens: int = 16000,
          kind: str = "") -> dict | None:
    if not ready():
        return None
    key = _cache_key(system, user, schema, effort)
    try:
        with _cache_db() as c:
            row = c.execute("SELECT result FROM calls WHERE key = ?", (key,)).fetchone()
            if row:
                c.execute("UPDATE calls SET hits = hits + 1 WHERE key = ?", (key,))
                _STATE["last_ms"] = 0
                return json.loads(row[0])
    except Exception as e:                       # noqa: BLE001 - a broken cache must never block a real call
        _STATE["error"] = f"cache read: {e}"
    d = _call_api(system, user, schema, effort, max_tokens)
    if d is not None:
        try:
            with _cache_db() as c:
                c.execute("INSERT OR REPLACE INTO calls (key, model, kind, result, created) VALUES (?, ?, ?, ?, ?)",
                          (key, _STATE["model"], kind, json.dumps(d, ensure_ascii=False), time.time()))
        except Exception as e:                   # noqa: BLE001
            _STATE["error"] = f"cache write: {e}"
    return d


def _cached(key: str) -> dict | None:
    try:
        with _cache_db() as c:
            row = c.execute("SELECT result FROM calls WHERE key = ?", (key,)).fetchone()
            if row:
                c.execute("UPDATE calls SET hits = hits + 1 WHERE key = ?", (key,))
                _STATE["last_ms"] = 0
                return json.loads(row[0])
    except Exception as e:                       # noqa: BLE001 - a broken cache must never block a real call
        _STATE["error"] = f"cache read: {e}"
    return None


def _store(key: str, kind: str, d: dict) -> None:
    try:
        with _cache_db() as c:
            c.execute("INSERT OR REPLACE INTO calls (key, model, kind, result, created) VALUES (?, ?, ?, ?, ?)",
                      (key, _STATE["model"], kind, json.dumps(d, ensure_ascii=False), time.time()))
    except Exception as e:                       # noqa: BLE001
        _STATE["error"] = f"cache write: {e}"


def _call_api(system: str, user: str, schema: dict, effort: str, max_tokens: int) -> dict | None:
    import anthropic
    t0 = time.perf_counter()
    try:
        r = _STATE["client"].beta.messages.create(
            model=_STATE["model"], max_tokens=max_tokens, **_fallback_args(),
            system=system, messages=[{"role": "user", "content": user}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        _STATE["error"] = f"{type(e).__name__}: {getattr(e, 'message', e)}"
        return None
    _STATE["last_ms"] = round(1000 * (time.perf_counter() - t0))
    if r.stop_reason in ("refusal", "max_tokens"):
        _STATE["error"] = f"stop_reason={r.stop_reason}"
        return None
    txt = "".join(b.text for b in r.content if b.type == "text")
    try:
        d = json.loads(txt)
    except json.JSONDecodeError:
        _STATE["error"] = "unparseable JSON"
        return None
    return d if isinstance(d, dict) else None


# ---------------------------------------------------------------------------------------------- role graph names
_GRAPH = {"mtime": None, "names": []}


def graph_role_names() -> list[str]:
    """Every field and role name in the role graph (data/role_graph/graph.json), reread when the file changes.
    Claude names roles from this list, so a picked role seeds the graph's search scope instead of free text."""
    p = os.path.join(_ROOT, "data", "role_graph", "graph.json")
    try:
        mt = os.path.getmtime(p)
        if mt != _GRAPH["mtime"]:
            with open(p, encoding="utf-8") as f:
                g = json.load(f)
            _GRAPH.update(mtime=mt, names=sorted({n["name"] for n in g["nodes"]}))
    except (OSError, ValueError, KeyError):
        pass
    return _GRAPH["names"]


# ---------------------------------------------------------------------------------------------- resume
_S = {"type": "string"}
_NS = {"anyOf": [{"type": "string"}, {"type": "null"}]}
_LS = {"type": "array", "items": {"type": "string"}}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


RESUME_SCHEMA = _obj({
    "education": {"type": "array", "items": _obj({
        "institution": _S, "degree": _S, "start": _NS, "end": _NS, "ongoing": {"type": "boolean"}, "details": _LS})},
    "experience": {"type": "array", "items": _obj({
        "organization": _S, "title": _S, "kind": {"type": "string", "enum": ["job", "internship", "student_role"]},
        "start": _NS, "end": _NS, "ongoing": {"type": "boolean"}, "bullets": _LS})},
    "projects": {"type": "array", "items": _obj({"name": _S, "stack": _LS, "start": _NS, "end": _NS, "bullets": _LS})},
    "skills": {"type": "array", "items": _obj({"category": _S, "items": _LS})},
    "achievements": _LS,
    "languages": _LS,
    "target": _S,
    "likely_roles": _LS,
})

RESUME_SYSTEM = (
    "You convert a resume's raw text (often extracted from a PDF, with broken lines and columns) into JSON. "
    "Transcribe; never invent. Keep each bullet's wording (you may re-join lines that a PDF split). "
    "Dates are 'YYYY-MM' when a month is given, else 'YYYY'; null if absent. ongoing=true for Present/Current/now; "
    "a degree still in progress has its expected graduation as end and ongoing=true. "
    "experience: paid or professional roles, internships (kind=internship, also trainee/apprentice/working student) "
    "and student-society or volunteer positions (kind=student_role); contractor and founding roles are kind=job. "
    "projects: personal/academic projects, with the tech stack named in their header or bullets; also research "
    "projects, fellowships and research programs (e.g. a mentored research fellowship), hackathon entries and "
    "papers, each as one project (name includes the program or venue) with its bullets as written. "
    "skills: the skills section as written, one entry per category line (category may be 'Skills'). "
    "languages: human languages the person states they speak, as English names (e.g. 'Hindi'); not programming "
    "languages. Drop contact details (email, phone, address, links). "
    "target: the roles the resume itself says the person is seeking (an objective or 'target:' line), as written; "
    "'' if it states none. likely_roles: 2-5 roles this person is best suited to apply for next, most likely "
    "first. Use names from the role list given with the resume when one fits (it is the app's role catalogue); a "
    "short standard job title otherwise (no company, no seniority words like Senior/Intern). Judge by the whole "
    "resume: the titles of the jobs held most recently are the career track, and sustained, recent fellowships, "
    "research, volunteering or organizing in one field show where the person is heading, so include that field's "
    "roles too (a product person who has spent the last year on AI-safety fellowships, research and community "
    "organizing gets AI-safety and field-building/operations roles alongside product ones). Tools and side "
    "projects alone only refine it: a product or growth person who builds AI side projects is still a product or "
    "growth candidate, not an AI engineer.")


def _year(s: str | None, is_end: bool) -> float | None:
    if not s:
        return None
    try:
        p = s.strip()[:7].split("-")
        y = int(p[0])
        if len(p) > 1 and p[1]:
            return y + (int(p[1]) - 1) / 12 + (1 / 12 if is_end else 0)
        return y + 0.5
    except (ValueError, IndexError):
        return None


def parse_resume(text: str, header: dict) -> Resume | None:
    """-> a parse.Resume (same shape the C7 rule parser gives, so build_profile works unchanged), or None."""
    names = graph_role_names()
    cat = ("Role list: " + " | ".join(names) + "\n\n") if names else ""
    d = _call(RESUME_SYSTEM, cat + "Resume text:\n\n" + text[:60000], RESUME_SCHEMA, effort="low", kind="resume")
    if d is None:
        return None
    from ml.slices.onboard_user.parse import TODAY_Y
    secs = {s: [] for s, _ in SECTION_PATTERNS}
    for e in d.get("education") or []:
        en = Entry("education", ", ".join(x for x in ((e.get("institution") or "").replace(",", " ·"), e.get("degree")) if x),
                   [b for b in e.get("details") or [] if b])
        en.start, en.end, en.ongoing = _year(e.get("start"), False), _year(e.get("end"), True), bool(e.get("ongoing"))
        if en.end is None and en.ongoing:
            en.end = TODAY_Y
        secs["education"].append(en)
    for e in d.get("experience") or []:
        title = (e.get("title") or "").strip()
        # the rule-side role classifier reads the header: make the kind Claude found visible to it
        if e.get("kind") == "internship" and "intern" not in title.lower():
            title += " (Intern)"
        elif e.get("kind") == "student_role" and not any(w in title.lower() for w in ("student", "club", "society",
                                                                                     "council", "volunteer", "secretary")):
            title += " (Student role)"
        org = (e.get("organization") or "").strip().replace(",", " ·")     # Entry.org = text before the first comma
        en = Entry("experience", ", ".join(x for x in (org, title) if x),
                   [b for b in e.get("bullets") or [] if b])
        en.start, en.end, en.ongoing = _year(e.get("start"), False), _year(e.get("end"), True), bool(e.get("ongoing"))
        if en.ongoing:
            en.end = TODAY_Y
        if en.start is not None and en.end is None:
            en.end = en.start + 0.5
        secs["experience"].append(en)
    for p in d.get("projects") or []:
        en = Entry("projects", (p.get("name") or "Project") + (" | " + ", ".join(p["stack"]) if p.get("stack") else ""),
                   [b for b in p.get("bullets") or [] if b])
        en.start, en.end = _year(p.get("start"), False), _year(p.get("end"), True)
        secs["projects"].append(en)
    for s in d.get("skills") or []:
        if s.get("items"):
            secs["skills"].append(Entry("skills", f"{s.get('category') or 'Skills'}: {', '.join(s['items'])}"))
    for a in d.get("achievements") or []:
        secs["achievements"].append(Entry("achievements", a))
    for es in secs.values():                 # same invariant as the rule parser: both dates set, or neither
        for en in es:
            if en.start is None and en.end is not None:
                en.start = en.end
            elif en.end is None and en.start is not None:
                en.end = en.start
            if en.start is not None and en.start > en.end:
                en.start, en.end = en.end, en.start
    hdr = dict(header)
    roles = [r.strip() for r in ([d.get("target") or ""] if (d.get("target") or "").strip() else [])
             + list(d.get("likely_roles") or []) if r and r.strip()]
    if roles and not hdr.get("target"):
        hdr["target"] = " / ".join(dict.fromkeys(roles))
    if d.get("languages"):
        hdr["languages"] = ", ".join(d["languages"])
    return Resume(hdr, secs, "")


# ---------------------------------------------------------------------------------------------- chat answers
ANSWER_SCHEMA = _obj({
    "target_roles": _LS, "keywords": _LS, "avoid_companies": _LS, "avoid_keywords": _LS,
    "relocate": {"anyOf": [{"type": "string", "enum": ["no", "within_country", "abroad", "abroad_only"]},
                           {"type": "null"}]},
    "countries": _LS, "cities": _LS,
    "level_shift": {"anyOf": [{"type": "integer", "enum": [-1, 0, 1]}, {"type": "null"}]},
    "stretch": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
    "languages": _LS,
    "visa_needed": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
})

ANSWER_SYSTEM = (
    "A job seeker is answering one onboarding question. Turn their answer into JSON. Extract only what the answer "
    "states or clearly implies; use [] or null for everything else. Fields:\n"
    "target_roles: short job titles they want next. keywords: domains, industries or technologies they want more of. "
    "avoid_companies: company names they don't want. avoid_keywords: kinds of work, industries or terms they don't "
    "want (e.g. 'crypto', 'on-call', 'sales').\n"
    "relocate (onsite/hybrid only): 'no' = stay near their city; 'within_country' = anywhere in their country but not "
    "abroad; 'abroad' = their country AND abroad; 'abroad_only' = only outside their country.\n"
    "countries: ISO 3166 alpha-2 codes of other countries they'd work or move to. cities: city names they'd work in "
    "or move to (not their current city).\n"
    "level_shift: -1 if they want the focus moved to more junior roles than proposed, 1 to move the whole focus "
    "more senior, 0 if they accept the proposal. stretch: true if they want SOME roles a level above included "
    "alongside their level (then level_shift is 0), false if they want only their level.\n"
    "languages: ISO 639-1 codes of human languages they can work in. visa_needed: whether they say they need "
    "visa sponsorship.")


def extract(question: str, answer: str, context: str = "") -> dict | None:
    user = (f"Context: {context}\n" if context else "") + f"Question: {question}\nAnswer: {answer}"
    d = _call(ANSWER_SYSTEM, user, ANSWER_SCHEMA, effort="low", max_tokens=4000, kind="chat")
    if d is None:
        return None
    return {k: v for k, v in d.items() if v not in (None, [], "")}


ROLES_SYSTEM = (
    "You map the roles a job seeker names to the job titles employers actually post for them. For each role give up "
    "to 8 short title phrases (2-4 words, no seniority, no company) that a matching posting's title would contain. "
    "Include the role itself, common synonyms and the narrower titles inside a field (a field such as 'AI Safety' "
    "is posted as 'Alignment', 'Interpretability', 'Safeguards', 'AI Governance'...). Only titles for the same "
    "kind of work: never a neighbouring occupation that merely shares a word.")
ROLES_SCHEMA = _obj({"roles": {"type": "array", "items": _obj({
    "role": {"type": "string"}, "titles": {"type": "array", "items": {"type": "string"}}})}})


def expand_roles(roles: list[str]) -> dict[str, list[str]]:
    """{role: [title phrases]}; one call per distinct role list, cached in SQLite. {} without Claude."""
    roles = [r for r in roles if r]
    if not roles:
        return {}
    d = _call(ROLES_SYSTEM, "Roles: " + " | ".join(roles), ROLES_SCHEMA, effort="low", max_tokens=2000, kind="roles")
    out = {}
    for x in (d or {}).get("roles", []):
        t = [y.strip()[:60] for y in x.get("titles") or [] if y and y.strip()][:8]
        if x.get("role") and t:
            out[x["role"]] = t
    return out


# ---------------------------------------------------------------------------------------------- chat edit tools
# One typed chat message -> the profile / search edits it asks for, as tool calls. A single request: the server
# applies the calls itself and writes the reply from what actually changed, so nothing goes back to the model.
_MODES3 = ["remote", "hybrid", "onsite"]
_NUM = {"anyOf": [{"type": "number"}, {"type": "null"}]}
_BOOL = {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
_LVL = ["Intern", "Entry level", "Mid level", "Senior", "Lead / Staff", "Manager", "Director+"]
_STAGE = ["new_grad", "exp_0_2", "exp_2_5", "exp_5_10", "exp_10_plus"]
_GROUPS = ["early_startup", "scaleup", "big_tech", "ai_lab", "enterprise", "consulting", "public_nonprofit",
           "small_business"]


def _tool(name: str, desc: str, props: dict, required: list[str] | None = None) -> dict:
    return {"name": name, "description": desc, "strict": True,
            "input_schema": {"type": "object", "properties": props, "required": required or list(props),
                             "additionalProperties": False}}


def edit_tools(job_types: list[str]) -> list[dict]:
    return [
        _tool("set_roles", "Change the roles the user is matched for. mode 'replace' sets exactly these roles, 'add' "
              "keeps the current ones and adds these, 'remove' drops these. Use names from the role catalogue when "
              "one fits. title_must_match true = only jobs whose title names one of the roles.",
              {"roles": _LS, "mode": {"type": "string", "enum": ["replace", "add", "remove"]},
               "title_must_match": _BOOL}),
        _tool("set_level", "Seniority focus. level = the level to aim at (null to keep it). include_stretch = also "
              "show some roles one level above (null to keep it).",
              {"level": {"anyOf": [{"type": "string", "enum": _LVL}, {"type": "null"}]}, "include_stretch": _BOOL}),
        _tool("set_experience_range", "Which experience stages to show jobs for, as a span: from_stage..to_stage "
              "(new_grad = students and new graduates, exp_0_2 = 0-2 years, exp_2_5, exp_5_10, exp_10_plus). "
              "'new grad to 2 years' = new_grad..exp_0_2. clear true = back to the level read from the profile.",
              {"from_stage": {"anyOf": [{"type": "string", "enum": _STAGE}, {"type": "null"}]},
               "to_stage": {"anyOf": [{"type": "string", "enum": _STAGE}, {"type": "null"}]}, "clear": _BOOL}),
        _tool("set_company_types", "Employer types to show. groups = only these types ([] = any type; null keeps): "
              "early_startup (seed to Series A, YC, small), scaleup (Series B+, VC or PE backed), big_tech (FAANG and "
              "famous tech), ai_lab (frontier AI labs), enterprise (large, listed or multinational), consulting "
              "(Big 4, strategy, IT services, agencies), public_nonprofit (government, NGOs, academia), "
              "small_business (SMEs, family-owned, bootstrapped). hide_recruiters: hide jobs posted by recruiters "
              "or staffing agencies (null keeps).",
              {"groups": {"anyOf": [{"type": "array", "items": {"type": "string", "enum": _GROUPS}}, {"type": "null"}]},
               "hide_recruiters": _BOOL}),
        _tool("set_experience", "Correct the years of professional experience read from the resume.",
              {"years": {"type": "number"}}),
        _tool("set_work_mode", "Turn one way of working on or off and/or set its pay range per the user's pay "
              "period. Give full numbers: 80k = 80000, 12 LPA / 12 lakh = 1200000, 1.5 crore = 15000000. "
              "pay_currency: the ISO 4217 currency the user stated the amount in ($ = USD, € = EUR, £ = GBP, "
              "lakh / crore / ₹ = INR); null when they gave no currency, which means their display currency. "
              "null keeps the current value, 0 clears it.",
              {"mode": {"type": "string", "enum": _MODES3}, "on": _BOOL, "min_pay": _NUM, "max_pay": _NUM,
               "pay_currency": _NS}),
        _tool("set_pay_display", "Currency (ISO 4217) and pay period used for pay floors and shown pay.",
              {"currency": _NS, "period": {"anyOf": [{"type": "string", "enum": ["year", "month"]}, {"type": "null"}]}}),
        _tool("set_location", "Where the user is and where they'd work. country: ISO 3166 alpha-2 of where they are "
              "based. relocate (onsite/hybrid): 'no' stay near their city, 'within_country', 'abroad' (home and "
              "abroad), 'abroad_only'. add_countries / remove_countries: other countries (ISO alpha-2) they can work "
              "in. remote_jobs_abroad_only: true = abroad only for remote jobs, onsite/hybrid at home. null/[] keeps.",
              {"country": _NS, "city": _NS,
               "relocate": {"anyOf": [{"type": "string", "enum": ["no", "within_country", "abroad", "abroad_only"]},
                                      {"type": "null"}]},
               "add_countries": _LS, "remove_countries": _LS, "remote_jobs_abroad_only": _BOOL}),
        _tool("set_posting_window", "How recent postings must be: days (7, 14, 30, 90; 0 = any age). "
              "include_undated: also show jobs with no posting date (null keeps it).",
              {"days": {"type": "integer"}, "include_undated": _BOOL}),
        _tool("set_job_types", "Exactly which job types to show.",
              {"types": {"type": "array", "items": {"type": "string", "enum": job_types}}}),
        _tool("set_preferences", "Steer matches: more_of = domains, industries or technologies to favour; less_of = "
              "kinds of work or terms to drop; hide_companies = companies never to show. *_add adds, *_remove takes "
              "away. visa_needed: whether they need visa sponsorship (null keeps it).",
              {"more_of_add": _LS, "more_of_remove": _LS, "less_of_add": _LS, "less_of_remove": _LS,
               "hide_companies_add": _LS, "hide_companies_remove": _LS, "visa_needed": _BOOL}),
        _tool("set_languages", "Human languages the user can work in (ISO 639-1 codes); mode 'replace' or 'add'.",
              {"languages": _LS, "mode": {"type": "string", "enum": ["replace", "add"]}}),
    ]


EDIT_SYSTEM = (
    "You are the assistant inside a job-matching app. The user types one message in the setup chat. If it asks to "
    "change their profile or search (roles, seniority, experience, ways of working, pay, location, relocation, how "
    "recent postings are, job types, industries or companies to favour or hide, languages), or answers the "
    "pending question, call the tools that make exactly those changes; several tools in one turn are fine. Never "
    "change what they did not ask for. Roles: prefer names from the role catalogue; 'AI safety' -> 'AI Safety', "
    "'generalist' -> 'Operations Generalist'. 'Switch/change my roles to X' = set_roles replace; 'also X' = add. "
    "Seniority words map to set_level ('more senior' = one level above the current level, 'mid-level roles too' = "
    "include_stretch when the current level is one below). Experience spans ('new grad to 2 years', 'student "
    "roles', 'up to 5 years') map to set_experience_range; employer kinds ('only early startups', 'no "
    "recruiters', 'big tech') map to set_company_types. If the message only asks a question or chats, call "
    "no tool and answer in one or two short sentences from the state given, in plain words for the user: never "
    "mention tools, calls or the state itself. Never invent facts about jobs.")


def edit_turn(state: str, question: str | None, message: str, job_types: list[str]) -> dict | None:
    """-> {"calls": [{"name", "input"}], "text": str} for one typed chat message, or None (no Claude, error)."""
    if not ready():
        return None
    names = graph_role_names()
    system = EDIT_SYSTEM + ("\n\nRole catalogue: " + " | ".join(names) if names else "")
    user = (f"Current state:\n{state}\n\n" + (f"Pending question: {question}\n" if question else "")
            + f"User message: {message}")
    tools = edit_tools(job_types)
    key = _cache_key(system, user, tools, "low")
    hit = _cached(key)
    if hit is not None:
        return hit
    import anthropic
    t0 = time.perf_counter()
    try:
        r = _STATE["client"].beta.messages.create(
            model=_STATE["model"], max_tokens=4000, **_fallback_args(), system=system, tools=tools,
            tool_choice={"type": "auto"}, messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"})
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        _STATE["error"] = f"{type(e).__name__}: {getattr(e, 'message', e)}"
        return None
    _STATE["last_ms"] = round(1000 * (time.perf_counter() - t0))
    if r.stop_reason in ("refusal", "max_tokens"):
        _STATE["error"] = f"stop_reason={r.stop_reason}"
        return None
    d = {"calls": [{"name": b.name, "input": dict(b.input)} for b in r.content if b.type == "tool_use"],
         "text": "".join(b.text for b in r.content if b.type == "text").strip()}
    _store(key, "edit", d)
    return d
