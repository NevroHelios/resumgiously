"""Web app: onboarding (work setup -> resume -> assistant chat) and matching for one user at a time.

  uv run python -m web.server [--dev] [--port 8000] [--no-llm]

--dev     match against the ~117k-job dev sample (starts in seconds) instead of the full 2.2M corpus (~2 min)
--no-llm  don't load the local assistant model; the chat runs on rules and one-tap answers only
Sessions live in memory, including saved / dismissed jobs and applications. The resume text is sent to Claude
(Anthropic) to be read when Claude is configured, and that parse is cached in cache/llm_cache.sqlite.
"""
import argparse
import os
import time
from datetime import date

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ml.slices.daily_match import pay
from ml.slices.onboard_user import profile
from web import countries, llm
from web.engine import Engine
from ml.slices.daily_match.jobs import normalize_country
from web.onboarding import LANG_NAME, MODES, Onboarder, Session, home_country
from web.resume_text import ResumeError, extract

UI_DIST = os.path.join(os.path.dirname(__file__), "ui", "dist")
app = FastAPI(title="Daily Match")
STATE: dict = {}


class ModePref(BaseModel):
    on: bool = False
    min: float | None = None
    max: float | None = None


class Setup(BaseModel):
    modes: dict[str, ModePref]
    currency: str = "INR"
    period: str = "year"
    country: str | None = "IN"
    city: str | None = None


class FiltersIn(BaseModel):
    """Everything the matches page's filter panel can set; fields left out keep their value."""
    modes: dict[str, ModePref] | None = None
    currency: str | None = None
    period: str | None = None
    country: str | None = None
    city: str | None = None
    max_age_days: int | None = None
    include_undated: bool | None = None
    hide_no_salary: bool | None = None      # only jobs that state pay
    job_types: list[str] | None = None
    level: int | None = None                # 0 intern .. 6 director+; a chosen level is the floor
    stretch: bool | None = None
    relocate: str | None = None             # no | within_country | abroad | abroad_only
    no_relocation: bool | None = None       # with remote + abroad: abroad for remote jobs only, onsite/hybrid at home
    reloc_countries: list[str] | None = None
    languages: list[str] | None = None      # ISO 639-1 codes the user works in
    avoid: list[str] | None = None          # companies never to show
    avoid_keywords: list[str] | None = None
    keywords: list[str] | None = None
    roles: list[str] | None = None
    roles_strict: bool | None = None
    exp_range: list[str] | None = None      # [from, to] of new_grad | exp_0_2 | exp_2_5 | exp_5_10 | exp_10_plus; [] clears
    company_groups: list[str] | None = None  # only these employer types ([] = any)
    hide_staffing: bool | None = None       # no recruiters / staffing agencies


class StretchIn(BaseModel):
    on: bool


class RolesIn(BaseModel):
    roles: list[str]            # empty: back to the roles read from the resume
    strict: bool = False        # only jobs whose title names one of the roles


class JobTypesIn(BaseModel):
    types: list[str]            # of full_time, internship, contract, part_time, temporary, volunteer


class RecencyIn(BaseModel):
    days: int = 14              # show jobs posted within this many days (0 = any age up to the global 365-day cap)
    undated: bool = False       # also show jobs whose source gives no posting date


FEEDBACK_ACTIONS = {"save", "unsave", "not_for_me", "apply_click", "applied", "not_yet", "changed_mind", "heard"}
NOT_FOR_ME = {"company", "role", "level", "location", "pay", "other"}
HEARD = {"no_reply": "ghosted", "interview": "interviewing", "offer": "offer", "rejected": "rejected"}


class FeedbackIn(BaseModel):
    uid: str
    action: str
    reason: str | None = None       # not_for_me: company | role | level | location | pay | other
    answer: str | None = None       # heard: no_reply | interview | offer | rejected
    card: dict | None = None        # the card shown, kept for the tracker (title, company, url)


class FixIn(BaseModel):
    field: str                  # target, level, exp_years, stage, languages, skills_removed, avoid, reloc_countries
    value: str | int | float | list[str] | None = None


class ChatIn(BaseModel):
    text: str = ""
    value: str | None = None


def _sess(sid: str) -> Session:
    s = STATE["onb"].sessions.get(sid)
    if s is None:
        raise HTTPException(404, "Session expired. Please start again.")
    return s


@app.get("/api/status")
def status():
    e = STATE["engine"]
    return {"matcher": e.status, "error": e.error, "load_s": e.load_s, "dev": e.dev,
            "jobs": e.m.n if e.ready else None, "assistant": llm.status()}


@app.get("/api/meta")
def meta():
    return {"countries": [{"code": c, "name": countries.NAMES[c], "currency": countries.currency_of(c)}
                          for c in countries.TOP] +
                         [{"code": c, "name": n, "currency": countries.currency_of(c)}
                          for c, n in sorted(countries.NAMES.items(), key=lambda kv: kv[1]) if c not in countries.TOP],
            "currencies": sorted(pay.FX_USD),
            "languages": sorted(({"code": c, "name": n} for c, n in LANG_NAME.items()), key=lambda x: x["name"])}


@app.post("/api/session")
def new_session():
    s = STATE["onb"].new()
    return {"id": s.id}


@app.post("/api/session/{sid}/setup")
def set_setup(sid: str, body: Setup):
    s = _sess(sid)
    if body.period not in ("year", "month", "hour"):
        raise HTTPException(400, "period must be year, month or hour")
    modes = {m: body.modes.get(m, ModePref()).model_dump() for m in MODES}
    if not any(v["on"] for v in modes.values()):
        raise HTTPException(400, "Pick at least one way of working.")
    for m, v in modes.items():
        if v["on"] and v["min"] and v["max"] and v["min"] > v["max"]:
            raise HTTPException(400, f"{m.title()}: the minimum is above the maximum.")
    with s.lock:
        s.setup = {"modes": modes, "currency": body.currency.upper(), "period": body.period,
                   "country": normalize_country(body.country) or (body.country or "").strip().upper() or None,
                   "city": (body.city or "").strip() or None,
                   "max_age_days": s.setup.get("max_age_days", 14), "include_undated": s.setup.get("include_undated", False),
                   "job_types": s.setup.get("job_types"), "roles_strict": s.setup.get("roles_strict", False)}
        if s.row is not None:
            STATE["onb"].rebuild(s)
        home, known = home_country(s.setup)
    if not known:       # kept, never dropped: the matcher shows only jobs open worldwide for it
        return {"ok": True, "warning": f"{home} isn't a country we recognise, so you'll only see jobs open worldwide."}
    return {"ok": True}


@app.post("/api/session/{sid}/resume")
async def upload_resume(sid: str, file: UploadFile | None = File(None), text: str | None = Form(None)):
    s = _sess(sid)
    t0 = time.perf_counter()
    try:
        if file is not None:
            data = await file.read()
            txt, name = extract(file.filename, data), file.filename
        elif text and text.strip():
            txt, name = extract("pasted.txt", text.encode("utf-8")), "Pasted text"
        else:
            raise ResumeError("Upload a file or paste your resume.")
    except ResumeError as e:
        raise HTTPException(422, str(e))
    onb = STATE["onb"]
    with s.lock:
        s.resume_text, s.resume_name = txt, name
        for k in ("exp_years", "stage", "skills_removed"):     # those fixed the old resume's reading
            s.answers.pop(k, None)
        onb.rebuild(s)
        msgs = onb.start_chat(s)
    return {"profile": onb.summary(s), "chat": s.chat, "new": msgs, "file": name,
            "parse_ms": round(1000 * (time.perf_counter() - t0))}


@app.post("/api/session/{sid}/chat")
def chat(sid: str, body: ChatIn):
    s = _sess(sid)
    if s.row is None:
        raise HTTPException(409, "Upload your resume first.")
    onb = STATE["onb"]
    with s.lock:
        new = onb.answer(s, body.text, body.value)
    return {"new": new, "profile": onb.summary(s), "done": s.done, "pending": s.pending, "setup": s.setup,
            "edited": any(m.get("edited") for m in new)}


@app.post("/api/session/{sid}/profile")
def fix_profile(sid: str, body: FixIn):
    """A fact corrected in the profile panel: applied directly, not through the chat."""
    s = _sess(sid)
    if s.row is None:
        raise HTTPException(409, "Upload your resume first.")
    onb = STATE["onb"]
    with s.lock:
        try:
            onb.correct(s, body.field, body.value)
        except (ValueError, TypeError) as e:
            raise HTTPException(422, str(e) or "That value doesn't work.")
    return {"profile": onb.summary(s)}


@app.post("/api/session/{sid}/stretch")
def set_stretch(sid: str, body: StretchIn):
    s = _sess(sid)
    with s.lock:
        s.answers["stretch"] = body.on
    return {"profile": STATE["onb"].summary(s) if s.row is not None else None}


@app.post("/api/session/{sid}/recency")
def set_recency(sid: str, body: RecencyIn):
    if body.days < 0 or body.days > 365:
        raise HTTPException(400, "days must be between 0 and 365")
    s = _sess(sid)
    with s.lock:
        s.setup["max_age_days"], s.setup["include_undated"] = body.days, body.undated
    return {"ok": True}


@app.post("/api/session/{sid}/roles")
def set_roles(sid: str, body: RolesIn):
    roles = [r.strip()[:80] for r in body.roles if r and r.strip()]
    roles = list(dict.fromkeys(roles))[:10]
    s = _sess(sid)
    with s.lock:
        s.answers["target"] = "; ".join(roles) or None
        s.answers["roles_cleared"] = not roles
        s.setup["roles_strict"] = bool(body.strict)
        if s.row is not None:
            STATE["onb"].rebuild(s)
    return {"ok": True, "roles": roles}


@app.post("/api/session/{sid}/filters")
def set_filters(sid: str, body: FiltersIn):
    s = _sess(sid)
    with s.lock:
        try:
            STATE["onb"].apply_filters(s, body.model_dump(exclude_none=True))
        except ValueError as e:
            raise HTTPException(400, str(e))
    return {"ok": True}


@app.post("/api/session/{sid}/jobtypes")
def set_job_types(sid: str, body: JobTypesIn):
    from ml.slices.daily_match.jobs import JOB_TYPES
    bad = [t for t in body.types if t not in JOB_TYPES]
    if bad or not body.types:
        raise HTTPException(400, f"types must be a non-empty subset of {', '.join(JOB_TYPES)}")
    s = _sess(sid)
    with s.lock:
        s.setup["job_types"] = list(dict.fromkeys(body.types))
    return {"ok": True}


def _brief(card: dict | None, uid: str) -> dict:
    c = card or {}
    return {"uid": uid, "title": str(c.get("title") or "")[:200], "company": str(c.get("company") or "")[:120],
            "url": str(c.get("url") or "")[:2000], "location": str(c.get("location") or "")[:200]}


@app.post("/api/session/{sid}/feedback")
def post_feedback(sid: str, body: FeedbackIn):
    """Save / not for me / apply tracking for one job. Session only. A 'not for me' job never comes back in this
    session; the company reason also adds the company to never-show."""
    if body.action not in FEEDBACK_ACTIONS:
        raise HTTPException(400, f"action must be one of {', '.join(sorted(FEEDBACK_ACTIONS))}")
    s = _sess(sid)
    today = date.today().isoformat()
    with s.lock:
        s.events.append((time.time(), body.uid, body.action, body.reason or body.answer))
        if body.action == "save":
            s.saved[body.uid] = _brief(body.card, body.uid)
        elif body.action == "unsave":
            s.saved.pop(body.uid, None)
        elif body.action == "not_for_me":
            if body.reason not in NOT_FOR_ME:
                raise HTTPException(400, f"reason must be one of {', '.join(sorted(NOT_FOR_ME))}")
            s.dismissed[body.uid] = body.reason
            s.saved.pop(body.uid, None)
            co = (body.card or {}).get("company")
            if body.reason == "company" and co and co not in s.answers["avoid"]:
                s.answers["avoid"] = s.answers["avoid"] + [co]
                if s.row is not None:
                    STATE["onb"].rebuild(s)
        elif body.action == "applied":
            a = s.applications.get(body.uid) or {**_brief(body.card, body.uid), "source": "portal", "applied_at": today}
            a.update(status="applied", status_at=today)
            s.applications[body.uid] = a
        elif body.action == "heard":
            if body.answer not in HEARD:
                raise HTTPException(400, f"answer must be one of {', '.join(HEARD)}")
            a = s.applications.get(body.uid)
            if a is None:
                raise HTTPException(409, "Not in your tracker.")
            a.update(status=HEARD[body.answer], status_at=today)
    return {"ok": True}


@app.get("/api/session/{sid}/tracker")
def tracker(sid: str):
    s = _sess(sid)
    with s.lock:
        items = [{**v, "status": "saved", "source": "portal", "applied_at": None, "status_at": None}
                 for k, v in s.saved.items() if k not in s.applications] + list(s.applications.values())
    return {"items": items}


def _drop_dismissed(res: dict, gone: dict) -> dict:
    """Take 'not for me' jobs out of the picks and refill from the next best fits (one per company)."""
    if not gone:
        return res
    picks = [c for c in res["picks"] if c["uid"] not in gone]
    more = [c for c in res["more"] if c["uid"] not in gone]
    n = len(res["picks"])
    cos = {c["company"] for c in picks}
    while len(picks) < n and more:
        i = next((k for k, c in enumerate(more) if c["company"] not in cos), None)
        if i is None:
            break
        c = more.pop(i)
        cos.add(c["company"])
        explore = [p for p in picks if p.get("explore")]          # keep the wildcard last
        picks = [p for p in picks if not p.get("explore")] + [{**c, "main": True}] + explore
    for i, c in enumerate(picks):
        c["rank"] = i + 1
    for i, c in enumerate(more):
        c["rank"] = len(picks) + i + 1
    res["picks"], res["more"] = picks, more
    res["programs"] = [c for c in res["programs"] if c["uid"] not in gone]
    return res


def _roles_payload(s, u: dict) -> dict:
    onb = STATE["onb"]
    roles, src = onb.roles(s)
    try:
        gv = onb.graph_view(s, roles, STATE["engine"].m)
    except Exception as e:                       # noqa: BLE001 - the graph view must never break a match
        print(f"graph view failed: {e}", flush=True)
        gv = {}
    sug = list(dict.fromkeys((gv.get("suggestions") or []) + onb.role_suggestions(s, roles)))[:8]
    return {"roles": roles, "roles_source": src, "roles_strict": bool(u.get("roles_strict")),
            "role_suggestions": sug, "role_all": gv.get("all_roles") or [], "reads_as": gv.get("reads_as") or [],
            "readiness": gv.get("readiness"), "role_nodes": gv.get("role_nodes") or []}


@app.post("/api/session/{sid}/match")
def match(sid: str):
    s = _sess(sid)
    if s.row is None:
        raise HTTPException(409, "Upload your resume first.")
    e = STATE["engine"]
    if not e.ready:
        return JSONResponse({"waiting": True, "status": e.status}, status_code=202)
    with s.lock:
        u = STATE["onb"].matcher_user(s)
    res = e.match(u, s.setup.get("currency", "USD"), s.setup.get("period", "year"))
    res = _drop_dismissed(res, dict(s.dismissed))
    res["profile"] = STATE["onb"].summary(s)
    res["setup"] = s.setup
    res["filters"] = {"work_modes": u["work_modes"], "remote_only": u["remote_only"], "countries_ok": u["countries_ok"],
                      "open_to_relocate": u["open_to_relocate"], "abroad_only": u["abroad_only"], "languages": u["languages"], "level": u["level"],
                      "cities": u["cities"], "never_companies": u["never_companies"], "stretch": bool(u.get("stretch")), "strict": u["stage"] in profile.STRICT_STAGES,
                      "level_range": [u["level"] + u["level_lo"], u["level"] + u["level_hi"]],
                      "exp_range": u.get("exp_range"), "company_groups": u.get("company_groups") or [],
                      "hide_staffing": bool(u.get("hide_staffing")),
                      "avoid_keywords": u["avoid_keywords"],
                      "max_age_days": u.get("max_age_days"), "include_undated": bool(u.get("include_undated")),
                      "hide_no_salary": bool(u.get("hide_no_salary")),
                      "job_types": u.get("job_types"), "remote_abroad": bool(u.get("remote_abroad")),
                      "no_relocation": bool(s.answers.get("no_relocation")),
                      **_roles_payload(s, u),
                      "pay_floor": {m: round(pay.from_annual_usd(v, s.setup.get("currency", "USD"),
                                                                 s.setup.get("period", "year")))
                                    for m, v in u["pay_floor_usd"].items() if v}}
    return res


@app.middleware("http")
async def build_cache_headers(request, call_next):
    """Hashed build assets never change, so cache them for good; everything that names the current build
    (index.html, version.json) is revalidated, so a new build reaches the browser on its next load."""
    resp = await call_next(request)
    if request.url.path.startswith("/assets/"):
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return resp


NOT_BUILT = ("<!doctype html><title>Daily Match</title><p style='font-family:sans-serif'>The front end is not built yet. "
             "Run <code>pnpm install &amp;&amp; pnpm build</code> in <code>web/ui</code>, then reload.</p>")


@app.get("/")
def index():
    """The React app built into web/ui/dist."""
    built = os.path.join(UI_DIST, "index.html")
    if not os.path.isfile(built):
        return HTMLResponse(NOT_BUILT, status_code=503)
    return HTMLResponse(open(built, encoding="utf-8").read(), headers={"Cache-Control": "no-cache"})


@app.get("/{name}", include_in_schema=False)
def dist_root_file(name: str):
    """The few top-level files of the build (favicon, version.json); nothing else."""
    types = {"favicon.svg": "image/svg+xml", "version.json": "application/json"}
    path = os.path.join(UI_DIST, name)
    if name not in types or not os.path.isfile(path):
        raise HTTPException(404)
    return FileResponse(path, media_type=types[name], headers={"Cache-Control": "no-cache"})


# check_dir=False: works for a build made after the server started (index() checks per request too).
app.mount("/assets", StaticFiles(directory=os.path.join(UI_DIST, "assets"), check_dir=False), name="ui-assets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--access-log", action="store_true", help="log every request (method, path, status, client)")
    a = ap.parse_args()
    STATE["onb"] = Onboarder()
    STATE["engine"] = Engine(a.dev)
    STATE["engine"].load_async()
    if not a.no_llm:
        llm.load_async()
    else:
        llm._STATE["status"] = "off (--no-llm); using rules"
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port, log_level="info" if a.access_log else "warning", access_log=a.access_log)


if __name__ == "__main__":
    main()
