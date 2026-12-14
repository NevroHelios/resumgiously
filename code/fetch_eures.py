"""EURES (europa.eu/eures), the EU's job mobility portal: vacancies from the public employment services of
the EU/EEA countries plus EURES members, about 1.9M live postings. Public search API, no key.
Usage:  python fetch_eures.py [country_code ...]      # default: every country
Writes ats_jobs_YYYY-MM-DD_eures.jsonl (resumable: state in eures_state.json).

One query returns at most 200 pages of 50 (10,000). Location codes are NUTS codes that nest
(de -> de1 -> de11 -> de111), so any area above 10,000 is split into its sub-areas, found by probing
the possible next characters; an area that cannot be split further is split by working-time code.
Germany's postings here mostly come from its federal employment agency, so every row keeps a `country`
field and the whole source can be dropped with one filter.
"""
import asyncio, datetime as dt, hashlib, json, os, sys
import httpx

U = "https://europa.eu/eures/api/jv-searchengine/public/jv-search/search"
CAP = 10000
COUNTRIES = "at be bg hr cy cz dk ee fi fr de gr hu is ie it lv li lt lu mt nl no pl pt ro sk si es se ch".split()
CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"
BASE = {"resultsPerPage": 50, "page": 1, "sortSearch": "MOST_RECENT", "keywords": [], "publicationPeriod": None,
        "occupationUris": [], "skillUris": [], "requiredExperienceCodes": [], "positionScheduleCodes": [], "sectorCodes": [],
        "educationAndQualificationLevelCodes": [], "positionOfferingCodes": [], "locationCodes": [], "euresFlagCodes": [],
        "otherBenefitsCodes": [], "requiredLanguages": [], "minNumberPost": None, "sessionId": "job-matching-research"}

async def post(c, sem, body, tries=6):
    for a in range(tries):
        async with sem:
            try:
                r = await c.post(U, json={**BASE, **body})
                if r.status_code == 200: return r.json()
                if r.status_code == 400: return None
            except (httpx.HTTPError, ValueError):
                pass
        await asyncio.sleep(3 * 2 ** a)
    return None

async def count(c, sem, body):
    d = await post(c, sem, {**body, "resultsPerPage": 1})
    return (d or {}).get("numberRecords") or 0

ISCO = "http://data.europa.eu/esco/isco/C"

async def plan(c, sem, loc, isco=None):
    """Return [(query, total)] that cover `loc` (optionally one ISCO occupation group), each at most CAP.
    How deep the region codes go differs by country (Germany: DE1 works but DE11 does not; Spain and
    France: ES11 / FR10 work but ES1 does not), so we probe one and then two more characters. When the
    regions run out we split by ISCO occupation code, which nests the same way (C2 -> C21 -> C211 -> C2111).
    A job can carry several ISCO codes, so those slices overlap; repeats are skipped when writing."""
    body = {"locationCodes": [loc]} | ({"occupationUris": [ISCO + isco]} if isco else {})
    n = await count(c, sem, body)
    if n <= CAP: return [(body, n)] if n else []
    async def gather_plans(items):
        out = []
        for res in await asyncio.gather(*items): out += res
        return out
    if isco is None and len(loc) <= 4 and "-" not in loc:
        for extra in ([""] if len(loc) > 2 else ["", "2"]):  # +1 char, then (country level only) +2 chars
            cands = [loc.upper() + a + b for a in CHARS.upper() for b in (CHARS.upper() if extra else [""])]
            if len(loc) == 2: cands.append(f"{loc}-NS")
            kids = await asyncio.gather(*(count(c, sem, {"locationCodes": [k]}) for k in cands))
            parts = [k for k, m in zip(cands, kids) if m]
            if parts and sum(m for m in kids) >= n * 0.9:
                return await gather_plans([plan(c, sem, k) for k in parts])
    if isco is None or len(isco) < 4:
        groups = [str(d) for d in range(10)] if isco is None else [isco + str(d) for d in range(10)]
        return await gather_plans([plan(c, sem, loc, g) for g in groups])
    print("  cannot split below cap:", loc, isco, n, "- taking the first", CAP, flush=True)
    return [(body, n)]

def record(j):
    tr = (j.get("translations") or {})
    lang = (j.get("availableLanguages") or [None])[0]
    t = tr.get(lang) or {}
    locs = j.get("locationMap") or {}
    emp = j.get("employer") or {}
    return dict(src="eures", slug=(emp.get("name") or "").lower() if isinstance(emp, dict) else "",
                company=emp.get("name") if isinstance(emp, dict) else None, ext_id=j["id"],
                title=j.get("title") or t.get("title"), html=j.get("description") or t.get("description"),
                location="; ".join(f"{cc}:{','.join(filter(None, v or []))}" for cc, v in locs.items()), country=",".join(locs) or None,
                posted=dt.datetime.fromtimestamp(j["creationDate"] / 1000, dt.timezone.utc).replace(tzinfo=None).isoformat() if j.get("creationDate") else None,
                updated=dt.datetime.fromtimestamp(j["lastModificationDate"] / 1000, dt.timezone.utc).replace(tzinfo=None).isoformat() if j.get("lastModificationDate") else None,
                url=f"https://europa.eu/eures/portal/jv-se/jv-details/{j['id']}?lang=en", language=lang,
                employment_type=j.get("positionScheduleCodes"), offering=j.get("positionOfferingCode"),
                occupations=j.get("jobCategoriesCodes"), openings=j.get("numberOfPosts"), remote=None,
                uid=hashlib.sha1(f"eures:{j['id']}".encode()).hexdigest())

async def main(countries):
    state_fn, fn = "state/eures_state.json", f"raw/ats_jobs_{dt.date.today()}_eures.jsonl"
    state = json.load(open(state_fn)) if os.path.exists(state_fn) else {"done": []}
    done = set(state["done"])
    conc = int(os.environ.get("EURES_CONC", "64"))  # requests in flight at once
    sem, seen, n = asyncio.Semaphore(conc), set(), 0
    if os.path.exists(fn):
        for l in open(fn, encoding="utf-8"):
            try: seen.add(json.loads(l)["ext_id"])
            except ValueError: pass
    out = open(fn, "a", encoding="utf-8")
    limits = httpx.Limits(max_connections=conc, max_keepalive_connections=conc)
    async with httpx.AsyncClient(timeout=120, limits=limits, headers={"User-Agent": "job-matching-research"}) as c:
        async def run(q, t):
            nonlocal n
            key = json.dumps(q, sort_keys=True)
            if key in done: return
            pages = await asyncio.gather(*(post(c, sem, {**q, "page": p}) for p in range(1, min(200, -(-t // 50)) + 1)))
            for d in pages:
                for j in (d or {}).get("jvs") or []:
                    if j["id"] in seen: continue
                    seen.add(j["id"]); n += 1
                    out.write(json.dumps(record(j), ensure_ascii=False) + "\n")
            out.flush(); done.add(key); state["done"] = sorted(done); json.dump(state, open(state_fn, "w"))
            print("query done", q, t, "-> total written", n, flush=True)
        async def country(cc):
            queries = await plan(c, sem, cc)
            print(cc, len(queries), "queries,", sum(t for _, t in queries), "postings", flush=True)
            await asyncio.gather(*(run(q, t) for q, t in queries))
            print(cc, "done; total written", n, flush=True)
        await asyncio.gather(*(country(cc) for cc in countries))
    print("eures done:", n, "new postings ->", fn)

if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or COUNTRIES))
