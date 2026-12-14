"""Large employers with their own public careers search (not on a shared ATS), and big public job portals.
Usage:  python fetch_bigco.py [source ...]      # default: every source in SOURCES
Writes ats_jobs_YYYY-MM-DD_<source>.jsonl (same schema as fetch_ats.py, so combine_jobs.py picks it up).

amazon    amazon.jobs search.json. Results stop at 10,000 per query, so we query per country and, for
          countries above that, per state.
trudvsem  "Работа России" (trudvsem.ru), Russia's federal job portal: its open-data API needs no key.
          At most 100 pages of 100 per query, so we query per region and, above 10,000, per day modified.
          Employer contact details (emails, phones) are not stored.
"""
import asyncio, datetime as dt, hashlib, json, os, sys
import httpx

UA = {"User-Agent": "job-matching-research"}
CONC = int(os.environ.get("CONC", "4"))

def uid(src, ext): return hashlib.sha1(f"{src}:{ext}".encode()).hexdigest()

async def get_json(c, url, params=None, tries=6):
    for a in range(tries):
        try:
            r = await c.get(url, params=params)
            if r.status_code == 200: return r.json()
            if r.status_code not in (429, 500, 502, 503, 504): return None
        except (httpx.HTTPError, ValueError):
            pass
        await asyncio.sleep(3 * 2 ** a)
    return None

# ---- Amazon -----------------------------------------------------------------------------------
async def amazon(c, out):
    B = "https://www.amazon.jobs/en/search.json"
    facet = lambda d, k: [(list(x)[0], list(x.values())[0]) for x in (d or {}).get("facets", {}).get(k, [])]
    d = await get_json(c, B, {"result_limit": 1, "facets[]": "normalized_country_code"})
    queries = []
    for cc, n in facet(d, "normalized_country_code_facet"):
        if n < 10000: queries.append({"normalized_country_code[]": cc}); continue
        s = await get_json(c, B, {"result_limit": 1, "facets[]": "normalized_state_name", "normalized_country_code[]": cc})
        queries += [{"normalized_country_code[]": cc, "normalized_state_name[]": st} for st, _ in facet(s, "normalized_state_name_facet")]
    seen, n = set(), 0
    for q in queries:
        for off in range(0, 10000, 100):
            d = await get_json(c, B, {**q, "result_limit": 100, "offset": off, "sort": "recent"})
            jobs = (d or {}).get("jobs") or []
            for j in jobs:
                if j["id"] in seen: continue
                seen.add(j["id"])
                body = "".join(f"<h3>{h}</h3><p>{j[k]}</p>" for h, k in [("Description", "description"),
                       ("Basic qualifications", "basic_qualifications"), ("Preferred qualifications", "preferred_qualifications")] if j.get(k))
                out.write(json.dumps(dict(src="amazon", slug="amazon", company=j.get("company_name") or "Amazon", ext_id=j["id"],
                    title=j.get("title"), location=j.get("normalized_location") or j.get("location"), posted=j.get("posted_date"),
                    updated=j.get("updated_time"), url="https://www.amazon.jobs" + j.get("job_path", ""), apply_url=j.get("url_next_step"),
                    html=body, department=j.get("job_category"), team=(j.get("team") or {}).get("label") if isinstance(j.get("team"), dict) else j.get("team"),
                    country=j.get("country_code"), uid=uid("amazon", j["id"])), ensure_ascii=False) + "\n"); n += 1
            if len(jobs) < 100: break
        print("amazon", q, "->", n, flush=True)
    return n

# ---- Trudvsem (Russia) ------------------------------------------------------------------------
async def trudvsem(c, out):
    B = "http://opendata.trudvsem.ru/api/v1/vacancies"
    sem, seen, n = asyncio.Semaphore(CONC), set(), 0
    async def total(url, params):
        async with sem: d = await get_json(c, url, {**params, "limit": 1})
        return ((d or {}).get("meta") or {}).get("total") or 0
    async def pages(url, params, t):
        nonlocal n
        for p in range(min(100, -(-t // 100))):
            async with sem: d = await get_json(c, url, {**params, "offset": p, "limit": 100})
            vs = ((d or {}).get("results") or {}).get("vacancies") or []
            for w in vs:
                v = w.get("vacancy") or {}
                if not v.get("id") or v["id"] in seen: continue
                seen.add(v["id"])
                co, req = v.get("company") or {}, v.get("requirement") or {}
                addr = ((v.get("addresses") or {}).get("address") or [{}])[0].get("location")
                body = "".join(f"<h3>{h}</h3><p>{x}</p>" for h, x in [("Обязанности", v.get("duty")), ("Требования", v.get("requirements")),
                               ("Условия", v.get("conditions"))] if x)
                out.write(json.dumps(dict(src="trudvsem", slug=co.get("ogrn") or co.get("inn") or "", company=co.get("name"), ext_id=v["id"],
                    title=v.get("job-name"), location=(v.get("region") or {}).get("name"), address=(addr or "")[:300] or None,
                    posted=v.get("creation-date"), updated=v.get("date_modify"), url=v.get("vac_url"), html=body,
                    salary_min=v.get("salary_min"), salary_max=v.get("salary_max"), currency="RUB", employment_type=v.get("employment"),
                    schedule=v.get("schedule"), department=(v.get("category") or {}).get("specialisation"),
                    education=req.get("education"), experience=req.get("experience"), country="RU",
                    uid=uid("trudvsem", v["id"])), ensure_ascii=False) + "\n"); n += 1
            if len(vs) < 100: break
    async def region(code):
        url = f"{B}/region/{code}"
        t = await total(url, {})
        if not t: return
        if t <= 10000: await pages(url, {}, t)
        else:  # split by the day each vacancy was last modified
            day = dt.date.today()
            for back in range(0, 400):
                d0 = day - dt.timedelta(days=back)
                q = {"modifiedFrom": f"{d0}T00:00:00Z", "modifiedTo": f"{d0 + dt.timedelta(days=1)}T00:00:00Z"}
                tt = await total(url, q)
                if tt: await pages(url, q, tt)
        print("trudvsem region", code, t, "-> written", n, flush=True)
    await asyncio.gather(*(region(f"{i:02d}00000000000") for i in range(1, 100)))
    return n

# ---- Google (list pages embed every job's full text in their AF_initDataCallback 'ds:1' block) -------
async def google(c, out):
    import re
    B, n = "https://www.google.com/about/careers/applications/jobs/results", 0
    for page in range(1, 1000):
        r = None
        for a in range(5):
            try:
                r = await c.get(B, params={"page": page})
                if r.status_code == 200: break
            except httpx.HTTPError: pass
            await asyncio.sleep(3 * 2 ** a)
        m = re.search(r"AF_initDataCallback\(\{key: 'ds:1', hash: '[^']*', data:(.*?), sideChannel: \{\}\}\);</script>", r.text if r else "", re.S)
        jobs = (json.loads(m.group(1))[0] or []) if m else []
        for j in jobs:
            txt = lambda i: (j[i] or [None, None])[1] if isinstance(j[i], list) else None
            slug = re.sub(r"[^a-z0-9]+", "-", (j[1] or "").lower()).strip("-")
            body = "".join(f"<h3>{h}</h3>{x}" for h, x in [("About the job", txt(10)), ("Responsibilities", txt(3)), ("Qualifications", txt(4))] if x)
            out.write(json.dumps(dict(src="google", slug="google", company=j[7] or "Google", ext_id=j[0], title=j[1],
                location="; ".join(l[0] for l in (j[9] or [])), country=",".join(sorted({l[5] for l in (j[9] or []) if l[5]})),
                posted=dt.datetime.utcfromtimestamp(j[12][0]).isoformat() if j[12] else None,
                url=f"{B}/{j[0]}-{slug}", apply_url=j[2], html=body, uid=uid("google", j[0])), ensure_ascii=False) + "\n"); n += 1
        if len(jobs) < 20: break
        await asyncio.sleep(0.5)
    return n

# ---- Apple (search pages list 20 jobs; each detail page embeds the full posting) -------------------
async def apple(c, out):
    import re
    B, sem, n = "https://jobs.apple.com/en-us", asyncio.Semaphore(CONC), 0
    def hydration(t):
        m = re.search(r'window\.__staticRouterHydrationData\s*=\s*JSON\.parse\((".*?")\);', t, re.S)
        return json.loads(json.loads(m.group(1)))["loaderData"] if m else {}
    async def page(url, params=None):
        for a in range(5):
            async with sem:
                try:
                    r = await c.get(url, params=params)
                    if r.status_code == 200: return hydration(r.text)
                    if r.status_code == 404: return {}
                except (httpx.HTTPError, ValueError): pass
            await asyncio.sleep(3 * 2 ** a)
        return {}
    first = (await page(f"{B}/search", {"page": 1})).get("search") or {}
    total = first.get("totalRecords") or 0
    lists = [first] + [(await page(f"{B}/search", {"page": p})).get("search") or {} for p in range(2, -(-total // 20) + 1)]
    items = {j["positionId"]: j for s in lists for j in s.get("searchResults") or [] if j.get("positionId")}
    print("apple:", total, "listed,", len(items), "distinct", flush=True)
    async def one(pid, j):
        nonlocal n
        url = f"{B}/details/{pid}/{j.get('transformedPostingTitle', '')}"
        d = ((await page(url)).get("jobDetails") or {}).get("jobsData") or {}
        body = "".join(f"<h3>{h}</h3><p>{x}</p>" for h, x in [("Summary", d.get("jobSummary") or j.get("jobSummary")), ("Description", d.get("description")),
                       ("Minimum qualifications", d.get("minimumQualifications")), ("Preferred qualifications", d.get("preferredQualifications"))] if x)
        locs = j.get("locations") or []
        out.write(json.dumps(dict(src="apple", slug="apple", company="Apple", ext_id=pid, title=j.get("postingTitle"),
            location="; ".join(", ".join(filter(None, [l.get("city"), l.get("stateProvince"), l.get("countryName")])) for l in locs),
            posted=j.get("postDateInGMT") or d.get("postDateInGMT"), url=url, html=body, team=(j.get("team") or {}).get("teamName"),
            remote=j.get("homeOffice"), uid=uid("apple", pid)), ensure_ascii=False) + "\n"); n += 1
    await asyncio.gather(*(one(p, j) for p, j in items.items()))
    return n

# ---- Gupy (Brazil's largest ATS; its public job portal covers every client company) ----------------
async def gupy(c, out):
    B = "https://portal.gupy.io/api/job-search"
    companies, off = [], 0
    while True:
        d = await get_json(c, f"{B}/job-companies", {"limit": 1000, "offset": off, "sortBy": "company", "sortOrder": "asc"})
        rows = (d or {}).get("data") or []
        companies += [r["careerPageName"] for r in rows if r.get("careerPageName")]
        if len(rows) < 1000: break
        off += 1000
    companies = list(dict.fromkeys(companies))
    print("gupy:", len(companies), "companies", flush=True)
    sem, seen, n = asyncio.Semaphore(CONC), set(), 0
    async def company(name):
        nonlocal n
        for off in range(0, 10000, 100):
            async with sem: d = await get_json(c, f"{B}/jobs", {"careerPageName": name, "limit": 100, "offset": off})
            rows = (d or {}).get("data") or []
            for j in rows:
                if j["id"] in seen: continue
                seen.add(j["id"])
                out.write(json.dumps(dict(src="gupy", slug=name.lower(), company=j.get("careerPageName"), ext_id=j["id"], title=j.get("name"),
                    location=", ".join(filter(None, [j.get("city"), j.get("state"), j.get("country") or "Brasil"])), country="BR",
                    remote=j.get("workplaceType") == "remote", workplace=j.get("workplaceType"), employment_type=j.get("type"),
                    posted=j.get("publishedDate"), valid_through=j.get("applicationDeadline"), url=j.get("jobUrl"),
                    html=j.get("description"), uid=uid("gupy", j["id"])), ensure_ascii=False) + "\n"); n += 1
            if len(rows) < 100: break
    for i in range(0, len(companies), 50):
        await asyncio.gather(*(company(x) for x in companies[i:i + 50]))
        print("gupy", min(i + 50, len(companies)), "/", len(companies), "companies ->", n, flush=True)
    return n

# ---- United Nations Secretariat (careers.un.org) ---------------------------------------------------
async def un(c, out):
    U, n, page = "https://careers.un.org/api/public/opening/jo/list/filteredV2/en", 0, 0
    while True:
        r = await c.post(U, json={"filterConfig": {"keyword": ""}, "pagination": {"page": page, "itemPerPage": 100, "sortBy": "startDate", "sortDirection": -1}})
        rows = ((r.json() if r.status_code == 200 else {}).get("data") or {}).get("list") or []
        for j in rows:
            out.write(json.dumps(dict(src="un", slug="united-nations", company=(j.get("dept") or {}).get("name") or "United Nations",
                ext_id=j["jobId"], title=j.get("postingTitle") or j.get("jobTitle"),
                location="; ".join(d.get("description", "") for d in j.get("dutyStation") or []), posted=j.get("startDate"),
                valid_through=j.get("endDate"), url=f"https://careers.un.org/jobSearchDescription/{j['jobId']}?language=en",
                html=j.get("jobDescription"), department=(j.get("jf") or {}).get("Name"), level=(j.get("jl") or {}).get("code"),
                employment_type=(j.get("recrttype") or {}).get("name"), uid=uid("un", j["jobId"])), ensure_ascii=False) + "\n"); n += 1
        if len(rows) < 100: break
        page += 1
    return n

# ---- UN system job aggregator (onehr.un.org): all UN agencies, World Bank, IMF... Title, agency, duty
# station, closing date and a link to the agency's own posting; no description. ---------------------
async def unsystem(c, out):
    U, n, page = "https://onehr.un.org/ja/api/JobData/list", 0, 0
    while True:
        r = await c.post(U, json={"filter": "", "filterAttributes": {}, "sortByTitle": 1,
                                  "pagination": {"page": page, "itemPerPage": 100, "sortBy": "Title", "sortDirection": 1}})
        rows = (r.json() if r.status_code == 200 else {}).get("result") or []
        for j in rows:
            out.write(json.dumps(dict(src="unsystem", slug=(j.get("Department") or "").lower(), company=j.get("Department"),
                ext_id=j.get("JobAggregatorID"), title=j.get("Title"), location=(j.get("DutyStation") or "").replace("\n", " "),
                posted=j.get("InsertDate"), valid_through=j.get("EndDate"), url=j.get("Link"), html=None,
                department=j.get("JobNetwork"), level=j.get("Level"), uid=uid("unsystem", j.get("JobAggregatorID"))), ensure_ascii=False) + "\n"); n += 1
        if len(rows) < 100: break
        page += 1
    return n

SOURCES = dict(amazon=amazon, trudvsem=trudvsem, google=google, apple=apple, gupy=gupy, un=un, unsystem=unsystem)

async def main(names):
    async with httpx.AsyncClient(timeout=90, headers=UA, follow_redirects=True, limits=httpx.Limits(max_connections=max(100, CONC))) as c:
        for name in names:
            fn = f"raw/ats_jobs_{dt.date.today()}_{name}.jsonl"
            with open(fn, "a", encoding="utf-8") as out:  # re-runs append; combine drops repeats by uid
                n = await SOURCES[name](c, out)
            print(name, "done:", n, "jobs ->", fn, flush=True)

if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or list(SOURCES)))
