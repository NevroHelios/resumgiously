"""Snapshot every open job (with full JD) from public ATS job boards.
Usage:  pip install httpx
        python code/fetch_ats.py config/ats_slugs.json [--only greenhouse,lever] [--out FILE]   (run from the project root)
Default output: raw/ats_jobs_YYYY-MM-DD.jsonl (refuses to overwrite an existing file).
Run it once a day; diff two snapshots by `uid` to get opened/closed jobs.

ats_slugs.json maps an ATS name to a list of board slugs. Workday slugs are "tenant|wdN|site",
e.g. "nvidia|wd5|NVIDIAExternalCareerSite" for https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite.
Every record: src, slug, ext_id, title, location, remote, posted, url, html, uid (+ a few ATS extras).
"""
import asyncio, datetime as dt, hashlib, html, json, os, re, sys
import xml.etree.ElementTree as ET
import httpx

# Requests in flight per ATS. Workday's job API is not throttled per client (its web pages are),
# and requests spread over thousands of tenant hosts.
# Greenhouse's public API rate-limits per client, so it gets fewer slots.
CONCURRENCY = dict(greenhouse=6, lever=16, ashby=16, smartrecruiters=8, workable=2, recruitee=8,
                   breezy=8, rippling=8, gem=8, personio=8, workday=16, lever_eu=8,
                   oracle_hcm=8, bamboohr=8, darwinbox=8, icims=32, paylocity=8, adp=8, ukg=8,
                   hrmos=8, softgarden=8, teamtailor=8, jobvite=8)
if os.environ.get("CONC"):  # one number for every ATS, e.g. CONC=64
    CONCURRENCY = {k: int(os.environ["CONC"]) for k in CONCURRENCY}
SHARED_HOST = dict(greenhouse_eu="greenhouse")  # same API host, so same slots

def J(r):
    return r.json() if r is not None and r.status_code == 200 else None

class Ctx:
    def __init__(self, client):
        self.client, self.sem = client, {a: asyncio.Semaphore(n) for a, n in CONCURRENCY.items()}
        for a, b in SHARED_HOST.items(): self.sem[a] = self.sem[b]

    async def req(self, ats, method, url, **kw):
        """One request under the ATS's concurrency cap, with backoff on 429/5xx (honours Retry-After)."""
        for attempt in range(8):
            async with self.sem[ats]:
                try:
                    r = await self.client.request(method, url, **kw)
                except httpx.HTTPError:
                    r = None
            if r is not None and r.status_code != 429 and r.status_code < 500:
                return r
            wait = min(120, 3 * 2 ** attempt)
            if r is not None and (r.headers.get("retry-after") or "").isdigit():
                wait = min(300, int(r.headers["retry-after"]))
            await asyncio.sleep(wait)
        return None

# ---- original three -------------------------------------------------------------------------
async def greenhouse(x, s, host="boards-api.greenhouse.io", ats="greenhouse"):
    d = J(await x.req(ats, "GET", f"https://{host}/v1/boards/{s}/jobs?content=true"))
    for j in (d or {}).get("jobs", []):
        yield dict(ext_id=j["id"], title=j.get("title"), location=(j.get("location") or {}).get("name"),
                   posted=j.get("first_published"), updated=j.get("updated_at"),
                   url=j.get("absolute_url"), html=j.get("content"))

async def lever(x, s, host="api.lever.co", ats="lever"):
    d = J(await x.req(ats, "GET", f"https://{host}/v0/postings/{s}?mode=json"))
    for j in d or []:
        c = j.get("categories") or {}
        yield dict(ext_id=j["id"], title=j.get("text"), location=c.get("location"),
                   workplace=j.get("workplaceType"), posted=j.get("createdAt"), url=j.get("hostedUrl"),
                   html=(j.get("descriptionPlain") or "") + "\n" +
                   "\n".join(l.get("text", "") + ": " + l.get("content", "") for l in j.get("lists", [])))

async def ashby(x, s):
    d = J(await x.req("ashby", "GET", f"https://api.ashbyhq.com/posting-api/job-board/{s}?includeCompensation=true"))
    for j in (d or {}).get("jobs", []):
        yield dict(ext_id=j["id"], title=j.get("title"), location=j.get("location"),
                   remote=j.get("isRemote"), posted=j.get("publishedAt"), url=j.get("jobUrl"),
                   html=j.get("descriptionPlain") or j.get("descriptionHtml"))

# EU-hosted boards: Lever has its own API host; Greenhouse EU boards are served by the main API.
def greenhouse_eu(x, s): return greenhouse(x, s, "boards-api.greenhouse.io", "greenhouse_eu")  # no separate EU API host
def lever_eu(x, s): return lever(x, s, "api.eu.lever.co", "lever_eu")

# ---- added ----------------------------------------------------------------------------------
async def smartrecruiters(x, s):
    base, off, posts = f"https://api.smartrecruiters.com/v1/companies/{s}/postings", 0, []
    while True:
        d = J(await x.req("smartrecruiters", "GET", base, params={"limit": 100, "offset": off}))
        if not d or not d.get("content"): break
        posts += d["content"]; off += 100
        if off >= d.get("totalFound", 0): break
    async def detail(p):  # the list has no description; one call per posting
        d = J(await x.req("smartrecruiters", "GET", f"{base}/{p['id']}")) or {}
        secs = (d.get("jobAd") or {}).get("sections") or {}
        body = "\n\n".join(f"{v.get('title', '')}\n{v.get('text', '')}" for v in secs.values() if isinstance(v, dict))
        loc = p.get("location") or {}
        return dict(ext_id=p["id"], title=p.get("name"), location=loc.get("fullLocation") or
                    ", ".join(filter(None, [loc.get("city"), loc.get("region"), loc.get("country")])),
                    remote=loc.get("remote"), hybrid=loc.get("hybrid"), posted=p.get("releasedDate"),
                    url=d.get("postingUrl") or f"https://jobs.smartrecruiters.com/{s}/{p['id']}", html=body,
                    company=(p.get("company") or {}).get("name"),
                    seniority=(p.get("experienceLevel") or {}).get("label"),
                    employment_type=(p.get("typeOfEmployment") or {}).get("label"))
    for r in await asyncio.gather(*(detail(p) for p in posts)):
        yield r

async def workable(x, s):
    d = J(await x.req("workable", "GET", f"https://apply.workable.com/api/v1/widget/accounts/{s}?details=true"))
    for j in (d or {}).get("jobs", []):
        loc = ", ".join(filter(None, [j.get("city"), j.get("state"), j.get("country")]))
        yield dict(ext_id=j.get("shortcode"), title=j.get("title"), location=loc, remote=j.get("telecommuting"),
                   posted=j.get("published_on") or j.get("created_at"), url=j.get("url") or j.get("shortlink"),
                   html=j.get("description"), company=d.get("name"), employment_type=j.get("employment_type"))

async def recruitee(x, s):
    d = J(await x.req("recruitee", "GET", f"https://{s}.recruitee.com/api/offers/"))
    for j in (d or {}).get("offers", []):
        loc = j.get("location") or ", ".join(filter(None, [j.get("city"), j.get("state_name"), j.get("country")]))
        yield dict(ext_id=j["id"], title=j.get("title"), location=loc, remote=j.get("remote"), hybrid=j.get("hybrid"),
                   posted=j.get("published_at"), url=j.get("careers_url"),
                   html=(j.get("description") or "") + "\n" + (j.get("requirements") or ""),
                   company=j.get("company_name"), employment_type=j.get("employment_type_code"),
                   salary=j.get("salary"))

async def breezy(x, s):
    d = J(await x.req("breezy", "GET", f"https://{s}.breezy.hr/json?verbose=true"))
    for j in d or []:
        loc = j.get("location") or {}
        yield dict(ext_id=j["id"], title=j.get("name"), location=loc.get("name"), remote=loc.get("is_remote"),
                   posted=j.get("published_date"), url=j.get("url"), html=j.get("description"),
                   company=(j.get("company") or {}).get("name"), salary=j.get("salary"),
                   employment_type=(j.get("type") or {}).get("name"))

async def rippling(x, s):
    items, page = [], 0
    while True:
        d = J(await x.req("rippling", "GET", f"https://ats.rippling.com/api/v2/board/{s}/jobs", params={"page": page}))
        if not d or not d.get("items"): break
        items += d["items"]; page += 1
        if page >= d.get("totalPages", 0): break
    async def detail(j):
        d = J(await x.req("rippling", "GET", f"https://api.rippling.com/platform/api/ats/v1/board/{s}/jobs/{j['id']}")) or {}
        desc = d.get("description") or {}
        body = "\n".join(v for v in desc.values() if isinstance(v, str)) if isinstance(desc, dict) else str(desc)
        return dict(ext_id=j["id"], title=j.get("name"), location="; ".join(l.get("name", "") for l in j.get("locations") or []),
                    posted=d.get("createdOn"), url=j.get("url"), html=body, employment_type=(d.get("employmentType") or {}).get("label")
                    if isinstance(d.get("employmentType"), dict) else d.get("employmentType"))
    for r in await asyncio.gather(*(detail(j) for j in items)):
        yield r

async def gem(x, s):
    d = J(await x.req("gem", "GET", f"https://api.gem.com/job_board/v0/{s}/job_posts/"))
    for j in d or []:
        yield dict(ext_id=j["id"], title=j.get("title"), location=(j.get("location") or {}).get("name"),
                   workplace=j.get("location_type"), posted=j.get("first_published_at"), url=j.get("absolute_url"),
                   html=j.get("content_plain") or j.get("content"), employment_type=j.get("employment_type"))

async def personio(x, s):
    r = await x.req("personio", "GET", f"https://{s}.jobs.personio.de/xml")
    if r is None or r.status_code != 200: return
    for p in ET.fromstring(r.content).iter("position"):
        body = "\n\n".join(f"{d.findtext('name') or ''}\n{d.findtext('value') or ''}" for d in p.iter("jobDescription"))
        pid = p.findtext("id")
        yield dict(ext_id=pid, title=p.findtext("name"), location=p.findtext("office"), posted=p.findtext("createdAt"),
                   url=f"https://{s}.jobs.personio.de/job/{pid}", html=body, seniority=p.findtext("seniority"),
                   employment_type=p.findtext("employmentType"), company=p.findtext("subcompany"))

async def workday(x, s):
    tenant, pod, site = s.split("|")
    base = f"https://{tenant}.{pod}.myworkdayjobs.com/wday/cxs/{tenant}/{site}"
    posts, off = [], 0
    while True:
        d = J(await x.req("workday", "POST", f"{base}/jobs", json={"limit": 20, "offset": off, "searchText": "", "appliedFacets": {}}))
        if not d or not d.get("jobPostings"): break
        posts += d["jobPostings"]; off += 20
        if off >= d.get("total", 0) or off >= 10000: break
    async def detail(p):
        d = J(await x.req("workday", "GET", base + p["externalPath"])) or {}
        info = d.get("jobPostingInfo") or {}
        return dict(ext_id=info.get("jobReqId") or p["externalPath"], title=p.get("title"),
                    location=info.get("location") or p.get("locationsText"), remote=info.get("remoteType"),
                    posted=info.get("startDate") or p.get("postedOn"),
                    url=info.get("externalUrl") or f"https://{tenant}.{pod}.myworkdayjobs.com/{site}{p['externalPath']}",
                    html=info.get("jobDescription"), employment_type=info.get("timeType"),
                    company=(d.get("hiringOrganization") or {}).get("name"))
    for r in await asyncio.gather(*(detail(p) for p in posts)):
        yield r

async def oracle_hcm(x, s):
    """Oracle Recruiting Cloud candidate site. Slug "host|siteNumber", e.g. "acme-ibwwjb|CX_1"."""
    host, site = s.split("|")
    api = f"https://{host}.fa.ocs.oraclecloud.com/hcmRestApi/resources/latest"
    reqs, off = [], 0
    while True:
        d = J(await x.req("oracle_hcm", "GET", f"{api}/recruitingCEJobRequisitions", params={
            "onlyData": "true", "expand": "requisitionList.secondaryLocations",
            "finder": f"findReqs;siteNumber={site},limit=200,offset={off},sortBy=POSTING_DATES_DESC"}))
        item = ((d or {}).get("items") or [{}])[0]
        page = item.get("requisitionList") or []
        reqs += page; off += len(page)
        if not page or off >= (item.get("TotalJobsCount") or 0) or off >= 5000: break
    async def detail(q):
        d = J(await x.req("oracle_hcm", "GET", f"{api}/recruitingCEJobRequisitionDetails", params={
            "expand": "all", "onlyData": "true", "finder": f'ById;Id="{q["Id"]}",siteNumber={site}'}))
        it = ((d or {}).get("items") or [{}])[0]
        body = "\n\n".join(filter(None, [it.get("ExternalDescriptionStr"), it.get("ExternalResponsibilitiesStr"),
                                          it.get("ExternalQualificationsStr"), it.get("CorporateDescriptionStr")]))
        return dict(ext_id=q["Id"], title=q.get("Title"), location=q.get("PrimaryLocation"),
                    workplace=q.get("WorkplaceType"), posted=q.get("PostedDate"),
                    url=f"https://{host}.fa.ocs.oraclecloud.com/hcmUI/CandidateExperience/en/sites/{site}/job/{q['Id']}",
                    html=body or q.get("ShortDescriptionStr"), company=it.get("LegalEmployer"))
    for r in await asyncio.gather(*(detail(q) for q in reqs)):
        yield r

async def bamboohr(x, s):
    d = J(await x.req("bamboohr", "GET", f"https://{s}.bamboohr.com/careers/list"))
    async def detail(j):
        d = J(await x.req("bamboohr", "GET", f"https://{s}.bamboohr.com/careers/{j['id']}/detail")) or {}
        o = (d.get("result") or {}).get("jobOpening") or {}
        loc = j.get("location") or {}
        return dict(ext_id=j["id"], title=j.get("jobOpeningName"), remote=j.get("isRemote"),
                    location=", ".join(filter(None, [loc.get("city"), loc.get("state"), loc.get("addressCountry")])),
                    posted=o.get("datePosted"), url=o.get("jobOpeningShareUrl") or f"https://{s}.bamboohr.com/careers/{j['id']}",
                    html=o.get("description"), employment_type=j.get("employmentStatusLabel"),
                    salary=o.get("compensation"), experience=o.get("minimumExperience"))
    for r in await asyncio.gather(*(detail(j) for j in (d or {}).get("result", []))):
        yield r

async def darwinbox(x, s):
    """Darwinbox (common with Indian employers)."""
    base, jobs, page = f"https://{s}.darwinbox.in/ms/candidateapi/job", [], 1
    while True:
        d = J(await x.req("darwinbox", "GET", base, params={"page": page, "limit": 50}))
        got = ((d or {}).get("message") or {}).get("jobs") or []
        jobs += got; page += 1
        if not got or len(jobs) >= (d["message"].get("jobscount") or 0) or page > 100: break
    async def detail(j):
        d = J(await x.req("darwinbox", "GET", f"{base}/{j['id']}")) or {}
        o = (((d.get("message") or {}).get("job")) or [{}])[0]
        return dict(ext_id=j["id"], title=j.get("title") or j.get("designation_display_name"),
                    location="; ".join(j.get("tool_tip_locations") or []) or j.get("officelocation_show_arr"),
                    posted=j.get("created_on"), url=f"https://{s}.darwinbox.in/ms/candidate/careers/{j['id']}",
                    html=o.get("jd") or o.get("job_description"), experience=o.get("experience"),
                    employment_type=j.get("emp_type"), department=j.get("department"))
    for r in await asyncio.gather(*(detail(j) for j in jobs)):
        yield r

def jobposting(page_html):
    """The schema.org JobPosting block a page embeds for search engines, or {}."""
    for blk in re.findall(r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>', page_html, re.S):
        try: d = json.loads(blk)
        except ValueError: continue
        for item in d if isinstance(d, list) else d.get("@graph", [d]):
            if isinstance(item, dict) and item.get("@type") == "JobPosting": return item
    return {}

def jp_location(jp):
    locs = jp.get("jobLocation") or []
    out = []
    for l in locs if isinstance(locs, list) else [locs]:
        a = (l or {}).get("address") or {}
        out.append(", ".join(v for v in [a.get("addressLocality"), a.get("addressRegion"), a.get("addressCountry")]
                             if v and v != "UNAVAILABLE"))
    return "; ".join(filter(None, out))

async def icims(x, s):
    """iCIMS has no public API. List jobs from the career site's search pages (and sitemap), then read
    the JobPosting block each job page embeds for search engines."""
    base, urls = f"https://{s}.icims.com", {}
    rx = re.compile(r'https://[a-z0-9-]+\.icims\.com/jobs/(\d+)/[^"?#<]*?/job')
    for pr in range(200):
        r = await x.req("icims", "GET", f"{base}/jobs/search", params={"ss": 1, "in_iframe": 1, "pr": pr})
        if r is None or r.status_code != 200: break
        found = {m.group(1): m.group(0) for m in rx.finditer(r.text)}
        if not set(found) - set(urls): break
        urls.update(found)
    r = await x.req("icims", "GET", f"{base}/sitemap.xml")
    if r is not None and r.status_code == 200:
        urls.update({m.group(1): m.group(0) for m in rx.finditer(r.text)} | urls)
    async def detail(jid, u):
        r = await x.req("icims", "GET", u, params={"in_iframe": 1})
        jp = jobposting(r.text) if r is not None and r.status_code == 200 else {}
        if not jp: return None
        org = jp.get("hiringOrganization") or {}
        return dict(ext_id=jid, title=jp.get("title"), location=jp_location(jp), posted=jp.get("datePosted"),
                    url=u, html=jp.get("description"), company=org.get("name") if isinstance(org, dict) else None,
                    employment_type=jp.get("employmentType"), remote=jp.get("jobLocationType") == "TELECOMMUTE",
                    valid_through=jp.get("validThrough"))
    for fut in asyncio.as_completed([detail(j, u) for j, u in urls.items()]):  # write each job as it arrives
        r = await fut
        if r: yield r

# ---- US payroll/HR suites (common with mid-size US employers) -----------------------------------
async def paylocity(x, s):
    """Slug is the company GUID. The job list (with descriptions) is embedded as window.pageData."""
    r = await x.req("paylocity", "GET", f"https://recruiting.paylocity.com/recruiting/jobs/All/{s}")
    m = re.search(r"window\.pageData\s*=\s*(\{.*?\});\s*\n", r.text, re.S) if r is not None and r.status_code == 200 else None
    if not m: return
    d = json.loads(m.group(1))
    async def detail(j):  # the list's Description is usually empty; the detail page has a JobPosting block
        u = f"https://recruiting.paylocity.com/Recruiting/Jobs/Details/{j['JobId']}"
        body = j.get("Description")
        if not body:
            r = await x.req("paylocity", "GET", u)
            body = jobposting(r.text).get("description") if r is not None and r.status_code == 200 else None
        loc = j.get("JobLocation") or {}
        return dict(ext_id=j["JobId"], title=j.get("JobTitle"), remote=j.get("IsRemote"),
                    location=j.get("LocationName") or ", ".join(filter(None, [loc.get("City"), loc.get("State"), loc.get("Country")])),
                    posted=j.get("PublishedDate"), url=u, html=body, department=j.get("HiringDepartment"),
                    company=d.get("CompanyName"))
    for r in await asyncio.gather(*(detail(j) for j in d.get("Jobs") or [])):
        yield r

async def adp(x, s):
    """ADP Workforce Now career center. Slug is the cid GUID."""
    api = "https://workforcenow.adp.com/mascsr/default/careercenter/public/events/staffing/v1/job-requisitions"
    hdr, reqs, skip = {"Accept": "application/json"}, [], 0
    while True:
        d = J(await x.req("adp", "GET", api, params={"cid": s, "lang": "en_US", "$top": 100, "$skip": skip}, headers=hdr))
        page = (d or {}).get("jobRequisitions") or []
        reqs += page; skip += 100
        if not page or skip >= ((d or {}).get("meta") or {}).get("totalNumber", 0): break
    async def detail(q):
        d = J(await x.req("adp", "GET", f"{api}/{q['itemID']}", params={"cid": s, "lang": "en_US"}, headers=hdr)) or {}
        locs = []
        for l in q.get("requisitionLocations") or []:
            a = (l.get("address") or {})
            locs.append(", ".join(filter(None, [a.get("cityName"), (a.get("countrySubdivisionLevel1") or {}).get("codeValue"),
                                                 (a.get("country") or {}).get("codeValue") if isinstance(a.get("country"), dict) else a.get("countryCode")])))
        return dict(ext_id=q["itemID"], title=q.get("requisitionTitle"), location="; ".join(filter(None, locs)),
                    posted=q.get("postDate"), html=d.get("requisitionDescription"),
                    url=f"https://workforcenow.adp.com/mascsr/default/mdf/recruitment/recruitment.html?cid={s}&jobId={q['itemID']}",
                    salary=q.get("payGradeRange"))
    for r in await asyncio.gather(*(detail(q) for q in reqs)):
        yield r

async def ukg(x, s):
    """UKG (UltiPro) recruiting. Slug "TENANT|board-guid"."""
    ten, board = s.split("|")
    base, opps, skip = f"https://recruiting.ultipro.com/{ten}/JobBoard/{board}", [], 0
    while True:
        d = J(await x.req("ukg", "POST", f"{base}/JobBoardView/LoadSearchResults", json={"opportunitySearch": {
            "Top": 50, "Skip": skip, "QueryString": "", "OrderBy": [], "Filters": []}}))
        page = (d or {}).get("opportunities") or []
        opps += page; skip += 50
        if not page or skip >= (d or {}).get("totalCount", 0): break
    async def detail(o):
        r = await x.req("ukg", "GET", f"{base}/OpportunityDetail", params={"opportunityId": o["Id"]})
        jp = jobposting(r.text) if r is not None and r.status_code == 200 else {}
        locs = "; ".join(", ".join(filter(None, [(l.get("Address") or {}).get("City"),
                                                   ((l.get("Address") or {}).get("State") or {}).get("Code"),
                                                   ((l.get("Address") or {}).get("Country") or {}).get("Code")]))
                         for l in o.get("Locations") or [])
        return dict(ext_id=o["Id"], title=o.get("Title"), location=locs or jp_location(jp), posted=o.get("PostedDate"),
                    url=f"{base}/OpportunityDetail?opportunityId={o['Id']}", html=jp.get("description") or o.get("BriefDescription"),
                    employment_type="Full time" if o.get("FullTime") else "Part time", remote=o.get("JobLocationType"))
    for r in await asyncio.gather(*(detail(o) for o in opps)):
        yield r

# ---- career sites with no API: list page -> job links -> each job page's JobPosting block ---------
LINKCRAWL = {  # ats: (list page URL, regex for job links on it)
    "hrmos": ("https://hrmos.co/pages/{s}/jobs", r'href="(https://hrmos\.co/pages/[^/"]+/jobs/[^"?#]+)"'),   # Japan
    "softgarden": ("https://{s}.softgarden.io/", r'href="([^"]*/job/\d+/[^"]+)"'),                          # Germany
    "teamtailor": ("https://{s}.teamtailor.com/jobs", r'href="([^"]*/jobs/\d+-[^"?#]+)"'),                  # Nordics/EU
    "jobvite": ("https://jobs.jobvite.com/{s}/jobs", r'href="(/[^/"]+/job/[A-Za-z0-9]+)"'),                 # US
}

def make_linkcrawl(ats):
    list_tpl, rx = LINKCRAWL[ats]
    async def fetch(x, s):
        from urllib.parse import urljoin
        list_url = list_tpl.format(s=s)
        r = await x.req(ats, "GET", list_url, follow_redirects=True)
        if r is None or r.status_code != 200: return
        links = list(dict.fromkeys(urljoin(str(r.url), html.unescape(l)) for l in re.findall(rx, r.text)))
        async def detail(u):
            p = await x.req(ats, "GET", u, follow_redirects=True)
            jp = jobposting(p.text) if p is not None and p.status_code == 200 else {}
            if not jp: return None
            org = jp.get("hiringOrganization") or {}
            ident = jp.get("identifier") or {}
            iv = str(ident.get("value") or "") if isinstance(ident, dict) else ""
            if iv.startswith("http") or "#" in iv: iv = ""  # e.g. softgarden puts the employer's id here, same on every job
            return dict(ext_id=iv or u.split("?")[0],
                        title=jp.get("title"), location=jp_location(jp), posted=jp.get("datePosted"), url=u,
                        html=jp.get("description"), company=org.get("name") if isinstance(org, dict) else None,
                        employment_type=jp.get("employmentType"), remote=jp.get("jobLocationType") == "TELECOMMUTE",
                        valid_through=jp.get("validThrough"), salary=jp.get("baseSalary"))
        for rec in await asyncio.gather(*(detail(u) for u in links)):
            if rec: yield rec
    return fetch

FETCH = dict(greenhouse=greenhouse, greenhouse_eu=greenhouse_eu, lever=lever, lever_eu=lever_eu, ashby=ashby, smartrecruiters=smartrecruiters, workable=workable,
             recruitee=recruitee, breezy=breezy, rippling=rippling, gem=gem, personio=personio, workday=workday,
             oracle_hcm=oracle_hcm, bamboohr=bamboohr, darwinbox=darwinbox, icims=icims,
             paylocity=paylocity, adp=adp, ukg=ukg, **{a: make_linkcrawl(a) for a in LINKCRAWL})

# ATSes whose adapter crawls many pages per site: run only this many sites at once, so each site
# finishes (and writes its rows) instead of every site advancing a little at a time.
BOARDS_AT_ONCE = dict(icims=24)

async def one(x, ats, slug, out, stats):
    if ats in BOARDS_AT_ONCE:
        x.boards = getattr(x, "boards", {})
        sem = x.boards.setdefault(ats, asyncio.Semaphore(BOARDS_AT_ONCE[ats]))
        async with sem:
            return await one_board(x, ats, slug, out, stats)
    return await one_board(x, ats, slug, out, stats)

async def one_board(x, ats, slug, out, stats):
    n = 0
    try:
        async for rec in FETCH[ats](x, slug):
            rec = {"src": ats, "slug": slug, **rec}
            rec["uid"] = hashlib.sha1(f"{ats}:{slug}:{rec['ext_id']}".encode()).hexdigest()
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
            stats["rows_written"] = stats.get("rows_written", 0) + 1
    except Exception as e:
        stats["errors"] = stats.get("errors", 0) + 1
    key = f"{ats}_{'ok' if n else 'empty'}"
    stats[key] = stats.get(key, 0) + 1
    stats[f"{ats}_jobs"] = stats.get(f"{ats}_jobs", 0) + n
    stats["jobs"] = stats.get("jobs", 0) + n
    stats["boards_done"] = stats.get("boards_done", 0) + 1
    if stats["boards_done"] % 500 == 0:
        print(stats["boards_done"], "boards finished,", stats.get("rows_written", 0), "rows written", flush=True)

async def main(path, only, fn):
    slugs = json.load(open(path))
    if os.path.exists(fn):
        sys.exit(f"{fn} exists; pass --out to write elsewhere")
    stats, limits = {}, httpx.Limits(max_connections=int(os.environ.get("MAXCONN", "1000")), max_keepalive_connections=200)
    async with httpx.AsyncClient(timeout=60, limits=limits, headers={"User-Agent": "job-matching-research"}) as client:
        x = Ctx(client)
        with open(fn, "w", encoding="utf-8") as out:
            await asyncio.gather(*(one(x, a, s, out, stats) for a, ss in slugs.items()
                                   if a in FETCH and (not only or a in only) for s in ss))
    print(fn, json.dumps(stats, indent=1))

if __name__ == "__main__":
    a = sys.argv[1:]
    only = a[a.index("--only") + 1].split(",") if "--only" in a else None
    fn = a[a.index("--out") + 1] if "--out" in a else f"raw/ats_jobs_{dt.date.today()}.jsonl"
    path = next((v for v in a if v.endswith(".json")), "config/ats_slugs.json")
    asyncio.run(main(path, only, fn))
