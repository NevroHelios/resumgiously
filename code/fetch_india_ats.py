"""Snapshot open jobs from ATS career portals popular with Indian startups and SMBs: Keka Hire, Freshteam, Zoho Recruit.
Usage:  python code/fetch_india_ats.py [config/cc_slugs.json] [--only keka,freshteam,zohorecruit] [--out FILE]
Default output: raw/ats_jobs_YYYY-MM-DD_india.jsonl.gz (same row schema as fetch_ats.py, so combine_jobs.py
picks it up with the other ats_jobs_* files).

Company slugs: the keka / freshteam / zohorecruit lists that code/cc_discover.py found in Common Crawl's URL index
(config/cc_slugs.json).

Endpoints (each one is what the vendor's own public careers page loads; robots.txt checked per host, with
Google-style longest-match rules, which Python's robotparser does not implement):
  keka         {s}.keka.com/careers/api/jobs/default/active        JSON list with full description HTML
               {s}.keka.com/careers/api/organization/default/careerportalinfo   company name
               robots.txt: "Disallow: /", "Allow: /careers", "Allow: /careers/"
  freshteam    {s}.freshteam.com/jobs  (list page) -> /jobs/{id}/{title}: schema.org JobPosting on each job page
               robots.txt: "Allow: /jobs", "Disallow: /"
  zohorecruit  {s}.zohorecruit.{com,in}/jobs/Careers  (list page: open jobs in a hidden input) ->
               /jobs/Careers/{id}: job record (with Job_Description) in the page's `var jobs = JSON.parse('...')`
               robots.txt: "Allow: /jobs/*", ..., "Disallow: /"
Zoho boards: at most ZOHO_MAX_JOBS job pages each. `internship` = title or job type says intern/trainee/apprentice.
Polite: at most 3 requests in flight per ATS, a short pause after each, backoff on 429/5xx; a host answering
401/403 is skipped (no block evasion). Only jobs listed on the live careers page are fetched (= open).
"""
import asyncio, datetime as dt, gzip, hashlib, html, json, os, re, sys
from urllib.parse import urlsplit
import httpx

UA = "job-matching-research"
CONC = int(os.environ.get("CONC", "3"))
PAUSE = 0.3

# ---- robots.txt, Google semantics (longest matching rule wins, Allow wins ties) ------------------------
_robots = {}

def _rules(txt):
    groups, cur, agents, out = [], None, [], []
    for line in txt.splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" not in line: continue
        k, v = (p.strip() for p in line.split(":", 1)); k = k.lower()
        if k == "user-agent":
            if cur is not None and cur[1]: cur = None
            if cur is None: cur = ([], []); groups.append(cur)
            cur[0].append(v.lower())
        elif k in ("allow", "disallow") and cur is not None:
            cur[1].append((k == "allow", v))
    mine = [g for g in groups if any(a != "*" and a in UA.lower() for a in g[0])] or [g for g in groups if "*" in g[0]]
    for g in mine: out += g[1]
    return out

def _match(rule, path):
    if not rule: return False
    rx = re.escape(rule).replace(r"\*", ".*")
    if rx.endswith(r"\$"): rx = rx[:-2] + "$"
    return re.match(rx, path) is not None

async def allowed(c, url):
    u = urlsplit(url); host = f"{u.scheme}://{u.netloc}"
    if host not in _robots:
        try:
            r = await c.get(host + "/robots.txt")
            _robots[host] = _rules(r.text) if r.status_code == 200 else []
        except httpx.HTTPError:
            _robots[host] = None  # unknown: do not crawl
    rules = _robots[host]
    if rules is None: return False
    path = u.path + (("?" + u.query) if u.query else "")
    best = max(((len(v), a) for a, v in rules if _match(v, path)), default=(0, True))
    return best[1]

class X:
    def __init__(self, c): self.c, self.sem = c, {a: asyncio.Semaphore(CONC) for a in FETCH}
    async def get(self, ats, url, **kw):
        if not await allowed(self.c, url): return None
        for attempt in range(5):
            async with self.sem[ats]:
                try: r = await self.c.get(url, follow_redirects=True, **kw)
                except httpx.HTTPError: r = None
                await asyncio.sleep(PAUSE)
            if r is not None and r.status_code != 429 and r.status_code < 500: return r
            wait = min(120, 5 * 2 ** attempt)
            if r is not None and (r.headers.get("retry-after") or "").isdigit(): wait = min(300, int(r.headers["retry-after"]))
            await asyncio.sleep(wait)
        return None

def ok(r): return r is not None and r.status_code == 200

# ---- Keka Hire ----------------------------------------------------------------------------------------
KEKA_JOBTYPE = {1: "Part Time", 2: "Full Time"}

async def keka(x, s):
    base = f"https://{s}.keka.com/careers"
    r = await x.get("keka", f"{base}/api/jobs/default/active")
    if not ok(r): return
    try: jobs = r.json()
    except ValueError: return
    if not jobs: return
    info = await x.get("keka", f"{base}/api/organization/default/careerportalinfo")
    try: company = info.json().get("name") if ok(info) else None
    except ValueError: company = None
    for j in jobs:
        locs = j.get("jobLocations") or []
        sal = j.get("salaryRange") or {}
        countries = sorted({l.get("countryCode") for l in locs if l.get("countryCode")})
        exp = j.get("experience")
        yield dict(ext_id=j["id"], company=company, title=j.get("title"),
                   location="; ".join(", ".join(filter(None, [l.get("name"), l.get("city"), l.get("countryName")])) for l in locs) or None,
                   country="; ".join(countries) or None,
                   remote=any("remote" in str(l.get("name", "")).lower() for l in locs) or None,
                   posted=j.get("publishedOn"), url=f"{base}/jobdetails/{j['id']}", html=j.get("description"),
                   department=j.get("departmentName"), employment_type=KEKA_JOBTYPE.get(j.get("jobType")),
                   salary_min=sal.get("minimum"), salary_max=sal.get("maximum"),
                   currency=sal.get("currency") if (sal.get("minimum") or sal.get("maximum")) else None,
                   experience=exp, job_number=j.get("jobNumber"), skills=j.get("skillNames") or None)

# ---- Freshteam ----------------------------------------------------------------------------------------
def jobposting(page):
    for blk in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', page, re.S):
        try: d = json.loads(blk)
        except ValueError: continue
        for it in d if isinstance(d, list) else d.get("@graph", [d]):
            if isinstance(it, dict) and it.get("@type") == "JobPosting": return it
    return {}

def jp_location(jp):
    locs = jp.get("jobLocation") or []
    out, cs = [], set()
    for l in locs if isinstance(locs, list) else [locs]:
        a = (l or {}).get("address") or {}
        if isinstance(a, str): out.append(a); continue
        c = a.get("addressCountry")
        if isinstance(c, dict): c = c.get("name")
        if c: cs.add(c)
        out.append(", ".join(v for v in [a.get("addressLocality"), a.get("addressRegion"), c] if isinstance(v, str) and v))
    return "; ".join(filter(None, out)) or None, "; ".join(sorted(cs)) or None

async def freshteam(x, s):
    base = f"https://{s}.freshteam.com"
    r = await x.get("freshteam", f"{base}/jobs")
    if not ok(r) or "freshteam" not in str(r.url): return
    cards = re.findall(r'<a href="(/jobs/[A-Za-z0-9_-]+/[^"]*)"([^>]*)>', r.text)
    meta = {}
    for href, attrs in cards:
        meta.setdefault(href, dict(re.findall(r'data-portal-([a-z-]+)="?([^" >]*)', attrs)))
    async def detail(href):
        p = await x.get("freshteam", base + html.unescape(href))
        jp = jobposting(p.text) if ok(p) else {}
        if not jp: return None
        org = jp.get("hiringOrganization") or {}
        loc, country = jp_location(jp)
        remote = str(jp.get("remote", "")).lower() == "true" or jp.get("jobLocationType") == "TELECOMMUTE" or \
            meta[href].get("remote-location") == "true"
        return dict(ext_id=href.split("/")[2], company=org.get("name") if isinstance(org, dict) else None,
                    title=jp.get("title"), location=loc, country=country, remote=remote, posted=jp.get("datePosted"),
                    url=base + href, html=jp.get("description"), employment_type=jp.get("employmentType"),
                    valid_through=jp.get("validThrough"), salary=jp.get("baseSalary"))
    for rec in await asyncio.gather(*(detail(h) for h in meta)):
        if rec: yield rec

# ---- Zoho Recruit -------------------------------------------------------------------------------------
_JS_ESC = re.compile(r"\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)", re.S)
_JS_MAP = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}

def js_string(s):
    """Decode the body of a single-quoted JavaScript string literal."""
    def rep(m):
        g = m.group(1)
        if len(g) > 1: return chr(int(g[1:], 16))
        return _JS_MAP.get(g, g)
    return _JS_ESC.sub(rep, s)

def zoho_record(page):
    m = re.search(r"var jobs = JSON\.parse\('(.*?)'\);", page, re.S)
    if not m: return {}
    try: d = json.loads(js_string(m.group(1)))
    except ValueError: return {}
    return d[0] if isinstance(d, list) and d else {}

def _num(v):
    try: return float(str(v).replace(",", "")) if v not in (None, "") else None
    except ValueError: return None

ZOHO_MAX_JOBS = 150  # each Zoho job page is ~1.7 MB; boards above this are mostly staffing agencies

async def zohorecruit(x, s):
    for tld in ("in", "com"):
        base = f"https://{s}.zohorecruit.{tld}"
        r = await x.get("zohorecruit", f"{base}/jobs/Careers")
        if not ok(r): continue
        m = re.search(r'<input type="hidden" value="([^"]*)" id="jobs"', r.text)
        if not m: continue
        try: listed = json.loads(html.unescape(m.group(1)))
        except ValueError: continue
        title = re.search(r"<title>([^<]*)</title>", r.text)
        portal = re.sub(r"^(jobs|careers)\s+(at|@)\s+", "", html.unescape(title.group(1)).strip(), flags=re.I) if title else None
        async def detail(j):
            p = await x.get("zohorecruit", f"{base}/jobs/Careers/{j['id']}")
            d = zoho_record(p.text) if ok(p) else {}
            d = {**j, **d}
            loc = ", ".join(str(v) for v in [d.get("City"), d.get("State"), d.get("Country")] if v)
            return dict(ext_id=j["id"], company=d.get("Client_Name") or d.get("Account_Name") or portal,
                        title=d.get("Posting_Title") or d.get("Job_Opening_Name"), location=loc or None,
                        country=d.get("Country"), remote=d.get("Remote_Job"), posted=d.get("Date_Opened"),
                        valid_through=d.get("Target_Date"), url=f"{base}/jobs/Careers/{j['id']}",
                        html=d.get("Job_Description"), employment_type=d.get("Job_Type"), department=d.get("Industry"),
                        salary=d.get("Salary"), experience=d.get("Work_Experience"),
                        skills=d.get("Required_Skills"), tld=tld)
        listed = [j for j in listed if isinstance(j, dict) and j.get("id")][:ZOHO_MAX_JOBS]
        for rec in await asyncio.gather(*(detail(j) for j in listed)):
            yield rec
        return  # found the portal on this TLD

INTERN = re.compile(r"\bintern(ship)?s?\b|\btrainee\b|\bapprentice", re.I)
FETCH = dict(keka=keka, freshteam=freshteam, zohorecruit=zohorecruit)

async def one(x, ats, slug, out, stats, boards):
    async with boards:
        n = 0
        try:
            async for rec in FETCH[ats](x, slug):
                rec = {"src": ats, "slug": slug, **rec}
                rec["internship"] = bool(INTERN.search(f"{rec.get('title') or ''} {rec.get('employment_type') or ''}"))
                rec["uid"] = hashlib.sha1(f"{ats}:{slug}:{rec['ext_id']}".encode()).hexdigest()
                out.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); n += 1
        except Exception as e:
            stats["errors"] = stats.get("errors", 0) + 1
            print("error", ats, slug, repr(e)[:200], flush=True)
        stats[f"{ats}_boards_ok" if n else f"{ats}_boards_empty"] = stats.get(f"{ats}_boards_ok" if n else f"{ats}_boards_empty", 0) + 1
        stats[f"{ats}_jobs"] = stats.get(f"{ats}_jobs", 0) + n
        stats["done"] = stats.get("done", 0) + 1
        if stats["done"] % 50 == 0: print(stats, flush=True)

async def main(path, only, fn):
    if os.path.exists(fn): sys.exit(f"{fn} exists; pass --out to write elsewhere")
    slugs = json.load(open(path))
    stats = {}
    async with httpx.AsyncClient(timeout=60, headers={"User-Agent": UA}) as c:
        x = X(c)
        boards = {a: asyncio.Semaphore(CONC) for a in FETCH}  # boards in progress per ATS
        with gzip.open(fn, "wt", encoding="utf-8") as out:
            await asyncio.gather(*(one(x, a, s, out, stats, boards[a]) for a in FETCH if not only or a in only
                                   for s in dict.fromkeys(slugs.get(a, []))))
    print(fn, json.dumps(stats, indent=1))

if __name__ == "__main__":
    a = sys.argv[1:]
    only = a[a.index("--only") + 1].split(",") if "--only" in a else None
    fn = a[a.index("--out") + 1] if "--out" in a else f"raw/ats_jobs_{dt.date.today()}_india.jsonl.gz"
    path = next((v for v in a if v.endswith(".json")), "config/cc_slugs.json")
    asyncio.run(main(path, only, fn))
