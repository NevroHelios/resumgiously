"""Long tail: organisations that post jobs only on their own website (no ATS), e.g. apartresearch.com/careers.
Usage:  python fetch_careerpages.py [extra_careers_url ...]
Seeds: careers pages implied by job URLs in feeds_eawork_*.jsonl and feeds_probablygood_*.jsonl (impact orgs:
AI safety, policy, biosecurity, global health...), minus hosts we already fetch through an ATS, plus a short
SEED list and any URLs passed on the command line. For each careers page we follow links that sit under the
same path and read the schema.org JobPosting block, or fall back to the page's <h1>/<title> and main text.
Obeys robots.txt; a few requests in flight. Writes careerpages_YYYY-MM-DD.jsonl.
"""
import asyncio, collections, datetime as dt, glob, hashlib, html, json, re, sys, urllib.robotparser
from urllib.parse import urljoin, urlparse
import httpx
from fetch_sitemaps import jobposting, location

UA = "job-matching-research"
SEED = ["https://apartresearch.com/careers", "https://www.governance.ai/opportunities/open-positions",
        "https://www.lensacademy.org/about", "https://far.ai/careers", "https://www.redwoodresearch.org/careers",
        "https://metr.org/careers", "https://www.safe.ai/careers", "https://epoch.ai/careers",
        "https://www.matsprogram.org/", "https://sparai.org/", "https://www.bluedot.org/join-us",
        "https://securebio.org/careers", "https://www.nti.org/about/careers/", "https://www.longtermresilience.org/careers"]
ATS_HOSTS = re.compile(r"greenhouse\.io|lever\.co|ashbyhq\.com|workable\.com|smartrecruiters\.com|recruitee\.com|breezy\.hr|"
                       r"personio\.|rippling\.com|gem\.com|myworkdayjobs\.com|icims\.com|bamboohr\.com|teamtailor\.com|"
                       r"jobvite\.com|paylocity\.com|ultipro\.com|adp\.com|oraclecloud\.com|notion\.site|google\.com|airtable\.com|"
                       r"linkedin\.com|indeed\.com|typeform\.com|forms\.|80000hours\.org|idealist\.org")
JOBWORD = re.compile(r"/(careers?|jobs?|opportunit(?:y|ies)|positions?|vacanc(?:y|ies)|join(?:-us)?|work-with-us|hiring|open-roles?)(/|$)", re.I)
NOT_JOB = re.compile(r"\.(pdf|jpg|png|svg|css|js)$|/(tag|category|page|blog|news|team|about)/|#|mailto:|tel:", re.I)

def seeds_from_feeds():
    pages = collections.OrderedDict()
    for fn in glob.glob("raw/feeds_eawork_*.jsonl") + glob.glob("raw/feeds_probablygood_*.jsonl"):
        for l in open(fn, encoding="utf-8"):
            u = json.loads(l).get("url") or ""
            p = urlparse(u)
            if not p.netloc or ATS_HOSTS.search(p.netloc): continue
            m = JOBWORD.search(p.path)
            base = f"{p.scheme}://{p.netloc}{p.path[:m.end(1) + 1]}" if m else f"{p.scheme}://{p.netloc}/careers"
            pages[base.rstrip("/")] = None
    return list(pages)

def text_of(page):
    page = re.sub(r"(?is)<(script|style|nav|header|footer|noscript)[^>]*>.*?</\1>", " ", page)
    main = re.search(r"(?is)<(main|article)[^>]*>(.*?)</\1>", page)
    t = re.sub(r"<[^>]+>", " ", main.group(2) if main else page)
    return re.sub(r"\s+", " ", html.unescape(t)).strip()

async def main(extra):
    seeds = list(dict.fromkeys(SEED + extra + seeds_from_feeds()))
    print(len(seeds), "careers pages to visit", flush=True)
    fn, robots, n, stats = f"raw/careerpages_{dt.date.today()}.jsonl", {}, 0, collections.Counter()
    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(timeout=30, follow_redirects=True, headers={"User-Agent": UA}) as c:
        async def get(u):
            host = urlparse(u).scheme + "://" + urlparse(u).netloc
            if host not in robots:
                rp = urllib.robotparser.RobotFileParser()
                try: rp.parse((await c.get(host + "/robots.txt")).text.splitlines())
                except httpx.HTTPError: rp.parse([])
                robots[host] = rp
            if not robots[host].can_fetch(UA, u): stats["robots_blocked"] += 1; return None
            async with sem:
                try:
                    r = await c.get(u)
                    return r if r.status_code == 200 and "html" in r.headers.get("content-type", "") else None
                except httpx.HTTPError:
                    return None
        with open(fn, "w", encoding="utf-8") as out:
            async def visit(seed):
                nonlocal n
                r = await get(seed)
                if r is None: stats["seed_failed"] += 1; return
                base = str(r.url).rstrip("/")
                bp = urlparse(base)
                links = []
                for h in re.findall(r'href="([^"]+)"', r.text):
                    u = urljoin(base + "/", html.unescape(h)).split("#")[0].rstrip("/")
                    p = urlparse(u)
                    if p.netloc == bp.netloc and p.path.startswith(bp.path + "/") and not NOT_JOB.search(u) and len(p.path) > len(bp.path) + 3:
                        links.append(u)
                links = list(dict.fromkeys(links))[:200]
                stats["seeds_ok"] += 1
                async def job(u):
                    nonlocal n
                    p = await get(u)
                    if p is None: return
                    jp = jobposting(p.text)
                    if jp:
                        org = jp.get("hiringOrganization") or {}
                        rec = dict(title=jp.get("title"), company=org.get("name") if isinstance(org, dict) else None,
                                   location=location(jp), posted=jp.get("datePosted"), html=jp.get("description"),
                                   valid_through=jp.get("validThrough"), employment_type=jp.get("employmentType"), has_jobposting=True)
                    else:
                        h1 = re.search(r"(?is)<h1[^>]*>(.*?)</h1>", p.text) or re.search(r"(?is)<title>(.*?)</title>", p.text)
                        body = text_of(p.text)
                        if not h1 or len(body) < 400: return
                        rec = dict(title=re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", h1.group(1)))).strip()[:200],
                                   company=bp.netloc.replace("www.", ""), location=None, posted=None, html=body[:20000],
                                   has_jobposting=False)
                    rec.update(src="careerpage", slug=bp.netloc.replace("www.", ""), ext_id=u, url=u, remote=None,
                               uid=hashlib.sha1(f"careerpage:{u}".encode()).hexdigest())
                    out.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); n += 1
                await asyncio.gather(*(job(u) for u in links))
            for i in range(0, len(seeds), 50):
                await asyncio.gather(*(visit(s) for s in seeds[i:i + 50]))
                print(f"{min(i + 50, len(seeds))}/{len(seeds)} careers pages, {n} job pages", dict(stats), flush=True)
    print(fn, n, "job pages", dict(stats))

if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
