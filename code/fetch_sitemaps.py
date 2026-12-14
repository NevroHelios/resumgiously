"""Crawl job sites that publish job sitemaps and embed schema.org JobPosting data in each job page.
Usage:  python fetch_sitemaps.py [site ...]          # default: every site in SITES
Writes sitemap_<site>_YYYY-MM-DD.jsonl (same schema as the other fetchers).

Rules: obeys robots.txt for every URL; few requests in flight per site; skips postings older than
max_age_days or past their validThrough date, since sitemaps keep closed jobs around. Sites that
answer scripts with 403 (Foundit, Hiring Cafe) are not crawled: no block evasion.
Add a site with one SITES entry: the job sitemap URL(s) and a regex that job URLs match.
"""
import asyncio, datetime as dt, gzip, hashlib, json, os, re, sys, urllib.robotparser
import httpx

UA = "job-matching-research"
SITES = {
    "cutshort": dict(sitemaps=["https://cutshort.io/sitemap_jobs.xml"], job=r"https://cutshort\.io/job/",
                     concurrency=4, max_age_days=60),
    # research / academic
    "naturecareers": dict(sitemaps=["https://www.nature.com/naturecareers/sitemapindex.xml"],
                          job=r"https://www\.nature\.com/naturecareers/job/", concurrency=3, max_age_days=120),
    # nonprofit / charity
    "charityjob": dict(sitemaps=["https://www.charityjob.co.uk/sitemap.xml"],
                       job=r"https://www\.charityjob\.co\.uk/jobs/[^/]+/[^/]+/\d+", concurrency=3, max_age_days=90),
    "idealist": dict(sitemaps=["https://www.idealist.org/sitemap.xml"],
                     job=r"https://www\.idealist\.org/[a-z]{2}/[a-z-]*(?:job|internship|volunteer)[a-z-]*/", concurrency=3, max_age_days=90),
}

def jobposting(page):
    for blk in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', page, re.S):
        try: d = json.loads(blk)
        except ValueError: continue
        for it in d if isinstance(d, list) else d.get("@graph", [d]):
            if isinstance(it, dict) and it.get("@type") == "JobPosting": return it
    return {}

def location(jp):
    locs = jp.get("jobLocation") or []
    out = []
    for l in locs if isinstance(locs, list) else [locs]:
        a = (l or {}).get("address") or {}
        if isinstance(a, str): out.append(a); continue
        out.append(", ".join(v for v in [a.get("addressLocality"), a.get("addressRegion"), a.get("addressCountry")]
                             if isinstance(v, str) and v and v != "UNAVAILABLE"))
    return "; ".join(filter(None, out))

def parse_date(s):
    try: return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).replace(tzinfo=None)
    except (ValueError, TypeError): return None

async def sitemap_urls(c, url, job_rx, depth=0):
    r = await c.get(url)
    b = r.content
    if b[:2] == b"\x1f\x8b": b = gzip.decompress(b)
    locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", b.decode("utf-8", "replace"))
    out = [u for u in locs if re.match(job_rx, u)]
    if depth < 2:
        for sub in [u for u in locs if re.search(r"\.xml(\.gz)?$", u)]:
            out += await sitemap_urls(c, sub, job_rx, depth + 1)
    return out

async def crawl(name, cfg):
    fn, now = f"raw/sitemap_{name}_{dt.date.today()}.jsonl", dt.datetime.utcnow()
    stats = dict(urls=0, robots_blocked=0, no_jobposting=0, too_old=0, expired=0, kept=0, errors=0)
    async with httpx.AsyncClient(timeout=40, follow_redirects=True, headers={"User-Agent": UA}) as c:
        host = re.match(r"https?://[^/]+", cfg["sitemaps"][0]).group(0)
        robots = urllib.robotparser.RobotFileParser()
        robots.parse((await c.get(host + "/robots.txt")).text.splitlines())
        urls = []
        for sm in cfg["sitemaps"]:
            urls += await sitemap_urls(c, sm, cfg["job"])
        urls = list(dict.fromkeys(urls)); stats["urls"] = len(urls)
        print(name, len(urls), "job urls in sitemaps", flush=True)
        sem = asyncio.Semaphore(int(os.environ.get("CONC", cfg.get("concurrency", 4))))
        have = set()
        if os.path.exists(fn):  # resume: skip pages already fetched
            for l in open(fn, encoding="utf-8"):
                try: have.add(json.loads(l)["url"])
                except ValueError: pass
        urls = [u for u in urls if u not in have]
        print(name, len(have), "already fetched,", len(urls), "to go", flush=True)
        with open(fn, "a", encoding="utf-8") as out:
            async def one(u):
                if not robots.can_fetch(UA, u): stats["robots_blocked"] += 1; return
                async with sem:
                    for attempt in range(4):
                        try:
                            r = await c.get(u)
                        except httpx.HTTPError:
                            r = None
                        if r is not None and r.status_code != 429 and r.status_code < 500: break
                        await asyncio.sleep(5 * 2 ** attempt)
                    await asyncio.sleep(0.2)
                if r is None or r.status_code != 200: stats["errors"] += 1; return
                jp = jobposting(r.text)
                if not jp: stats["no_jobposting"] += 1; return
                posted, until = parse_date(jp.get("datePosted")), parse_date(jp.get("validThrough"))
                if until and until < now: stats["expired"] += 1; return
                if posted and (now - posted).days > cfg.get("max_age_days", 60): stats["too_old"] += 1; return
                org = jp.get("hiringOrganization") or {}
                ident = jp.get("identifier") or {}
                rec = dict(src=name, company=org.get("name") if isinstance(org, dict) else org,
                           ext_id=(ident.get("value") if isinstance(ident, dict) else None) or u,
                           title=jp.get("title"), location=location(jp), remote=jp.get("jobLocationType") == "TELECOMMUTE",
                           posted=jp.get("datePosted"), url=u, html=jp.get("description"),
                           employment_type=jp.get("employmentType"), valid_through=jp.get("validThrough"),
                           salary=jp.get("baseSalary"), skills=jp.get("skills"))
                rec["slug"] = (rec["company"] or "").lower()
                rec["uid"] = hashlib.sha1(f"{name}:{rec['ext_id']}".encode()).hexdigest()
                out.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); stats["kept"] += 1
                done = sum(stats[k] for k in ("robots_blocked", "no_jobposting", "too_old", "expired", "kept", "errors"))
                if done % 2000 == 0: print(name, done, "/", len(urls), stats, flush=True)
            for i in range(0, len(urls), 2000):
                await asyncio.gather(*(one(u) for u in urls[i:i + 2000]))
    print(name, "done ->", fn, stats, flush=True)

if __name__ == "__main__":
    for n in sys.argv[1:] or list(SITES):
        asyncio.run(crawl(n, SITES[n]))
