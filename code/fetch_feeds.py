"""Snapshot live jobs from public aggregator feeds (remote-job boards).
Usage:  python fetch_feeds.py [source ...]      # default: all sources
Writes feeds_<source>_YYYY-MM-DD.jsonl, same record schema as fetch_ats.py plus `company`.
Each feed is polite: one request at a time with a small delay. Attribution: these boards ask
that you link back to them when you show their jobs; keep `url` pointing at the board.
"""
import datetime as dt, hashlib, html, json, re, sys, time
import xml.etree.ElementTree as ET
import httpx

UA = {"User-Agent": "job-matching-research"}
TODAY = dt.date.today()

def rec(src, company, ext_id, title, location, remote, posted, url, body, **extra):
    r = dict(src=src, slug=(company or "").lower(), company=company, ext_id=str(ext_id), title=title,
             location=location, remote=remote, posted=posted, url=url, html=body, **extra)
    r["uid"] = hashlib.sha1(f"{src}:{r['ext_id']}".encode()).hexdigest()
    return r

def get(c, url, **kw):
    for attempt in range(6):
        try:
            r = c.get(url, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (attempt + 1)); continue
            return r
        except httpx.HTTPError:
            time.sleep(5 * (attempt + 1))
    return None

def himalayas(c):
    cursor, n = None, 0
    while True:
        p = {"limit": 20}
        if cursor: p["cursor"] = cursor
        r = get(c, "https://himalayas.app/jobs/api", params=p)
        if r is None or r.status_code != 200: break
        d = r.json()
        for j in d.get("jobs", []):
            loc = ", ".join(j.get("locationRestrictions") or []) or "Remote"
            yield rec("himalayas", j.get("companyName"), j.get("guid"), j.get("title"), loc, True,
                      j.get("pubDate"), j.get("applicationLink"), j.get("description"),
                      seniority=j.get("seniority"), employment_type=j.get("employmentType"),
                      salary_min=j.get("minSalary"), salary_max=j.get("maxSalary"), currency=j.get("currency"))
            n += 1
        cursor = d.get("nextCursor")
        if not cursor or not d.get("jobs"): break
        time.sleep(0.25)

def remotive(c):
    r = get(c, "https://remotive.com/api/remote-jobs")
    for j in r.json().get("jobs", []):
        yield rec("remotive", j.get("company_name"), j["id"], j.get("title"), j.get("candidate_required_location"),
                  True, j.get("publication_date"), j.get("url"), j.get("description"), salary=j.get("salary"))

def remoteok(c):
    r = get(c, "https://remoteok.com/api")
    for j in r.json()[1:]:  # first element is the legal notice
        yield rec("remoteok", j.get("company"), j.get("id"), j.get("position"), j.get("location") or "Remote",
                  True, j.get("date"), j.get("url"), j.get("description"),
                  salary_min=j.get("salary_min"), salary_max=j.get("salary_max"), tags=j.get("tags"))

def arbeitnow(c):
    url = "https://www.arbeitnow.com/api/job-board-api"
    while url:
        r = get(c, url)
        if r is None or r.status_code != 200: break
        d = r.json()
        for j in d.get("data", []):
            yield rec("arbeitnow", j.get("company_name"), j.get("slug"), j.get("title"), j.get("location"),
                      j.get("remote"), j.get("created_at"), j.get("url"), j.get("description"), tags=j.get("tags"))
        url = (d.get("links") or {}).get("next")
        time.sleep(0.5)

def jobicy(c):
    r = get(c, "https://jobicy.com/api/v2/remote-jobs", params={"count": 100})
    for j in r.json().get("jobs", []):
        yield rec("jobicy", j.get("companyName"), j.get("id"), j.get("jobTitle"), j.get("jobGeo"), True,
                  j.get("pubDate"), j.get("url"), j.get("jobDescription"), level=j.get("jobLevel"))

def workingnomads(c):
    r = get(c, "https://www.workingnomads.com/api/exposed_jobs/")
    for j in r.json():
        yield rec("workingnomads", j.get("company_name"), j.get("url"), j.get("title"), j.get("location"), True,
                  j.get("pub_date"), j.get("url"), j.get("description"), tags=j.get("tags"))

def weworkremotely(c):
    r = get(c, "https://weworkremotely.com/remote-jobs.rss")
    for it in ET.fromstring(r.content).iter("item"):
        t = it.findtext("title") or ""
        company, _, title = t.partition(": ")
        yield rec("weworkremotely", company, it.findtext("guid"), title or t, it.findtext("region"), True,
                  it.findtext("pubDate"), it.findtext("link"), it.findtext("description"))

def landingjobs(c):
    off = 0
    while True:
        r = get(c, "https://landing.jobs/api/v1/jobs", params={"limit": 50, "offset": off})
        if r is None or r.status_code != 200: break
        rows = r.json()
        if not rows: break
        for j in rows:
            locs = ", ".join(f"{l.get('city')}, {l.get('country_code')}" for l in j.get("locations") or [])
            body = "\n".join(filter(None, [j.get("role_description"), j.get("main_requirements"), j.get("nice_to_have")]))
            yield rec("landingjobs", str(j.get("company_id")), j["id"], j.get("title"), locs, j.get("remote"),
                      j.get("published_at"), j.get("url"), body, salary_min=j.get("gross_salary_low"),
                      salary_max=j.get("gross_salary_high"), currency=j.get("currency_code"), tags=j.get("skills"))
        off += 50
        time.sleep(0.5)

def eawork(c):
    """Community mirror of the 80,000 Hours job board (AI safety, policy, biosecurity, EA orgs)."""
    r = get(c, "https://backend.eawork.org/api/jobs/")
    for j in r.json():
        co = j.get("company") or {}
        loc = ", ".join((j.get("tags_city") or []) + (j.get("tags_region_country") or []))
        yield rec("eawork", co.get("name"), j.get("url_external") or j.get("title"), j.get("title"), loc,
                  any("remote" in t.lower() for t in j.get("tags_region_country") or []), j.get("posted_at"),
                  j.get("url_external"), j.get("description"), closes=j.get("closes_at"),
                  tags=(j.get("tags_area") or []) + (j.get("tags_skill") or []),
                  experience=j.get("tags_exp_required"), employment_type=j.get("tags_role_type"))

def govai(c):
    """Centre for the Governance of AI: open positions page links to one /post/ page per role."""
    base = "https://www.governance.ai"
    page = get(c, base + "/opportunities/open-positions").text
    for path in sorted(set(re.findall(r'href="(/post/[^"]+)"', page))):
        t = get(c, base + path).text
        title = html.unescape(re.sub(r"<[^>]+>", "", (re.search(r"<h1[^>]*>(.*?)</h1>", t, re.S) or re.search(r"<title>(.*?)</title>", t, re.S)).group(1))).strip()
        body = re.search(r'<div[^>]*class="[^"]*w-richtext[^"]*"[^>]*>(.*?)</div>\s*</div>', t, re.S)
        yield rec("govai", "GovAI", path, title, None, None, None, base + path, body.group(1) if body else t)
        time.sleep(0.5)

def hn_whoishiring(c):
    """Top-level comments of the latest monthly Hacker News 'Who is hiring?' thread (official HN Algolia API)."""
    stories = get(c, "https://hn.algolia.com/api/v1/search_by_date",
                  params={"tags": "story,author_whoishiring", "query": "who is hiring", "hitsPerPage": 5}).json()["hits"]
    story = next(s for s in stories if "who is hiring" in s["title"].lower())
    page = 0
    while True:
        d = get(c, "https://hn.algolia.com/api/v1/search", params={"tags": f"comment,story_{story['objectID']}",
                "hitsPerPage": 1000, "page": page}).json()
        for h in d["hits"]:
            if str(h.get("parent_id")) != str(story["objectID"]): continue  # replies, not postings
            text = h.get("comment_text") or ""
            first = html.unescape(re.sub(r"<[^>]+>", "", text.split("<p>")[0]))
            parts = [p.strip() for p in first.split("|")]
            yield rec("hn_whoishiring", parts[0] if parts else None, h["objectID"], first[:200],
                      parts[2] if len(parts) > 2 else None, "remote" in first.lower(), h.get("created_at"),
                      f"https://news.ycombinator.com/item?id={h['objectID']}", text)
        page += 1
        if page >= d.get("nbPages", 0): break

def probablygood(c):
    """Probably Good job board (impact roles: AI safety, global health, animal welfare...). Its public
    Airtable view https://airtable.com/appZANZAyzdYZvei2/shrRrac8lBnav6fey has a Download CSV button;
    save that as raw/probablygood_<date>.csv (newest file is used)."""
    import csv, glob
    files = sorted(glob.glob("raw/probablygood_*.csv"))
    if not files: raise FileNotFoundError("download the Airtable CSV to probablygood_<date>.csv first")
    for row in csv.DictReader(open(files[-1], encoding="utf-8-sig")):
        loc = row.get("Location(s)") or ", ".join(filter(None, [row.get("City / State"), row.get("Country")]))
        yield rec("probablygood", row.get("Organization"), row.get("Job URL") or row.get("Role"), row.get("Job Title"),
                  loc.strip('"'), row.get("Remote", "").startswith("1"), row.get("Date Added"), row.get("Job URL"),
                  row.get("Job Description"), salary=row.get("Salary Range"), deadline=row.get("Deadline"),
                  tags=[t for t in (row.get("Cause Area(s)", "") + "," + row.get("Skill Sets", "")).split(",") if t],
                  experience=row.get("Experience"), employment_type=row.get("Role Type"))

SOURCES = dict(himalayas=himalayas, remotive=remotive, remoteok=remoteok, arbeitnow=arbeitnow, jobicy=jobicy,
               workingnomads=workingnomads, weworkremotely=weworkremotely, landingjobs=landingjobs,
               eawork=eawork, govai=govai, hn_whoishiring=hn_whoishiring, probablygood=probablygood)

def main(names):
    with httpx.Client(timeout=60, headers=UA, follow_redirects=True) as c:
        for name in names:
            fn, n, t0 = f"raw/feeds_{name}_{TODAY}.jsonl", 0, time.time()
            try:
                with open(fn, "w", encoding="utf-8") as out:
                    for r in SOURCES[name](c):
                        out.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
                        if n % 5000 == 0: print(name, n, flush=True)
            except Exception as e:
                print(name, "ERROR", repr(e)[:200], flush=True)
            print(f"{name}: {n} jobs in {time.time()-t0:.0f}s -> {fn}", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:] or list(SOURCES))
