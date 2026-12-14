"""Snapshot every open internship and job on Unstop (unstop.com, India's student/fresher opportunity platform).
Usage:  python code/fetch_unstop.py [--out FILE]        (run from the project root)
Default output: raw/feeds_unstop_YYYY-MM-DD.jsonl.gz (same row schema as fetch_ats.py / fetch_feeds.py).

Source: the public search API the site's own listing pages use,
  https://unstop.com/api/public/opportunity/search-result?opportunity={internships|jobs}&oppstatus=open&page=N
robots.txt: "Allow: /internship/", "Allow: /job/", "Allow: /api/public/*" (checked at start; the run stops if
that changes). Every list item already carries the full description HTML (`details`), so no per-job requests.
One request at a time with a 1 s pause. Kept: status LIVE and deadline not passed. Postings whose applications go
to the employer's own site have regn_open=0 in the list; for those the public detail endpoint
/api/public/competition/{id} is read to confirm listing_status Live / closed_at empty and to get that apply link.
"""
import datetime as dt, gzip, hashlib, json, os, sys, time
import httpx

UA = "job-matching-research"
API = "https://unstop.com/api/public/opportunity/search-result"
PER_PAGE = 50
WORK_MODE = {"wfh": "remote", "in_office": "onsite", "hybrid": "hybrid", "field_work": "onsite", "on_field": "onsite"}

def robots_ok(c):
    txt = c.get("https://unstop.com/robots.txt").text
    # Google-style longest match: "/api/public/*" (Allow) beats "/api/*" (Disallow). Python's robotparser
    # does not implement wildcards or longest-match, so check the explicit lines.
    block = txt.split("User-agent: *", 1)[1].split("User-agent:", 1)[0] if "User-agent: *" in txt else ""
    return "Allow: /api/public/*" in block

def get(c, params, url=API):
    for attempt in range(5):
        try:
            r = c.get(url, params=params)
        except httpx.HTTPError:
            r = None
        if r is not None and r.status_code == 200: return r.json()
        if r is not None and r.status_code == 404: return None
        if r is not None and r.status_code in (401, 403):
            sys.exit(f"unstop answered {r.status_code}: stopping (no block evasion)")
        time.sleep(5 * 2 ** attempt)
    return None

def as_list(v):
    if v is None: return []
    return v if isinstance(v, list) else [v]

def location(it):
    out = []
    for l in as_list(it.get("locations")):
        if isinstance(l, dict):
            out.append(", ".join(filter(None, [l.get("city"), l.get("state"), l.get("country")])))
        elif isinstance(l, str): out.append(l)
    if not out:
        for l in as_list((it.get("jobDetail") or {}).get("locations")):
            out.append(l if isinstance(l, str) else (l or {}).get("city") or "")
    return "; ".join(dict.fromkeys(filter(None, out)))

def country(it):
    cs = {l.get("country") for l in as_list(it.get("locations")) if isinstance(l, dict) and l.get("country")}
    if not cs or cs == {"India"}: return "IN"
    return "; ".join(sorted(cs))

def row(it, kind, apply_url=None):
    jd = it.get("jobDetail") or {}
    if not isinstance(jd, dict): jd = {}
    org = it.get("organisation") or {}
    mode = WORK_MODE.get(jd.get("type"), jd.get("type"))
    timing = (jd.get("timing") or "").replace("_", " ")
    is_intern = it.get("subtype") == "internships" or kind == "internships"
    emp = ("Internship" + (f", {timing}" if timing else "")) if is_intern else (timing.title() or None)
    regn = it.get("regnRequirements") or {}
    filters = [f.get("name") for f in as_list(it.get("filters")) if isinstance(f, dict)]
    skills = [s.get("skill_name") or s.get("skill") for s in as_list(it.get("required_skills")) if isinstance(s, dict)]
    funcs = [w.get("name") for w in as_list(it.get("workfunction")) if isinstance(w, dict)]
    salary_min, salary_max = jd.get("min_salary"), jd.get("max_salary")
    if jd.get("not_disclosed"): salary_min = salary_max = None
    rec = dict(src="unstop", slug=(org.get("public_url") or "").removeprefix("c/") or str(it.get("organization_id")),
               ext_id=it["id"], company=org.get("name"), title=it.get("title"), location=location(it) or None,
               country=country(it), remote=mode == "remote", work_mode=mode, hybrid=mode == "hybrid",
               posted=regn.get("start_regn_dt") or it.get("approved_date"), updated=it.get("updated_at"),
               valid_through=regn.get("end_regn_dt") or it.get("end_date"),
               url=it.get("seo_url") or f"https://unstop.com/{it.get('public_url')}", html=it.get("details"), apply_url=apply_url,
               employment_type=emp, internship=is_intern, department=", ".join(funcs) or None,
               salary_min=salary_min, salary_max=salary_max,
               currency="INR" if (salary_min or salary_max) and "rupee" in str(jd.get("currency")) else
               (jd.get("currency") if salary_min or salary_max else None),
               salary_period=jd.get("pay_in") if salary_min or salary_max else None,
               paid=jd.get("paid_unpaid"), min_experience=jd.get("min_experience"),
               max_experience=jd.get("max_experience"), eligibility=filters or None, skills=skills or None)
    rec["uid"] = hashlib.sha1(f"unstop:{it['id']}".encode()).hexdigest()
    return rec

def main(fn):
    if os.path.exists(fn): sys.exit(f"{fn} exists; pass --out to write elsewhere")
    stats, seen = dict(listed=0, written=0, skipped_closed=0, dup=0, external_apply=0), set()
    now = dt.datetime.now(dt.timezone.utc)
    with httpx.Client(timeout=60, headers={"User-Agent": UA}) as c:
        if not robots_ok(c): sys.exit("robots.txt no longer allows /api/public/: stopping")
        with gzip.open(fn, "wt", encoding="utf-8") as out:
            for kind in ("internships", "jobs"):
                page, last = 1, 1
                while page <= last:
                    d = get(c, dict(opportunity=kind, page=page, per_page=PER_PAGE, oppstatus="open"))
                    if not d: print("giving up on", kind, "page", page, flush=True); break
                    d = d.get("data") or {}
                    last = d.get("last_page") or 1
                    for it in d.get("data") or []:
                        stats["listed"] += 1
                        if it["id"] in seen: stats["dup"] += 1; continue
                        seen.add(it["id"])
                        end = (it.get("regnRequirements") or {}).get("end_regn_dt") or it.get("end_date")
                        try: past = bool(end) and dt.datetime.fromisoformat(end) < now
                        except ValueError: past = False
                        if it.get("status") != "LIVE" or past: stats["skipped_closed"] += 1; continue
                        apply_url = None
                        if not it.get("regn_open"):  # external application link, or closed: ask the detail endpoint
                            time.sleep(1)
                            co = ((get(c, None, f"https://unstop.com/api/public/competition/{it['id']}") or {})
                                  .get("data") or {}).get("competition") or {}
                            if co.get("closed_at") or str(co.get("listing_status", "")).lower() != "live" or not co.get("regn_url"):
                                stats["skipped_closed"] += 1; continue
                            apply_url = co["regn_url"]; stats["external_apply"] += 1
                        out.write(json.dumps(row(it, kind, apply_url), ensure_ascii=False, default=str) + "\n"); stats["written"] += 1
                    print(kind, "page", page, "/", last, stats, flush=True)
                    page += 1; time.sleep(1)
    print(fn, stats)

if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[a.index("--out") + 1] if "--out" in a else f"raw/feeds_unstop_{dt.date.today()}.jsonl.gz")
