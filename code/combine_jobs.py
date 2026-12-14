"""Merge every fetched snapshot into ONE normalized, de-duplicated corpus file and report counts before and after dedup.
Usage:  python code/combine_jobs.py [YYYY-MM-DD] [--raw-dir DIR] [--out-dir DIR]
        defaults: date = today, raw dir = raw/, out dir = corpus/
Reads   <raw>/*.jsonl or *.jsonl.gz  (the per-source files the fetchers write)
Writes  <out>/jobs_corpus_<date>.jsonl.gz   one JSON object per line, schema below
        <out>/jobs_corpus_<date>_counts.json raw / unique / dropped counts per source

Priority when the same job appears twice (the earlier copy is kept): employer ATS and employer career sites,
then public employment portals, then job-board feeds and sitemaps, then career pages, then scraped job
boards (JobSpy) last. Dedup: same `uid` first, then the same job on two sources, keyed on normalized
(company, title, location); Unicode-aware, so Japanese, Russian, etc. titles are compared correctly.

`description` is plain text converted from the source HTML (paragraphs, headings and "- " bullets kept);
the original HTML stays in the gzipped raw/ files.
Record schema (every source mapped onto it; anything else the source gave is kept under `extra`):
  uid, source, source_type, company, title, location, country, remote, posted, updated, valid_through,
  url, apply_url, description, employment_type, department, salary_min, salary_max, salary_currency,
  language, restricted, extra
`restricted` is true for rows scraped from job boards whose terms forbid scraping (Indeed, LinkedIn,
Glassdoor, Naukri via JobSpy): fine for internal testing, not for shipping.
"""
import collections, datetime as dt, glob, gzip, html, json, os, re, sys

# src -> source_type. See DATA_SOURCES.md for where each one comes from.
SOURCE_TYPE = {
    **{s: "employer_ats" for s in ("greenhouse greenhouse_eu lever lever_eu ashby smartrecruiters workable recruitee breezy "
                                    "rippling gem personio workday oracle_hcm bamboohr darwinbox icims paylocity adp ukg hrmos "
                                    "softgarden teamtailor jobvite gupy keka freshteam zohorecruit").split()},
    **{s: "employer_site" for s in ("amazon google apple").split()},
    **{s: "intergovernmental" for s in ("un unsystem").split()},
    **{s: "public_employment_portal" for s in ("eures trudvsem").split()},
    **{s: "job_board_feed" for s in ("himalayas remotive remoteok arbeitnow jobicy workingnomads weworkremotely landingjobs "
                                      "hn_whoishiring unstop").split()},
    **{s: "impact_job_board" for s in ("eawork probablygood govai").split()},
    **{s: "job_board_site" for s in ("cutshort naturecareers charityjob idealist").split()},
    "careerpage": "org_career_page",
    **{s: "job_board_scraped" for s in ("indeed linkedin glassdoor naukri yc").split()},
}
FILE_ORDER = ["ats_jobs_", "feeds_", "sitemap_", "careerpages_", "boards_jobspy_", "boards_yc_"]  # priority order
CORE = {"uid", "src", "company", "title", "location", "country", "remote", "posted", "updated", "valid_through", "url",
        "apply_url", "html", "description", "employment_type", "department", "salary_min", "salary_max", "currency",
        "language", "tos_restricted", "slug", "ext_id"}

def norm(s):
    return re.sub(r"[\W_]+", "", str(s or "").casefold())

_BLOCK = re.compile(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>")
_BREAK = re.compile(r"(?i)<br\s*/?>|</(p|div|li|ul|ol|h[1-6]|tr|section|article|blockquote)>")
_ITEM = re.compile(r"(?i)<li[^>]*>")
_HEAD = re.compile(r"(?i)<h[1-6][^>]*>")
_TAG = re.compile(r"<[^>]+>")

def html_to_text(s):
    """Job description HTML -> plain text that keeps paragraphs, headings and bullet points."""
    if not s: return None
    s = str(s)
    if "&lt;" in s and "<" not in s[:200]: s = html.unescape(s)  # some APIs (Greenhouse) send escaped HTML
    if "<" in s:
        s = _BLOCK.sub(" ", s)
        s = _ITEM.sub("\n- ", s); s = _HEAD.sub("\n\n", s); s = _BREAK.sub("\n", s)
        s = _TAG.sub(" ", s)
    s = html.unescape(s).replace("\xa0", " ")
    lines = [re.sub(r"[ \t\r\f\v]+", " ", l).strip() for l in s.split("\n")]
    s = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return s or None

def opener(fn):
    return gzip.open(fn, "rt", encoding="utf-8") if fn.endswith(".gz") else open(fn, encoding="utf-8")

def normalize(r):
    src = r.get("src", "?")
    company = r.get("company") or str(r.get("slug") or "").split("|")[0] or None
    extra = {k: v for k, v in r.items() if k not in CORE and v not in (None, "", [], {})}
    if r.get("slug"): extra["board"] = r["slug"]
    if r.get("ext_id") is not None: extra["source_job_id"] = r["ext_id"]
    return dict(uid=r.get("uid"), source=src, source_type=SOURCE_TYPE.get(src, "other"), company=company,
                title=r.get("title"), location=r.get("location"), country=r.get("country"), remote=r.get("remote"),
                posted=r.get("posted"), updated=r.get("updated"), valid_through=r.get("valid_through"),
                url=r.get("url"), apply_url=r.get("apply_url"), description=html_to_text(r.get("html") or r.get("description")),
                employment_type=r.get("employment_type"), department=r.get("department"),
                salary_min=r.get("salary_min"), salary_max=r.get("salary_max"), salary_currency=r.get("currency") or r.get("salary_currency"),
                language=r.get("language"), restricted=bool(r.get("tos_restricted")), extra=extra or None)

def main(day, raw_dir, out_dir):
    files = []
    for prefix in FILE_ORDER:
        files += sorted(f for f in glob.glob(os.path.join(raw_dir, f"{prefix}*")) if day in f and ".jsonl" in f)
    if not files: sys.exit(f"no snapshots for {day} in {raw_dir}")
    os.makedirs(out_dir, exist_ok=True)
    seen_uid, seen_key = set(), set()
    raw, kept, dropped_uid, dropped_xsrc, per_type = (collections.Counter() for _ in range(5))
    restricted_kept, bad_lines = 0, 0
    out_fn = os.path.join(out_dir, f"jobs_corpus_{day}.jsonl.gz")
    with gzip.open(out_fn, "wt", encoding="utf-8", compresslevel=6) as out:
        for fn in files:
            for line in opener(fn):
                try: r = json.loads(line)
                except ValueError: bad_lines += 1; continue  # a line cut off when a fetch was stopped
                src = r.get("src", "?"); raw[src] += 1
                company = r.get("company") or str(r.get("slug", "")).split("|")[0]
                key = (norm(company), norm(r.get("title")), norm(r.get("location")))
                if r.get("uid") in seen_uid: dropped_uid[src] += 1; continue
                if key[1] and key in seen_key: dropped_xsrc[src] += 1; continue  # no title: no key-based match
                seen_uid.add(r.get("uid"))
                if key[1]: seen_key.add(key)
                rec = normalize(r)
                out.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                kept[src] += 1; per_type[rec["source_type"]] += 1; restricted_kept += rec["restricted"]
            print("  read", fn, flush=True)
    total_raw, total_kept = sum(raw.values()), sum(kept.values())
    print(f"{out_fn}\n  BEFORE dedup (raw rows fetched): {total_raw:,}\n  AFTER dedup (unique jobs):       {total_kept:,}"
          f"\n  removed: {sum(dropped_uid.values()):,} exact repeats, {sum(dropped_xsrc.values()):,} same job on another source"
          f"\n  unique jobs from scraped job boards (restricted, internal only): {restricted_kept:,}"
          f"\n  unreadable (cut-off) lines skipped: {bad_lines:,}")
    print(f"  {'source':22} {'raw':>10} {'unique':>10}")
    for k, v in raw.most_common(): print(f"  {k:22} {v:>10,} {kept[k]:>10,}")
    json.dump(dict(day=day, raw_total=total_raw, unique_total=total_kept, restricted_unique=restricted_kept,
                   by_source_type=per_type, raw=raw, unique=kept, dropped_same_uid=dropped_uid,
                   dropped_cross_source=dropped_xsrc, input_files=[os.path.basename(f) for f in files]),
              open(os.path.join(out_dir, f"jobs_corpus_{day}_counts.json"), "w"), indent=1)

if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    day = next((x for x in a if re.fullmatch(r"\d{4}-\d{2}-\d{2}", x)), str(dt.date.today()))
    main(day, opt("--raw-dir", "raw"), opt("--out-dir", "corpus"))
