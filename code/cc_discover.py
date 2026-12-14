"""Discover ATS job-board slugs from Common Crawl's URL index, without its (often overloaded) index server.
Usage:  python cc_discover.py [CRAWL_ID ...] [--only ats1,ats2]   # default: the latest crawl, all targets
Writes cc_slugs.json ({ats: [slug, ...]}) and cc_counts.json (how many URLs each ATS/host family had).

How: cluster.idx lists the first URL key (SURT form, e.g. "io,greenhouse,boards)/stripe") of every
compressed block of the index. For each ATS host prefix we fetch only the blocks covering it, with
HTTP range requests on data.commoncrawl.org, and pull the company slug out of each URL.
"""
import bisect, gzip, json, os, re, sys, collections
import httpx

BASE = "https://data.commoncrawl.org/cc-index/collections/{c}/indexes/"
UA = {"User-Agent": "job-matching-research"}

# SURT prefix -> (ats, regex on the original URL giving the slug)
TARGETS = [
    ("io,greenhouse,boards)/", "greenhouse", r"boards\.greenhouse\.io/(?:embed/job_board\?for=)?([A-Za-z0-9_-]+)"),
    ("io,greenhouse,job-boards)/", "greenhouse", r"job-boards\.greenhouse\.io/([A-Za-z0-9_-]+)"),
    ("io,greenhouse,eu,boards)/", "greenhouse_eu", r"boards\.eu\.greenhouse\.io/([A-Za-z0-9_-]+)"),
    ("io,greenhouse,eu,job-boards)/", "greenhouse_eu", r"job-boards\.eu\.greenhouse\.io/([A-Za-z0-9_-]+)"),
    ("co,lever,jobs)/", "lever", r"jobs\.lever\.co/([A-Za-z0-9_.-]+)"),
    ("co,lever,eu,jobs)/", "lever_eu", r"jobs\.eu\.lever\.co/([A-Za-z0-9_.-]+)"),
    ("com,ashbyhq,jobs)/", "ashby", r"jobs\.ashbyhq\.com/([^/?#]+)"),
    ("com,workable,apply)/", "workable", r"apply\.workable\.com/([A-Za-z0-9_-]+)"),
    ("com,smartrecruiters,jobs)/", "smartrecruiters", r"jobs\.smartrecruiters\.com/([A-Za-z0-9_-]+)"),
    ("com,smartrecruiters,careers)/", "smartrecruiters", r"careers\.smartrecruiters\.com/([A-Za-z0-9_-]+)"),
    ("com,recruitee,", "recruitee", r"//([a-z0-9-]+)\.recruitee\.com"),
    ("hr,breezy,", "breezy", r"//([a-z0-9-]+)\.breezy\.hr"),
    ("de,personio,jobs,", "personio", r"//([a-z0-9-]+)\.jobs\.personio\.de"),
    ("com,personio,jobs,", "personio", r"//([a-z0-9-]+)\.jobs\.personio\.com"),
    ("com,rippling,ats)/", "rippling", r"ats\.rippling\.com/(?:[a-z]{2}-[A-Z]{2}/)?([A-Za-z0-9_-]+)"),
    ("com,gem,jobs)/", "gem", r"jobs\.gem\.com/([A-Za-z0-9_-]+)"),
    ("com,myworkdayjobs,", "workday",
     r"//([a-z0-9-]+)\.(wd\d+)\.myworkdayjobs\.com/(?:[a-z]{2}-[A-Z]{2}/)?([A-Za-z0-9_-]+)"),
    # Not fetched yet; counted to size the opportunity.
    ("com,icims,", "icims", r"//([a-z0-9-]+)\.icims\.com"),
    ("com,oraclecloud,", "oracle_hcm", r"//([a-z0-9-]+)\.fa\.[a-z0-9-]+\.oraclecloud\.com/hcmUI/CandidateExperience/[a-z-]+/sites/([A-Za-z0-9_]+)"),
    ("com,successfactors,", "successfactors", r"//([a-z0-9-]+)\.successfactors\.com"),
    ("net,taleo,", "taleo", r"//([a-z0-9-]+)\.taleo\.net"),
    ("com,keka,", "keka", r"//([a-z0-9-]+)\.keka\.com"),
    ("in,darwinbox,", "darwinbox", r"//([a-z0-9-]+)\.darwinbox\.in"),
    ("com,freshteam,", "freshteam", r"//([a-z0-9-]+)\.freshteam\.com"),
    ("in,zohorecruit,", "zohorecruit", r"//([a-z0-9-]+)\.zohorecruit\.in"),
    ("com,zohorecruit,", "zohorecruit", r"//([a-z0-9-]+)\.zohorecruit\.com"),
    ("com,teamtailor,", "teamtailor", r"//([a-z0-9-]+)\.teamtailor\.com"),
    ("com,jobvite,jobs)/", "jobvite", r"jobs\.jobvite\.com/([A-Za-z0-9_-]+)"),
    ("com,bamboohr,", "bamboohr", r"//([a-z0-9-]+)\.bamboohr\.com/careers"),
    ("co,pinpointhq,", "pinpoint", r"//([a-z0-9-]+)\.pinpointhq\.com"),
    # Regional ATSes (added for global coverage)
    ("io,gupy,", "gupy", r"//([a-z0-9-]+)\.gupy\.io"),                                   # Brazil
    ("co,hrmos)/pages/", "hrmos", r"hrmos\.co/pages/([A-Za-z0-9_-]+)"),                   # Japan
    ("careers,herp)/", "herp", r"herp\.careers/v1/([A-Za-z0-9_-]+)"),                      # Japan
    ("net,en-gage)/", "engage", r"en-gage\.net/([A-Za-z0-9_-]+)"),                         # Japan
    ("com,join)/companies/", "join", r"join\.com/companies/([A-Za-z0-9_-]+)"),            # Germany/EU
    ("io,softgarden,", "softgarden", r"//([a-z0-9-]+)\.softgarden\.io"),                 # Germany
    ("de,dvinci-easy,", "dvinci", r"//([a-z0-9-]+)\.dvinci-easy\.de"),                   # Germany
    ("com,jobylon,emp)/", "jobylon", r"emp\.jobylon\.com/(?:jobs/)?([A-Za-z0-9_-]+)"),   # Nordics
    ("com,welcomekit,", "welcomekit", r"//([a-z0-9-]+)\.welcomekit\.co"),               # France
    ("co,welcomekit,", "welcomekit", r"//([a-z0-9-]+)\.welcomekit\.co"),
    ("com,flatchr,careers)/", "flatchr", r"careers\.flatchr\.io/([A-Za-z0-9_-]+)"),     # France
    ("io,flatchr,careers)/", "flatchr", r"careers\.flatchr\.io/(?:company/)?([A-Za-z0-9_-]+)"),
    ("com,homerun,", "homerun", r"//([a-z0-9-]+)\.homerun\.co"),                         # NL
    ("co,homerun,", "homerun", r"//([a-z0-9-]+)\.homerun\.co"),
    ("com,mokahr,app)/", "moka", r"app\.mokahr\.com/(?:social-recruitment|campus-recruitment)/([A-Za-z0-9_-]+)"),  # China
    ("com,eightfold,", "eightfold", r"//([a-z0-9-]+)\.eightfold\.ai"),
    ("ai,eightfold,", "eightfold", r"//([a-z0-9-]+)\.eightfold\.ai"),
    ("com,applytojob,", "jazzhr", r"//([a-z0-9-]+)\.applytojob\.com"),                  # US SMB
    ("com,paylocity,recruiting)/", "paylocity", r"recruiting\.paylocity\.com/recruiting/jobs/All/([A-Za-z0-9-]+)"),  # US
    ("com,ultipro,recruiting)/", "ukg", r"recruiting\.ultipro\.com/([A-Za-z0-9]+)/JobBoard/([A-Za-z0-9-]+)"),       # US
    ("com,adp,workforcenow)/", "adp", r"workforcenow\.adp\.com/mascsr/default/mdf/recruitment/recruitment\.html\?cid=([a-f0-9-]+)"),  # US
]
NOT_SLUGS = {"embed", "api", "jobs", "job", "search", "www", "careers", "static", "assets", "robots.txt",
             "sitemap.xml", "favicon.ico", "en-us", "apply", "login", "privacy", "oauth", "app", "help", "support"}

def cluster(c, crawl):
    path = f"cache/commoncrawl/cluster_{crawl}.idx"
    if not os.path.exists(path):
        os.makedirs("cache/commoncrawl", exist_ok=True)
        print("downloading cluster.idx for", crawl, flush=True)
        with c.stream("GET", BASE.format(c=crawl) + "cluster.idx") as r, open(path, "wb") as f:
            for b in r.iter_bytes(): f.write(b)
    keys, locs = [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        head, fn, off, ln, _ = line.rstrip("\n").split("\t")
        keys.append(head.split(" ")[0]); locs.append((fn, int(off), int(ln)))
    return keys, locs

def blocks_for(prefix, keys):
    i = max(0, bisect.bisect_left(keys, prefix) - 1)  # block before may hold the first matches
    j = bisect.bisect_left(keys, prefix + "￿")
    return range(i, j)

def main(crawls, only=None):
    found = collections.defaultdict(set)
    counts = collections.Counter()
    with httpx.Client(timeout=120, headers=UA) as c:
        for crawl in crawls:
            keys, locs = cluster(c, crawl)
            for prefix, ats, rx in TARGETS:
                if only and ats not in only: continue
                rx_c, blks = re.compile(rx), blocks_for(prefix, keys)
                n0 = len(found[ats])
                for b in blks:
                    fn, off, ln = locs[b]
                    for attempt in range(5):
                        try:
                            r = c.get(BASE.format(c=crawl) + fn, headers={"Range": f"bytes={off}-{off+ln-1}"})
                            if r.status_code in (200, 206): break
                        except httpx.HTTPError:
                            pass
                    else:
                        print("  failed block", fn, off, flush=True); continue
                    for line in gzip.decompress(r.content).decode("utf-8", "replace").splitlines():
                        if not line.startswith(prefix): continue
                        counts[ats] += 1
                        try: url = json.loads(line.split(" ", 2)[2])["url"]
                        except Exception: continue
                        m = rx_c.search(url)
                        if not m: continue
                        slug = "|".join(m.groups())
                        if slug.lower() not in NOT_SLUGS: found[ats].add(slug)
                print(f"{crawl} {prefix:34} {len(blks):4} blocks -> {ats}: +{len(found[ats])-n0} (total {len(found[ats])})", flush=True)
    out = json.load(open("config/cc_slugs.json")) if only and os.path.exists("config/cc_slugs.json") else {}
    out.update({k: sorted(v) for k, v in found.items()})  # --only runs add to the existing file
    json.dump(out, open("config/cc_slugs.json", "w"), indent=0)
    cnt = json.load(open("config/cc_counts.json")) if only and os.path.exists("config/cc_counts.json") else {}
    cnt.update(counts)
    json.dump(cnt, open("config/cc_counts.json", "w"), indent=0)
    print({k: len(v) for k, v in found.items()})

if __name__ == "__main__":
    args = sys.argv[1:]
    only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None
    ids = [a for a in args if a.startswith("CC-MAIN")]
    if not ids:
        ids = [httpx.get("https://index.commoncrawl.org/collinfo.json", timeout=60).json()[0]["id"]]
    main(ids, only)
