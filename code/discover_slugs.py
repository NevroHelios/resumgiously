"""Find which companies have a live job board on each public ATS by probing candidate slugs.
Usage:  python discover_slugs.py candidates.txt [--ats greenhouse,lever,...]
candidates.txt: one candidate slug per line, best first (see build_candidates.py).
Hits are appended to discover_hits.jsonl ({"ats","slug","n"}); progress to discover_state.json, so
re-running resumes. merge with:  python discover_slugs.py --merge   -> rewrites ats_slugs.json
Only boards with at least one open job count as hits. Polite: 8 requests in flight per ATS, backoff on 429/5xx.
"""
import asyncio, json, os, re, sys, time
import httpx

PROBE = {
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{s}/jobs",
    "lever": "https://api.lever.co/v0/postings/{s}?mode=json&limit=1",  # hit flag only, so n is 0 or 1
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{s}",
    "workable": "https://apply.workable.com/api/v1/widget/accounts/{s}",
    "smartrecruiters": "https://api.smartrecruiters.com/v1/companies/{s}/postings?limit=1",
    "recruitee": "https://{s}.recruitee.com/api/offers/",
    "breezy": "https://{s}.breezy.hr/json",
    "rippling": "https://ats.rippling.com/api/v2/board/{s}/jobs",
    "gem": "https://api.gem.com/job_board/v0/{s}/job_posts/",
    "personio": "https://{s}.jobs.personio.de/xml",
}
SUBDOMAIN = {"recruitee", "breezy", "personio"}  # slug becomes a hostname label
# Workable throttles any client that requests many boards that do not exist, so it is only probed
# with --ats workable on a short list of likely names, never on the big guess list.
NO_GUESS = {"workable"}
PER_ATS = int(os.environ.get("CONC", "8"))
STATE, HITS = "state/discover_state.json", "config/discover_hits.jsonl"

def count(ats, r):
    if ats == "personio": return r.text.count("<position>")
    d = r.json()
    if ats == "smartrecruiters": return d.get("totalFound", 0)
    if isinstance(d, list): return len(d)
    for k in ("jobs", "offers", "items", "results"):
        if isinstance(d.get(k), list): return len(d[k])
    return 0

async def probe(client, ats, slug):
    url = PROBE[ats].format(s=slug)
    for attempt in range(5):
        try:
            r = await client.get(url)
        except httpx.HTTPError:
            await asyncio.sleep(2 * (attempt + 1)); continue
        if r.status_code == 200:
            try: return count(ats, r)
            except Exception: return 0
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(min(60, 5 * 2 ** attempt)); continue
        return 0
    return -1  # gave up; not marked as a miss

async def run_ats(client, ats, cands, state, hits_out, lock):
    start = state.get(ats, 0)
    valid = (lambda s: re.fullmatch(r"[a-z0-9][a-z0-9-]{0,61}[a-z0-9]", s)) if ats in SUBDOMAIN else (lambda s: True)
    sem, i, found, t0 = asyncio.Semaphore(PER_ATS), start, 0, time.time()
    async def one(s):
        nonlocal found
        async with sem:
            n = await probe(client, ats, s)
            if n > 0:
                found += 1
                async with lock:
                    hits_out.write(json.dumps({"ats": ats, "slug": s, "n": n}) + "\n"); hits_out.flush()
    while i < len(cands):
        batch = [s for s in cands[i:i + 400] if valid(s)]
        await asyncio.gather(*(one(s) for s in batch))
        i += 400
        state[ats] = i
        async with lock:
            json.dump(state, open(STATE, "w"))
        print(f"{ats}: {min(i, len(cands))}/{len(cands)} probed, {found} new hits, {time.time()-t0:.0f}s", flush=True)

async def main(path, atss):
    cands = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    global STATE
    STATE = f"state/discover_state_{os.path.splitext(os.path.basename(path))[0]}.json"  # one resume point per list
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    lock = asyncio.Lock()
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=100)
    async with httpx.AsyncClient(timeout=30, limits=limits, headers={"User-Agent": "job-matching-research"}) as client:
        with open(HITS, "a", encoding="utf-8") as hits_out:
            await asyncio.gather(*(run_ats(client, a, cands, state, hits_out, lock) for a in atss))

def merge():
    slugs = json.load(open("config/ats_slugs.json"))
    for l in open(HITS, encoding="utf-8"):
        h = json.loads(l)
        slugs.setdefault(h["ats"], [])
        if h["slug"] not in slugs[h["ats"]]: slugs[h["ats"]].append(h["slug"])
    json.dump(slugs, open("config/ats_slugs.json", "w"), indent=0)
    print({k: len(v) for k, v in slugs.items()})

if __name__ == "__main__":
    if "--merge" in sys.argv: merge(); sys.exit()
    atss = [a for a in PROBE if a not in NO_GUESS]
    if "--ats" in sys.argv: atss = sys.argv[sys.argv.index("--ats") + 1].split(",")
    asyncio.run(main(sys.argv[1], atss))
