"""Fetch all ESCO skills (labels in all languages, alt labels, skill type, reuse level) from the public ESCO API.

Responses are cached page by page under cache/esco/ so re-runs are offline. Only missing pages are fetched,
sequentially with a pause between requests (be polite to the API).

Cache layout:
  brief_NNNN.json      100 skills/page, full=false: preferred labels (all languages), skill type, reuse level
  full_NNNN.json       100 skills/page, full=true: + alternative labels
  full_NNNN_KK.json    fallback when a 100-page returns HTTP 500 (some records break the server's full
                       serialisation): the same range fetched as 10 sub-pages of 10. Sub-pages that still fail
                       are recorded in failed.json; their skills keep only the preferred labels from brief pages.
"""
import json
import os
import time

API = "https://ec.europa.eu/esco/api/search"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "esco")
PAGE = 100
PAUSE = 1.0  # seconds between live requests


def _path(kind, page, sub=None):
    return os.path.join(CACHE, f"{kind}_{page:04d}.json" if sub is None else f"{kind}_{page:04d}_{sub:02d}.json")


def _get(client, path, limit, offset, full, retries=3):
    """GET one page into `path`. Returns True on success. ESCO's `offset` is a page index, not a record index."""
    if os.path.exists(path):
        return True
    import httpx  # only needed when something is missing from the cache
    params = {"type": "skill", "language": "en", "limit": limit, "offset": offset, "full": "true" if full else "false"}
    delay = 2.0
    for _ in range(retries):
        time.sleep(PAUSE)
        try:
            r = client.get(API, params=params, timeout=120)
            if r.status_code == 200:
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(r.json()["_embedded"]["results"], f, ensure_ascii=False)
                os.replace(tmp, path)
                return True
            err = f"http {r.status_code}"
        except httpx.HTTPError as e:
            err = repr(e)
        print(f"  {os.path.basename(path)}: {err}, retry in {delay:.0f}s", flush=True)
        time.sleep(delay)
        delay *= 2
    return False


def fetch_missing():
    """Fill the cache. Returns the number of 100-skill pages."""
    os.makedirs(CACHE, exist_ok=True)
    total = json.load(open(os.path.join(CACHE, "total.json")))["total"]
    n_pages = (total + PAGE - 1) // PAGE
    failed_path = os.path.join(CACHE, "failed.json")
    failed = set(map(tuple, json.load(open(failed_path)))) if os.path.exists(failed_path) else set()
    todo = [("brief", p) for p in range(n_pages) if not os.path.exists(_path("brief", p))]
    todo += [("full", p) for p in range(n_pages)
             if not os.path.exists(_path("full", p)) and not os.path.exists(_path("full", p, 0)) and ("page", p) not in failed]
    if not todo:
        return n_pages
    import httpx
    with httpx.Client(headers={"User-Agent": "skills-dict-builder/0.1"}) as client:
        for kind, p in todo:
            if _get(client, _path(kind, p), PAGE, p, kind == "full"):
                continue
            if kind == "brief":
                raise RuntimeError(f"ESCO brief page {p} unavailable")
            print(f"  full page {p}: falling back to 10 sub-pages", flush=True)
            for k in range(PAGE // 10):
                if not _get(client, _path("full", p, k), 10, p * 10 + k, True, retries=2):
                    failed.add((p, k))
            failed.add(("page", p))
            json.dump(sorted(map(list, failed), key=str), open(failed_path, "w"))
    return n_pages


def _full_files(page):
    if os.path.exists(_path("full", page)):
        return [_path("full", page)]
    return [_path("full", page, k) for k in range(PAGE // 10) if os.path.exists(_path("full", page, k))]


def load_esco(fetch=True):
    """Return {uri: {uri, pref: {lang: label}, alt: {lang: [labels]}, type: [...], reuse: [...]}}."""
    n_pages = fetch_missing() if fetch else json.load(open(os.path.join(CACHE, "total.json")))["total"] // PAGE + 1
    recs = {}
    for pg in range(n_pages):
        for fp in _full_files(pg):
            for r in json.load(open(fp, encoding="utf-8")):
                recs[r["uri"]] = {"uri": r["uri"], "pref": r.get("preferredLabel") or {},
                                  "alt": r.get("alternativeLabel") or {}, "status": r.get("status")}
    for pg in range(n_pages):
        bp = _path("brief", pg)
        if not os.path.exists(bp):
            continue
        for r in json.load(open(bp, encoding="utf-8")):
            rec = recs.setdefault(r["uri"], {"uri": r["uri"], "pref": r.get("preferredLabel") or {}, "alt": {}})
            rec["type"] = [t.rsplit("/", 1)[-1] for t in r.get("hasSkillType") or []]
            rec["reuse"] = [t.rsplit("/", 1)[-1] for t in r.get("hasReuseLevel") or []]
    return recs


if __name__ == "__main__":
    recs = load_esco()
    print(len(recs), "ESCO skills;", sum(bool(r["alt"]) for r in recs.values()), "with alt labels")
