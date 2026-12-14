"""The daily_match Matcher held in memory for one-user-at-a-time matching from the web app.

Loading the full corpus takes ~2 minutes (job features + BM25 index + GPU embeddings), so it starts in a background
thread when the server starts; /api/status reports progress. A match is one personal group through the same
retrieval + rescoring + filters + explore slot as the nightly run (~0.5-1.5 s on the full corpus).
"""
import math
import os
from datetime import date, timedelta
from urllib.parse import unquote
import threading
import time

import numpy as np
import polars as pl

from ml.core import contracts
from ml.core.contracts import LEVELS
from ml.slices.daily_match import pay
from ml.slices.daily_match import profiles as P
from ml.slices.daily_match.config import CFG
from web.cards import Cards

MODE_LABEL = {"onsite": "Onsite", "hybrid": "Hybrid", "remote_global": "Remote", "remote_region": "Remote",
              "remote_unspecified": "Remote", "unknown": "Onsite (not stated)"}
EXPLORE_HEAD = "Something a bit different"
CLOSE_HORIZON_DAYS = 120   # a close date further out than this is a board default (2031-01-01 and the like), not stated


def load_close_dates(dev: bool) -> dict:
    """uid -> ISO close date, only for dates that look stated: ISO, not before the snapshot, within the horizon."""
    snap = date.fromisoformat(contracts.DAY)
    hi = (snap + timedelta(days=CLOSE_HORIZON_DAYS)).isoformat()
    d = (pl.scan_parquet(contracts.corpus_path(dev)).select("uid", "valid_through")
         .filter(pl.col("valid_through").str.contains(r"^\d{4}-\d{2}-\d{2}"))
         .with_columns(pl.col("valid_through").str.slice(0, 10))
         .filter((pl.col("valid_through") >= snap.isoformat()) & (pl.col("valid_through") <= hi)).collect())
    return dict(zip(d["uid"].to_list(), d["valid_through"].to_list()))


class Engine:
    def __init__(self, dev: bool):
        self.dev = dev
        self.m = None
        self.cards = None
        self.status = "starting"
        self.error = None
        self.load_s = None
        self.lock = threading.Lock()
        self.closes: dict = {}

    def load_async(self):
        def _load():
            t0 = time.time()
            try:
                from ml.slices.daily_match.match import Matcher
                CFG["tech_only"] = CFG["dated_only"] = True      # serving scope: dated technical jobs (~292k)
                # round 7 (blind-graded +0.133 on 15 users): no-JD rows out, labelling gigs out, wider role-conflict list
                CFG["min_desc_chars"], CFG["gigs_separate"], CFG["conflict_ext"] = 200, True, True
                # restricted job-board rows (JobSpy) are shown while the app is internal; a public deployment must
                # start with DM_HIDE_RESTRICTED=1 (production data rule in docs/design/BUILD-SPEC.md)
                CFG["show_restricted"] = os.environ.get("DM_HIDE_RESTRICTED") != "1"
                self.status = f"loading {'dev sample' if self.dev else 'full corpus'} (jobs, index, embeddings)"
                self.m = Matcher(dev=self.dev, verbose=True)
                if self.m.ann is not None:          # load the query encoder now, not on the first match
                    self.status = "warming up the query encoder"
                    self.m.ann.encode(["query warm-up"])
                self.status = "loading job cards"
                self.cards = Cards(self.dev)
                self.closes = load_close_dates(self.dev)
                self.load_s = round(time.time() - t0, 1)
                self.status = "ready"
            except Exception as e:      # surfaced in /api/status
                import traceback
                traceback.print_exc()
                self.status, self.error = "failed", f"{type(e).__name__}: {e}"
        threading.Thread(target=_load, daemon=True).start()

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def match(self, u: dict, currency: str, period: str, n_more: int = 20) -> dict:
        # never cached: every call ranks fresh on the live matcher, which changes as the recommender is tuned
        m = self.m
        t0 = time.perf_counter()
        def run(uu):
            with self.lock:
                gk = "u:" + uu["user_id"]
                m.prepare_queries({gk: [uu]})
                _, rr, fulls, _ = m.match_group(gk, [uu], keep_all_for=(uu["user_id"],))
                m.explore_rows.clear()
                m.group_vec.pop(gk, None)
            return rr, fulls.get(uu["user_id"])

        rows, full = run(u)
        # programs (bootcamps, fellowships, residencies) are a separate class: their own short list, never mixed in
        prog_rows, _ = run({**u, "user_id": u["user_id"] + ":programs", "programs_only": True})
        t_match = time.perf_counter() - t0
        picked = [r["uid"] for r in sorted(rows, key=lambda r: r["rank"])]
        progs = [r["uid"] for r in sorted(prog_rows, key=lambda r: r["rank"])
                 if not _split_reasons(r["reasons"])[0].startswith(EXPLORE_HEAD)][:5]
        more = []
        if full is not None:
            more = [x for x in full["uid"].to_list() if x not in set(picked)][:n_more]
        uids = picked + more + progs
        rows = rows + prog_rows
        info = (m.jobs.filter(pl.col("uid").is_in(uids))
                .select("idx", "uid", "title", "company", "location", "loc_mode", "countries", "age_days", "level",
                        "level_conf", "restricted", "pay_lo_usd", "pay_hi_usd",
                        *[k for k in ("sponsors_visa", "pay_src", "pay_est_p30_usd", "pay_est_p70_usd", "company_group")
                          if k in m.jobs.columns]))
        by_uid = {r["uid"]: r for r in info.iter_rows(named=True)}
        cards = self.cards.get([by_uid[x]["idx"] for x in uids if x in by_uid])
        reasons = {r["uid"]: r for r in rows}
        feats = {}
        if full is not None:
            keep = [c for c in ("title_fit", "arch_fit", "exp_fit", "lang_fit", "loc", "city", "retrieval", "score")
                    if c in full.columns]
            feats = {r["uid"]: r for r in full.filter(pl.col("uid").is_in(uids)).select("uid", *keep)
                     .iter_rows(named=True)}

        def card(x, rank, main):
            j = by_uid.get(x)
            if j is None:
                return None
            c = cards.get(j["idx"], {})
            r = reasons.get(x)
            rs = _split_reasons(r["reasons"] if r else "")
            explore = bool(rs and rs[0].startswith(EXPLORE_HEAD))
            lo, hi = j["pay_lo_usd"], j["pay_hi_usd"]
            nan = lambda v: v is None or (isinstance(v, float) and math.isnan(v))   # noqa: E731
            lo, hi = (hi if nan(lo) else lo), (lo if nan(hi) else hi)               # a one-sided range: both ends
            pay_u = None
            if lo is not None and not (isinstance(lo, float) and math.isnan(lo)):
                pay_u = [round(pay.from_annual_usd(lo, currency, period)), round(pay.from_annual_usd(hi, currency, period))]
            pay_est = None              # no stated pay: the model's estimate, shown as estimated (never as posted)
            e_lo, e_hi = j.get("pay_est_p30_usd"), j.get("pay_est_p70_usd")
            if pay_u is None and e_lo is not None and e_hi is not None and not (math.isnan(e_lo) or math.isnan(e_hi)):
                pay_est = [round(pay.from_annual_usd(e_lo, currency, period)), round(pay.from_annual_usd(e_hi, currency, period))]
            posted_raw = None
            if c.get("salary_min") or c.get("salary_max"):
                posted_raw = f"{c.get('salary_min') or ''}–{c.get('salary_max') or ''} {c.get('salary_currency') or ''}".strip("– ")
            f = feats.get(x, {})
            return {
                "uid": x, "rank": rank, "main": main, "explore": explore,
                "title": j["title"], "company": unquote(j["company"] or ""), "location": j["location"],
                "mode": j["loc_mode"], "mode_label": MODE_LABEL.get(j["loc_mode"], j["loc_mode"]),
                "countries": j["countries"] or [], "age_days": None if j["age_days"] is None or
                (isinstance(j["age_days"], float) and math.isnan(j["age_days"])) else int(j["age_days"]),
                "level": LEVELS.get(int(j["level"])) if j["level"] is not None and j["level_conf"] and
                j["level_conf"] >= CFG["level_hard_min_conf"] else None,
                "pay": pay_u, "pay_raw": posted_raw, "pay_est": pay_est,
                "pay_src": j.get("pay_src") if pay_u is not None else ("estimate" if pay_est else None),
                "valid_through": self.closes.get(x), "sponsors_visa": j.get("sponsors_visa"),
                "company_group": None if j.get("company_group") in (None, "unknown") else j["company_group"],
                "reasons": [s for s in rs if s][: 5] if r else [],
                "url": c.get("apply_url") or c.get("url"), "source": c.get("source"),
                "employment_type": c.get("employment_type"), "snippet": c.get("snippet"),
                "restricted": bool(j["restricted"]),
                "fit": {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 3))
                        for k, v in f.items() if k != "uid"},
            }

        main = [c for c in (card(x, i + 1, True) for i, x in enumerate(picked)) if c]
        extra = [c for c in (card(x, len(picked) + i + 1, False) for i, x in enumerate(more)) if c]
        programs = [c for c in (card(x, i + 1, False) for i, x in enumerate(progs)) if c]
        return {"picks": main, "more": extra, "programs": programs, "ms": round(1000 * t_match), "jobs": m.n,
                "pool": 0 if full is None else full.height,
                # jobs passing the filters whose title names a role (fit >= 0.5): few -> the app says so
                "role_hits": None if full is None or not u.get("target_text") or "title_fit" not in full.columns
                else int((full["title_fit"].fill_nan(0).fill_null(0) >= 0.5).sum()),
                "group": P.group_key(u), "show_restricted": CFG["show_restricted"]}


def _split_reasons(text: str) -> list[str]:
    """Split ' · '-joined reasons, keeping a parenthesised part (archetype names contain ' · ') in one piece."""
    out, cur = [], ""
    for part in text.split(" · "):
        cur = f"{cur} · {part}" if cur else part
        if cur.count("(") <= cur.count(")"):
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out
