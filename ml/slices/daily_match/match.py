"""C9 retrieval -> per-user filters -> per-user rescoring -> C11 day-0 score -> top-k, one group of users at a time.

Group (shared):  eligible = fresh enough & inside the union of the members' level bands (confident levels only)
                 BM25 top N over the group query + ANN top N over the group embedding (mean of the members' query
                 embeddings) -> RRF -> `candidates`
User (private):  level band, location/remote/visa, hide_no_salary, hide_unpaid_trial, never_companies
                 rescoring: the user's pool ranked by RRF of (group rank, the user's OWN BM25 query scored on the pool
                 docs only, the user's OWN embedding cosine on the pool docs) -> no new corpus-wide query per user
                 score = C11 over ranker.pool_features: day-0 Σ w·feature (CFG ranker "linear") or LightGBM ("lgbm")
                 at most `max_per_company` picks per company in the top k; C14 template reasons
Location is never in the group key, so a global top 1000 can hold few jobs a user may take (C9 risk). Mitigation: per
distinct (country, remote_only) in the group, a local top `n_local` from the group's BM25 vector (still in memory: no
second query), written to `candidates` as '<group>@<CC>'. If the personal prefs still leave fewer than
`fallback_min_pool`, the user gets a last-resort top-up walking the same vector.
"""
import os
import re
import time
import zlib

import numpy as np
import polars as pl

from ml.core import contracts
from ml.slices.daily_match import profiles as P
from ml.slices.daily_match import ranker as R
from ml.slices.daily_match.ann import Ann
from ml.slices.daily_match.config import CFG
from ml.slices.daily_match.jobs import JOB_TYPES
from ml.slices.daily_match.index import Index, compound, tokenize
from ml.slices.daily_match.jobs import build_job_features, company_key_expr
from ml.slices.daily_match.reasons import reasons

DOCTORAL_RE = r"(?i)\b(ph\.?\s?d|doctoral|doctorate|post-?doc(toral)?)\b"

REMOTE_MODES = ("remote_global", "remote_region", "remote_unspecified")
MODE_CLASS = {"onsite": 0, "hybrid": 1, "remote": 2}


class Matcher:
    def __init__(self, dev=False, day=contracts.DAY, rebuild=False, verbose=True):
        t0 = time.perf_counter()
        self.dev, self.day = dev, day
        self.index = Index(dev, day, rebuild=rebuild, verbose=verbose)
        t1 = time.perf_counter()
        jobs, self.provenance = build_job_features(dev, day)
        assert jobs.height == self.index.n, "job features and BM25 index disagree on row count"
        self.jobs = jobs
        self.n = jobs.height
        age = jobs["age_days"].to_numpy().astype(np.float32)
        self.age = age
        self.fresh = np.where(np.isnan(age), CFG["fresh_unknown"],
                              np.exp(-np.nan_to_num(age) / CFG["fresh_tau_days"])).astype(np.float32)
        # base eligibility shared by every user: fresh enough, and (when show_restricted is off) no internal-use-only row
        self.base_ok = np.isnan(age) | (age <= CFG["max_age_days"])
        if not CFG["show_restricted"]:
            self.base_ok &= ~jobs["restricted"].to_numpy()
        self.level = jobs["level"].to_numpy().astype(np.int16)
        self.level_conf = jobs["level_conf"].fill_null(0.0).to_numpy().astype(np.float32)
        self.level_sure = self.level_conf >= CFG["level_hard_min_conf"]
        self.mode = jobs["loc_mode"].to_numpy()
        self.remote_global = self.mode == "remote_global"
        self.remote_unspec = self.mode == "remote_unspecified"
        self.remote_any = np.isin(self.mode, REMOTE_MODES)
        self.onsite_like = np.isin(self.mode, ("onsite", "hybrid"))
        self.visa = jobs["sponsors_visa"].fill_null(False).to_numpy()
        self.has_salary = jobs["has_salary"].to_numpy()
        self.pay_lo = jobs["pay_lo_usd"].to_numpy() if "pay_lo_usd" in jobs.columns else np.full(len(age), np.nan, np.float32)
        self.pay_hi = jobs["pay_hi_usd"].to_numpy() if "pay_hi_usd" in jobs.columns else np.full(len(age), np.nan, np.float32)
        self.pay_est_lo = (jobs["pay_est_lo_usd"].fill_null(np.nan).to_numpy() if "pay_est_lo_usd" in jobs.columns
                           else np.full(len(age), np.nan, np.float32))
        # work-mode class per job for the user's mode choice: 0 onsite (and unknown), 1 hybrid, 2 remote
        self.mode_class = np.where(self.remote_any, 2, np.where(self.mode == "hybrid", 1, 0)).astype(np.int8)
        self.unpaid = jobs["unpaid_trial"].to_numpy()
        # legitimacy (round 5): employer seen on a real employer channel; scam cues from the JD (C2)
        n = jobs.height
        self.verified = (jobs["verified"].fill_null(False).to_numpy() if "verified" in jobs.columns
                         else np.ones(n, bool))
        sc = jobs["scam_cues"] if "scam_cues" in jobs.columns else pl.Series([None] * n, dtype=pl.List(pl.String))
        hard = sc.list.contains("fee_or_deposit").fill_null(False).to_numpy()
        self.red_flag = (sc.list.len().fill_null(0).to_numpy() > 0) & ~self.verified
        self.base_ok &= ~(hard & ~self.verified)          # an unverified employer asking the applicant for money
        pk = jobs["program_kind"] if "program_kind" in jobs.columns else pl.Series([None] * n, dtype=pl.String)
        self.program_kind = pk.to_numpy()
        self.is_program = pk.is_not_null().to_numpy()
        # PhD / doctoral / postdoc places (fellowships, studentships, positions): only for users who mention a PhD
        self.doctoral = jobs["title"].fill_null("").str.contains(DOCTORAL_RE).to_numpy()
        self.company_key = jobs["company_key"].to_numpy()
        # employer type group (ingest_jobs/company): early_startup | scaleup | big_tech | ai_lab | enterprise |
        # consulting | public_nonprofit | small_business | staffing | unknown
        self.company_group = (jobs["company_group"].fill_null("unknown").to_numpy() if "company_group" in jobs.columns
                              else np.full(n, "unknown", object))
        self.title_key = jobs["title_key"].fill_null("").to_numpy()
        self.uid = jobs["uid"].to_numpy()
        self.exp_min = jobs["exp_min"].cast(pl.Float32).fill_null(np.nan).to_numpy()
        # round 7: engagement kind (gig / job types) and whether there is a JD to read at all
        self.desc_n = (jobs["desc_n"].fill_null(0).to_numpy() if "desc_n" in jobs.columns else np.full(n, 10**6))
        self.gig = jobs["gig"].fill_null(False).to_numpy() if "gig" in jobs.columns else np.zeros(n, bool)
        jt = jobs["job_types"] if "job_types" in jobs.columns else pl.Series([[]] * n, dtype=pl.List(pl.String))
        self.type_mask = (jt.list.eval(pl.element().replace_strict({k: 1 << i for i, k in enumerate(JOB_TYPES)},
                                                                    default=0, return_dtype=pl.Int32)).list.sum()
                          .fill_null(0).to_numpy().astype(np.int32))
        if CFG["min_desc_chars"]:
            self.base_ok &= self.desc_n >= CFG["min_desc_chars"]
        self._init_job_skills(jobs)
        self._init_must(jobs)
        self._init_langs(jobs)
        self._init_titles(jobs)
        self._init_city(jobs)
        self.jobs = jobs.drop("must_haves", "must_have_w", "skill_ids", "langs_required",
                              *[c for c in ("must_ids", "nice_ids", "scam_cues") if c in jobs.columns])   # display fields only
        self._country_idx = {c: g["idx"].to_numpy() for (c,), g in
                             jobs.select("idx", "elig_countries").explode("elig_countries").drop_nulls()
                             .group_by(["elig_countries"])}
        self._country_mask = {}
        self._loc_mask = {}
        self.skills = P.SkillNames(dev, day)
        self.arch_text = P.ArchText(dev, day)
        self._skill_re = {}
        t2 = time.perf_counter()
        self.ann = Ann(self.uid, day, verbose=verbose) if CFG["ann"] else None
        if self.ann is not None and not self.ann.ok:
            self.ann = None
        if CFG["dated_only"]:
            self.base_ok &= ~np.isnan(self.age)
        if CFG["tech_only"]:
            tp = contracts.path("job_emb_index", day, False)
            tech = pl.read_parquet(tp, columns=["uid"])["uid"] if os.path.exists(tp) else pl.Series([], dtype=pl.String)
            self.base_ok &= pl.Series(self.uid).is_in(tech.implode()).to_numpy()
        self.user_vec: dict[str, np.ndarray] = {}
        self.run_date = day                     # seeds exploration; the impressions window ends the day before it
        self.shown: dict[str, np.ndarray] = {}  # user_id -> doc ids shown in the window (never shown again)
        self.explore_rows: list[dict] = []      # explore picks of this run (run.py logs them with impressions)
        self._arch_docs = None
        self.rescore_s, self.rescore_n, self.grouppool_s = 0.0, 0, 0.0   # cost of per-user rescoring
        self.group_vec: dict[str, np.ndarray] = {}
        self.inject: dict[str, np.ndarray] = {}   # training only: user_id -> extra doc ids ranked with the pool
        self.injected: dict[str, set] = {}        # user_id -> uids that were injected (not in the real pool)
        self.inject_ungated = False               # training only: injected jobs skip the user's hard filters ...
        self.gated: dict[str, set] = {}           # ... and are listed here when a filter would have removed them
        self.score_fn = R.scorer(day)           # C11: CFG["ranker"] linear (day-0) | lgbm (cache/ranker/)
        self.timing = {"load_index_s": round(t1 - t0, 2), "job_features_s": round(t2 - t1, 2),
                       "load_ann_s": round(time.perf_counter() - t2, 2)}

    # ------------------------------------------------------------------ query embeddings (GPU, once per run)
    def prepare_queries(self, groups: dict[str, list[dict]]) -> dict:
        """Encode every member with query text (one GPU batch), then each group's vector = normalised mean of its
        members' vectors; groups without any member text encode their group BM25 query words instead."""
        if self.ann is None:
            return {"ann": "off"}
        t0 = time.perf_counter()
        users = [u for ms in groups.values() for u in ms if P.user_text(u)]
        V = self.ann.encode([P.user_text(u) for u in users])
        self.user_vec = {u["user_id"]: V[i] for i, u in enumerate(users)}
        t1 = time.perf_counter()
        need = {}
        for gk, ms in groups.items():
            vs = [self.user_vec[u["user_id"]] for u in ms if u["user_id"] in self.user_vec]
            if vs:
                g = np.mean(vs, axis=0)
                self.group_vec[gk] = (g / max(np.linalg.norm(g), 1e-9)).astype(np.float32)
            else:
                txt = " ".join(dict.fromkeys(P.group_query(ms, self.arch_text)))
                if txt:
                    need[gk] = txt
        G = self.ann.encode(list(need.values()))
        self.group_vec.update({gk: G[i] for i, gk in enumerate(need)})
        return {"users_encoded": len(users), "model_load_s": self.ann.model_load_s, "groups_encoded_from_words": len(need),
                "encode_users_s": round(t1 - t0, 2), "encode_groups_s": round(time.perf_counter() - t1, 2)}

    # ------------------------------------------------------------------ helpers
    def country_mask(self, c) -> np.ndarray:
        if c not in self._country_mask:
            m = np.zeros(self.n, dtype=bool)
            ix = self._country_idx.get(c)
            if ix is not None:
                m[ix] = True
            self._country_mask[c] = m
        return self._country_mask[c]

    def level_ok(self, ix, user_level, lo, hi) -> np.ndarray:
        gap = self.level[ix] - user_level
        return ~self.level_sure[ix] | ((gap >= lo) & (gap <= hi))

    def _init_job_skills(self, jobs: pl.DataFrame):
        """Per-job skill ids as a CSR of int codes (no 2.2M Python lists on the full corpus)."""
        self.js_indptr, self.js_codes, self.skill_code = None, None, {}
        sk = jobs["skill_ids"].list.drop_nulls()
        if sk.null_count() == jobs.height:
            return
        flat = sk.explode().drop_nulls() if sk.dtype == pl.List(pl.String) else pl.Series([], dtype=pl.String)
        names = flat.unique(maintain_order=True)
        self.skill_code = dict(zip(names.to_list(), range(names.len())))
        codes = pl.DataFrame({"s": flat}).join(pl.DataFrame({"s": names, "c": np.arange(names.len(), dtype=np.int32)}),
                                               on="s", how="left", maintain_order="left")["c"].to_numpy()
        lens = sk.list.len().fill_null(0).to_numpy().astype(np.int64)
        self.js_indptr = np.concatenate([[0], np.cumsum(lens)])
        self.js_codes = codes.astype(np.int32)

    def _init_must(self, jobs: pl.DataFrame):
        """Per-job must-have skill codes (C1 hits in the requirements section or the title, not only under
        nice-to-have) as a CSR over the same skill codes as _init_job_skills."""
        self.mh_indptr = None
        if "must_ids" not in jobs.columns or not self.skill_code:
            return
        mh = jobs["must_ids"].list.drop_nulls()
        flat = mh.explode().drop_nulls()
        codes = flat.replace_strict(self.skill_code, default=-1, return_dtype=pl.Int32).to_numpy()
        self.mh_indptr = np.concatenate([[0], np.cumsum(mh.list.len().fill_null(0).to_numpy().astype(np.int64))])
        self.mh_codes = codes.astype(np.int32)

    def must_fit(self, u: dict, ix: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
        """-> (fit in [0,1], n_must, per-job missing skill codes). fit = share of the job's must-have skills the user
        has; jobs naming fewer than must_min_n must-haves are neutral (must_neutral)."""
        neutral = CFG["must_neutral"]
        fit = np.full(len(ix), neutral, np.float32)
        nm = np.zeros(len(ix), np.int32)
        miss = [[] for _ in range(len(ix))]
        if self.mh_indptr is None or not len(ix):
            return fit, nm, miss
        ucodes = np.array([c for c in (self.skill_code.get(s, -1) for s in (u.get("skill_ids") or [])) if c >= 0],
                          np.int32)
        for i, d in enumerate(ix.tolist()):
            v = self.mh_codes[self.mh_indptr[d]:self.mh_indptr[d + 1]]
            v = v[v >= 0]
            nm[i] = len(v)
            if len(v) >= CFG["must_min_n"]:
                have = np.isin(v, ucodes)
                fit[i] = have.mean()
                miss[i] = v[~have].tolist()
        return fit, nm, miss

    def _init_langs(self, jobs: pl.DataFrame):
        """Required languages per job (C2 langs_required; null = not stated) as a uint64 bit set over the codes seen
        (the 63 most frequent; rarer codes share the last bit), so a user's check is one AND over the pool."""
        lr = jobs.select("idx", "langs_required").explode("langs_required").drop_nulls()
        codes = lr["langs_required"].value_counts(sort=True)["langs_required"].to_list()
        self.lang_bit = {c: min(i, 63) for i, c in enumerate(codes)}
        self.lang_req = np.zeros(self.n, np.uint64)
        if lr.height:
            bits = np.left_shift(np.uint64(1), lr["langs_required"].replace_strict(self.lang_bit, return_dtype=pl.UInt64)
                                 .to_numpy().astype(np.uint64))
            np.bitwise_or.at(self.lang_req, lr["idx"].to_numpy(), bits)

    def _init_titles(self, jobs: pl.DataFrame):
        """Title tokens (same tokenizer as BM25) per distinct title, idf over job titles (role words such as
        'representative' or 'architect' weigh more than 'engineer')."""
        tc = jobs.select(pl.col("title").fill_null("")).with_row_index("i")
        uniq = tc.select("title").unique(maintain_order=True)
        self._title_code = tc.join(uniq.with_row_index("code"), on="title", how="left").sort("i")["code"].to_numpy()
        from ml.core.rowcache import by_key, code_version
        tt = by_key("title_tokens", uniq, lambda m: m.with_columns(pl.Series(
            "toks", [sorted(set(tokenize(compound(t)))) for t in m["title"].to_list()], pl.List(pl.String))),
            code_version(tokenize, compound, extra=CFG.get("title_compound", True)), self.dev)
        toks = uniq.join(tt, on="title", how="left", maintain_order="left")["toks"].to_list()
        self._title_toks = [frozenset(x or ()) for x in toks]
        df = {}
        cnt = np.bincount(self._title_code, minlength=len(self._title_toks))
        for toks, c in zip(self._title_toks, cnt.tolist()):
            for t in toks:
                df[t] = df.get(t, 0) + c
        n = max(self.n, 1)
        self.title_idf = {t: float(np.log(1 + n / c)) for t, c in df.items()}
        self._idf_unseen = float(np.log(1 + n))
        self._phrases: dict[str, list] = {}

    def _init_city(self, jobs: pl.DataFrame):
        """Lowercased location text (metro matching) + whether it names any place below country level."""
        from ml.slices.daily_match.jobs import METROS, _CITY2ISO
        loc = (jobs.select(pl.col("location").fill_null("").str.to_lowercase()
                           .str.replace_all(r"\b(remote|hybrid|on-?site|anywhere|fully remote)\b", "")
                           .str.strip_chars(" ,;-/()|").alias("l"))["l"])
        self._loc_l = loc
        city_re = "|".join(re.escape(a) for a in sorted({*_CITY2ISO, *(a for al in METROS.values() for a in al)},
                                                       key=len, reverse=True))
        self.has_city = (loc.str.contains(",") | loc.str.contains(r"(?:^|[^\w])(?:" + city_re + r")(?:[^\w]|$)")).to_numpy()
        self._metro_mask: dict[str, np.ndarray] = {}
        # per distinct title, same order as _init_titles' codes
        ut = jobs.select(pl.col("title").fill_null("")).unique(maintain_order=True)["title"].to_list()
        from ml.core.rowcache import by_key, code_version
        from ml.slices.daily_match.jobs import _NAME_RE, _NAME2ISO, _CITY2ISO
        def _per_title(m):
            ts = m["title"].to_list()
            def _tc(t):
                return sorted({c for c in ((_NAME2ISO.get(n.lower()) or _CITY2ISO.get(n.lower()))
                                            for n in _NAME_RE.findall(t)) if c}) if t else []
            return m.with_columns(
                pl.Series("conf", [sorted({w.lower() for w in P.ROLE_CONFLICT.findall(t)}) for t in ts], pl.List(pl.String)),
                pl.Series("conf_ext", [sorted({w.lower() for w in P.ROLE_CONFLICT_EXT.findall(t)}) for t in ts],
                          pl.List(pl.String)),
                pl.Series("tcountries", [_tc(t) for t in ts], pl.List(pl.String)))
        ver = code_version(_per_title, extra=(P.ROLE_CONFLICT.pattern, P.ROLE_CONFLICT_EXT.pattern, _NAME_RE.pattern,
                                              sorted(_NAME2ISO.items()), sorted(_CITY2ISO.items())))
        pt = pl.DataFrame({"title": ut}).join(by_key("title_city", pl.DataFrame({"title": ut}), _per_title, ver, self.dev),
                                              on="title", how="left", maintain_order="left")
        self._title_conflicts = {False: [frozenset(x or ()) for x in pt["conf"].to_list()],
                                 True: [frozenset(x or ()) for x in pt["conf_ext"].to_list()]}
        self._title_lower = [t.lower() for t in ut]
        # countries a title names ("Senior Backend Engineer - India"): the title wins over a contradicting location field
        # full country/city names only: 2-letter codes in titles are roles ("QA", "IT", "HR", "PT"), not countries
        self._title_countries = [frozenset(x or ()) for x in pt["tcountries"].to_list()]

    def metro_mask(self, metro: str) -> np.ndarray:
        if metro not in self._metro_mask:
            from ml.slices.daily_match.jobs import METROS
            al = [metro] + METROS.get(metro, [])          # a city outside METROS matches by its own name
            rx = r"(?:^|[^\w])(?:" + "|".join(re.escape(a) for a in al) + r")(?:[^\w]|$)"
            self._metro_mask[metro] = self._loc_l.str.contains(rx).to_numpy()
        return self._metro_mask[metro]

    def city_fit(self, u: dict, ix: np.ndarray) -> np.ndarray:
        """1 when the job is remote, abroad (handled by loc_fit), in a metro the user named, or the user named none;
        city_fit["unknown"] when an in-country onsite/hybrid job names no city; city_fit["other"] for another city."""
        out = np.ones(len(ix), np.float32)
        ms = tuple(dict.fromkeys(P.metros(u) + tuple(x.lower() for x in (u.get("cities") or ()) if x)))
        c = u.get("country")
        if not ms or not c or not len(ix):
            return out
        hit = np.zeros(len(ix), bool)
        for mt in ms:
            hit |= self.metro_mask(mt)[ix]
        cand = self.onsite_like[ix] & self.country_mask(c)[ix] & ~hit
        cf = CFG["city_fit"]
        out[cand] = np.where(self.has_city[ix][cand], cf["other"], cf["unknown"])
        return out

    def role_conflict(self, u: dict, ix: np.ndarray) -> np.ndarray:
        """1 when the job title names a different occupation (trainer, recruiter, sales...) the user's target does not."""
        own = P.conflict_words(u)
        # a conflict sharing a meaningful word with the user's own target is their field, not another one:
        # "Growth Associate" / "Growth Marketer" for a user who picked "Growth Manager"
        mine = set(re.findall(r"[a-z]+", (u.get("target_text") or "").lower())) - self._CONFLICT_GENERIC
        tc = self._title_conflicts[bool(CFG["conflict_ext"])]
        memo = {}
        def hit(c):
            v = memo.get(c)
            if v is None:
                v = memo[c] = any(not (set(w.split()) & mine) for w in tc[c] - own)
            return v
        return np.array([1.0 if hit(c) else 0.0 for c in self._title_code[ix].tolist()], np.float32)

    _CONFLICT_GENERIC = frozenset("engineer engineering developer manager lead senior junior ai ml data and of the "
                                  "for in roles role intern associate".split())

    def title_match_strict(self, u: dict, ix: np.ndarray) -> np.ndarray:
        """Title names one of the roles: for some phrase, its head noun (last word: engineer, scientist, analyst) is
        in the title and its idf-weighted share >= role_strict_min. "AI" alone never makes "Content Rewriter (AI)"
        an AI Engineer."""
        ph = [(toks, f) for toks, f in P.role_phrases(u) if f >= 1.0]
        out = np.zeros(len(ix), bool)
        if not ph or not len(ix):
            return out
        ws = [np.array([self.title_idf.get(t, self._idf_unseen) for t in toks], np.float64) for toks, _ in ph]
        ws = [w / w.sum() for w in ws]
        cache = {}
        for i, c in enumerate(self._title_code[ix].tolist()):
            v = cache.get(c)
            if v is None:
                tt = self._title_toks[c]
                v = any(toks[-1] in tt and sum(w for t, w in zip(toks, wv) if t in tt) >= CFG["role_strict_min"]
                        for (toks, _), wv in zip(ph, ws))
                cache[c] = v
            out[i] = v
        return out

    _TITLE_SEG = re.compile(r"\s+[|\u2013\u2014-]\s+|\s*\|\s*")
    _FAMILIES = (frozenset("ai ml gen genai llm llms machine learning artificial intelligence generative".split()),
                 frozenset("engineer developer programmer sde dev swe".split()))
    _GENERIC = frozenset("software engineering development".split())   # never change the role on their own

    def _title_segments(self, c: int):
        """Title code -> [(main tokens, bracket tokens)] per segment ("Co | Software Engineer (AI) | Remote"), with
        words that do not change the role (seniority, contract kind, places, 'remote') dropped. Cached."""
        cache = self.__dict__.setdefault("_seg_cache", {})
        v = cache.get(c)
        if v is None:
            v = []
            for seg in self._TITLE_SEG.split(self._title_lower[c]):
                br = " ".join(re.findall(r"\(([^)]*)\)", seg))
                main = re.sub(r"\([^)]*\)", " ", seg)
                keep = lambda toks: frozenset(t for t in toks if t not in P.TITLE_NOISE and not t.isdigit()
                                              and not P._PLACE.fullmatch(t))
                m_, b_ = keep(tokenize(compound(main))), keep(tokenize(compound(br)))
                if m_ or b_:
                    v.append((m_, b_ - m_))
            cache[c] = v
        return v

    def _title_fit_precise(self, ph: list, ix: np.ndarray, a: float) -> np.ndarray:
        """Title fit both ways, per title segment, best over (role phrase, segment):
        recall = idf share of the role's words in the segment (as before);
        precision = matched / (matched + idf of the segment's other role words; bracket words count half).
        fit = recall * precision ** title_precision. "AI Security Engineer" for the role "AI Engineer": recall 1,
        precision < 1 (security is a role word the user did not ask for); "AI Engineer Internship": 1."""
        out = np.zeros(len(ix), np.float32)
        idf = lambda t: self.title_idf.get(t, self._idf_unseen)
        ph2 = []
        for toks, ws in ph:          # "Machine Learning Intern": intern is noise in titles, so in the role too
            keep = [(t, w) for t, w in zip(toks, ws) if t not in P.TITLE_NOISE]
            if keep:
                tot, s = float(np.sum(ws)), sum(w for _, w in keep)
                ph2.append(([t for t, _ in keep], np.array([w for _, w in keep]) / s * tot))
        ph = ph2 or ph
        cache = {}
        for i, c in enumerate(self._title_code[ix].tolist()):
            v = cache.get(c)
            if v is None:
                v = 0.0
                for toks, ws in ph:
                    tset = set(toks)
                    fams = [f for f in self._FAMILIES if tset & f]     # families the role names
                    for main, br in self._title_segments(c):
                        allt = main | br
                        # a word of the same family in the title stands in (at 0.8) for the role's word:
                        # "ML / LLM Engineer" ~ "AI Engineer", "Backend Developer" ~ "Backend Engineer"
                        sub = {t for f in fams if allt & f for t in f}
                        hit = sum(w if t in allt else 0.8 * w if t in sub else 0.0 for t, w in zip(toks, ws))
                        if hit <= 0:
                            continue
                        matched = sum(idf(t) for t in tset if t in allt or t in sub)
                        near = {t for f in fams for t in f}
                        other = lambda ts: sum(idf(t) for t in ts if t not in tset and t not in near
                                               and t not in self._GENERIC)
                        extra = other(main) + 0.25 * other(br)          # bracketed words: tools/specialty, weaker
                        v = max(v, hit * (matched / (matched + extra)) ** a)
                cache[c] = v
            out[i] = v
        return out

    # title words that put a job in a different discipline than a role without them ("AI Security Engineer" for
    # "AI Engineer"): skill overlap understates that distance (AI security jobs ask for LLMs and agents too)
    _FIELD_CHANGE = frozenset("security secur cybersecurity cyber soc pentest penetr qa test tester testing network "
                              "hardware sales presales support helpdesk".split())

    def _field_change_mult(self, u: dict, ix: np.ndarray) -> np.ndarray:
        role = {t for toks, _ in P.role_phrases(u) for t in toks}
        bad = self._FIELD_CHANGE - role
        m = CFG["field_change_mult"]
        out = np.ones(len(ix), np.float32)
        cache = {}
        for i, c in enumerate(self._title_code[ix].tolist()):
            v = cache.get(c)
            if v is None:
                v = cache[c] = m if (self._title_toks[c] & bad) else 1.0
            out[i] = v
        return out

    # the kind of job a title or role names: engineering (builds the product) vs business (product / growth /
    # marketing). Field credit only within a kind: an AI-heavy JD under "AI Forward Deployed Engineer" shares
    # skills with growth jobs at AI startups but is not a growth job
    _ENG_KIND = frozenset("engineer engineers engineering developer developers sde sdet swe programmer scientist "
                          "architect devops sre mlops".split())
    _BIZ_KIND = frozenset("manager marketer marketing strategist strategy executive owner growth gtm apm "
                          "partnerships brand seo".split())

    @classmethod
    def _kind(cls, toks) -> str | None:
        toks = set(toks)
        return "eng" if toks & cls._ENG_KIND else ("biz" if toks & cls._BIZ_KIND else None)

    def role_kinds(self, u: dict) -> set:
        """Kinds named by the user's role phrases ({'eng'}, {'biz'}, both, or empty)."""
        return {k for toks, _ in P.role_phrases(u) if (k := self._kind(toks))}

    def _kind_ok(self, u: dict, ix: np.ndarray) -> np.ndarray:
        """1 where the job title's kind is one of the user's role kinds (or either has none), else 0."""
        rk = self.role_kinds(u)
        out = np.ones(len(ix), np.float32)
        if not rk:
            return out
        cache = {}
        for i, c in enumerate(self._title_code[ix].tolist()):
            v = cache.get(c)
            if v is None:
                k = self._kind(self._title_toks[c])
                v = cache[c] = 1.0 if (k is None or k in rk) else 0.0
            out[i] = v
        return out

    def role_graph(self):
        """The role graph (data/role_graph) and, per node, the matcher doc ids tagged with it. None if not built."""
        mt = tuple(os.path.getmtime(f) if os.path.exists(f) else 0.0
                   for f in ("data/role_graph/graph.json", "data/role_graph/job_nodes.parquet"))
        if getattr(self, "_rg_mtime", None) != mt:      # graph edited on disk: reload it, no restart needed
            self._rg_mtime = mt
            self.__dict__.pop("_rg", None)
            self.__dict__.pop("_graph_cache", None)
        if not hasattr(self, "_rg"):
            self._rg = None
            try:
                from ml.slices.daily_match.role_graph import RoleGraph
                g = RoleGraph()
                jn = pl.read_parquet("data/role_graph/job_nodes.parquet")
                pos = pl.DataFrame({"uid": self.uid, "doc": np.arange(self.n, dtype=np.int64)})
                ex = jn.join(pos, on="uid").explode("nodes").drop_nulls("nodes")
                node_docs = {k[0]: v["doc"].to_numpy() for k, v in ex.group_by("nodes")}
                self._rg = (g, node_docs)
            except Exception as e:                       # noqa: BLE001 - no graph: the matcher works without it
                print(f"role graph not loaded: {e}", flush=True)
        return self._rg

    def graph_scope(self, u: dict):
        """(per-doc role relevance from the graph, {seeds, scope}) for the user's roles, or (None, None) when the
        roles name no graph node. Cached per role text."""
        key = (u.get("target_text") or "").strip().lower()
        self.role_graph()                                # reloads (and clears this cache) if the graph changed
        cache = self.__dict__.setdefault("_graph_cache", {})
        if key in cache:
            return cache[key]
        cache[key] = (None, None)
        rg = self.role_graph() if CFG["role_graph"] and key else None
        if rg is None:
            return cache[key]
        g, node_docs = rg
        tt = u.get("target_text") or ""
        roles = [r for r in re.split(r"\s*;\s*" if ";" in tt else r"\s*/\s*|\s*;\s*", tt) if r.strip()]
        seeds = g.seeds(roles)
        if not seeds:
            return cache[key]
        sc = g.scope(seeds, hops=CFG["graph_hops"], decay=CFG["graph_decay"], mass=CFG["graph_mass"],
                     min_rel=CFG["graph_min_rel"])
        cache[key] = (g.doc_vector(sc, node_docs, self.n), {"seeds": seeds, "scope": sc})
        return cache[key]

    def role_field(self, u: dict) -> np.ndarray | None:
        """Per-job fit to the field of the user's picked roles, learned from the corpus (cached per role text):
        seed = in-scope jobs whose title names a role (precise title fit >= 0.9); field skills = skills >= 5x more
        common in the seed than in the other in-scope jobs (and in >= 1% of the seed); for every job
          field = share of its skills that are field skills, / the seed's median share (cap 1)
          stack = cosine of its skills with the seed's idf-weighted skill profile, / the seed's median (cap 1)
          fit   = 0.6 field + 0.4 stack.
        So a "Computer Vision Engineer" asking for PyTorch / CV / deep learning fits "AI Engineer" without the word
        AI in its title, and a Data or Backend Engineer gets a little (adjacent stack), a Security Engineer ~0.
        None when fewer than 30 seed jobs (the role is too rare to learn a field from)."""
        key = (u.get("target_text") or "").lower()
        cache = self.__dict__.setdefault("_field_cache", {})
        if key in cache:
            return cache[key]
        cache[key] = None
        if self.js_indptr is None:
            return None
        ph = [(toks, f) for toks, f in P.role_phrases(u) if f >= 1.0]
        if not ph:
            return None
        scope = np.flatnonzero(self.base_ok)
        rtoks = {t for toks, _ in ph for t in toks}
        cand = scope[np.fromiter((bool(self._title_toks[c] & rtoks) for c in self._title_code[scope].tolist()),
                                 bool, len(scope))]
        ws = [np.array([self.title_idf.get(t, self._idf_unseen) for t in toks], np.float64) for toks, _ in ph]
        tf = self._title_fit_precise([(toks, w / w.sum() * f) for (toks, f), w in zip(ph, ws)], cand, 1.0)
        seed = cand[tf >= 0.9]
        if len(seed) < 30:
            return None
        n = self.n
        lens = np.diff(self.js_indptr)
        if not hasattr(self, "_job_of_code"):
            self._job_of_code = np.repeat(np.arange(n, dtype=np.int32), lens)
        K = len(self.skill_code)
        in_seed = np.zeros(n, bool); in_seed[seed] = True
        in_base = np.zeros(n, bool); in_base[scope] = True; in_base[cand[tf >= 0.3]] = False
        jc = self._job_of_code
        has = lens > 0
        ns, nb = max(int((in_seed & has).sum()), 1), max(int((in_base & has).sum()), 1)
        fs = np.bincount(self.js_codes[in_seed[jc]], minlength=K) / ns
        fb = np.bincount(self.js_codes[in_base[jc]], minlength=K) / nb
        field = (fs / np.maximum(fb, 0.5 / nb) >= 5.0) & (fs >= 0.01)
        df_all = np.bincount(self.js_codes[(in_seed | in_base)[jc]], minlength=K)
        prof = fs * np.log1p((ns + nb) / np.maximum(df_all, 1))
        prof /= max(np.linalg.norm(prof), 1e-12)
        safe = np.maximum(lens, 1)
        starts = self.js_indptr[:-1]
        def per_job(vals):                       # sum of vals over each job's skill codes
            cs = np.concatenate([[0.0], np.cumsum(vals, dtype=np.float64)])
            return cs[self.js_indptr[1:]] - cs[starts]
        share = per_job(field[self.js_codes].astype(np.float64)) / safe
        stack = per_job(prof[self.js_codes]) / np.sqrt(safe)
        share[~has] = 0.0; stack[~has] = 0.0
        ms, mk = float(np.median(share[seed])), float(np.median(stack[seed]))
        fit = (0.6 * np.clip(share / max(ms, 1e-6), 0, 1) + 0.4 * np.clip(stack / max(mk, 1e-6), 0, 1)).astype(np.float32)
        cache[key] = fit
        self.field_info = {"role": key, "seed": int(len(seed)), "field_skills": int(field.sum())}
        return fit

    def title_fit(self, u: dict, ix: np.ndarray) -> np.ndarray:
        """Does the job title name one of the user's target roles? Max over target phrases of the idf-weighted share
        of the phrase's words found in the title (bracketed tool phrases x title_secondary). 0 for every job when the
        user has no target text (the feature then cannot reorder anything)."""
        uid = (u["user_id"], u.get("target_text") or "", bool(u.get("roles_explicit")))   # roles change in a session
        if uid not in self._phrases:
            ph = []
            for toks, f in P.role_phrases(u):
                w = np.array([self.title_idf.get(t, self._idf_unseen) for t in toks], np.float64)
                ph.append((toks, w / w.sum() * f))
            self._phrases[uid] = ph
        ph = self._phrases[uid]
        out = np.zeros(len(ix), np.float32)
        if not ph or not len(ix):
            return out
        a = CFG["title_precision_explicit"] if u.get("roles_explicit") else CFG["title_precision"]
        if a:
            out = self._title_fit_precise(ph, ix, a)
            if u.get("roles_explicit") and CFG["role_field"]:
                rf = self.role_field(u)
                if rf is not None:       # never for a title naming another occupation (marketing, sales, ...):
                    # an AI-heavy JD under "Growth Executive" is still a marketing job
                    out = np.maximum(out, CFG["role_field_cap"] * rf[ix] * (1.0 - self.role_conflict(u, ix))
                                     * self._kind_ok(u, ix))
                out = out * self._field_change_mult(u, ix)
            if u.get("roles_explicit"):
                gv, _ = self.graph_scope(u)
                if gv is not None:            # graph scope: seed-node jobs 1.0, neighbours by weighted importance;
                    g = gv[ix]                # a job outside the scope is not one of the picked roles, whatever its
                    out = np.where(g > 0, g,          # words or JD say (title fit below the tier); inside, the
                                   # graph's weighted importance orders it: picked node 1.0, neighbours by closeness
                                   np.minimum(out, np.float32(CFG["role_tier_below"] - 0.01)))
            return out
        codes = self._title_code[ix]
        cache = {}
        for i, c in enumerate(codes.tolist()):
            v = cache.get(c)
            if v is None:
                tt = self._title_toks[c]
                v = max(sum(w for t, w in zip(toks, ws) if t in tt) for toks, ws in ph)
                cache[c] = v
            out[i] = v
        return out

    @property
    def job_arch(self):
        """CSR (n jobs x n archetypes) of C6 job loadings, rows L2-normalised (None without job_archetypes)."""
        if not hasattr(self, "_job_arch"):
            self._job_arch = None
            p = contracts.path("job_archetypes", self.day, self.dev)
            if os.path.exists(p):
                import scipy.sparse as sp
                ja = pl.read_parquet(p, columns=["uid", "arch_ids", "arch_w"]).unique("uid", keep="first")
                if not hasattr(self, "_uid_idx"):
                    self._uid_idx = pl.DataFrame({"uid": self.uid, "idx": np.arange(self.n, dtype=np.int64)})
                e = (self._uid_idx.join(ja, on="uid", how="inner").explode("arch_ids", "arch_w").drop_nulls())
                if e.height:
                    r, c, w = e["idx"].to_numpy(), e["arch_ids"].cast(pl.Int64).to_numpy(), e["arch_w"].to_numpy()
                    M = sp.csr_matrix((w.astype(np.float32), (r, c)), shape=(self.n, int(c.max()) + 1))
                    nrm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
                    self._job_arch = sp.diags(1 / np.maximum(nrm, 1e-9)).dot(M).tocsr()
        return self._job_arch

    @property
    def filler(self):
        """C6 filler score per job (float32, NaN where unknown); None without job_archetypes."""
        if not hasattr(self, "_filler"):
            self._filler = None
            p = contracts.path("job_archetypes", self.day, self.dev)
            if os.path.exists(p) and "filler" in pl.read_parquet_schema(p):
                fl = pl.read_parquet(p, columns=["uid", "filler"]).unique("uid", keep="first")
                if not hasattr(self, "_uid_idx"):
                    self._uid_idx = pl.DataFrame({"uid": self.uid, "idx": np.arange(self.n, dtype=np.int64)})
                j = self._uid_idx.join(fl, on="uid", how="inner")
                f = np.full(self.n, np.nan, np.float32)
                f[j["idx"].to_numpy()] = j["filler"].cast(pl.Float32).fill_null(np.nan).to_numpy()
                self._filler = f
        return self._filler

    def arch_fit(self, u: dict, ix: np.ndarray) -> np.ndarray:
        """Cosine of the user's archetype mix (C6 user_mix) and each job's archetype loadings; 0 when either is missing."""
        J = self.job_arch
        ids, ws = list(u.get("arch_ids") or []), list(u.get("arch_w") or [])
        if J is None or not ids or not len(ix):
            return np.zeros(len(ix), np.float32)
        v = np.zeros(J.shape[1], np.float32)
        for a, w in zip(ids, ws or [1.0] * len(ids)):
            if int(a) < len(v):
                v[int(a)] += w
        nv = np.linalg.norm(v)
        if nv == 0:
            return np.zeros(len(ix), np.float32)
        return np.asarray(J[ix] @ (v / nv), np.float32).ravel()

    def exp_fit(self, u: dict, ix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> (fit in [0, 1], gated). fit 1 when the user has the years the JD asks (or it asks none), falling linearly
        to 0 at exp_years + exp_gate_slack; gated = asks more than that."""
        rng = u.get("exp_range")
        if rng:     # the user's chosen range: the years of its top stage; a range ending at new grad gets the tight gate
            y = CFG["range_years"][rng[1]]
            slack = (CFG["exp_gate_slack_stretch"] if u.get("stretch") else
                     CFG["exp_gate_slack_strict"] if rng[1] in CFG["range_strict"] else CFG["exp_gate_slack"])
            gap = np.nan_to_num(self.exp_min[ix] - y, nan=0.0)
            fit = np.clip(1.0 - gap / (slack + 1.0), 0.0, 1.0).astype(np.float32)
            gated = gap > slack
            fit[gated] = 0.0
            fit[np.isnan(self.exp_min[ix])] = CFG["exp_unknown"]
            return fit, gated
        y = P.exp_years(u)
        slack = (CFG["exp_gate_slack_stretch"] if u.get("stretch") else
                 CFG["exp_gate_slack_strict"] if u.get("stage") in CFG["strict_stages"] else
                 CFG["exp_gate_slack_tight"] if self.tight(u) else CFG["exp_gate_slack"])
        gap = np.nan_to_num(self.exp_min[ix] - y, nan=0.0)
        fit = np.clip(1.0 - gap / (slack + 1.0), 0.0, 1.0).astype(np.float32)
        gated = gap > slack
        fit[gated] = 0.0
        fit[np.isnan(self.exp_min[ix])] = CFG["exp_unknown"]     # JD states no years: 1.0 (old) or a neutral 0.5
        return fit, gated

    def lang_missing(self, u: dict, ix: np.ndarray) -> tuple[np.ndarray, bool]:
        """-> (JD requires a language the user does not list, user's languages known?)."""
        langs, known = P.languages(u)
        mask = np.uint64(0)
        for c in langs:
            b = self.lang_bit.get(c)
            if b is not None and b < 63:                 # the shared overflow bit is never "spoken"
                mask |= np.uint64(1) << np.uint64(b)
        return (self.lang_req[ix] & ~mask) != 0, known

    def _job_skill_hits(self, ix: np.ndarray, codes: list[int]) -> np.ndarray:
        """(len(ix), len(codes)) bool: does job ix[i] list skill codes[j]."""
        H = np.zeros((len(ix), len(codes)), bool)
        if not len(ix) or self.js_indptr is None:
            return H
        st, en = self.js_indptr[ix], self.js_indptr[ix + 1]
        ln = en - st
        tot = int(ln.sum())
        if tot == 0:
            return H
        row = np.repeat(np.arange(len(ix)), ln)
        off = np.arange(tot) - np.repeat(np.cumsum(ln) - ln, ln) + np.repeat(st, ln)
        vals = self.js_codes[off]
        for j, c in enumerate(codes):
            if c >= 0:
                H[row[vals == c], j] = True
        return H

    # ------------------------------------------------------------------ already shown (C7 impressions)
    def set_shown(self, shown: pl.DataFrame | None, run_date: str | None = None):
        """shown: (user_id, uid) pairs already in the window (impressions.recent_shown); run_date seeds exploration."""
        if run_date is not None:
            self.run_date = str(run_date)
        self.shown = {}
        if shown is None or shown.height == 0:
            return
        if not hasattr(self, "_uid_idx"):
            self._uid_idx = pl.DataFrame({"uid": self.uid, "idx": np.arange(self.n, dtype=np.int64)})
        j = shown.select("user_id", "uid").join(self._uid_idx, on="uid", how="inner")
        for (uid_,), g in j.group_by(["user_id"]):
            self.shown[str(uid_)] = np.sort(g["idx"].to_numpy())

    def _seen(self, u: dict, ix: np.ndarray) -> np.ndarray:
        s = self.shown.get(u["user_id"])
        if s is None or not len(ix):
            return np.zeros(len(ix), bool)
        return np.isin(ix, s)

    # ------------------------------------------------------------------ C9 group retrieval
    def retrieve(self, group_key: str, members: list[dict]):
        """-> (candidates df, cand_idx, BM25 vector over the whole corpus or None, group eligibility mask)."""
        lvl = members[0]["level"]
        lo = min(u["level_lo"] for u in members)
        hi = max(u["level_hi"] for u in members)
        all_ix = np.arange(self.n)
        elig = self.base_ok & ~self.blocked() & (self.level_ok(all_ix, lvl, lo, hi)
                               | (any(self.wants_interns(u) for u in members) & (self.level == 0)))
        # company type before retrieval: filtered after it, "only early startups" kept the few startups that happened to
        # be in the top-N pool and filled up with unrelated ones (2026-12-10, real resumes). Union over the members.
        if all(u.get("company_groups") for u in members):
            elig = elig & np.isin(self.company_group, sorted({g for u in members for g in u["company_groups"]}))
        if all(u.get("hide_staffing") for u in members):
            elig = elig & (self.company_group != "staffing")
        toks = P.group_query(members, self.arch_text)
        s = self.index.scores(toks) if toks else None
        N = CFG["n_candidates"]
        lists = []
        if s is not None and s.max() > 0:
            pool = np.flatnonzero(elig & (s > 0))
            top = pool[np.argsort(-s[pool], kind="stable")[:N]] if pool.size > N else pool[np.argsort(-s[pool], kind="stable")]
            lists.append(top)
        else:                                    # no usable query (e.g. archetype 'other'): freshest eligible jobs
            s = None
            pool = np.flatnonzero(elig)
            lists.append(pool[np.argsort(-self.fresh[pool], kind="stable")[:N]])
        ann_full = None
        gv = self.group_vec.get(group_key) if self.ann is not None else None
        if gv is not None:
            a_idx, a_cos, ann_full = self.ann.search(gv, elig, CFG["ann_n"])
            if len(a_idx):
                lists.append(a_idx)
        k = CFG["rrf_k"]
        rrf = {}
        for lst in lists:
            for r, d in enumerate(lst.tolist(), 1):
                rrf[d] = rrf.get(d, 0.0) + 1.0 / (k + r)
        order = sorted(rrf, key=lambda d: -rrf[d])[:N]
        cand_idx = np.array(order, dtype=np.int64)
        bm = s[cand_idx] if s is not None else np.zeros(len(cand_idx), np.float32)
        cand = pl.DataFrame({
            "group_key": group_key, "uid": self.uid[cand_idx] if len(cand_idx) else np.array([], dtype=object),
            "bm25": bm.astype(np.float32),
            "ann": _ann_col(ann_full, cand_idx),
            "rrf": np.array([rrf[d] for d in order], np.float32), "rank": np.arange(1, len(order) + 1, dtype=np.int32),
        })
        return cand, cand_idx, s, elig, ann_full, np.array([rrf[d] for d in order], np.float32)

    # ------------------------------------------------------------------ per-user filters + score
    def visa_ok(self, u: dict) -> bool:
        """Onsite/hybrid abroad with visa sponsorship: only when the profile says open_to_relocate. Unknown -> no,
        unless CFG visa_min_user_level is set (the old guess: from that level up)."""
        rel = u.get("open_to_relocate")
        if u.get("remote_abroad"):
            return False
        if rel is not None:
            return bool(rel)
        lv = CFG["visa_min_user_level"]
        return lv is not None and (u.get("level") or 0) >= lv

    def loc_key(self, u: dict) -> tuple:
        """Everything location eligibility depends on: (country, remote_only, visa allowed, countries_ok,
        remote_abroad). remote_abroad: remote jobs based in any country are open to the user (they work from home);
        onsite / hybrid stay at home (no relocation, so no visa)."""
        return (u.get("country"), bool(u.get("remote_only")), self.visa_ok(u), P.countries_ok(u),
                bool(u.get("remote_abroad")))

    def blocked(self) -> np.ndarray:
        """Per doc: company on config/blocklist.json (never shown to anyone). Reloaded when the file changes."""
        p = "config/blocklist.json"
        mt = os.path.getmtime(p) if os.path.exists(p) else 0.0
        if getattr(self, "_block_mt", None) != mt:
            self._block_mt = mt
            names = []
            if mt:
                import json
                names = [c.get("name") for c in json.load(open(p, encoding="utf-8")).get("companies") or []]
            from ml.slices.daily_match.jobs import company_key_expr
            keys = (pl.DataFrame({"company": [n for n in names if n]}, schema={"company": pl.String})
                    .select(company_key_expr())["company_key"].to_list())
            self._blocked = np.isin(self.company_key, [k for k in keys if k]) if keys else np.zeros(self.n, bool)
        return self._blocked

    @staticmethod
    def wants_interns(u: dict) -> bool:
        """The user ticked Internship: intern-level jobs pass whatever level floor they chose (an entry-level user
        who asks for internships gets them)."""
        return "internship" in (u.get("job_types") or ()) and int(u.get("level", 99)) <= 2

    def user_filter(self, u: dict, ix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> (keep mask, loc_fit) over doc ids ix."""
        hi = min(u["level_hi"], 0) if self.tight(u) else u["level_hi"]
        keep = self.base_ok[ix] & ~self.blocked()[ix] & (self.level_ok(ix, u["level"], u["level_lo"], hi)
                                                         | (self.wants_interns(u) & (self.level[ix] == 0)))
        ma = u.get("max_age_days")
        if ma:                                   # user's own recency window (web: 7 days by default)
            a = self.age[ix]
            keep &= (a <= ma) | (np.isnan(a) & bool(u.get("include_undated")))
        if not re.search(DOCTORAL_RE, f"{u.get('target_text') or ''} {u.get('query_text') or ''}"):
            keep &= ~self.doctoral[ix]
        groups = u.get("company_groups")
        if groups:                               # only these employer types (jobs of unknown type drop out)
            keep &= np.isin(self.company_group[ix], list(groups))
        if u.get("hide_staffing"):               # no recruiters / staffing agencies posting for a client
            keep &= self.company_group[ix] != "staffing"
        if u.get("programs_only"):               # the separate "programs" list: bootcamps, fellowships, residencies
            keep &= self.is_program[ix]
        elif CFG["programs_separate"]:
            keep &= ~self.is_program[ix]
        c = u.get("country")
        lf = CFG["loc_fit"]
        key = self.loc_key(u)
        keep &= self.loc_mask(*key)[ix]
        if CFG["exp_gate"] == "hard":
            keep &= ~self.exp_fit(u, ix)[1]
        if CFG["title_country_gate"] and c and not key[2]:        # relocating users accept other countries
            ok = set(key[3]) | {c}
            tcs = self._title_countries
            tg = np.array([not tcs[t] or bool(tcs[t] & ok) for t in self._title_code[ix].tolist()], bool)
            if key[4]:                           # remote from abroad: a remote job's title may name its country
                tg |= self.remote_any[ix]
            keep &= tg
        if CFG["lang_gate"] == "hard" and self.lang_bit:
            bad, known = self.lang_missing(u, ix)
            if known:
                keep &= ~bad
        if c:
            inc = self.country_mask(c)[ix]
            rg, ru = self.remote_global[ix], self.remote_unspec[ix]
            if not self.remote_unspec_ok(c) and not key[4]:   # remote, no stated region: often US-only in the JD
                keep &= ~ru
            ok_abroad = np.zeros(len(ix), bool)
            for c2 in key[3]:
                if c2 != c:
                    ok_abroad |= self.onsite_like[ix] & self.country_mask(c2)[ix]
            if u.get("abroad_only"):             # user wants to move: onsite/hybrid at home is out, remote stays
                keep &= ~(inc & self.onsite_like[ix])
            visa = self.visa[ix] & self.onsite_like[ix] & ~inc
            ra = self.remote_any[ix] & key[4]    # remote based abroad, worked from home
            loc = np.select([inc, rg, ru, ok_abroad, visa, ra],
                            [lf["in_country"], lf["remote_global"], lf["remote_unspecified"], CFG["countries_ok_fit"],
                             lf["visa"], lf["remote_unspecified"]], 0.0).astype(np.float32)
        else:                                    # no country on the profile: any placed job, no location preference
            loc = np.full(len(ix), lf["remote_unspecified"], np.float32)
        if u.get("hide_no_salary"):
            keep &= self.has_salary[ix]
        ak = [k.strip().lower() for k in (u.get("avoid_keywords") or []) if k and k.strip()]
        if ak:                                   # user-stated "less of": titles naming it are dropped
            rx = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in ak) + r")(?!\w)")
            tl = self._title_lower
            keep &= np.array([not rx.search(tl[t]) for t in self._title_code[ix].tolist()], bool)
            cl = self.jobs["company"][ix].fill_null("").str.to_lowercase().str.replace_all("%20", " ").to_list()
            keep &= np.array([not rx.search(k) for k in cl], bool)
        if u.get("city_strict") and c and u.get("cities"):   # "stay near <city>": other named cities in-country go
            hit = np.zeros(len(ix), bool)
            for mt in dict.fromkeys(P.metros(u) + tuple(x.lower() for x in u["cities"])):
                hit |= self.metro_mask(mt)[ix]
            keep &= ~(self.onsite_like[ix] & self.country_mask(c)[ix] & self.has_city[ix] & ~hit)
        wm = u.get("work_modes")
        if wm:                                   # user's own choice of onsite / hybrid / remote (web onboarding)
            keep &= np.isin(self.mode_class[ix], [MODE_CLASS[m] for m in wm])
        floors = u.get("pay_floor_usd")
        if floors:                               # per-mode salary floor, annual USD: jobs with a posted top below it go
            f = np.array([floors.get(m) or 0.0 for m in ("onsite", "hybrid", "remote")], np.float32)[self.mode_class[ix]]
            top = self.pay_hi[ix]
            if CFG["pay_floor_unlisted"] == "estimate":     # no stated pay: the conservative estimate must reach it
                est = self.pay_est_lo[ix]
                # no posted pay and no estimate (internships, fellowships, programs, jobs outside the model): a
                # floor the user set drops them, since nothing says they reach it (precision over recall)
                keep &= np.where(np.isnan(top), np.where(np.isnan(est), f <= 0, est >= f), top >= f)
            else:
                keep &= np.isnan(top) | (top >= f)
        if u.get("hide_unpaid_trial"):
            keep &= ~self.unpaid[ix]
        nc = u.get("never_companies") or []
        if nc:
            keep &= ~np.isin(self.company_key[ix], company_keys(nc))
        if CFG["gigs_separate"] and not u.get("show_gigs"):     # labelling / rating / talent-hub gigs
            keep &= ~self.gig[ix]
        jt = u.get("job_types") or CFG["job_types"]
        if jt:                                   # a job with no stated type passes; else it needs one allowed type
            want = sum(1 << JOB_TYPES.index(k) for k in jt if k in JOB_TYPES)
            tm = self.type_mask[ix]
            keep &= (tm == 0) | ((tm & want) != 0)
        if CFG["conflict_gate"] == "hard":
            keep &= self.role_conflict(u, ix) == 0
        if u.get("roles_strict") and P.role_phrases(u):    # web: "title must match one of my roles"
            keep &= self.title_match_strict(u, ix)
        return keep, loc

    def coverage(self, u: dict, ix: np.ndarray, core: list[str], mode: str | None = None):
        """Share of the user's core skills found in each job + the (len(ix), len(core)) hit matrix (for reasons) +
        the mode used. mode None: C1 skill ids when the jobs of the pool head carry any of the user's core skills,
        else alias regexes over the title + description head; 'ids' / 'regex' force one (explore candidates and
        single-job reasons reuse the mode of the user's main list, so a few docs never trigger the regex path)."""
        if not core or len(ix) == 0:
            return np.zeros(len(ix), np.float32), np.zeros((len(ix), len(core)), bool), mode
        H = None
        if mode != "regex" and self.js_indptr is not None:
            codes = [self.skill_code.get(s, -1) for s in core]
            if mode == "ids" or any(c >= 0 for c in codes):
                H = self._job_skill_hits(ix, codes)
                if mode is None and not H[:200].any():
                    H = None
        if H is None and mode == "ids":
            H = np.zeros((len(ix), len(core)), bool)
        if H is None:
            mode = "regex"
            heads = self.index.heads
            res = []
            for s in core:
                if s not in self._skill_re:
                    self._skill_re[s] = self.skills.regex(s)
                res.append(self._skill_re[s])
            H = np.array([[bool(rx.search(heads[d])) for rx in res] for d in ix.tolist()], bool).reshape(len(ix), len(core))
        else:
            mode = "ids"
        return (H.sum(1) / len(core)).astype(np.float32), H, mode

    def fit_features(self, u: dict, ix: np.ndarray) -> dict[str, np.ndarray]:
        """Round-1 day-0 features, each in [0, 1]: title (role named in the title), arch (archetype overlap), exp
        (years asked vs had), lang (required language the user lacks: 0; only bites in soft mode or for profiles
        without languages, since hard mode filtered those jobs out)."""
        bad, _ = self.lang_missing(u, ix) if self.lang_bit else (np.zeros(len(ix), bool), True)
        return {"title": self.title_fit(u, ix), "arch": self.arch_fit(u, ix), "exp": self.exp_fit(u, ix)[0],
                "lang": (~bad).astype(np.float32), "city": self.city_fit(u, ix),
                "conflict": self.role_conflict(u, ix), "must": self.must_fit(u, ix)[0],
                "unverified": (~self.verified[ix]).astype(np.float32), "red_flag": self.red_flag[ix].astype(np.float32)}

    def level_fit(self, u: dict, ix: np.ndarray) -> np.ndarray:
        sp = u.get("level_span")
        if sp:      # a chosen experience range: every level inside it is "your level", steps count from its ends
            lv = self.level[ix].astype(np.int16)
            gap = np.where(lv < sp[0], lv - sp[0], np.where(lv > sp[1], lv - sp[1], 0))
        else:
            gap = self.level[ix] - u["level"]
        lf = CFG["level_fit"]
        fit = np.array([lf.get(int(g), 0.1) for g in gap], np.float32) if len(ix) else np.zeros(0, np.float32)
        conf = self.level_conf[ix]
        return conf * fit + (1 - conf) * CFG["level_unsure"]


    # ------------------------------------------------------------------ per-user rescoring (C9)
    def user_lists(self, u: dict, ix: np.ndarray, gscore: np.ndarray, gp: "GroupPool | None"):
        """The user's own ranking of their filtered pool ix: RRF of the group rank (gscore, higher = better), the
        user's own BM25 query and own embedding, both scored on these docs only. -> (retrieval in [0,1], own bm25,
        own cosine (nan = no embedding))."""
        k = CFG["rrf_k"]
        n = len(ix)
        rrf = np.zeros(n, np.float64)
        wsum = 0.0
        own_bm = np.zeros(n, np.float32)
        own_cos = np.full(n, np.nan, np.float32)
        W = CFG["user_rescore_lists"]
        if W.get("group"):
            rrf += W["group"] * _rrf_of(gscore, k)
            wsum += W["group"]
        if gp is not None:
            pos = gp.positions(ix)
            if W.get("bm25"):
                ids, w = self.index.query_weights(P.user_tokens(u))
                if len(ids):
                    own_bm = gp.bm25(pos, ids, w)
                    if own_bm.max() > 0:
                        rrf += W["bm25"] * _rrf_of(own_bm, k, positive_only=True)
                        wsum += W["bm25"]
            v = self.user_vec.get(u["user_id"])
            if W.get("ann") and v is not None and gp.E is not None:
                own_cos = gp.cosine(pos, v)
                if np.isfinite(own_cos).any():
                    rrf += W["ann"] * _rrf_of(np.nan_to_num(own_cos, nan=-np.inf), k, positive_only=False)
                    wsum += W["ann"]
        retr = (rrf * (k + 1) / max(wsum, 1e-9)).astype(np.float32)
        return retr, own_bm, own_cos

    def rank_user(self, u: dict, pool: np.ndarray, gscore_pool: np.ndarray, s_full, group_elig, bm_norm: float,
                  gp=None, top_k=None, keep_all=False):
        """pool: the user's candidate doc ids (group list + local list), gscore_pool: their group RRF.
        Jobs already shown in the impressions window are scored (the profile's ranking) but never picked.
        -> (matches rows for the user's top_k, full ranked frame if keep_all else None, personal list or None)."""
        top_k = top_k or CFG["top_k"]
        keep, loc = self.user_filter(u, pool)
        if self.inject_ungated and u["user_id"] in self.inject:     # training only: keep gated injected jobs too
            gated = ~keep & np.isin(pool, self.inject[u["user_id"]])
            self.gated[u["user_id"]] = set(self.uid[pool[gated]].tolist())
            keep = keep | gated
        ix, loc, gsc = pool[keep], loc[keep], gscore_pool[keep]
        seen = self._seen(u, ix)
        src = np.zeros(len(ix), np.int8)                      # 0 = from the group's candidates, 1 = personal top-up
        if len(ix) - int(seen.sum()) < CFG["fallback_min_pool"]:
            if s_full is not None:
                cand = np.flatnonzero(group_elig & (s_full > 0))
                extra = cand[np.argsort(-s_full[cand], kind="stable")]
            else:
                cand = np.flatnonzero(group_elig)
                extra = cand[np.argsort(-self.fresh[cand], kind="stable")]
            extra = extra[~np.isin(extra, ix)]
            # walk the whole pool in chunks until enough survive the user's filters (cheap: masks only)
            got, got_loc = [], []
            need = CFG["fallback_n"]
            for start in range(0, len(extra), 5000):
                ch = extra[start:start + 5000]
                k2, l2 = self.user_filter(u, ch)
                k2 &= ~self._seen(u, ch)
                got.append(ch[k2])
                got_loc.append(l2[k2])
                if sum(len(g) for g in got) >= need:
                    break
            if got:
                ex = np.concatenate(got)[:need]
                el = np.concatenate(got_loc)[:need]
                ix = np.concatenate([ix, ex])
                loc = np.concatenate([loc, el])
                # top-up docs rank after the pool, in walk order
                floor = (gsc.min() if len(gsc) else 1.0) * 0.5
                gsc = np.concatenate([gsc, floor / (1 + np.arange(len(ex), dtype=np.float32))])
                src = np.concatenate([src, np.ones(len(ex), np.int8)])
                seen = np.concatenate([seen, np.zeros(len(ex), bool)])
        if len(ix) == 0:
            return [], None, None
        gp_use, base_retr = None, None
        if CFG["user_rescore"]:
            gp_use = gp if (gp is not None and src.max(initial=0) == 0) else (
                GroupPool(self, ix) if gp is not None else None)
        else:
            bm = s_full[ix] if s_full is not None else np.zeros(len(ix), np.float32)
            base_retr = np.clip(bm / bm_norm, 0, 1) if bm_norm > 0 else np.zeros(len(ix), np.float32)
        # C11: one feature function for serving and training (ranker.py), scored by CFG["ranker"]
        F, aux = R.pool_features(self, u, ix, gsc, loc, gp_use, base_retr)
        core, hits, cov_mode, own_bm, own_cos = aux["core"], aux["hits"], aux["cov_mode"], aux["own_bm"], aux["own_cos"]
        score = self.score_fn(F)
        order_all = np.argsort(-score, kind="stable")
        if u.get("company_groups"):  # a narrow employer filter shows fewer jobs rather than fill up with unrelated ones
            rel = (F["title"] >= CFG["narrow_min_title"]) | (F["arch"] >= CFG["narrow_min_arch"])
            order_all = order_all[rel[order_all]]
        sp = u.get("level_span")
        if sp and sp[1] > sp[0]:   # a span of levels: every level in it gets its share of the list, not only the top-scored
            order_all = _mix_levels(order_all, self.level[ix], sp, {**CFG["range_level_w"], **(u.get("range_level_w") or {})})
        c = u.get("country")
        abroad = (self.visa[ix] & self.onsite_like[ix] & ~self.country_mask(c)[ix]) if c else None
        order = order_all[~seen[order_all]] if seen.any() else order_all
        tkey = self.title_key[ix] if CFG["dedup_titles"] else None
        order, n_head = _diversify(order, self.company_key[ix], top_k, CFG["max_per_company"], abroad,
                                   CFG["max_visa_abroad_top"], tkey)
        n_pick = min(top_k, n_head) if CFG["strict_company_cap"] else min(top_k, len(order))
        picks = [("main", int(o), None) for o in order[:n_pick]]
        n_ex = CFG["explore_slots"]
        if n_ex > 0 and n_pick >= 2 and top_k >= 2:
            picks = self.explore(u, ix, score, picks, top_k, n_ex, core, abroad, cov_mode)
        rows = []
        for r, (kind, o, info) in enumerate(picks, 1):
            if kind == "main":
                d = int(ix[o])
                rows.append({"user_id": u["user_id"], "date": self.day, "rank": r, "uid": self.uid[d],
                             "score": float(score[o]),
                             "reasons": reasons(self, u, d, [core[j] for j in np.flatnonzero(hits[o])], core,
                                                float(loc[o]))})
            else:
                d = info["doc"]
                rows.append({"user_id": u["user_id"], "date": self.day, "rank": r, "uid": self.uid[d],
                             "score": info["score"], "reasons": info["reasons"]})
                self.explore_rows.append({"user_id": u["user_id"], "uid": self.uid[d], "position": r,
                                          "kind": info["kind"], "arch_id": info.get("arch_id"),
                                          "level_gap": int(self.level[d]) - int(u["level"])})
        full = None
        if keep_all:                                   # the profile's ranking, already-shown jobs included
            fo = order if not seen.any() else _diversify(order_all, self.company_key[ix], top_k,
                                                         CFG["max_per_company"], abroad, CFG["max_visa_abroad_top"],
                                                         tkey)[0]
            full = pl.DataFrame({"uid": self.uid[ix[fo]], "score": score[fo],
                                 **{k: v[fo] for k, v in F.items()},
                                 **{f"{k}_fit": F[k][fo] for k in ("title", "arch", "exp", "lang")},
                                 "from_fallback": src[fo], "already_shown": seen[fo]}
                                ).with_row_index("rank", offset=1)
        personal = None
        if _personal(u["user_id"]):
            po = np.argsort(-F["retrieval"], kind="stable")[: CFG["store_personal_n"]]
            d = ix[po]
            personal = pl.DataFrame({
                "group_key": "", "uid": self.uid[d], "bm25": own_bm[po],
                "ann": pl.Series(np.where(np.isnan(own_cos[po]), None, own_cos[po]).tolist(), dtype=pl.Float32),
                "rrf": F["retrieval"][po], "rank": np.arange(1, len(d) + 1, dtype=np.int32)})
        return rows, full, personal

    # ------------------------------------------------------------------ exploration (C9/C7)
    @property
    def arch_docs(self) -> dict[int, np.ndarray]:
        """archetype -> doc ids whose TOP archetype it is (loading >= explore_min_arch_w), highest loading first."""
        if self._arch_docs is None:
            self._arch_docs = {}
            self.job_arch1 = np.full(self.n, -1, np.int32)
            p = contracts.path("job_archetypes", self.day, self.dev)
            if os.path.exists(p):
                ja = (pl.read_parquet(p, columns=["uid", "arch_ids", "arch_w"])
                      .filter(pl.col("arch_w").list.len() > 0)
                      .select("uid", pl.col("arch_ids").list.get(pl.col("arch_w").list.arg_max()).cast(pl.Int32).alias("a"),
                              pl.col("arch_w").list.max().alias("w"))
                      .unique("uid", keep="first"))
                if not hasattr(self, "_uid_idx"):
                    self._uid_idx = pl.DataFrame({"uid": self.uid, "idx": np.arange(self.n, dtype=np.int64)})
                j = self._uid_idx.join(ja, on="uid", how="inner")
                idx, a, w = j["idx"].to_numpy(), j["a"].to_numpy(), j["w"].to_numpy()
                self.job_arch1[idx] = a
                ok = w >= CFG["explore_min_arch_w"]
                idx, a, w = idx[ok], a[ok], w[ok]
                o = np.lexsort((-w, a))
                idx, a = idx[o], a[o]
                cut = np.flatnonzero(np.diff(a)) + 1
                for part_i, part_a in zip(np.split(idx, cut), np.split(a, cut)):
                    if len(part_a):
                        self._arch_docs[int(part_a[0])] = part_i
        return self._arch_docs

    def explore(self, u: dict, ix, score, picks: list, top_k: int, n_ex: int, core, abroad, cov_mode=None) -> list:
        """Replace the last n_ex picks of a full top_k (or append to a short one) with jobs from the user's 2nd/3rd
        archetype or an adjacent level, chosen uniformly among the explore_top best by a seeded RNG (user, date)."""
        rng = np.random.default_rng(zlib.crc32(f"{u['user_id']}|{self.run_date}".encode()))
        main = picks[: top_k - n_ex] if len(picks) >= top_k else list(picks)
        taken = {int(ix[o]) for _, o, _ in picks}
        comp = {self.company_key[int(ix[o])] for _, o, _ in main}
        n_abroad = int(sum(bool(abroad[o]) for _, o, _ in main)) if abroad is not None else 0
        sources = [("arch", a, w) for a, w in P.ranked_archs(u)[1:3] if w > 0]
        sources.append(("level", None, CFG["explore_level_w"]))
        out = []
        for _ in range(n_ex):
            got = None
            cand = list(sources)
            while cand and got is None:
                wts = np.array([max(x[2], 1e-6) for x in cand], np.float64)
                k = int(rng.choice(len(cand), p=wts / wts.sum()))
                kind, a, _ = cand.pop(k)
                got = self._explore_from(u, kind, a, ix, score, main, taken, comp, n_abroad, core, rng, cov_mode)
            if got is None:
                break
            out.append(("explore", -1, got))
            taken.add(got["doc"])
            comp.add(self.company_key[got["doc"]])
        if not out:
            return picks
        pos = CFG["explore_position"] or top_k
        pos = max(1, min(pos, len(main) + 1)) - 1
        return main[:pos] + out + main[pos:]

    def _explore_from(self, u, kind, a, ix, score, main, taken, comp, n_abroad, core, rng, cov_mode=None):
        cap_abroad = CFG["max_visa_abroad_top"]
        c = u.get("country")
        # picked roles with a graph scope: the "something different" pick stays inside the roles asked for
        gv = self.graph_scope(u)[0] if u.get("roles_explicit") else None
        if kind == "level":
            gaps = [int(self.level[int(ix[o])]) - int(u["level"]) for _, o, _ in main
                    if self.level_sure[int(ix[o])]]
            want = sorted((-1, 1), key=lambda g: (gaps.count(g), -g))      # the adjacent level the picks lack
            for g in want:
                d_all = ix
                ok = (self.level_sure[d_all] & (self.level[d_all] - int(u["level"]) == g)
                      & ~np.isin(d_all, list(taken)) & ~np.isin(self.company_key[d_all], list(comp))
                      & ~self._seen(u, d_all))
                if gv is not None:
                    ok &= gv[d_all] > 0
                if c and cap_abroad >= 0 and n_abroad >= cap_abroad:
                    ok &= ~(self.visa[d_all] & self.onsite_like[d_all] & ~self.country_mask(c)[d_all])
                pos = np.flatnonzero(ok)
                if not len(pos):
                    continue
                best = pos[np.argsort(-score[pos], kind="stable")[: CFG["explore_top"]]]
                o = int(best[int(rng.integers(len(best)))])
                d = int(ix[o])
                head = "Something a bit different: " + (
                    "one level up from your usual picks" if g > 0 else "one level below your usual picks")
                return {"doc": d, "kind": "level", "score": float(score[o]),
                        "reasons": head + " · " + self._reasons_for(u, d, core, cov_mode)}
            return None
        docs = self.arch_docs.get(int(a))
        if docs is None or not len(docs):
            return None
        need = CFG["explore_pool"]
        got, got_loc = [], []
        for start in range(0, len(docs), 2000):
            ch = docs[start:start + 2000]
            k2, l2 = self.user_filter(u, ch)
            k2 &= ~np.isin(ch, list(taken)) & ~np.isin(self.company_key[ch], list(comp)) & ~self._seen(u, ch)
            if gv is not None:
                k2 &= gv[ch] > 0
            if c and cap_abroad >= 0 and n_abroad >= cap_abroad:
                k2 &= ~(self.visa[ch] & self.onsite_like[ch] & ~self.country_mask(c)[ch])
            got.append(ch[k2])
            got_loc.append(l2[k2])
            if sum(len(x) for x in got) >= need:
                break
        cd = np.concatenate(got)[:need] if got else np.zeros(0, np.int64)
        if not len(cd):
            return None
        cl = np.concatenate(got_loc)[:need]
        cov, _, _ = self.coverage(u, cd, core, cov_mode or "ids")
        w = CFG["weights"]
        ex = self.fit_features(u, cd)
        ex.pop("title")       # exploring a different archetype: the user's target title is not the yardstick
        sc = (w["coverage"] * cov + w["level"] * self.level_fit(u, cd) + w["location"] * cl
              + w["fresh"] * self.fresh[cd] + sum(w[k] * v for k, v in ex.items())).astype(np.float32)
        _, d_u = np.unique(self.company_key[cd], return_index=True)    # one per company among the finalists
        keep = np.zeros(len(cd), bool)
        keep[d_u] = True
        pos = np.flatnonzero(keep)
        best = pos[np.argsort(-sc[pos], kind="stable")[: CFG["explore_top"]]]
        o = int(best[int(rng.integers(len(best)))])
        d = int(cd[o])
        rank = 1 + [x for x, _ in P.ranked_archs(u)].index(int(a))
        head = f"Something a bit different: from your #{rank} interest ({self.arch_text.name(a)})"
        return {"doc": d, "kind": "arch", "arch_id": int(a), "score": float(sc[o]),
                "reasons": head + " · " + self._reasons_for(u, d, core, cov_mode)}

    def _reasons_for(self, u, d, core, cov_mode=None) -> str:
        _, H, _ = self.coverage(u, np.array([d]), core, cov_mode or "ids")
        lf = self.user_filter(u, np.array([d]))[1][0]
        return reasons(self, u, d, [core[j] for j in np.flatnonzero(H[0])] if len(core) else [], core, float(lf))

    # ------------------------------------------------------------------ location
    def loc_mask(self, country, remote_only, visa=True, countries_ok=(), remote_abroad=False) -> np.ndarray:
        """Location eligibility over the whole corpus for (country, remote_only, visa allowed, countries_ok), before
        personal prefs. Cached. Home country: onsite/hybrid there and remote jobs whose scope includes it; other
        countries_ok: onsite/hybrid there only (a remote job's scope is where the worker lives); remote_global and
        remote_unspecified everywhere; visa-abroad onsite only when visa is allowed."""
        key = (country, bool(remote_only), bool(visa), tuple(countries_ok or ()), CFG["remote_unspec"], bool(remote_abroad))
        if key not in self._loc_mask:
            if country:
                inc = self.country_mask(country)
                ok = inc | self.remote_global | (self.remote_unspec if self.remote_unspec_ok(country) else False)
                for c2 in key[3]:
                    if c2 != country:
                        ok = ok | (self.onsite_like & self.country_mask(c2))
                if remote_abroad:                # remote from anywhere, worked from home
                    ok = ok | self.remote_any
                if remote_only:
                    ok = ok & self.remote_any
                elif visa:
                    ok = ok | (self.visa & self.onsite_like)
            else:
                ok = self.mode != "unknown"
                ok = ok & self.remote_any if remote_only else ok
            self._loc_mask[key] = ok
        return self._loc_mask[key]

    def core_skills(self, u: dict, ix: np.ndarray, gsc) -> list[str]:
        """The user's n core skills. core_from_pool: weight x (0.25 + share of the user's best-retrieved 300 jobs that
        ask for it), so a real but off-target skill ("SAP" for an AI engineer) gives way to what these jobs ask for."""
        ids, ws = list(u.get("skill_ids") or []), list(u.get("skill_w") or [])
        n = CFG["n_core_skills"]
        if not CFG["core_from_pool"] or self.js_indptr is None or len(ids) <= n or not len(ix):
            return P.core_skills(ids, ws)
        top = np.asarray(ix)[np.argsort(-np.asarray(gsc, np.float64), kind="stable")[:300]]
        H = self._job_skill_hits(top, [self.skill_code.get(s, -1) for s in ids])
        w = np.array([ws[i] if i < len(ws) else 0.0 for i in range(len(ids))], np.float64)
        score = w / max(w.max(), 1e-9) * (0.25 + H.mean(0))
        return [ids[i] for i in np.argsort(-score, kind="stable")[:n]]

    @staticmethod
    def tight(u: dict) -> bool:
        """Experienced users from level tight_from_level up: no step up and a tighter years gate unless they opt in to
        stretch (blind grades, round 6: '5+ years' senior roles shown to 2-5-year users were the top miss)."""
        n = CFG["tight_from_level"]
        return n is not None and not u.get("stretch") and not u.get("level_span") and \
            u.get("stage") not in CFG["strict_stages"] and             int(u.get("level") or 0) >= n

    @staticmethod
    def remote_unspec_ok(country) -> bool:
        pol = CFG["remote_unspec"]
        return pol == "everywhere" or (pol == "us_only" and country == "US")

    def role_candidates(self, u: dict, elig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Jobs fetched by the user's picked roles: eligible, allowed by their location and recency window, whose title
        fit (exact title or learned field) >= role_retrieve_min; top role_retrieve_n by title fit then freshness.
        -> (doc ids, RRF scores 1/(k + rank))."""
        mask = elig & self.loc_mask(*self.loc_key(u))
        ma = u.get("max_age_days")
        if ma:
            mask &= ~(self.age > ma)
        ix = np.flatnonzero(mask)
        if not len(ix):
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        rtoks = {t for toks, _ in P.role_phrases(u) for t in toks} - P.TITLE_NOISE
        pre = np.fromiter((bool(self._title_toks[c] & rtoks) for c in self._title_code[ix].tolist()), bool, len(ix))
        rf = self.role_field(u)
        if rf is not None:
            pre |= rf[ix] >= CFG["role_retrieve_min"]
        gv, _ = self.graph_scope(u)
        if gv is not None:
            pre |= gv[ix] > 0
        ix = ix[pre]
        tf = self.title_fit(u, ix)
        ok = tf >= CFG["role_retrieve_min"]
        ix, tf = ix[ok], tf[ok]
        order = np.lexsort((-self.fresh[ix], -tf))[:CFG["role_retrieve_n"]]
        k = CFG["rrf_k"]
        return ix[order].astype(np.int64), (1.0 / (k + np.arange(1, len(order) + 1))).astype(np.float32)

    def local_lists(self, group_key, members, s_full, elig, ann_full):
        """C9 small-market mitigation: one extra top-N per distinct (country, remote_only, visa) in the group, over
        the jobs that location allows, re-using the group's BM25 and ANN score vectors (no new query), fused by RRF.
        Keyed '<group>@<CC>[:remote]'. -> {(country, remote_only, visa): (doc ids, rrf)}"""
        out = {}
        N = CFG["n_local"]
        k = CFG["rrf_k"]
        keys = {self.loc_key(u) for u in members}
        for c, ro, vi, cok, ra in sorted(keys, key=str):
            mask = elig & self.loc_mask(c, ro, vi, cok, ra)
            lists = []
            if s_full is not None:
                pool = np.flatnonzero(mask & (s_full > 0))
                lists.append(_top(pool, s_full[pool], N))
            else:
                pool = np.flatnonzero(mask)
                lists.append(_top(pool, self.fresh[pool], N))
            if ann_full is not None:
                pool = np.flatnonzero(mask & np.isfinite(ann_full))
                lists.append(_top(pool, ann_full[pool], N))
            rrf = {}
            for lst in lists:
                for r, d in enumerate(lst.tolist(), 1):
                    rrf[d] = rrf.get(d, 0.0) + 1.0 / (k + r)
            order = sorted(rrf, key=lambda d: -rrf[d])[:N]
            out[(c, ro, vi, cok)] = (np.array(order, np.int64), np.array([rrf[d] for d in order], np.float32))
        return out

    def _cand_frame(self, key, idx, rrf, s_full, ann_full):
        return pl.DataFrame({
            "group_key": key, "uid": self.uid[idx] if len(idx) else np.array([], dtype=object),
            "bm25": (s_full[idx] if s_full is not None else np.zeros(len(idx))).astype(np.float32),
            "ann": _ann_col(ann_full, idx), "rrf": rrf.astype(np.float32),
            "rank": np.arange(1, len(idx) + 1, dtype=np.int32)})

    # ------------------------------------------------------------------ one group end to end
    def match_group(self, group_key: str, members: list[dict], keep_all_for=()):
        t0 = time.perf_counter()
        cand, cand_idx, s_full, elig, ann_full, cand_rrf = self.retrieve(group_key, members)
        local = self.local_lists(group_key, members, s_full, elig, ann_full) if CFG["n_local"] else {}
        # storage only (pools below use the full in-memory lists): group top store_group_n, locals top store_local_n
        nl = CFG["store_local_n"]
        cands = [cand.head(CFG["store_group_n"])] + [
            self._cand_frame(f"{group_key}@{c}{':remote' if ro else ''}{'' if vi else ':novisa'}"
                             f"{'+' + '+'.join(x for x in cok if x != c) if len(cok) > 1 else ''}",
                             ix[:nl], rr[:nl], s_full, ann_full)
            for (c, ro, vi, cok), (ix, rr) in local.items() if nl > 0]
        # each user's pool: group list ∪ their local list, with group score = RRF over the two lists
        g_rrf = dict(zip(cand_idx.tolist(), cand_rrf.tolist()))
        pools = {}
        for key, (ix, rr) in local.items():
            sc = dict(g_rrf)
            for d, v in zip(ix.tolist(), rr.tolist()):
                sc[d] = sc.get(d, 0.0) + v
            p = np.fromiter(sc.keys(), np.int64, len(sc))
            pools[key] = (p, np.fromiter(sc.values(), np.float32, len(sc)))
        default = (cand_idx, cand_rrf)
        t_gp = time.perf_counter()
        need_gp = CFG["user_rescore"] and any(P.user_tokens(u) or u["user_id"] in self.user_vec for u in members)
        gp = None
        inj = [self.inject[u["user_id"]] for u in members if u["user_id"] in self.inject]
        # picked roles also fetch: retrieval runs on the resume text, so without this a user who picks "Backend
        # Engineer" on an AI resume only re-ranks AI-flavoured jobs (the role never reaches the candidate pool)
        role_add = {u["user_id"]: self.role_candidates(u, elig) for u in members
                    if u.get("roles_explicit") and CFG["role_retrieve_n"]}
        inj = inj + [ix for ix, _ in role_add.values()]
        if need_gp:
            allp = np.unique(np.concatenate([cand_idx] + [p for p, _ in pools.values()] + inj))
            gp = GroupPool(self, allp)
        self.grouppool_s += time.perf_counter() - t_gp
        t1 = time.perf_counter()
        bm_norm = float(s_full[cand_idx].max()) if (s_full is not None and len(cand_idx)) else 0.0
        rows, fulls = [], {}
        for u in members:
            pool, gsc = pools.get(self.loc_key(u), default)
            if u["user_id"] in self.inject:     # training only (train.py): labeled jobs outside the pool, group score 0
                extra = self.inject[u["user_id"]]
                extra = np.unique(extra[~np.isin(extra, pool)])
                self.injected[u["user_id"]] = set(self.uid[extra].tolist())
                pool, gsc = np.concatenate([pool, extra]), np.concatenate([gsc, np.zeros(len(extra), np.float32)])
            if u["user_id"] in role_add:          # union, group score = RRF over the lists (as local lists do)
                rix, rsc = role_add[u["user_id"]]
                sc = dict(zip(pool.tolist(), gsc.tolist()))
                for d, v in zip(rix.tolist(), rsc.tolist()):
                    sc[d] = sc.get(d, 0.0) + v
                pool = np.fromiter(sc.keys(), np.int64, len(sc))
                gsc = np.fromiter(sc.values(), np.float32, len(sc))
            r, full, personal = self.rank_user(u, pool, gsc, s_full, elig, bm_norm, gp=gp,
                                               keep_all=u["user_id"] in keep_all_for)
            rows += r
            if full is not None:
                fulls[u["user_id"]] = full
            if personal is not None:
                cands.append(personal.with_columns(pl.lit(f"u:{u['user_id']}|{group_key}").alias("group_key")))
        t2 = time.perf_counter()
        return pl.concat(cands), rows, fulls, (t1 - t0, t2 - t1)


class GroupPool:
    """BM25 term weights and embeddings of one group's candidate docs (sorted doc ids), sliced once per group so each
    member's own query costs a sparse column slice + a small dense matvec, never a corpus-wide scan."""

    def __init__(self, m: Matcher, docs: np.ndarray):
        self.docs = np.asarray(docs, np.int64)
        srt = np.argsort(self.docs, kind="stable")
        self._sorted, self._perm = self.docs[srt], srt
        self.X = m.index.doc_major[self.docs].tocsc()
        self.E = None
        if m.ann is not None and m.user_vec:
            has, E = m.ann.doc_matrix(self.docs)
            if len(has):
                self.E = np.zeros((len(self.docs), E.shape[1]), np.float32)
                self.E[has] = E
                self.has = np.zeros(len(self.docs), bool)
                self.has[has] = True

    def positions(self, ix: np.ndarray) -> np.ndarray:
        """Rows of these doc ids in the pool (every id must be in the pool)."""
        p = np.searchsorted(self._sorted, ix)
        return self._perm[p]

    def bm25(self, pos: np.ndarray, ids: np.ndarray, w: np.ndarray) -> np.ndarray:
        s = self.X[:, ids] @ w
        return np.asarray(s, np.float32).ravel()[pos]

    def cosine(self, pos: np.ndarray, v: np.ndarray) -> np.ndarray:
        c = self.E @ v                      # whole pool (contiguous matvec) then gather: cheaper than E[pos] @ v
        c[~self.has] = np.nan
        return c[pos]


def _rrf_of(score: np.ndarray, k: int, positive_only=False) -> np.ndarray:
    """1/(k + rank) by descending score; docs with score <= 0 (positive_only) or -inf get no contribution."""
    order = np.argsort(-score, kind="stable")
    rank = np.empty(len(score), np.int64)
    rank[order] = np.arange(1, len(score) + 1)
    out = 1.0 / (k + rank)
    bad = (score <= 0) if positive_only else ~np.isfinite(score)
    out[bad] = 0.0
    return out


def _top(pool: np.ndarray, score: np.ndarray, n: int) -> np.ndarray:
    if len(pool) > n:
        part = np.argpartition(-score, n - 1)[:n]
        return pool[part[np.argsort(-score[part], kind="stable")]]
    return pool[np.argsort(-score, kind="stable")]


def _ann_col(ann_full, idx) -> pl.Series:
    if ann_full is None or len(idx) == 0:
        return pl.Series([None] * len(idx), dtype=pl.Float32)
    a = ann_full[idx]
    return pl.Series(np.where(np.isfinite(a), a, np.nan), dtype=pl.Float32).fill_nan(None)


def _personal(user_id: str) -> bool:
    mode = CFG["personal_candidates"]
    return mode == "all" or (mode == "real" and not str(user_id).startswith("syn:"))


def company_keys(names) -> list[str]:
    """Same normalisation as jobs.company_key_expr, for never_companies entries."""
    return pl.DataFrame({"company": list(names)}, schema={"company": pl.String}).select(company_key_expr())[
        "company_key"].to_list()


def _mix_levels(order: np.ndarray, level: np.ndarray, span, weights: dict) -> np.ndarray:
    """Weighted round robin over the levels of span (lo, hi): the next slot goes to the level furthest below its share
    (taken / weight), which then gives its best remaining job. Levels outside the span (interns let in by the job type,
    for example) count as the nearest end. Score order is kept within a level; a level that runs out drops out."""
    lo, hi = span
    lv = np.clip(level[order], lo, hi)
    queues = {L: list(order[lv == L]) for L in range(lo, hi + 1)}
    w = {L: float(weights.get(L, 1.0)) for L in queues}
    taken = {L: 0 for L in queues}
    pos = {L: 0 for L in queues}
    out = []
    while len(out) < len(order):
        live = [L for L in queues if pos[L] < len(queues[L]) and w[L] > 0]
        if not live:        # only zero-weight levels left: their jobs go last, in score order
            rest = [o for L in queues for o in queues[L][pos[L]:]]
            out.extend(sorted(rest, key=list(order).index))
            break
        L = min(live, key=lambda k: (taken[k] / w[k], k))
        out.append(queues[L][pos[L]])
        pos[L] += 1
        taken[L] += 1
    return np.asarray(out, dtype=order.dtype)


def _diversify(order: np.ndarray, company: np.ndarray, top_k: int, max_per: int, capped: np.ndarray | None = None,
               max_capped: int = -1, title_key: np.ndarray | None = None) -> np.ndarray:
    """Stable re-order so the first top_k picks hold at most max_per jobs per company (0 = no cap) and at most
    max_capped jobs flagged in `capped` (e.g. visa-abroad fallbacks; -1 = no cap). Skipped jobs keep score order after
    them. If the pool runs short, the head is shorter and the rest follow in score order.
    title_key (optional): duplicate postings -- same normalised title at the same company, or at a company whose key
    contains the other's ("deepmind" / "googledeepmind") -- keep only the best one in the head.
    -> (order, head length): with strict_company_cap only the head is picked (fewer than top_k rather than a repeat)."""
    if (max_per <= 0 and (capped is None or max_capped < 0) and title_key is None) or len(order) <= 1:
        return order, min(top_k, len(order))
    head, cnt, rest, n_cap = [], {}, [], 0
    titles: dict[str, list[str]] = {}                    # title key -> company keys already in the head
    lst = order.tolist()
    for i, o in enumerate(lst):
        if len(head) >= top_k:                           # head full: the rest keeps score order
            rest += lst[i:]
            break
        c = company[o]
        cap = capped is not None and max_capped >= 0 and bool(capped[o])
        dup = False
        if title_key is not None and title_key[o]:
            dup = any(c == c2 or (c and c2 and (c in c2 or c2 in c)) for c2 in titles.get(title_key[o], ()))
        if (len(head) < top_k and (max_per <= 0 or cnt.get(c, 0) < max_per) and not (cap and n_cap >= max_capped)
                and not dup):
            head.append(o)
            cnt[c] = cnt.get(c, 0) + 1
            n_cap += cap
            if title_key is not None and title_key[o]:
                titles.setdefault(title_key[o], []).append(c)
        else:
            rest.append(o)
    return np.array(head + rest, dtype=order.dtype), len(head)
