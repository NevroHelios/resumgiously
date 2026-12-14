"""All tunable knobs of the nightly match in one dict (day-0: hand-set, then sanity-checked on the golden set)."""

CFG = {
    # ---- C9 retrieval ----
    "n_candidates": 1000,          # per group: top N of the fused list -> `candidates` (the contract's "top 1000")
    "rrf_k": 60,                   # rrf = sum over lists of 1/(rrf_k + rank) (BM25 + ANN, group and per user)
    "title_repeat": 3,             # job text = title x3 + must-haves + first desc_tokens of description
    "desc_tokens": 300,
    "target_repeat": 2,            # user query = target_text x2 + query_text (stated target anchors retrieval, C7)
    "group_query_min_share": 0.2,  # multi-user group query: tokens used by >= 20% of members ...
    "group_query_max_tokens": 64,  # ... at most this many
    "n_local": 1000,               # + per (country, remote_only) in the group: local top N (C9 small-market mitigation)
    "fallback_min_pool": 30,       # a user with fewer eligible candidates in the group top N gets a personal top-up
                                   # from the group's full BM25 vector (C9 mitigation for small markets)
    "fallback_n": 300,
    # ---- what is written to `candidates` (the in-memory lists above are unchanged; this only caps storage) ----
    "store_group_n": 1000,         # group list: the contract's top 1000
    "store_local_n": 200,          # per local list '<group>@<CC>...': top 200 (debug / small-market checks)
    "store_personal_n": 200,       # per user list 'u:<user_id>|<group>': top 200 (evaluate's recall@50/200)
    # ---- BM25 index build (index.py) ----
    "bm25_min_df": 1,              # drop terms found in fewer docs (1 = keep all, identical to bm25s); the
                                   # full corpus uses bm25_min_df_full to keep the vocab (and RAM) small
    "bm25_min_df_full": 2,
    "index_batch": 50_000,         # docs per tokenizer batch (streamed from the parquet; never the whole corpus)
    "index_workers": 6,            # tokenizer processes (0 = in-process)
    # ---- already shown (C7 impression log) ----
    "shown_window_days": 30,       # a job in the user's impressions of the last N days (before the match day) is
                                   # never shown again (0 = off)
    # ---- exploration (C9/C7: learn beyond the dominant archetype) ----
    "explore_slots": 1,            # picks of the top_k reserved for something a bit different (0 = off)
    "explore_position": None,      # 1-based slot it takes (None = the last of the top_k)
    "explore_top": 5,              # pick uniformly among this many best explore candidates, seeded by (user, date)
    "explore_pool": 50,            # explore candidates scored per source (after the user's filters)
    "explore_min_arch_w": 0.3,     # a job counts for archetype a when a is its top archetype with loading >= this
    "explore_level_w": 0.25,       # chance weight of the adjacent-level source vs the 2nd/3rd archetype weights
    # ---- C8 dense list (ANN) ----
    "ann": True,                   # use features/job_emb_<day>.npy when present (model/prefix/dim read from its meta)
    "ann_n": 1000,                 # group ANN top N, fused with the group BM25 list by RRF
    "ann_query_max_len": 256,      # query-side max tokens (target + skills + 3 bullets fit)
    "ann_cpu_max_queries": 1000,   # refuse to encode more than this many queries without CUDA
    # ---- per-user rescoring (C9: the group query dilutes a user's distinctive terms) ----
    "user_rescore": True,          # rank the user's pool (group list + local list) by RRF of: group rank, the user's
                                   # OWN BM25 query scored on the pool docs only, the user's OWN embedding cosine
    "user_rescore_lists": {"group": 0.5, "bm25": 1.0, "ann": 1.0},   # weighted RRF (0 = off): the
                                   # user's own lists outweigh the group list, which is only a proxy for them
    "personal_candidates": "real", # write each real user's fused pool (top store_personal_n) to `candidates` as 'u:<user_id>|<group>'
                                   # ('real' | 'all' | 'none'); evaluate reads it as the user's retrieval list
    # ---- eligibility ----
    "show_restricted": True,       # JobSpy rows (Indeed/LinkedIn/Glassdoor/Naukri) are internal-use data. True for tests
                                   # (the user asked not to restrict anything); production sets False -> never shown
    "exp_unknown": 1.0,            # round 8: experience fit when the JD states no years
    "min_core_hits": 0,            # round 8: jobs matching fewer of the user's core skills sink to the bottom
    "min_desc_chars": 0,           # round 7 (web sets 200): jobs with less JD text than this are not eligible
    "gigs_separate": False,        # round 7: labelling / rating / talent-hub gigs out of the list
    "job_types": None,             # round 7: allowed job types when the user states none (None = all)
    "conflict_ext": False,         # round 7: role-conflict list + marketing, growth, e-commerce, SEO, labelling ...
    "conflict_gate": "soft",       # "soft" (score -0.7) | "hard" (title naming another occupation is dropped)
    "core_from_pool": False,       # round 7: core skills = the user's skills that their retrieved jobs ask for
    "tech_only": False,            # serving scope (web sets True): only technical jobs (embedded set, job_emb_index)
    "dated_only": False,           # serving scope (web sets True): only jobs whose source gives a posting date
    "max_age_days": 365,           # older postings are not eligible; unknown post date stays eligible
    # a pay floor vs a job with no stated pay (corpus field or description): "estimate" = it passes only when the
    # conservative estimate (job_salary_est est_lo: model q05 x company factor) reaches the floor (held-out: 1-6% of
    # such admitted jobs truly pay below); "pass" = it always passes (before 2026-12-09); jobs with no estimate pass
    "pay_floor_unlisted": "estimate",
    "level_window": (-1, 1),       # default offsets around the user level (C16) when the profile has none
    # students and new grads: their level comes from the education stage (reliable), so the band is hard with no step
    # up and the years gate is tight; experienced users' level is read from title words (noisy), so they keep +1 and
    # the looser years gate (round 4: a hard band for everyone cost held-out 0.680 -> 0.456)
    # 2026-12-09: students and new grads merged into exp_0_2, which keeps (-1, +1) and the normal years gate (a new
    # grad working at an org lost that org's next-level roles); the mechanism stays for any stage put back here
    "strict_stages": (),
    "exp_gate_slack_strict": 0.5,
    # experience range a user picks (2026-12-10: "new grad" is back as a choice, and a user can span stages, e.g. new
    # grad -> 0-2 years): job levels each stage covers, the years its top stage gates on, and which tops gate tightly.
    # Every level inside the range is "your level" (level fit 1, no tight mode); a range is never inferred from a resume
    "range_levels": {"new_grad": (0, 1), "exp_0_2": (1, 1), "exp_2_5": (2, 2), "exp_5_10": (3, 3),
                     "exp_10_plus": (4, 6)},
    "range_years": {"new_grad": 0.0, "exp_0_2": 1.0, "exp_2_5": 3.0, "exp_5_10": 6.0, "exp_10_plus": 10.0},
    "range_strict": ("new_grad",),
    # share of the list per job level inside a chosen span (weighted round robin; missing = 1.0, 0 = only after the rest).
    # Even by default: new grad -> 2-5 years showed 28 of 30 mid-level jobs when the span was only a filter
    "range_level_w": {},
    # company-type filter (u["company_groups"]): only jobs whose title or role type fits the user stay. "Only early
    # startups" on an ML resume filled with Talent Operations / L1 Database Ops (title fit <= 0.29, role-type fit
    # <= 0.27) after the three real fits (title fit 1.0); 2026-12-10, real resumes
    "narrow_min_title": 0.5,
    "narrow_min_arch": 0.5,
    "stretch_level_up": 1,         # a user who opts in to stretch roles also gets this many levels above their own
    "level_hard_min_conf": 0.6,    # the level band is a hard filter only for jobs whose level is this certain
    "visa_min_user_level": None,   # onsite/hybrid abroad with sponsors_visa: only when the profile says
                                   # open_to_relocate=True. None: an unknown open_to_relocate means "no" (graders: onsite
                                   # abroad is a 0 for every user who did not ask for it); an int N restores the old
                                   # "from level N up" guess for profiles without the field
    "countries_ok_fit": 0.9,
    "remote_unspec": "us_only",    # round 6: remote jobs naming no country/region are shown only to US users ("everywhere" | "us_only" | "none")
    # ---- experience gate (C2 exp_min vs the user's exp_years; fallback: years implied by the stage) ----
    "exp_gate_slack": 2.0,         # exp_min > exp_years + slack -> gated (graders: asked >= years + 3 is a 0)
    "exp_gate_slack_stretch": 2.0, # with stretch on, for every stage
    "tight_from_level": 2,         # round 6 (blind grades, +0.11): users at this level or above (not students, no stretch): band (-1, 0), slack below
    "exp_gate_slack_tight": 1.0,
    "exp_gate": "hard",            # "hard" (filtered like the level band) | "soft" (exp_fit 0, still rankable)
    "stage_years": {"exp_0_2": 1.0, "exp_2_5": 3.0,
                    "exp_5_10": 6.0, "exp_10_plus": 10.0},   # exp_years fallback (low end of the stage)
    "exp_level": [(8.0, 4), (5.0, 3), (2.0, 2), (0.0, 1)],  # exp_min >= y -> at least this job level, applied only
                                   # when C16 is unsure (level_conf < level_hard_min_conf): "5+ yrs" is senior
    "level_bump_max_conf": 0.7,    # years / JD cues may raise levels below this confidence (plain-title rule = 0.65)
    "exp_level_conf": 0.6,         # confidence given to a level raised that way (= the hard-band threshold)
    # ---- language (C2 langs_required vs the user's languages) ----
    "lang_gate": "hard",           # a JD requiring a language the user does not list: "hard" gate | "soft" (lang_fit 0)
                                   # profiles without `languages` are always soft, against the fallback below
    "lang_fallback": ["en"],       # + the user's country language (COUNTRY_LANG in profiles.py) when languages is null
    "max_visa_abroad_top": 2,      # visa-abroad jobs are a fallback: at most this many in the top_k
    # ---- C11 scorer (ranker.py): "linear" = the day-0 weights below | "lgbm" = LightGBM lambdarank over
    # ranker.FEATURES, model cache/ranker/lgbm_<day>.txt (train.py; falls back to linear if unusable) ----
    "ranker": "linear",
    "ranker_model": None,          # explicit model path (None = cache/ranker/lgbm_<day>.txt)
    # ---- C11 day-0 linear score (all features in [0, 1]) ----
    # retrieval = normalised RRF of the user's lists when user_rescore is on (else group bm25 / max)
    # title: the job title read as a role against the user's target roles (false friends: shared tools pull in SDR,
    # architect, sysadmin roles); arch: cosine of the user's archetype mix and the job's; exp: 1 when the user has the
    # years asked, falling linearly to 0 at the gate; lang: 0 for a required language the user lacks (soft mode)
    "weights": {"retrieval": 1.0, "coverage": 0.6, "level": 0.5, "location": 0.2, "fresh": 0.3,
                "title": 0.5, "arch": 0.3, "exp": 0.5, "lang": 0.5,
                "city": 0.5, "conflict": -0.7,    # round 2 (priors, not searched)
                "must": 0.4, "unverified": -0.15, "red_flag": -0.3,    # round 5 (priors)
                "filler": 0.0},                   # C6 skill-soup score; round 6 ablation sets it negative
    "must_min_n": 2,               # a job naming fewer must-have skills than this gets must_neutral
    "must_neutral": 0.6,
    "programs_separate": True,     # bootcamps / fellowships / residencies stay out of the main list (own list)
    "title_country_gate": True,   # a title naming only countries the user does not accept ("... - India") is dropped
    "city_fit": {"other": 0.4, "unknown": 0.8},   # in-country onsite/hybrid job outside the metros the user named
    "title_compound": True,        # title fit reads "front end"/"Front-End" as frontend, "full stack" as fullstack ...
    "role_strict_min": 0.6,        # roles_strict users: idf-weighted share of a role phrase the title must contain
    "title_precision": 0.0,        # round 9: exponent on title precision (0 = off: extra title words cost nothing);
                                   # blind-graded on resume targets: every precision / weight variant was worse
    "title_precision_explicit": 1.0,   # ... but for roles the user picked themselves (not measurable by that eval)
    "title_explicit_mult": 2.0,
    "role_tier_min_hits": 10,          # picked roles: with >= this many jobs of title fit >= 0.5 in the pool ...
    "role_tier_below": 0.3,            # ... jobs with title fit below this ...
    "role_tier_pen": 2.0,              # ... lose this much score (they rank after the role-titled jobs)        # title weight x2 for picked roles (round 10: x3 overrode level, -0.08;
                                       # x1 / x2 tie within noise, x2 ranks a plain "AI Engineer" above AI Security)
    "role_retrieve_n": 300,            # picked roles also fetch up to this many jobs by title / field fit (0 = off)
    "role_retrieve_min": 0.5,          # ... with title fit at least this
    "role_graph": True,                # picked roles that name role-graph nodes: scope by weighted importance
    "graph_hops": 3,
    "graph_decay": 0.5,
    "graph_mass": 0.95,
    "graph_min_rel": 0.25,             # scope drops nodes weaker than this x the strongest neighbour
    "role_field": True,                # picked roles: title fit = max(exact match, learned field fit x cap)
    "role_field_cap": 0.85,            # a same-field title never beats a title naming the role itself
    "field_change_mult": 0.5,          # title in another discipline (security, QA, network ...) the role lacks
    "title_secondary": 0.5,        # target phrases in brackets ("(Java, Go)") count half: a tool in the title is
                                   # weaker evidence of the role than the role words themselves
    "fresh_tau_days": 60.0,        # freshness = exp(-age / tau): a 4-month-old posting keeps ~0.12 (round 5: user asked for age decay)
    "fresh_unknown": 0.5,          # freshness when the post date is unknown
    "level_fit": {0: 1.0, -1: 0.8, 1: 0.7, -2: 0.4, 2: 0.3},   # by level_gap = job_level - user_level; else 0.1
    "level_unsure": 0.6,           # fit blended in by (1 - level_conf): a plain title says little about seniority
    "loc_fit": {"in_country": 1.0, "remote_global": 1.0, "remote_region": 1.0, "remote_unspecified": 0.6, "visa": 0.25},
    "n_core_skills": 8,            # user's top skills used for coverage and the "Matches x of your n core skills" reason
    "dedup_titles": True,          # same company (or one company name inside the other) + same normalised title
                                   # (seniority, gender tags and the company's own words dropped) -> keep the best one
    "max_per_company": 1,          # at most this many picks per company in the top_k (0 = no cap)
    "strict_company_cap": True,    # True: a user whose pool has too few companies gets fewer picks, never a repeat
    "top_k": 10,
}
