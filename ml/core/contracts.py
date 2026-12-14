"""Shared contracts between slices. Slices talk ONLY through these parquet tables; change a schema here, never inside a slice.

Every table lives at  features/<table>_<day>.parquet  (full corpus)  or  features/dev/<table>_<day>.parquet  (dev sample).
Use `path(table, day, dev)` to build paths and `validate(df, table)` before writing.
`uid` is the job id from the corpus; `user_id` is a user id (synthetic users: uint32; real users: string like "real:demo").
"""
import os
import polars as pl

DAY = "2026-12-07"
CORPUS = f"corpus/jobs_corpus_{DAY}.parquet"
DEV_CORPUS = f"features/dev/jobs_dev_{DAY}.parquet"     # ~120k-row sample with the same columns as CORPUS

SECTIONS = ["title", "requirements", "responsibilities", "nice_to_have", "about", "benefits", "other"]
LOC_MODES = ["onsite", "hybrid", "remote_global", "remote_region", "unknown"]
LEVELS = {0: "intern", 1: "entry", 2: "mid", 3: "senior", 4: "lead_staff", 5: "manager", 6: "director_plus"}
# career stage of a user profile. Since 2026-12-09 students and new graduates are one "0-2 years" stage (exp_0_2):
# the three early stages hid one-level-up roles from people already doing them (a new grad working at Kairos
# lost Kairos's own generalist roles). Old ids still read: canon_stage maps them.
STAGES = ["exp_0_2", "exp_2_5", "exp_5_10", "exp_10_plus"]
LEGACY_STAGES = {"year_1": "exp_0_2", "year_3_4": "exp_0_2", "new_grad": "exp_0_2"}
# the 7 stages the synthetic personas and labelled eval sets were generated with (frozen data, kept as made)
PERSONA_STAGES = ["year_1", "year_3_4", "new_grad", "exp_0_2", "exp_2_5", "exp_5_10", "exp_10_plus"]
STAGE_YEARS = {"exp_0_2": (0.0, 2.0), "exp_2_5": (2.0, 5.0), "exp_5_10": (5.0, 10.0), "exp_10_plus": (10.0, 60.0)}


def canon_stage(s):
    """A stage id, old or new -> the current id (unknown values pass through)."""
    return LEGACY_STAGES.get(s, s)


def stage_for_years(y: float) -> str:
    """Years of work -> the stage that covers them."""
    return next(s for s in reversed(STAGES) if y >= STAGE_YEARS[s][0])

SCHEMAS = {
    # ---- ingest_jobs slice (one row per job unless noted) ----
    "skills_dict": {          # C1 dictionary: one row per canonical skill
        "skill_id": pl.String, "name": pl.String, "aliases": pl.List(pl.String),
        "source": pl.String,  # esco | manual | mined
        "family": pl.String,  # C6a skill family, null until archetypes slice fills it
    },
    "job_skills": {           # C1 output: one row per (job, skill hit)
        "uid": pl.String, "skill_id": pl.String, "surface": pl.String, "section": pl.String, "char_pos": pl.Int32,
    },
    "job_structure": {        # C2
        "uid": pl.String, "exp_min": pl.Float32, "exp_max": pl.Float32,
        "qual_level": pl.String,  # none | highschool | diploma | bachelor | master | phd | null
        "sections_found": pl.List(pl.String), "must_haves": pl.List(pl.String), "must_have_w": pl.List(pl.Float32),
        "confidence": pl.Float32,
        "langs_required": pl.List(pl.String),  # OPTIONAL: ISO-639-1 codes the JD requires (e.g. ["de"] for "German C1"), null = not stated
        "jd_level_min": pl.Int8,                # OPTIONAL: seniority the JD wording implies (ownership / lead cues), null = none
        "jd_level_cues": pl.List(pl.String),   # OPTIONAL: which cues
        "program_kind": pl.String,              # OPTIONAL: bootcamp | fellowship | residency | graduate_program | training | competition
        "scam_cues": pl.List(pl.String),       # OPTIONAL: fee_or_deposit | pay_per_day | chat_contact | personal_mailbox
    },
    "job_location": {         # C3
        "uid": pl.String, "mode": pl.String, "countries": pl.List(pl.String), "regions": pl.List(pl.String),
        "sponsors_visa": pl.Boolean, "confidence": pl.Float32,
    },
    "job_company": {          # ingest_jobs/company: employer type from the company name and the JD's self-description
        "uid": pl.String, "company_type": pl.String, "company_group": pl.String, "headcount": pl.Int32,
        "company_tags": pl.List(pl.String),   # clearance | remote_first | public_benefit
    },
    "job_level": {            # C16
        "uid": pl.String, "level": pl.Int8, "level_source": pl.String,  # rule | override | model
        "domain": pl.String, "confidence": pl.Float32,
    },
    # ---- archetypes (shared model, C6) ----
    "job_archetypes": {       # C6 output: top archetypes per job
        "uid": pl.String, "arch_ids": pl.List(pl.UInt16), "arch_w": pl.List(pl.Float32), "filler": pl.Float32,
    },
    "archetypes": {           # C6 model summary
        "arch_id": pl.UInt16, "domain": pl.String, "top_skills": pl.List(pl.String), "top_titles": pl.List(pl.String),
        "share": pl.Float64,
    },
    # ---- embed_jobs slice: rows of features/job_emb_<day>.npy (float16, e5-small, normalised) ----
    "job_emb_index": {
        "row": pl.Int32, "uid": pl.String, "bucket": pl.String,  # it | tech_sw (only technical jobs are embedded)
        "restricted": pl.Boolean,
    },
    # ---- onboard_user slice (C7) ----
    "user_profiles": {
        "user_id": pl.String, "stage": pl.String, "engineering": pl.Boolean, "country": pl.String, "level": pl.Int8,
        "skill_ids": pl.List(pl.String), "skill_w": pl.List(pl.Float32),   # recency- and evidence-weighted
        "arch_ids": pl.List(pl.UInt16), "arch_w": pl.List(pl.Float32),     # user_mix (filled once C6 exists)
        "target_text": pl.String, "query_text": pl.String,                 # for BM25 / embeddings
        "remote_only": pl.Boolean, "min_pay_pctile": pl.Float32, "hide_unpaid_trial": pl.Boolean,
        "hide_no_salary": pl.Boolean, "level_lo": pl.Int8, "level_hi": pl.Int8, "never_companies": pl.List(pl.String),
        # OPTIONAL (round-1 additions; null when unknown)
        "exp_years": pl.Float32,               # real work experience in years (evidence-weighted, see onboard_user)
        "languages": pl.List(pl.String),       # ISO-639-1 codes the user can work in
        "countries_ok": pl.List(pl.String),    # countries the user accepts onsite/hybrid work in (default [country])
        "open_to_relocate": pl.Boolean,
        "stretch": pl.Boolean,                 # user opted in to stretch roles: one level up + looser years gate
    },
    # ---- daily_match slice (C9, C11, C14) ----
    "candidates": {           # C9 output: per user group, fused retrieval list
        "group_key": pl.String, "uid": pl.String, "bm25": pl.Float32, "ann": pl.Float32, "rrf": pl.Float32, "rank": pl.Int32,
    },
    "matches": {              # final picks per user per day
        "user_id": pl.String, "date": pl.String, "rank": pl.Int8, "uid": pl.String, "score": pl.Float32, "reasons": pl.String,
    },
    # ---- label_pairs slice (C10, offline LLM labels for training C11) ----
    "pair_labels": {          # one row per (user, job) pair graded 0-3 by the local LLM labeler
        "user_id": pl.String, "uid": pl.String, "grade": pl.Int8,   # grade = argmax over p0..p3
        "p0": pl.Float32, "p1": pl.Float32, "p2": pl.Float32, "p3": pl.Float32,  # next-token probs, renormalised
        "stratum": pl.String,  # top20 | mid21_200 | random  (calibration rows golden|demo_top live in the slice's eval/)
        "model": pl.String,    # labeler model + prompt version, e.g. "Qwen/Qwen3-4B-Instruct-2507|v2"
    },
    "impressions": {          # shown/open log, P0 from day 1 (append-only)
        "user_id": pl.String, "uid": pl.String, "position": pl.Int8, "shown_at": pl.Datetime("us"),
        "opened_at": pl.Datetime("us"), "reply": pl.String,
    },
    # ---- reply slice (C13) ----
    "replies": {              # one row per parsed user reply to a shown match (append-only)
        "user_id": pl.String, "uid": pl.String,   # uid null when the reply could not be tied to a shown job
        "date": pl.String, "intent": pl.String,   # like | apply | not_interested | more_like_this | stop | question | other
        "reason": pl.String,                      # company | role | level | location | pay | other (not_interested only)
        "company": pl.String,                     # company the reply is about (from the reply or the replied-to job)
        "raw": pl.String,                         # the reply text as received
    },
}

def path(table, day=DAY, dev=False):
    root = os.environ.get("ML_FEATURES_DIR")      # delta runs (code/append_corpus.py): write to a side folder
    if root and not dev:
        return os.path.join(root, f"{table}_{day}.parquet")
    return os.path.join("features", "dev" if dev else "", f"{table}_{day}.parquet")

def corpus_path(dev=False):
    return DEV_CORPUS if dev else os.environ.get("ML_CORPUS", CORPUS)

OPTIONAL = {"job_structure": {"langs_required", "jd_level_min", "jd_level_cues", "program_kind", "scam_cues"},
            "user_profiles": {"exp_years", "languages", "countries_ok", "open_to_relocate", "stretch"}}

def validate(df: pl.DataFrame, table: str) -> pl.DataFrame:
    """Cast to the contract schema and fail loudly on missing columns (OPTIONAL ones are filled with null). Extra columns are dropped."""
    schema = SCHEMAS[table]
    opt = [c for c in OPTIONAL.get(table, ()) if c not in df.columns]
    if opt:
        df = df.with_columns([pl.lit(None, dtype=schema[c]).alias(c) for c in opt])
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing columns {missing}")
    return df.select([pl.col(c).cast(t) for c, t in schema.items()])

def write(df: pl.DataFrame, table: str, day=DAY, dev=False):
    os.makedirs(os.path.dirname(path(table, day, dev)), exist_ok=True)
    validate(df, table).write_parquet(path(table, day, dev), compression="zstd")
    return path(table, day, dev)

def read(table, day=DAY, dev=False, lazy=True):
    p = path(table, day, dev)
    return pl.scan_parquet(p) if lazy else pl.read_parquet(p)
