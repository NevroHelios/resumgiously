"""Bring corpus rows outside the technical selection into the serving scope (rows already in the corpus; nothing
is appended to it). The web matcher's scope is job_emb_index (tech_only) + a post date (dated_only), so a row enters
it by getting features and an embedding.

  uv run python code/extend_scope.py biz_1208                  # bucket 'biz' (the default)
  uv run python code/extend_scope.py ops_1209 --bucket ops
  uv run python code/extend_scope.py it2_1209 --bucket it2 --stage cache/staged_scope_cov_1209
  uv run python code/extend_scope.py --veto-tech-sw --stage cache/staged_scope_cov_1209
  uv run python code/extend_scope.py --scope-titles            # only rebuild data/role_graph/scope_titles.parquet

--stage DIR: embeddings, their meta and job_emb_index are read from DIR when it holds them (else features/) and
written to DIR, so a running web server (which memory-maps the live .npy) is not touched. To go live: stop the server,
copy DIR/* over features/, start it. Feature tables and scope_titles are written in place either way (a running
server has them in memory already; extra uids are ignored until the index names them).

Buckets (BUCKETS), each a title regex over dated rows not yet in job_emb_index:
- biz: product / growth / go-to-market / marketing roles (added 2026-12-08).
- ops: operations, program / project management, recruiting / talent, community / organizing, generalist /
  chief of staff, research management / fellowships, policy / governance (added 2026-12-09). Families in OPS_FAMILIES.
  Titles naming manual, trade, clinical or classroom work are vetoed (OPS_ROLE_VETO). For the setting-neutral families
  (operations, program, community, research_mgmt) a site / plant / property / clinic setting in the title
  (OPS_CTX_VETO) or a construction / leasing description (OPS_DESC_VETO) also vetoes the row.
- it2: technical titles the first selection missed (2026-12-09 coverage audit, eval/coverage_1209): help desk / desktop
  support, SOC / security analyst, FPGA / ASIC / firmware, SDET, ServiceNow, BI, scrum / agile, quant, SAP, generic IT
  titles, business / systems analysts (finance-side analysts vetoed), statistical programmers, bioinformatics,
  technical writers, PLM, simulation / CFD. IT2_RE, IT2_VETO.
- bd: business development, partnerships / alliances, SDR / BDR, and management / strategy / IT consulting
  (added 2026-12-09). BD_RE, BD_VETO.

--veto-tech-sw drops tech_sw rows whose title names non-technical work (finance, accounting, audit, tax, mechanical
/ maintenance trades, CNC / CMM, medical coding: TECH_SW_VETO; sales stays, it is a graph role now) from job_emb_index; their embedding rows stay in the .npy
unused (rows are addressed by the index's row column).

Runs the feature stages on the selected rows only (append_corpus.stages: location, level, skills, structure,
archetypes), merges each feature table, embeds them on the GPU with the same model and text recipe as the technical
jobs and appends to job_emb / job_emb_index with the bucket's name. Old tables are copied to
cache/before_scope_<tag>/ first. Finally rebuilds data/role_graph/scope_titles.parquet (one row per index uid; the
role graph tags its titles) and logs the run to corpus/delta/scope.jsonl.
"""
import argparse, json, os, shutil, sys, time
import polars as pl

sys.path[:0] = ["code", "."]
from append_corpus import CORPUS, DAY, TABLES, stages  # noqa: E402
from ml.slices.daily_match.jobs import age_days_expr  # noqa: E402  (the matcher's own date reader: ISO, epoch s/ms, "October 16, 2026")

BIZ_RE = (r"(?i)\b(product (manager|owner|lead|management|strategist|analyst|marketing\w*|operations)|"
          r"\bapm\b|growth|go[- ]to[- ]market|\bgtm\b|marketing|marketer|demand generation|lifecycle|"
          r"brand (manager|strategist)|seo|sem|performance market\w*|user acquisition|partnerships? manager)\b")

OPS_FAMILIES = {
    "operations": r"\b(operations (manager|lead|associate|coordinator|generalist|specialist|director|analyst)|"
                  r"head of (operations|ops)|director of operations|vp,? (of )?operations|chief of staff|"
                  r"chief operating officer|business operations|people operations|people ops|biz ?ops|"
                  r"ops (manager|lead|associate|generalist|specialist))\b",
    "program": r"\b(program(me)? (manager|management|lead|director|coordinator|associate|officer|specialist|analyst)|"
               r"project (manager|management|coordinator|lead|director|officer|associate|analyst)|pmo)\b",
    "recruiting": r"\b(recruiter|recruiting|recruitment|talent (acquisition|operations|partner|sourcer|lead|manager|"
                  r"management)|sourcer|head of talent|people partner|hr business partner)\b",
    "community": r"\b(community (manager|lead|organi[sz]er|builder|building|management|coordinator|specialist|"
                 r"engagement|associate)|organi[sz]er|outreach|field[- ]building)\b",
    "generalist": r"\b(generalist|special projects|founding team|founder'?s'? (associate|office)|"
                  r"associate to the (ceo|founder)|strategy (and|&) op(eration)?s)\b",
    "research_mgmt": r"\b(research (manager|program\w*|operations|coordinator|project manager|management)|"
                     r"fellowship|fellow|residency)\b",
    "policy": r"\b(policy|governance|advocacy|government (affairs|relations)|public affairs|regulatory affairs|"
              r"legislative)\b",
}
# the person does manual, trade, clinical or classroom work: vetoed in every family
OPS_ROLE_VETO = (
    r"\b(operators?|forklift|drivers?|technicians?|mechanics?|electricians?|welders?|carpent\w*|superintendent|"
    r"estimator|janitor\w*|custodian|cleaners?|housekeep\w*|chef|cook|security officer|guards?|labou?rers?|"
    r"nurse|nursing|rn|lpn|lpc|lcsw|lmsw|lmft|bcba|md|physicians?|surgeons?|dentist|pharmacist|hospitalist|doctor|"
    r"veterinar\w*|rad tech|caregivers?|care (assistant|aide|worker)|support worker|social worker|outreach worker|"
    r"caseworker|nurse practitioner|physician assistant|np|slp|speech|therapist|typist|"
    r"teachers?|tutors?|teaching|lecturer|professor|post[- ]?doc\w*|post[- ]?doctoral|phd|"
    r"clinical fellow\w*|medical (residency|fellow\w*)|(technical|distinguished|engineering) fellow|"
    r"fellow( \w+){0,2} engineer\w*)\b")
# the setting is a site, plant, property or clinic: vetoed for the setting-neutral families (OPS_CTX_FAMILIES)
OPS_CTX_VETO = (
    r"\b(machinery|machine (operator|shop)|equipment|warehous\w*|plant|(pre-?)?construction|civil|"
    r"site (manager|engineer)|hvac|plumb\w*|concrete|renovation|remodel\w*|retrofit|roofing|substations?|"
    r"electrical|mechanical|structural|commissioning|mep|residential|interior|land development|apartments?|"
    r"leasing|property manager|cleaning|landscap\w*|fleet|cdl|truck\w*|\w+ shift|night|seasonal|fulfil?lment|"
    r"yard|dumpster|tanker|restaurants?|hotel|front desk|kitchen|food (&|and) beverage|store manager|"
    r"retail store|movement|manufacturing|production (operations|manager|supervisor)|facilit(y|ies)|maintenance|"
    r"surg\w*|anesthes\w*|dental|psychiatr\w*|psycholog\w*|mental health|homeless\w*|home health|medicine|"
    r"internal medicine|gastro\w*|cardiolog\w*|oncolog\w*|\w*radiolog\w*|patholog\w*|p(a)?ediatric\w*|neuro\w*|"
    r"ortho\w*|obstetric\w*|gyn\w*|dermatolog\w*|fy\d|\w*chirurgie|rhinologie|kardiologie|onkologie|"
    r"neurologie|urologie|gyn\w+kologie|an\w+sthesie|\w*geneeskunde|\w*arzt|\w*ärztin)\b")
OPS_CTX_FAMILIES = ("operations", "program", "community", "research_mgmt")
OPS_NEUTRAL = r"(?i)(data ?warehous\w*|civil (rights|liberties|society|service)|machine learning)"  # not a site
OPS_DESC_VETO = r"(?i)\b(general contractor|subcontractors?|jobsite|job site|leasing|apartment homes)\b"


def ops_families():
    """One boolean column per family, plus 'veto'."""
    t = pl.col("title").str.replace_all(OPS_NEUTRAL, "x")
    fam = [pl.col("title").str.contains("(?i)" + r).alias(k) for k, r in OPS_FAMILIES.items()]
    ctx = (pl.any_horizontal([pl.col(k) for k in OPS_CTX_FAMILIES])
           & ~pl.any_horizontal([pl.col(k) for k in OPS_FAMILIES if k not in OPS_CTX_FAMILIES]))
    veto = (t.str.contains("(?i)" + OPS_ROLE_VETO)
            | (ctx & (t.str.contains("(?i)" + OPS_CTX_VETO)
                      | pl.col("description").fill_null("").str.contains(OPS_DESC_VETO))))
    return fam, veto.alias("veto")


def ops_filter(lf):
    fam, veto = ops_families()
    return (lf.with_columns(fam).with_columns(veto)
            .filter(pl.any_horizontal(list(OPS_FAMILIES)) & ~pl.col("veto"))
            .drop(*OPS_FAMILIES, "veto"))


IT2_RE = (r"(?i)\b(desktop support|service ?desk|help ?desk|it support|soc analyst|security analyst|security architect|"
          r"cyber ?security|fpga|asic|firmware|sdet|servicenow|bi (analyst|developer|engineer)|business intelligence|"
          r"react (engineer|developer)|technical program manager|scrum master|agile coach|"
          r"quant(itative)? (researcher|trader|developer|analyst)|sap (berater\w*|consultant|developer|basis|abap)|"
          r"it[- ](specialist|engineer|administrator|technician|analyst|manager|director|lead|consultant)|"
          r"systems? administrator|network (engineer|administrator|technician)|devops|cloud engineer|data engineer|"
          r"software (engineer|developer)|developer|programmer|entwickler(in)?|business analyst|systems analyst|"
          r"database administrator|dba|penetration tester|statistical programmer|bioinformatic\w*|technical writer|"
          r"plm|simulation engineer|cfd engineer)\b")
# finance-side analysts (credit, M&A, actuarial...) are not IT business analysts; developers of property / food / business
IT2_VETO = (r"(?i)\b(credit|m&a|capital markets|actuarial|underwriting|treasury|accounting|accountant|tax|audit|"
            r"insurance claims|loan|mortgage|pricing|fp&a|investment banking|property developer|real estate developer|"
            r"business developer|food|culinary|recipe|land developer|sales|account executive|recruiter|cnc|plc)\b")
BD_RE = (r"(?i)\b(business development|business developer|partnerships? (manager|lead|director|associate|specialist)|"
         r"head of partnerships|strategic partnerships|alliances? (manager|lead|director)|channel (partner )?manager|"
         r"partner manager|bdr|sdr|sales development representative|business development representative|"
         r"management consultant|management consulting|strategy consultant|strategy consulting|business consultant|"
         r"associate consultant|consulting analyst|engagement manager|transformation consultant|it consultant|"
         r"technology consultant|technical consultant)\b")
# "risk / asset management consultant" contain "management consultant"; lab / civil / clinical consultants are not
# business consulting; community engagement is not an engagement manager
BD_VETO = (r"(?i)\b(risk management consultant|asset management consultant|wealth management consultant|"
           r"laboratory|civil|clinical|medical|nurse|pharmacy|community engagement|student engagement|patient|"
           r"insurance agent|real estate agent|property|mortgage|beauty|salon|travel consultant)\b")
TECH_SW_VETO = (r"(?i)\b(financial analyst|finance manager|finance (business )?partner|accountant|accounting|"
                r"bookkeep\w*|financial controller|auditor|audit (manager|senior|associate|director|principal)|"
                r"internal audit|tax (manager|advisor|consultant|senior|director)|mechanical engineer|"
                r"maintenance (technician|engineer|mechanic|manager|supervisor)|cnc|cmm|machinist|medical coder|"
                r"medical coding|hvac|electrician|welder|field service technician)\b")
# sales titles stay: business development / account executive are graph roles since 2026-12-09
TECH_SW_KEEP = (r"(?i)\b(software|developer|data|cloud|saas|it|ai|ml|cyber\w*|security|devops|systems? engineer|bi|"
                r"analytics|automation|platform|core|engineer\s*[-,]\s*accounting|technology|product manager)\b")


def it2_filter(lf):
    t = pl.col("title")
    return lf.filter(t.str.contains(IT2_RE) & ~t.str.contains(IT2_VETO) & ~t.str.contains("(?i)" + OPS_ROLE_VETO))


def bd_filter(lf):
    t = pl.col("title")
    return lf.filter(t.str.contains(BD_RE) & ~t.str.contains(BD_VETO) & ~t.str.contains("(?i)" + OPS_ROLE_VETO))


BUCKETS = {"biz": lambda lf: lf.filter(pl.col("title").str.contains(BIZ_RE)),
           "ops": ops_filter, "it2": it2_filter, "bd": bd_filter}
STAGE = None      # --stage DIR


def emb_files():
    """(npy, meta, index) paths to read: the staged copies when --stage holds them, else the live ones."""
    live = (f"features/job_emb_{DAY}.npy", f"features/job_emb_{DAY}_meta.json", f"features/job_emb_index_{DAY}.parquet")
    if STAGE and all(os.path.exists(os.path.join(STAGE, os.path.basename(f))) for f in live):
        return tuple(os.path.join(STAGE, os.path.basename(f)) for f in live)
    return live


def emb_out():
    live = (f"features/job_emb_{DAY}.npy", f"features/job_emb_{DAY}_meta.json", f"features/job_emb_index_{DAY}.parquet")
    if not STAGE:
        return live
    os.makedirs(STAGE, exist_ok=True)
    return tuple(os.path.join(STAGE, os.path.basename(f)) for f in live)


def select_rows(tag, bucket):
    idx = pl.read_parquet(emb_files()[2], columns=["uid"])
    out = f"corpus/delta/jobs_delta_{tag}_tech.parquet"       # the name append_corpus.stages reads
    os.makedirs("corpus/delta", exist_ok=True)
    lf = (pl.scan_parquet(CORPUS).join(idx.lazy(), on="uid", how="anti")
          .filter(age_days_expr(DAY).is_not_null()))   # dated as the matcher reads dates (not ISO only)
    BUCKETS[bucket](lf).sink_parquet(out, compression="zstd")
    n = pl.scan_parquet(out).select(pl.len()).collect().item()
    print(f"selected {n:,} rows -> {out}", flush=True)
    if bucket == "ops":
        fam, _ = ops_families()
        c = pl.scan_parquet(out).select(fam).select(pl.all().sum()).collect().row(0, named=True)
        print("  per family (a title can be in several): " + ", ".join(f"{k} {v:,}" for k, v in c.items()), flush=True)
    return out


def merge_tables(tag):
    bk = f"cache/before_scope_{tag}"
    os.makedirs(bk, exist_ok=True)
    for t in TABLES:
        full, d = f"features/{t}_{DAY}.parquet", f"features/delta_{tag}/{t}_{DAY}.parquet"
        shutil.copy(full, bk)
        new, old = pl.read_parquet(d), pl.read_parquet(full)
        out = pl.concat([old.filter(~pl.col("uid").is_in(new["uid"].unique().implode())),
                         new.select([c for c in old.columns if c in new.columns])], how="diagonal_relaxed")
        out.cast({c: old.schema[c] for c in old.columns}, strict=False).write_parquet(full, compression="zstd")
        print(f"  {t}: {old.height:,} -> {out.height:,}", flush=True)


def embed(path, tag, bucket):
    import numpy as np, torch
    from sentence_transformers import SentenceTransformer
    from ml.slices.embed_jobs.run import MODELS
    if not torch.cuda.is_available():
        sys.exit("CUDA not available: refusing to embed on CPU")
    npy, meta_p, idx_p = emb_files()
    o_npy, o_meta, o_idx = emb_out()
    bk = f"cache/before_scope_{tag}"
    if not STAGE:                      # staged runs leave the live files untouched: no backup needed
        for f in (npy, meta_p, idx_p):
            shutil.copy(f, bk)
    meta, idx = json.load(open(meta_p)), pl.read_parquet(idx_p)
    cfg = next(v for k, v in MODELS.items() if v["path"] == meta["model"])
    df = (pl.read_parquet(path, columns=["uid", "title", "company", "description", "restricted"])
          .filter(~pl.col("uid").is_in(idx["uid"].implode())).sort("uid"))
    texts = (cfg["dp"] + df["title"].fill_null("") + " | " + df["company"].fill_null("") + "\n"
             + df["description"].fill_null("").str.slice(0, 8000)).to_list()
    m = SentenceTransformer(cfg["path"], device="cuda"); m.half(); m.max_seq_length = meta["max_len"]
    E = m.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                 show_progress_bar=False).astype(np.float16)
    old = np.load(npy)
    assert idx["row"].max() < old.shape[0]       # rows address the npy (vetoed index rows leave unused npy rows)
    np.save(o_npy, np.concatenate([old, E]))
    add = (df.select("uid", pl.lit(bucket).alias("bucket"), pl.col("restricted").fill_null(False))
           .with_row_index("row", offset=old.shape[0]).with_columns(pl.col("row").cast(pl.Int32)))
    pl.concat([idx, add.select(idx.columns).cast(idx.schema)]).write_parquet(o_idx, compression="zstd")
    meta.update(n=int(old.shape[0] + len(E)), bytes=os.path.getsize(o_npy))
    json.dump(meta, open(o_meta, "w"), indent=1)
    print(f"  embeddings: +{len(E):,} rows -> {meta['n']:,}", flush=True)


def veto_tech_sw():
    """Drop tech_sw rows with a non-technical title (TECH_SW_VETO, unless the title also names technical work) from
    the index; the dropped uids go to cache/<stage or before_veto>/tech_sw_vetoed.parquet."""
    npy, meta_p, idx_p = emb_files()
    o_idx = emb_out()[2]
    idx = pl.read_parquet(idx_p)
    t = idx.join(pl.scan_parquet(CORPUS).select("uid", "title").collect(), on="uid", how="left")
    bad = t.filter((pl.col("bucket") == "tech_sw") & pl.col("title").fill_null("").str.contains(TECH_SW_VETO)
                   & ~pl.col("title").fill_null("").str.contains(TECH_SW_KEEP))
    keep = idx.filter(~pl.col("uid").is_in(bad["uid"].implode()))
    out_dir = STAGE or "cache/before_veto_tech_sw"
    os.makedirs(out_dir, exist_ok=True)
    if not STAGE:
        shutil.copy(idx_p, out_dir)
    bad.select("uid", "title", "row").write_parquet(os.path.join(out_dir, "tech_sw_vetoed.parquet"))
    keep.write_parquet(o_idx, compression="zstd")
    if STAGE:                                    # the staged set is complete: npy + meta alongside the index
        for f, o in ((npy, emb_out()[0]), (meta_p, emb_out()[1])):
            if os.path.abspath(f) != os.path.abspath(o):
                shutil.copy(f, o)
    print(f"  tech_sw veto: {bad.height:,} rows out of the index ({idx.height:,} -> {keep.height:,})", flush=True)


def scope_titles(out="data/role_graph/scope_titles.parquet"):
    """One row per job_emb_index uid (index order): uid, title, company, bucket, restricted (from the index),
    age_days (as the matcher reads the posted date, clipped at 0; null when there is no readable date), title_lc."""
    idx = pl.read_parquet(emb_files()[2], columns=["row", "uid", "bucket", "restricted"])
    t = (idx.lazy().join(pl.scan_parquet(CORPUS).select("uid", "title", "company", "posted"), on="uid", how="left")
         .sort("row")
         .select("uid", "title", "company", "bucket", "restricted",
                 age_days_expr(DAY).cast(pl.Int64).alias("age_days"),
                 pl.col("title").str.to_lowercase().alias("title_lc"))
         .collect())
    assert t.height == idx.height and t["uid"].n_unique() == t.height
    t.write_parquet(out, compression="zstd")
    print(f"  scope_titles: {t.height:,} rows -> {out}", flush=True)
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?")
    ap.add_argument("--bucket", default="biz", choices=sorted(BUCKETS))
    ap.add_argument("--scope-titles", action="store_true", help="only rebuild scope_titles.parquet")
    ap.add_argument("--veto-tech-sw", action="store_true", help="drop non-technical titles from the tech_sw bucket")
    ap.add_argument("--stage", help="read / write embeddings and the index in this folder (see the module doc)")
    a = ap.parse_args()
    STAGE = a.stage
    if a.scope_titles:
        scope_titles(); sys.exit()
    if a.veto_tech_sw:
        veto_tech_sw()
        st = "data/role_graph/scope_titles.parquet"
        os.makedirs("cache/before_veto_tech_sw", exist_ok=True)
        if os.path.exists(st):
            shutil.copy(st, "cache/before_veto_tech_sw")
        scope_titles(st)
        sys.exit()
    if not a.tag:
        ap.error("tag is required")
    t0 = time.time()
    path = select_rows(a.tag, a.bucket)
    stages(a.tag)
    merge_tables(a.tag)
    embed(path, a.tag, a.bucket)
    p = "cache/web/job_cards_" + DAY + ".parquet"
    try:
        if os.path.exists(p):
            os.remove(p)                   # rebuilt on the next server start
    except PermissionError:                # a running web server holds it open (Windows)
        print(f"  WARNING: could not delete {p} (in use): delete it after stopping the server, before restarting")
    st = "data/role_graph/scope_titles.parquet"
    if os.path.exists(st):
        shutil.copy(st, f"cache/before_scope_{a.tag}")
    scope_titles(st)
    with open("corpus/delta/scope.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"tag": a.tag, "bucket": a.bucket, "at": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    print(f"done in {time.time() - t0:.0f}s")
