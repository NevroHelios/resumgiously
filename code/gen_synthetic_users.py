"""Synthetic LOAD users: profiles only (no resume text), for the 1M-user throughput and cost test.
They prove speed and cost, never match quality (see ML_COMPONENTS.md, "Users at three scales").

Usage:  uv run code/gen_synthetic_users.py [--n 1000000] [--seed 7] [--n-sub 8] [--geo corpus|IN=0.6,US=0.1,...]
Writes  users/synthetic_load_users_<n>.parquet     one row per user
        users/provisional_archetypes.parquet       the archetype table the users point at
        users/synthetic_load_users_<n>_report.json group-size stats

Archetypes: C6 (NMF) isn't built yet, so archetypes are PROVISIONAL: the corpus's job titles are sorted into ~18 domains
by keyword, and each domain is split into --n-sub sub-archetypes with a Zipf-like share. Once C6 exists, pass its table
with --archetypes <parquet with arch_id, domain, share> and the users are regenerated on the real archetypes.

Per user (all sampled, seeded, vectorised with numpy):
  stage        career stage from the persona grid; the default weights lean toward 3rd year .. 2 years of work
  engineering  engineering vs non-engineering background; decides which domains the user's archetypes come from
  country      from the corpus's own job geography (or --geo weights)
  level        C16 level 0-6, drawn from the stage
  arch1..3, w1..3   user_mix as up to 3 archetypes with Dirichlet weights; students get more archetypes and flatter weights
  target_arch  stated target role (C7), sometimes a pivot into another domain
  prefs        C15-style user preferences and the C16 level window
  group_key    (dominant archetype, level, country): the batching unit of C9
"""
import argparse, json, os, re, sys, time
import numpy as np, polars as pl

sys.path.insert(0, os.path.dirname(__file__))
from tech_share import IT_RE, TECH_RE  # multilingual title keywords, validated against EURES occupation codes

DAY = "2026-12-07"
PRIORS = "config/synthetic_user_priors.json"

# order matters: first match wins
DOMAINS = [
    ("data_ml", True, r"(?i)data scien|machine learning|\bml\b|\bai\b|\bllm|deep learning|data engineer|analytics engineer|data analy|statistic|аналитик данных"),
    ("software_it", True, IT_RE),
    ("research_science", True, r"(?i)research|scientist|chemist|biolog|physicist|laborator|forsch|chercheur|investigador|научн|лаборант"),
    ("engineering_other", True, TECH_RE),
    ("product_design", True, r"(?i)product (manager|owner)|designer|\bux\b|\bui\b|дизайнер"),
    ("healthcare", False, r"(?i)nurse|doctor|physician|medical|clinical|pharmac|pflege|krankenschwester|infirmi|enfermer|врач|медсест|фельдшер|therap|dental|caregiver|care (assistant|worker)|санитар"),
    ("education", False, r"(?i)teacher|tutor|lecturer|professor|lehrer|erzieher|enseignant|profesor|docente|учител|педагог|воспитател|преподават"),
    ("sales", False, r"(?i)sales|account executive|account manager|business development|vendedor|verkäufer|vertrieb|commercial|продаж|торгов"),
    ("marketing_growth", False, r"(?i)marketing|growth|\bseo\b|content|brand|social media|маркетолог|smm"),
    ("finance", False, r"(?i)financ|accountant|accounting|auditor|controller|treasury|invest|banking|buchhalt|comptab|contador|contabil|бухгалтер|экономист|финанс"),
    ("consulting_strategy", False, r"(?i)consult|strategy|berater|conseil|консультант"),
    ("hr_people", False, r"(?i)\bhr\b|human resources|recruit|talent|people (partner|ops)|personal(referent|sachbearbeiter)|\brh\b|кадр|подбор"),
    ("legal", False, r"(?i)legal|lawyer|attorney|paralegal|jurist|avocat|abogad|юрист"),
    ("operations_logistics", False, r"(?i)operations|logistic|warehouse|supply chain|driver|fahrer|chauffeur|conductor|motorista|водител|lager|courier|кладовщик|экспедитор"),
    ("hospitality_retail", False, r"(?i)retail|store|cashier|kassierer|waiter|kellner|hotel|barista|cook|chef|koch|cuisinier|cocinero|повар|официант|продавец|кассир"),
    ("trades_manufacturing", False, r"(?i)operator|bediener|op[ée]rat|operario|оператор|рабоч|monteur|installer|plumber|carpenter|maler|construction|\bbau|строител|cleaner|reinigung|уборщ|слесар|сборщик"),
    ("admin_support", False, r"(?i)assistant|administrat|office|reception|customer (service|support)|call cent|secretar|sachbearbeiter|секретар|администратор"),
]
OTHER = ("other", False)

STAGES = ["year_1", "year_3_4", "new_grad", "exp_0_2", "exp_2_5", "exp_5_10", "exp_10_plus"]
STAGE_W = [0.08, 0.22, 0.18, 0.20, 0.14, 0.10, 0.08]  # hypothesis: core users are 3rd year .. 2 years of work
LEVEL_BY_STAGE = {  # C16 levels: 0 intern, 1 entry, 2 mid, 3 senior, 4 lead/staff, 5 manager, 6 director+
    "year_1": {0: 1.0}, "year_3_4": {0: 0.7, 1: 0.3}, "new_grad": {1: 1.0}, "exp_0_2": {1: 0.8, 2: 0.2},
    "exp_2_5": {2: 0.6, 3: 0.4}, "exp_5_10": {3: 0.6, 4: 0.3, 5: 0.1}, "exp_10_plus": {4: 0.3, 5: 0.4, 6: 0.3}}
N_ARCH_BY_STAGE = {  # P(1, 2, 3 archetypes) and Dirichlet concentration: students are flatter
    "year_1": ([0.1, 0.4, 0.5], 1.0), "year_3_4": ([0.2, 0.4, 0.4], 1.2), "new_grad": ([0.3, 0.4, 0.3], 1.5),
    "exp_0_2": ([0.4, 0.4, 0.2], 2.0), "exp_2_5": ([0.5, 0.35, 0.15], 3.0), "exp_5_10": ([0.6, 0.3, 0.1], 4.0),
    "exp_10_plus": ([0.6, 0.3, 0.1], 4.0)}
ENGINEERING_SHARE = 0.45
TARGET_SHARE, PIVOT_SHARE = 0.40, 0.20  # stated target role; share of targets outside the user's current domain

COUNTRY_NAMES = {"usa": "US", "united states": "US", "india": "IN", "united kingdom": "GB", "uk": "GB", "canada": "CA",
                 "germany": "DE", "france": "FR", "spain": "ES", "italy": "IT", "netherlands": "NL", "brazil": "BR",
                 "australia": "AU", "singapore": "SG", "japan": "JP", "mexico": "MX", "ireland": "IE", "poland": "PL",
                 "malaysia": "MY", "philippines": "PH", "portugal": "PT", "switzerland": "CH", "sweden": "SE",
                 "united arab emirates": "AE", "uae": "AE", "russia": "RU", "south africa": "ZA", "argentina": "AR"}

def corpus_priors(refresh=False):
    if os.path.exists(PRIORS) and not refresh:
        return json.load(open(PRIORS, encoding="utf-8"))
    t0 = time.time()
    df = pl.scan_parquet(f"corpus/jobs_corpus_{DAY}.parquet").select("title", "country", "location")
    expr = pl.lit(OTHER[0])
    for name, _, pat in reversed(DOMAINS):
        expr = pl.when(pl.col("title").str.contains(pat)).then(pl.lit(name)).otherwise(expr)
    c = pl.col("country").str.strip_chars().str.to_lowercase()
    # country is empty for ~45% of rows (Indeed and most ATS boards put it in location, e.g. "KA, India"), so read the
    # location's last comma part as a fallback
    tail = pl.col("location").fill_null("").str.split(",").list.last().str.strip_chars().str.to_lowercase()
    india = pl.col("location").fill_null("").str.contains(r"(?i)\bindia\b|\bIND\b|bengaluru|bangalore|hyderabad|pune|mumbai|gurugram|gurgaon|noida|chennai|kolkata")
    iso = (pl.when(c.str.len_chars() == 2).then(c.str.to_uppercase())
             .when(c.is_not_null()).then(c.replace_strict(COUNTRY_NAMES, default=None))
             .when(india).then(pl.lit("IN"))
             .otherwise(tail.replace_strict(COUNTRY_NAMES, default=None)))
    out = df.with_columns(domain=expr, iso=iso).collect()
    dom = out.group_by("domain").len().sort("len", descending=True)
    geo = out.filter(pl.col("iso").is_not_null()).group_by("iso").len().sort("len", descending=True)
    top = geo.head(40)
    priors = dict(domains={r["domain"]: r["len"] for r in dom.iter_rows(named=True)},
                  countries={r["iso"]: r["len"] for r in top.iter_rows(named=True)} | {"OTHER": int(geo["len"].sum() - top["len"].sum())},
                  jobs=out.height, built_s=round(time.time() - t0, 1))
    os.makedirs("config", exist_ok=True)
    json.dump(priors, open(PRIORS, "w", encoding="utf-8"), indent=1)
    return priors

def archetype_table(priors, n_sub, path=None):
    if path:
        a = pl.read_parquet(path)
        eng = {n for n, e, _ in DOMAINS if e}
        return a.with_columns(engineering=pl.col("domain").is_in(list(eng)), share=pl.col("share") / pl.col("share").sum())
    eng = {n: e for n, e, _ in DOMAINS} | {OTHER[0]: OTHER[1]}
    tot = sum(priors["domains"].values())
    zipf = 1 / np.arange(1, n_sub + 1); zipf /= zipf.sum()
    rows = []
    for d, cnt in priors["domains"].items():
        for s in range(n_sub):
            rows.append(dict(domain=d, sub=s, engineering=eng[d], share=cnt / tot * zipf[s]))
    return pl.DataFrame(rows).with_row_index("arch_id").with_columns(pl.col("arch_id").cast(pl.UInt16))

def generate(n, seed, arch, priors, geo):
    rng = np.random.default_rng(seed)
    k = arch.height
    share = arch["share"].to_numpy(); is_eng = arch["engineering"].to_numpy(); domain = arch["domain"].to_numpy()
    p_eng = np.where(is_eng, share, 0); p_eng /= p_eng.sum()
    p_non = np.where(~is_eng, share, 0); p_non /= p_non.sum()
    dom_codes, dom_idx = np.unique(domain, return_inverse=True)
    members = [np.flatnonzero(dom_idx == i) for i in range(len(dom_codes))]

    stage = rng.choice(len(STAGES), n, p=STAGE_W)
    engineering = rng.random(n) < ENGINEERING_SHARE
    level = np.empty(n, np.int8); n_arch = np.empty(n, np.int8); alpha = np.empty(n)
    for i, s in enumerate(STAGES):
        m = stage == i
        lv, lp = zip(*LEVEL_BY_STAGE[s].items())
        level[m] = rng.choice(lv, m.sum(), p=lp)
        pn, a = N_ARCH_BY_STAGE[s]
        n_arch[m] = rng.choice([1, 2, 3], m.sum(), p=pn); alpha[m] = a

    ids = np.full((n, 3), -1, np.int32)
    ids[engineering, 0] = rng.choice(k, engineering.sum(), p=p_eng)
    ids[~engineering, 0] = rng.choice(k, (~engineering).sum(), p=p_non)
    for j in (1, 2):  # extra archetypes: 70% same domain, 30% another domain of the same background
        need = n_arch > j
        same = need & (rng.random(n) < 0.7)
        for di, mem in enumerate(members):
            sel = same & (dom_idx[ids[:, 0].clip(0)] == di)
            if sel.any() and len(mem) > 1:
                pick = mem[rng.integers(len(mem), size=sel.sum())]
                clash = pick == ids[sel, 0]
                pick[clash] = mem[(np.searchsorted(mem, pick[clash]) + 1) % len(mem)]
                ids[sel, j] = pick
        other = need & (ids[:, j] < 0)
        oe, on = other & engineering, other & ~engineering
        ids[oe, j] = rng.choice(k, oe.sum(), p=p_eng)
        ids[on, j] = rng.choice(k, on.sum(), p=p_non)
    g = rng.gamma(alpha[:, None], 1.0, size=(n, 3)) * (ids >= 0)
    w = np.sort(g, axis=1)[:, ::-1]; w = w / w.sum(axis=1, keepdims=True)  # dominant archetype first

    target = np.full(n, -1, np.int32)
    has_t = rng.random(n) < TARGET_SHARE
    pivot = has_t & (rng.random(n) < PIVOT_SHARE)
    target[has_t & ~pivot] = ids[has_t & ~pivot, 0]
    pe, pn_ = pivot & engineering, pivot & ~engineering  # a pivot crosses background too, e.g. growth -> AI safety
    target[pe] = rng.choice(k, pe.sum(), p=p_non)
    target[pn_] = rng.choice(k, pn_.sum(), p=p_eng)

    if geo == "corpus":
        cw = priors["countries"]
    else:
        cw = {c: float(v) for c, v in (x.split("=") for x in geo.split(","))}
    cc = np.array(list(cw)); cp = np.array(list(cw.values()), float); cp /= cp.sum()
    country = cc[rng.choice(len(cc), n, p=cp)]

    lo = np.full(n, -1, np.int8); hi = np.full(n, 1, np.int8)
    r = rng.random(n); lo[r < 0.2] = -2; lo[(r >= 0.2) & (r < 0.3)] = 0; hi[(r >= 0.2) & (r < 0.3)] = 0
    min_pay = np.where(rng.random(n) < 0.3, rng.uniform(0.2, 0.6, n), np.nan)

    users = pl.DataFrame({
        "user_id": np.arange(n, dtype=np.uint32), "stage": np.array(STAGES)[stage], "engineering": engineering,
        "country": country, "level": level,
        "arch1": ids[:, 0], "arch2": ids[:, 1], "arch3": ids[:, 2],
        "w1": w[:, 0].astype(np.float32), "w2": w[:, 1].astype(np.float32), "w3": w[:, 2].astype(np.float32),
        "target_arch": target, "remote_only": rng.random(n) < 0.15, "min_pay_pctile": min_pay.astype(np.float32),
        "hide_unpaid_trial": rng.random(n) < 0.30, "hide_no_salary": rng.random(n) < 0.15,
        "level_lo": lo, "level_hi": hi,
    }).with_columns(
        [pl.when(pl.col(c) < 0).then(None).otherwise(pl.col(c)).cast(pl.UInt16).alias(c) for c in ("arch2", "arch3", "target_arch")]
        + [pl.col("arch1").cast(pl.UInt16), pl.col("min_pay_pctile").fill_nan(None)]
    ).with_columns(group_key=pl.format("{}|{}|{}", "arch1", "level", "country"))
    return users

def report(users, arch):
    def sizes(keys):
        s = users.group_by(keys).len()["len"]
        return dict(groups=s.len(), users_per_group_mean=round(users.height / s.len(), 1), p50=int(s.median()),
                    p90=int(s.quantile(0.9)), max=int(s.max()), share_users_in_groups_under_10=round(float(s.filter(s < 10).sum() / users.height), 3))
    # C9 assumes about one group per 1000 users; compare candidate group keys
    region = pl.col("country").replace_strict({"IN": "IN", "US": "NA", "CA": "NA"}, default="ROW")
    rep = dict(users=users.height, archetypes=arch.height,
               group_keys={"archetype|level|country": sizes(["arch1", "level", "country"]),
                           "archetype|level|region(IN,NA,ROW)": sizes([pl.col("arch1"), pl.col("level"), region.alias("region")]),
                           "archetype|level": sizes(["arch1", "level"])},
               stage=users["stage"].value_counts(normalize=True).sort("stage").to_dicts(),
               engineering_share=round(float(users["engineering"].mean()), 3),
               top_countries=users["country"].value_counts(sort=True).head(8).to_dicts())
    return rep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-sub", type=int, default=8); ap.add_argument("--geo", default="corpus")
    ap.add_argument("--archetypes"); ap.add_argument("--refresh-priors", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    priors = corpus_priors(a.refresh_priors); t1 = time.time()
    arch = archetype_table(priors, a.n_sub, a.archetypes)
    users = generate(a.n, a.seed, arch, priors, a.geo); t2 = time.time()
    os.makedirs("users", exist_ok=True)
    users.write_parquet(f"users/synthetic_load_users_{a.n}.parquet", compression="zstd")
    if not a.archetypes:
        arch.write_parquet("users/provisional_archetypes.parquet")
    rep = report(users, arch) | dict(seed=a.seed, priors_s=round(t1 - t0, 1), generate_s=round(t2 - t1, 1),
                                    archetypes_source=a.archetypes or "provisional (title keywords x Zipf split)")
    json.dump(rep, open(f"users/synthetic_load_users_{a.n}_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("stage",)}, indent=1))
    print("domain mix of jobs:", {k: round(v / priors["jobs"], 3) for k, v in priors["domains"].items()})

if __name__ == "__main__":
    main()
