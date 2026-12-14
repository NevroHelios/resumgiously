"""How much of the corpus is tech? Uses occupation codes where a source has them, title keywords elsewhere,
and measures how much the keywords miss by checking them against the codes.
Usage:  uv run code/tech_share.py
Buckets:  it = software, IT, data, ML (ISCO 25 ICT professionals, 35 ICT technicians, 2120 statisticians/data)
          technical = other engineering and technicians (ISCO 214x/215x engineers, 31xx science/engineering technicians)
          non_tech = everything else
Ground truth: EURES rows carry an ESCO occupation, mapped to ISCO via the ESCO API (cached in config/esco_isco.json).
"""
import asyncio, json, os, sys, time
import httpx, polars as pl

DAY = "2026-12-07"
CACHE = "config/esco_isco.json"

IT_RE = (r"(?i)software|develop(er|ment engineer)|programm(er|ierer|eur|ista|atore)|\bcoder\b|devops|\bsre\b|site reliability|"
         r"data (scien\w*|engineer\w*|analy\w*)|machine learning|\bml\b|\bai\b|\bllm|deep learning|computer vision|"
         r"full[- ]?stack|front[- ]?end|back[- ]?end|web (developer|designer)|\bios\b|android|mobile developer|"
         r"\bit\b|i\.t\.|information technology|it[- ](support|specialist|administrator|consultant|engineer|manager)|"
         r"system(s)? (administrator|engineer|analyst)|sysadmin|network (engineer|administrator)|database|\bdba\b|"
         r"cyber|security engineer|cloud|platform engineer|\bqa\b|test (engineer|automation)|tester|scrum master|"
         r"salesforce|\bsap\b|erp (consultant|developer)|solutions? architect|tech lead|\bcto\b|"
         # German, French, Spanish/Portuguese, Italian, Dutch, Polish
         r"entwickler|informatik\w*|fachinformatiker|systemadministrator|anwendungsbetreuer|"
         r"d[ée]veloppeur|informaticien|ing[ée]nieur (logiciel|syst[eè]mes|r[ée]seau|devops|donn[ée]es)|"
         r"desarroll?ador|desenvolvedor|programador|analista (de sistemas|programador)|inform[áa]tic[oa]|engenheiro de (software|dados)|"
         r"sviluppatore|sistemista|ontwikkelaar|informaticus|programista|informatyk|administrator (system|sieci)|"
         # Russian
         r"программист|разработчик|системный администратор|сисадмин|тестировщик|1с|аналитик данных|"
         r"инженер-программист|специалист по информационн|информационн\w* технолог|web-|веб-|"
         # Japanese
         r"エンジニア|プログラマ|開発|インフラ|データサイエン|情報システム")
TECH_RE = (r"(?i)engineer|ingenieur|ing[ée]nieur|ingeniero|engenheiro|ingegnere|inżynier|инженер|"
           r"technician|techniker|technicien|t[ée]cnico|tecnico|technik|техник|"
           r"mechanic|mechaniker|m[ée]canicien|mec[áa]nico|механик|electrician|elektri(ker|k)|[ée]lectricien|electricista|электрик|"
           r"electronic|elektronik|электрон|machinist|cnc|welder|schwei[sß]er|soudeur|soldador|сварщик|"
           r"draftsman|konstrukt|constructeur|проектировщик|technolog|технолог|lab(oratory)? (technician|analyst)|chemist|chemiker|химик")

def isco_bucket(code):
    if not code: return None
    c = code.split(".")[0]
    if c.startswith(("25", "35")) or c.startswith("2120"): return "it"
    if c.startswith(("214", "215", "211", "213", "31")): return "technical"
    return "non_tech"

async def fetch_isco(uris):
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    todo = [u for u in uris if u not in cache]
    sem = asyncio.Semaphore(32)
    async with httpx.AsyncClient(timeout=30) as c:
        async def one(u):
            async with sem:
                for a in range(4):
                    try:
                        r = await c.get("https://ec.europa.eu/esco/api/resource/occupation", params={"uri": u, "language": "en"})
                        if r.status_code == 200:
                            j = r.json(); cache[u] = [j.get("code"), j.get("title")]; return
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(1 + a)
                cache[u] = [None, None]
        await asyncio.gather(*(one(u) for u in todo))
    json.dump(cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    return cache

def main():
    t0 = time.time()
    df = pl.scan_parquet(f"corpus/jobs_corpus_{DAY}.parquet").select(
        "source", "source_type", "title", "restricted",
        occ=pl.col("extra").cast(pl.String).str.extract(r"(http://data\.europa\.eu/esco/occupation/[0-9a-f-]+)", 1)).collect()
    uris = df["occ"].drop_nulls().unique().to_list()
    cache = asyncio.run(fetch_isco(uris))
    m = pl.DataFrame({"occ": list(cache), "isco": [v[0] for v in cache.values()]})
    df = df.join(m, on="occ", how="left").with_columns(
        kw=pl.when(pl.col("title").str.contains(IT_RE)).then(pl.lit("it"))
            .when(pl.col("title").str.contains(TECH_RE)).then(pl.lit("technical")).otherwise(pl.lit("non_tech")),
        code=pl.col("isco").map_elements(isco_bucket, return_dtype=pl.String))
    df = df.with_columns(bucket=pl.coalesce("code", "kw"), method=pl.when(pl.col("code").is_not_null()).then(pl.lit("occupation code")).otherwise(pl.lit("title keywords")))
    print(f"{df.height:,} unique jobs, {len(uris):,} ESCO occupations looked up ({time.time() - t0:.0f}s)\n")

    print("== Keyword accuracy, checked on EURES rows that have a code (multilingual titles)")
    v = df.filter(pl.col("code").is_not_null())
    for b in ["it", "technical"]:
        tp = v.filter((pl.col("code") == b) & (pl.col("kw") == b)).height
        print(f"{b:9}: codes say {v.filter(pl.col('code') == b).height:,}; keywords find {v.filter(pl.col('kw') == b).height:,}; "
              f"recall {tp / max(1, v.filter(pl.col('code') == b).height):.0%}, precision {tp / max(1, v.filter(pl.col('kw') == b).height):.0%}")
    print(pl.crosstab if False else v.group_by("code", "kw").len().sort("code", "kw"))
    with pl.Config(tbl_rows=15, fmt_str_lengths=60):
        print("IT by code, missed by keywords (sample):")
        print(v.filter((pl.col("code") == "it") & (pl.col("kw") != "it")).select("title", "isco").sample(15, seed=1))

    print("\n== Whole corpus")
    tot = df.group_by("bucket").len().with_columns(share=pl.col("len") / df.height).sort("len", descending=True)
    print(tot)
    print(df.group_by("bucket", "restricted").len().sort("bucket", "restricted"))
    with pl.Config(tbl_rows=40):
        print(df.group_by("source").agg(n=pl.len(), it=(pl.col("bucket") == "it").mean(), technical=(pl.col("bucket") == "technical").mean(),
                                        method=pl.col("method").mode().first()).sort("n", descending=True).head(25))
        print(df.group_by("source_type").agg(n=pl.len(), it=(pl.col("bucket") == "it").mean(), technical=(pl.col("bucket") == "technical").mean()).sort("n", descending=True))

if __name__ == "__main__":
    main()
