"""Users for the nightly match, read from the C7 `user_profiles` contract table.

- `--dev`: real users from features/dev/user_profiles (e.g. real:demo) + optionally N synthetic users sampled from the
  full table features/user_profiles (1M `syn:*` load profiles; profiles only, no text).
- full: features/user_profiles (all, or a sample of N plus every real user).

Group key (C9): (dominant archetype, level) -> "a<arch>|L<level>". Users without archetypes (C6 not built yet) fall back
to their top target terms -> "q:<t1>+<t2>+<t3>|L<level>", then to their stage -> "s:<stage>|L<level>", so similar users
still share one retrieval. Location and prefs are never in the key (per-user post-filters).
"""
import os
import re
from collections import Counter

import polars as pl

from ml.core import contracts
from ml.slices.daily_match.config import CFG
from ml.slices.daily_match.index import compound, tokenize
from ml.slices.daily_match.jobs import _NAME_RE as _JOB_NAME_RE, normalize_country

STAGE_LEVEL = {"exp_0_2": 1, "exp_2_5": 2, "exp_5_10": 3, "exp_10_plus": 4}
PROV_ARCH = "users/provisional_archetypes.parquet"   # stand-in archetype names until the C6 `archetypes` table exists
DOMAIN_QUERY_EXPAND = {"ml": "machine learning", "it": "it software", "hr": "hr human resources", "ops": "operations"}

# Stand-in for skills_dict names/aliases for the onboard_user fallback ids ("fb:*") that do not read as plain words.
# Used only when skills_dict is absent (or lacks the id). Everything else: id -> words ("fb:vector_db" -> "vector db").
FB_ALIASES = {
    "fb:llm_eval": ["llm evaluation", "llm eval", "evals", "model evaluation", "ragas", "ai evaluation"],
    "fb:agents": ["agentic", "llm agent", "ai agent", "agents", "multi-agent"],
    "fb:llm": ["llm", "large language model", "genai", "generative ai"],
    "fb:tool_calling": ["tool calling", "tool use", "function calling", "tool-call"],
    "fb:rag": ["rag", "retrieval-augmented", "retrieval augmented"],
    "fb:hybrid_search": ["hybrid search", "bm25", "hybrid retrieval"],
    "fb:vector_db": ["vector database", "vector db", "vector search", "pinecone", "qdrant", "weaviate", "faiss"],
    "fb:postgres": ["postgres"], "fb:cpp": ["c++"], "fb:cicd": ["ci/cd", "github actions", "gitlab ci"],
    "fb:ml": ["machine learning"], "fb:mcp": ["mcp", "model context protocol"],
    "fb:red_teaming": ["red team", "red-team", "jailbreak", "prompt injection"],
    "fb:ai_safety": ["ai safety", "alignment"], "fb:text2sql": ["text-to-sql", "nl2sql", "text2sql"],
    "fb:semantic_cache": ["semantic cach"], "fb:structured_outputs": ["structured output", "pydantic"],
    "fb:anomaly": ["anomaly detection"], "fb:nodejs": ["node.js", "nodejs"], "fb:nextjs": ["next.js", "nextjs"],
    "fb:rate_limit": ["rate limit"], "fb:reranking": ["rerank", "re-rank"], "fb:data_analysis": ["data analysis"],
}
FB_NAMES = {"fb:agents": "LLM agents", "fb:llm": "LLMs", "fb:llm_eval": "LLM evaluation", "fb:rag": "RAG",
            "fb:vector_db": "vector databases", "fb:aws": "AWS", "fb:postgres": "PostgreSQL", "fb:mcp": "MCP",
            "fb:ml": "machine learning", "fb:cpp": "C++", "fb:cicd": "CI/CD", "fb:sql": "SQL", "fb:ai_safety": "AI safety",
            "fb:text2sql": "text-to-SQL", "fb:nodejs": "Node.js", "fb:nextjs": "Next.js", "fb:fastapi": "FastAPI",
            "fb:pytorch": "PyTorch", "fb:mongodb": "MongoDB", "fb:typescript": "TypeScript", "fb:sap": "SAP"}
_ARCH_PLACEHOLDER = re.compile(r"^arch:\d+$")


# ---------------------------------------------------------------- loading
def _maybe(table, day, dev):
    p = contracts.path(table, day, dev)
    return pl.read_parquet(p) if os.path.exists(p) else None


def load_users(dev=False, n_synth: int | None = None, seed=0, day=contracts.DAY) -> pl.DataFrame:
    """Contract-shaped user rows. dev: real users of the dev table + n_synth sampled synthetic ones (default 0).
    full: the whole table, or n_synth sampled synthetic + every real user."""
    full_p = contracts.path("user_profiles", day, False)
    parts = []
    if dev:
        d = _maybe("user_profiles", day, True)
        if d is not None:
            parts.append(d)
        if n_synth:
            syn = pl.scan_parquet(full_p).filter(pl.col("user_id").str.starts_with("syn:")).collect()
            parts.append(syn.sample(min(n_synth, syn.height), seed=seed))
    else:
        f = pl.read_parquet(full_p)
        if n_synth is not None:
            syn = f.filter(pl.col("user_id").str.starts_with("syn:"))
            f = pl.concat([f.filter(~pl.col("user_id").str.starts_with("syn:")),
                           syn.sample(min(n_synth, syn.height), seed=seed)])
        parts.append(f)
    if not parts:
        raise SystemExit("no user_profiles table found (run onboard_user first)")
    return normalize_users(pl.concat([contracts.validate(p, "user_profiles") for p in parts]))


def normalize_users(u: pl.DataFrame) -> pl.DataFrame:
    """Contract rows -> matcher rows (defaults for level / band / country / never_companies, placeholder targets)."""
    cols = list(contracts.SCHEMAS["user_profiles"])
    u = contracts.validate(u, "user_profiles").unique("user_id", keep="first", maintain_order=True)
    lo, hi = CFG["level_window"]
    u = u.with_columns(pl.col("stage").replace(contracts.LEGACY_STAGES))     # old stage ids (stored profiles, eval sets)
    return u.select(cols).with_columns(
        pl.col("level").fill_null(pl.col("stage").replace_strict(STAGE_LEVEL, default=2, return_dtype=pl.Int8)),
        pl.col("level_lo").fill_null(lo),
        pl.when(pl.col("stretch").fill_null(False))
        .then(pl.max_horizontal(pl.col("level_hi").fill_null(hi), pl.lit(CFG["stretch_level_up"])))
        .otherwise(pl.col("level_hi").fill_null(hi)).cast(pl.Int8).alias("level_hi"),
        pl.col("country").map_elements(lambda c: normalize_country(c) or c, return_dtype=pl.String),
        pl.col("never_companies").fill_null([]),
        pl.col("target_text").map_elements(lambda t: None if _ARCH_PLACEHOLDER.match(t) else t, return_dtype=pl.String),
    )


# ---------------------------------------------------------------- skills
class SkillNames:
    """skill_id -> display name and match aliases: skills_dict when present, else FB_ALIASES / the id's words."""

    def __init__(self, dev=False, day=contracts.DAY):
        sd = _maybe("skills_dict", day, dev)
        self.names, self.aliases = {}, {}
        if sd is not None:
            for sid, name, al in sd.select("skill_id", "name", "aliases").iter_rows():
                self.names[sid] = name
                self.aliases[sid] = sorted({a.lower() for a in (al or [])} | {name.lower()})

    def name(self, sid: str) -> str:
        return self.names.get(sid) or FB_NAMES.get(sid) or sid.split(":", 1)[-1].replace("_", " ")

    def alias_list(self, sid: str) -> list[str]:
        if sid in self.aliases:
            return self.aliases[sid]
        return sorted(set(FB_ALIASES.get(sid, [])) | {self.name(sid).lower()})

    def regex(self, sid: str) -> re.Pattern:
        """Left word boundary always; right boundary only for short aliases ('rerank' hits 'reranking', 'sql' not
        'sqlite')."""
        parts = []
        for a in self.alias_list(sid):
            right = r"(?![a-z0-9])" if len(a) < 5 else ""
            parts.append(r"(?<![a-z0-9])" + re.escape(a) + right)
        return re.compile("|".join(parts))


def core_skills(skill_ids, skill_w, n=None) -> list[str]:
    """Top-n skill ids by weight (stable on ties)."""
    ids, ws = list(skill_ids or []), list(skill_w or [])
    order = sorted(range(len(ids)), key=lambda i: -(ws[i] if i < len(ws) else 0.0))
    return [ids[i] for i in order][: n or CFG["n_core_skills"]]


# ---------------------------------------------------------------- round-1 optional profile fields (null-safe)
# main working language per country, for users whose `languages` is null (English is always assumed)
COUNTRY_LANG = {"DE": "de", "AT": "de", "CH": "de", "NL": "nl", "BE": "nl", "FR": "fr", "ES": "es", "IT": "it",
                "PT": "pt", "BR": "pt", "PL": "pl", "CZ": "cs", "SK": "sk", "HU": "hu", "RO": "ro", "BG": "bg",
                "HR": "hr", "SI": "sl", "SE": "sv", "NO": "no", "DK": "da", "FI": "fi", "GR": "el", "RU": "ru",
                "UA": "uk", "TR": "tr", "JP": "ja", "KR": "ko", "CN": "zh", "TW": "zh", "MX": "es", "AR": "es",
                "CO": "es", "CL": "es", "PE": "es", "IL": "he", "EE": "et", "LV": "lv", "LT": "lt"}


RANGE_STAGES = ["new_grad", "exp_0_2", "exp_2_5", "exp_5_10", "exp_10_plus"]


def apply_exp_range(u: dict) -> dict:
    """A chosen experience range (u["exp_range"] = [from_stage, to_stage], RANGE_STAGES ids) -> the level band that
    covers exactly those stages' levels (one more on top with stretch), as offsets from u["level"], plus
    u["level_span"] (absolute) for level fit and reasons. No range: u unchanged."""
    rng = u.get("exp_range")
    if not rng:
        return u
    lo, hi = sorted(rng, key=RANGE_STAGES.index)
    lv = CFG["range_levels"]
    L, H = lv[lo][0], lv[hi][1] + (CFG["stretch_level_up"] if u.get("stretch") else 0)
    u["exp_range"] = [lo, hi]
    u["level_span"] = (L, H)
    u["level_lo"], u["level_hi"] = L - int(u["level"]), H - int(u["level"])
    return u


def exp_years(u: dict) -> float:
    """Real work experience in years: the profile's exp_years, else the low end of the stage (CFG stage_years), else
    a guess from the level."""
    y = u.get("exp_years")
    if y is not None and y == y:
        return float(y)
    sy, st = CFG["stage_years"], contracts.canon_stage(u.get("stage"))
    if st in sy:
        return float(sy[st])
    return {0: 0.0, 1: 0.5, 2: 3.0, 3: 6.0}.get(int(u.get("level") or 1), 10.0)


def languages(u: dict) -> tuple[frozenset, bool]:
    """-> (ISO-639-1 codes the user can work in, known?). Unknown: English + the country's language (soft use only)."""
    ls = u.get("languages")
    if ls:
        return frozenset(str(x).lower()[:2] for x in ls), True
    fb = set(CFG["lang_fallback"])
    if u.get("country") in COUNTRY_LANG:
        fb.add(COUNTRY_LANG[u["country"]])
    return frozenset(fb), False


def countries_ok(u: dict) -> tuple:
    """Countries where onsite/hybrid work is acceptable: countries_ok, else (country,). Sorted ISO codes."""
    cs = {normalize_country(c) or c for c in (u.get("countries_ok") or []) if c}
    if u.get("country"):
        cs.add(u["country"])
    return tuple(sorted(cs))


_PHRASE_SPLIT = re.compile(r"[/;,|]|\bor\b|\band\b|\bopen to\b", re.I)
# a segment naming a place: country / city names (not 2-letter codes: "QA engineer" is not Qatar) or "remote"
_PLACE = re.compile(_JOB_NAME_RE.pattern + r"|\bremote\b", re.I)
# title words that do not change the role (title-fit precision ignores them); stemmed like the tokenizer
TITLE_NOISE = frozenset("""intern internship trainee apprentic junior jr senior sr lead staff princip associ entri
    level fresher graduat grad new i ii iii iv v remot hybrid onsit site full time part contract contractor perman
    temporari m w d f x h all gender opportun role posit job hire hiring urgent immedi joiner wfh work home year yr
    exp experi month base work india team hire""".split()) | frozenset(
    __import__("ml.slices.daily_match.index", fromlist=["tokenize"]).tokenize(
        "intern internship trainee apprentice junior senior principal associate entry graduate remote onsite "
        "permanent temporary opportunity position hiring immediate joiner experience months based"))
_PHRASE_NOISE = set("""role roles position positions job jobs level entry mid senior junior lead staff principal open
    remote only hybrid onsite based team lead full time part interested looking target eu europe emea apac global
    worldwide anywhere""".split())


def role_phrases(u: dict) -> list[tuple[list[str], float]]:
    """Target roles as token lists: target_text split on / ; , or; text in brackets is secondary (tools, not roles;
    weight CFG title_secondary). Segments naming a place ("Bengaluru or remote India") or only seniority are dropped."""
    t = u.get("target_text") or ""
    if not t:
        return []
    sec = CFG["title_secondary"]
    out, seen = [], set()
    t = compound(t)                       # "CI/CD" must not split on "/"
    main = re.sub(r"\([^)]*\)", " ", t)
    brackets = re.findall(r"\(([^)]*)\)", t)
    for text, f in [(main, 1.0)] + [(b, sec) for b in brackets]:
        for seg in _PHRASE_SPLIT.split(text):
            if not seg.strip() or _PLACE.search(seg):
                continue
            toks = [x for x in tokenize(compound(seg)) if x not in _PHRASE_NOISE]
            key = tuple(toks)
            if toks and key not in seen:
                seen.add(key)
                out.append((toks, f))
    for alias in u.get("role_aliases") or []:   # titles employers post for these roles (web: Claude, cached)
        toks = [x for x in tokenize(compound(alias)) if x not in _PHRASE_NOISE]
        if toks and tuple(toks) not in seen:
            seen.add(tuple(toks))
            out.append((toks, 1.0))
    return out


def metros(u: dict) -> tuple:
    """Metro areas the user names in their target text (jobs.METROS keys), e.g. ("bengaluru", "hyderabad")."""
    from ml.slices.daily_match.jobs import METROS
    t = (u.get("target_text") or "").lower()
    return tuple(sorted(m for m, al in METROS.items()
                        if any(re.search(r"(?<![\w])" + re.escape(a) + r"(?![\w])", t) for a in [m] + al[:2])))


# job titles naming a different occupation than an engineering/analytics target: teaching, recruiting, sales, gig labelling
ROLE_CONFLICT = re.compile(r"(?i)\b(trainer|training specialist|tutor|teacher|faculty|instructor|lecturer|professor|"
                           r"post-?doc\w*|recruiter|talent acquisition|sales|account executive|business development|"
                           r"telecaller|annotator|annotation|content writer|ai training)\b")


ROLE_CONFLICT_EXT = re.compile(ROLE_CONFLICT.pattern[:-3] + r"|marketing|marketer|e-?commerce|seo|social media|"
                               r"copywriter|content (?:creation|creator|rewriter|editing|editor|strategist)|"
                               r"growth (?:executive|marketer|marketing|manager|hacker|associate|intern)|"
                               r"customer (?:support|service)|labell?er|labell?ing|rater|linguist|translator|"
                               r"transcri\w+|talent hub|data quality (?:analyst|associate|specialist)|"
                               r"operations executive|executive assistant|project coordinator|coordinator|"
                               r"data operations|data ops|(?:customer|client) success|account manager|"
                               r"technical support|tech support|help ?desk|service desk|call cent(?:er|re)|bpo|"
                               r"voice process)\b", re.I)


def conflict_words(u: dict) -> frozenset:
    """Conflict roles the user's own target names (those are not conflicts for them)."""
    from ml.slices.daily_match.config import CFG
    rc = ROLE_CONFLICT_EXT if CFG["conflict_ext"] else ROLE_CONFLICT
    return frozenset(m.lower() for m in rc.findall(u.get("target_text") or ""))


# ---------------------------------------------------------------- query + group key
def user_tokens(u: dict) -> list[str]:
    t = u.get("target_text") or ""
    return tokenize(t) * CFG["target_repeat"] + tokenize(u.get("query_text") or "")


def user_text(u: dict) -> str:
    """Text for the user's query embedding: query_text (target first, then skills and recent bullets), else target."""
    return (u.get("query_text") or u.get("target_text") or "").strip()


def ranked_archs(u: dict) -> list[tuple[int, float]]:
    """The user's archetypes by weight, highest first (stable on ties)."""
    ids = list(u.get("arch_ids") or [])
    ws = list(u.get("arch_w") or []) or [1.0] * len(ids)
    order = sorted(range(len(ids)), key=lambda i: -(ws[i] if i < len(ws) else 0.0))
    return [(int(ids[i]), float(ws[i]) if i < len(ws) else 0.0) for i in order]


def dominant_arch(u: dict):
    ids = u.get("arch_ids") or []
    if not ids:
        return None
    ws = list(u.get("arch_w") or []) or [1.0] * len(ids)
    return ids[max(range(len(ids)), key=lambda i: ws[i] if i < len(ws) else 0.0)]


def group_key(u: dict) -> str:
    lvl = u.get("level")
    a = dominant_arch(u)
    if a is not None:
        return f"a{a}|L{lvl}"
    toks = tokenize(u.get("target_text") or "") or tokenize(u.get("query_text") or "")
    top = list(dict.fromkeys(toks))[:3]
    if top:
        return "q:" + "+".join(sorted(top)) + f"|L{lvl}"
    return f"s:{u.get('stage')}|L{lvl}"


class ArchText:
    """Query words for an archetype group: C6 `archetypes` (top titles + skills) when present, else the provisional
    archetype's domain name (a crude proxy; 'other' -> no words)."""

    def __init__(self, dev=False, day=contracts.DAY):
        self.text, self.names = {}, {}
        a = _maybe("archetypes", day, dev) if dev else None
        a = a if a is not None else _maybe("archetypes", day, False)
        if a is not None:
            for aid, titles, skills in a.select("arch_id", "top_titles", "top_skills").iter_rows():
                self.text[int(aid)] = " ".join((titles or [])[:5] + (skills or [])[:10])
                self.names[int(aid)] = " · ".join(x for x in [(titles or [""])[0], ", ".join((skills or [])[:2])] if x)
            self.source = "archetypes"
        elif os.path.exists(PROV_ARCH):
            for aid, dom in pl.read_parquet(PROV_ARCH).select("arch_id", "domain").iter_rows():
                self.text[int(aid)] = "" if dom == "other" else " ".join(
                    DOMAIN_QUERY_EXPAND.get(w, w) for w in dom.split("_"))
                self.names[int(aid)] = dom.replace("_", " ")
            self.source = "provisional_archetypes (domain names)"
        else:
            self.source = "none"

    def name(self, arch_id) -> str:
        """Short display name for reasons: '<top title> · <top 2 skills>' (C6), else the domain."""
        return self.names.get(int(arch_id), f"archetype {arch_id}")

    def tokens(self, arch_id) -> list[str]:
        return tokenize(self.text.get(int(arch_id), "")) if arch_id is not None else []


def group_query(members: list[dict], arch_text: ArchText | None = None) -> list[str]:
    """One BM25 query per group. Single member: the user's own tokens (target x2 + query_text). Several: tokens used by
    >= group_query_min_share of members, weighted by their mean count, capped; plus the archetype's words."""
    per = [user_tokens(u) for u in members]
    if len(members) == 1:
        toks = per[0]
    else:
        df, tot = Counter(), Counter()
        for t in per:
            df.update(set(t))
            tot.update(t)
        # ties broken by first use, not by set order (string hashing is randomised per process: the group query,
        # and so the whole group's retrieval, changed from run to run)
        first = {t: i for i, t in enumerate(reversed([t for toks in per for t in toks]))}
        ranked = sorted(df.items(), key=lambda kv: (-kv[1], -first[kv[0]]))
        keep = [t for t, c in ranked if c >= CFG["group_query_min_share"] * len(members)]
        keep = keep[: CFG["group_query_max_tokens"]]
        toks = []
        for t in keep:
            toks += [t] * max(1, round(tot[t] / df[t]))
    a = dominant_arch(members[0])
    if arch_text is not None and a is not None:
        toks = toks + arch_text.tokens(a)
    return toks
