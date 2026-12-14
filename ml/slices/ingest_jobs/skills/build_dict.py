"""Build the C1 skill dictionary (contract table `skills_dict`) from ESCO + manual skills.

    uv run python -m ml.slices.ingest_jobs.skills.build_dict [--dev]

Sources and precedence
1. manual_skills.py (source=manual, id "m:<id>"): tech, tools, licences, Russian. Always wins an alias.
2. ESCO (source=esco, id "esco:<uuid>"): preferred + alternative labels in the corpus languages (LANGS).
   An ESCO skill whose English preferred label equals a manual skill's name/alias is merged into that manual skill
   (its multilingual labels become aliases of the manual skill) instead of becoming a duplicate skill.

Alias cleaning (ESCO only; manual aliases are curated by hand)
- "Python (computer programming)" -> "python (computer programming)" and "python" (parenthetical stripped).
- dropped: < 3 chars, no letters, > 6 tokens (never occurs verbatim), phrases starting/ending in a function word
  ("and procedures"), single words that are not an ESCO preferred label ("design" is an alt label of "think
  creatively"), and anything in stop_aliases.txt (reviewed by hand from the most frequent hits on dev, see README).
- short all-caps acronyms (<= 4 chars, e.g. "ABAP", "HACCP") become case-sensitive ("=ABAP").
- an alias claimed by several ESCO skills goes to the skill that has it as preferred label (English first);
  if still tied it is dropped as ambiguous.
"""
import argparse
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

import polars as pl

from ml.core import contracts
from ml.core.skill_matcher import normalize
from ml.slices.ingest_jobs.skills import manual_skills
from ml.slices.ingest_jobs.skills.esco_fetch import load_esco

# languages present in the corpus (EURES etc.); ESCO has no Russian, the manual list covers Trudvsem
LANGS = ["en", "en-us", "de", "nl", "fr", "es", "it", "pt", "sv", "da", "no", "fi", "pl", "cs", "sk", "sl", "hr",
         "bg", "ro", "hu", "lt", "lv", "et"]

# ESCO aliases that are common words / too ambiguous in job ads (reviewed on dev hit frequencies, see README)
STOP_ALIASES = set("""
""".split("\n")) - {""}
EDGE_STOP = set("a an the and or of to be in on for with by at as from und oder der die das ein eine zu von mit "
                "et ou le la les de des du un une y o el los las en van het een op voor og och i".split())
STOP_ALIASES_FILE = __file__.replace("build_dict.py", "stop_aliases.txt")


def _load_stop():
    stop = set()
    try:
        for line in open(STOP_ALIASES_FILE, encoding="utf-8"):
            line = line.split("#", 1)[0].strip()
            if line:
                stop.add(normalize(line))
    except FileNotFoundError:
        pass
    return stop


def _clean(label: str) -> str:
    label = unicodedata.normalize("NFC", label).strip().strip(".;,")
    return re.sub(r"\s+", " ", label)


def _variants(label: str):
    """Yield (alias, is_stripped_variant)."""
    label = _clean(label)
    if not label:
        return
    yield label
    stripped = _clean(re.sub(r"\s*\([^)]*\)", "", label))
    if stripped and stripped != label:
        yield stripped


def _esco_alias_ok(alias: str, stop) -> bool:
    key = normalize(alias)
    if len(key) < 3 or not any(c.isalpha() for c in key) or len(key.split()) > 6:
        return False
    if key in stop:
        return False
    toks = key.split()
    if len(toks) > 1 and (toks[0] in EDGE_STOP or toks[-1] in EDGE_STOP):  # "and procedures", "a computer"
        return False
    if any(c in alias for c in "()[]/"):  # "x (y)" kept via stripped variant; slashes are label lists
        return False
    return True


def _esco_form(alias: str) -> str:
    """Short all-caps acronyms are case-sensitive."""
    if len(alias) <= 4 and alias.isupper() and " " not in alias:
        return "=" + alias
    return alias


def _lang_token_df(n_per_lang=3000, seed=0):
    """{lang: (n_docs, {token: doc_freq})} on a dev-corpus sample; null language counted as "en". Cached."""
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "lang_token_df.json")
    if os.path.exists(cache):
        return {k: (v[0], v[1]) for k, v in json.load(open(cache, encoding="utf-8")).items()}
    df = (pl.read_parquet(contracts.DEV_CORPUS, columns=["language", "description"])
          .filter(pl.col("description").is_not_null())
          .with_columns(pl.col("language").fill_null("en"))
          .filter(pl.int_range(pl.len()).shuffle(seed).over("language") < n_per_lang))
    out = {}
    for lang, grp in df.group_by("language"):
        c = Counter()
        for d in grp["description"]:
            c.update(set(re.findall(r"\w+", normalize(d))))
        out[lang[0]] = (grp.height, {t: n for t, n in c.items() if n >= 2})
    json.dump(out, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return out


def _single_ok(key, lang, is_pref, en_single, rec, lang_df, min_docs=300, max_df=0.003):
    """Single-word ESCO aliases are the main precision risk. Keep one only if
    - it is a preferred label as written (not an alt label, not a stripped "(...)" variant),
    - the skill's English preferred label is itself one word ("logistics"/"Logistik", not "solution deployment"),
    - it is not a common word in another corpus language where it is not this skill's label
      ("lassen" = weld in nl but "let" in de; "montage", "paris", "operation")."""
    if not (is_pref and en_single):
        return False
    own = {"en", "en-us"} if lang in ("en", "en-us") else {lang}
    for other, (n, df) in lang_df.items():
        if other in own or n < min_docs:
            continue
        if df.get(key, 0) / n > max_df:
            lab = rec["pref"].get(other)
            if not (lab and normalize(_clean(lab)) == key):
                return False
    return True


def _manual_entries():
    out = []
    for kind, rows in (("tech", manual_skills.TECH), ("ru", manual_skills.RUSSIAN)):
        for sid, name, aliases in rows:
            al = list(dict.fromkeys(aliases))
            plain = {normalize(a.lstrip("=~")) for a in al}
            if normalize(name) not in plain:
                al.insert(0, name)
            out.append(("m:" + sid, name, al))
    return out


def build(stop=None) -> pl.DataFrame:
    stop = _load_stop() if stop is None else stop
    manual = _manual_entries()
    # case-insensitive keys owned by manual skills (case-sensitive manual aliases don't block ESCO, except same text)
    manual_key = {}
    for sid, name, al in manual:
        for a in [name] + al:
            k = normalize(a.lstrip("=~"))
            if a[0] not in "=~":
                manual_key.setdefault(k, sid)
    manual_names = {normalize(name): sid for sid, name, _ in manual}

    esco = load_esco()
    lang_df = _lang_token_df()
    # 1) collect ESCO candidate aliases with a priority score
    claims = defaultdict(list)  # key -> [(score, skill_id, form)]
    esco_name, merged_into = {}, {}
    for uri, rec in esco.items():
        sid = "esco:" + uri.rsplit("/", 1)[-1]
        en = rec["pref"].get("en") or rec["pref"].get("en-us") or next(iter(rec["pref"].values()), None)
        if not en:
            continue
        esco_name[sid] = _clean(en)
        en_keys = {normalize(v) for v in _variants(en)}
        target = next((manual_names.get(k) or manual_key.get(k) for k in en_keys
                       if k in manual_names or k in manual_key), None)
        if target:
            merged_into[sid] = target
        en_single = " " not in normalize(_clean(en)) and "(" not in en
        for lang in LANGS:
            labels = [(rec["pref"][lang], 2)] if rec["pref"].get(lang) else []
            labels += [(a, 0) for a in (rec["alt"].get(lang) or [])]
            for label, pref in labels:
                for j, v in enumerate(_variants(label)):
                    if not _esco_alias_ok(v, stop):
                        continue
                    key = normalize(v)
                    if " " not in key and not _single_ok(key, lang, pref and not j, en_single, rec, lang_df):
                        continue
                    score = pref + (1 if lang in ("en", "en-us") else 0) - (0.5 if j else 0)
                    claims[normalize(v)].append((score, sid, _esco_form(v)))

    # 2) resolve: manual wins; else best-scoring ESCO skill; ties between different skills -> drop
    aliases = defaultdict(list)
    n_amb = 0
    for key, cl in claims.items():
        if key in manual_key:
            continue
        cl.sort(key=lambda t: -t[0])
        best = cl[0]
        rivals = {merged_into.get(s, s) for sc, s, _ in cl if sc == best[0]}
        if len(rivals) > 1:
            n_amb += 1
            continue
        owner = merged_into.get(best[1], best[1])
        aliases[owner].append(best[2])

    rows = []
    for sid, name, al in manual:
        extra = [a for a in aliases.pop(sid, []) if normalize(a.lstrip("=")) not in manual_key]
        rows.append({"skill_id": sid, "name": name, "aliases": list(dict.fromkeys(al + extra)), "source": "manual"})
    for sid, al in aliases.items():
        if sid in merged_into:
            continue
        rows.append({"skill_id": sid, "name": esco_name[sid], "aliases": list(dict.fromkeys(al)), "source": "esco"})
    df = pl.DataFrame(rows, schema={"skill_id": pl.String, "name": pl.String, "aliases": pl.List(pl.String),
                                    "source": pl.String})
    df = df.with_columns(pl.lit(None, dtype=pl.String).alias("family")).sort("skill_id")
    print(f"skills_dict: {df.height} skills ({(df['source'] == 'manual').sum()} manual, "
          f"{(df['source'] == 'esco').sum()} esco; {len(merged_into)} esco merged into manual), "
          f"{df['aliases'].list.len().sum()} aliases, {n_amb} ambiguous ESCO aliases dropped")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    print("wrote", contracts.write(build(), "skills_dict", dev=args.dev))


if __name__ == "__main__":
    main()
