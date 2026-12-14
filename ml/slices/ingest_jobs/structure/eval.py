"""C2 eval on the dev sample.

uv run python -m ml.slices.ingest_jobs.structure.eval coverage      # coverage per language (needs a --dev run first)
uv run python -m ml.slices.ingest_jobs.structure.eval dump SEED     # print a 50-job hand-check sample (snippets)
uv run python -m ml.slices.ingest_jobs.structure.eval score SEED    # exp_min accuracy vs eval/handcheck_exp_seed<SEED>.json
uv run python -m ml.slices.ingest_jobs.structure.eval langs 31      # langs_required vs eval/handcheck_langs_seed31.json
  seed 7 = tuning sample (rules were fixed after reading it), seed 8 = held-out sample (labelled, never tuned on).

The corpus `language` column is null for ~78% of dev rows, so coverage uses a cheap stopword / script detector
(only for reporting; nothing in the extractor depends on language).
"""
import json
import os
import re
import sys
from collections import Counter

import polars as pl

from ml.core import contracts

HERE = os.path.dirname(__file__)
N = 50


def _labels_path(seed):
    return os.path.join(HERE, "eval", f"handcheck_exp_seed{seed}.json")

_STOP = {
    "en": "the and of to in for with you our we are is will on as be your",
    "de": "und der die das mit für wir sie ist ein eine zu von den im auf du ihre",
    "fr": "et de la le les des pour vous un une en du dans nous est sur avec",
    "nl": "en de het van een voor je met wij jij zijn op te in ons naar",
    "es": "y de la el en los para con las una del por que su tu nuestro",
    "pt": "e de da do em para com os uma que no na você das seu",
    "it": "e di il la per con una che del della in un sono nel le",
    "sv": "och att för med som du en på är vi av till det har",
    "no": "og for med som du en på er vi av til det har i ikke",
    "da": "og at for med som du en på er vi af til det har i",
    "pl": "i w na z do oraz się dla jest w od pracy przez",
    "cs": "a v na s se pro je k do o z práce nebo",
    "fi": "ja on että sekä tai sinä me olemme työ kanssa",
}
_STOP = {k: set(v.split()) for k, v in _STOP.items()}
_WORD = re.compile(r"[^\W\d_]+")


def detect(text, given=None):
    if given:
        return given
    if not text:
        return "empty"
    t = text[:2000]
    if len(re.findall(r"[぀-ヿ]", t)) > 20:
        return "ja"
    if len(re.findall(r"[一-鿿]", t)) > 50:
        return "zh"
    cyr = len(re.findall(r"[а-яА-ЯёЁ]", t))
    if cyr > 100:
        return "bg" if len(re.findall(r"[ъ]", t)) > cyr * 0.01 and " за " in t else "ru"
    words = [w.lower() for w in _WORD.findall(t)]
    if not words:
        return "other"
    c = {k: sum(w in s for w in words) for k, s in _STOP.items()}
    best = max(c, key=c.get)
    return best if c[best] >= 3 else "other"


def coverage():
    corp = pl.read_parquet(contracts.DEV_CORPUS, columns=["uid", "description", "language"])
    st = contracts.read("job_structure", dev=True, lazy=False)
    lang = [detect(d, g) for d, g in zip(corp["description"], corp["language"])]
    df = corp.select("uid").with_columns(pl.Series("lang", lang)).join(st, on="uid")
    out = (df.group_by("lang").agg(
        pl.len().alias("n"),
        pl.col("sections_found").list.len().gt(0).mean().alias("any_section"),
        pl.col("sections_found").list.contains("requirements").mean().alias("req_section"),
        pl.col("exp_min").is_not_null().mean().alias("exp_found"),
        pl.col("qual_level").is_not_null().mean().alias("qual_found"),
        pl.col("must_haves").list.len().gt(0).mean().alias("must_haves"),
        pl.col("confidence").mean().alias("mean_conf"),
    ).sort("n", descending=True))
    with pl.Config(tbl_rows=40, float_precision=2, tbl_width_chars=200):
        print(out)
    return out


_SNIP = re.compile(
    r"(?i)[^\n]{0,90}(?:\d+\s*\+?\s*(?:-|–|to|bis|à|a)?\s*\d*\s*(?:years?|yrs|jahre?n?|ans?|années|jaar|años|anni|anos|"
    r"år|lat|let|года|лет|год|months?|monate?n?|mois|meses)|exp[eé]rien|erfahrung|ervaring|esperienz|опыт|стаж|"
    r"graduate|einsteiger|débutant|starter|entry|junior|senior)[^\n]{0,90}")


def _sample(seed):
    corp = pl.read_parquet(contracts.DEV_CORPUS, columns=["uid", "title", "description"])
    corp = corp.filter(pl.col("description").str.len_chars() > 200).sample(N, seed=seed)
    st = contracts.read("job_structure", dev=True, lazy=False)
    return corp.join(st.select("uid", "exp_min", "exp_max"), on="uid", how="left")


def dump(seed):
    for r in _sample(seed).iter_rows(named=True):
        snips = [m.group(0).strip() for m in _SNIP.finditer(r["description"])][:8]
        print(json.dumps({"uid": r["uid"], "title": r["title"], "pred": [r["exp_min"], r["exp_max"]],
                          "snips": snips}, ensure_ascii=False))


def score(seed):
    labels = json.load(open(_labels_path(seed), encoding="utf-8"))
    s = _sample(seed)
    pred = dict(zip(s["uid"], s["exp_min"]))
    rows = []
    for uid, lab in labels.items():
        if uid.startswith("_"):
            continue
        p = pred.get(uid)
        gold = lab["exp_min"]
        rows.append((uid, gold, p, (gold is None and p is None) or (gold is not None and p is not None
                                                                     and abs(gold - p) < 1e-6)))
    n = len(rows)
    acc = sum(r[3] for r in rows) / n
    with_gold = [r for r in rows if r[1] is not None]
    tp = sum(r[3] for r in with_gold)
    fp = sum(1 for r in rows if r[1] is None and r[2] is not None)
    print(f"exp_min exact accuracy {acc:.2%} on {n} jobs | gold has exp: {len(with_gold)}, "
          f"found & correct: {tp} (recall {tp / max(len(with_gold), 1):.0%}) | false positives on no-exp jobs: {fp}")
    for r in rows:
        if not r[3]:
            print("  miss", r)
    return acc


def langs(seed=31):
    """langs_required vs eval/handcheck_langs_seed<SEED>.json: exact-set accuracy and per-code precision / recall."""
    from .extract import structure_one
    lab = json.load(open(os.path.join(HERE, "eval", f"handcheck_langs_seed{seed}.json"), encoding="utf-8"))["labels"]
    corp = pl.read_parquet(contracts.DEV_CORPUS, columns=["uid", "title", "description"])
    corp = corp.filter(pl.col("uid").is_in([x["uid"] for x in lab]))
    pred = {u: structure_one(u, t, d)["langs_required"] for u, t, d in corp.iter_rows()}
    exact = tp = fp = fn = 0
    for x in lab:
        g, p = set(x["langs"] or []), set(pred.get(x["uid"]) or [])
        exact += g == p
        tp, fp, fn = tp + len(g & p), fp + len(p - g), fn + len(g - p)
        if g != p:
            print(f"  miss {x['uid'][:10]} gold={sorted(g)} pred={sorted(p)}")
    print(f"langs_required exact-set accuracy {exact}/{len(lab)} | per-code precision {tp / max(tp + fp, 1):.2f} "
          f"recall {tp / max(tp + fn, 1):.2f} (tp {tp}, fp {fp}, fn {fn})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "coverage"
    if cmd == "coverage":
        coverage()
    else:
        {"dump": dump, "score": score, "langs": langs}[cmd](int(sys.argv[2]) if len(sys.argv) > 2 else 7)
