"""Merge the role-graph drafts, validate them, tag in-scope jobs and measure coverage.

  uv run python code/role_graph.py

Reads data/role_graph/drafts/*.json (format: data/role_graph/SPEC.md); a draft's "extend" list adds title / veto
phrases (and sets other keys, e.g. "generic") on nodes another draft defines. Checks that every parent / related id exists,
that there are no cycles and no duplicate ids. Tags every in-scope job title with the nodes whose title phrases it
contains (whole words, case-insensitive) and that no not_titles phrase vetoes. Writes:
  data/role_graph/graph.json        merged nodes + edges + per-node job counts (all / last 30 days)
  data/role_graph/job_nodes.parquet uid -> list of node ids
and prints coverage per bucket and the most frequent untagged titles.
"""
import glob, json, re, sys
from collections import Counter
import polars as pl

OUT = "data/role_graph"


def load():
    nodes, src, ext = {}, {}, []
    for fn in sorted(glob.glob(f"{OUT}/drafts/*.json")):
        d = json.load(open(fn, encoding="utf-8"))
        for n in d["nodes"]:
            if n["id"] in nodes:
                print(f"  duplicate id {n['id']} in {fn} (also in {src[n['id']]}); keeping the first")
                continue
            n["domain"] = n.get("domain") or d.get("domain")
            nodes[n["id"]] = n
            src[n["id"]] = fn
        ext += [(fn, e) for e in d.get("extend") or []]
    for fn, e in ext:                                   # aliases added to another draft's node
        n = nodes.get(e["id"])
        if n is None:
            print(f"  {fn}: extend of unknown node {e['id']}")
            continue
        for k in ("titles", "not_titles"):
            n[k] = list(dict.fromkeys((n.get(k) or []) + [p.lower() for p in e.get(k) or []]))
        n.update({k: v for k, v in e.items() if k not in ("id", "titles", "not_titles")})   # e.g. "generic": true
    return nodes


def validate(nodes):
    bad = 0
    for n in nodes.values():
        for p in n.get("parents") or []:
            if p not in nodes:
                print(f"  {n['id']}: unknown parent {p}"); bad += 1
        for r in n.get("related") or []:
            if r.get("id") not in nodes:
                print(f"  {n['id']}: unknown related {r.get('id')}"); bad += 1
    state = {}
    def visit(i, path):
        if state.get(i) == 1:
            print("  cycle:", " -> ".join(path + [i])); return True
        if state.get(i) == 2:
            return False
        state[i] = 1
        cyc = any(visit(p, path + [i]) for p in nodes[i].get("parents") or [] if p in nodes)
        state[i] = 2
        return cyc
    cycles = sum(visit(i, []) for i in nodes)
    return bad, cycles


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uff66-\uff9f]")


def phrase_rx(ps):
    """Whole-word match of any phrase (case-insensitive input expected lower-cased). Phrases with Japanese / Chinese
    characters match as substrings: those scripts don't separate words ("【大阪】インフラエンジニア/未経験")."""
    ps = sorted({p.strip().lower() for p in ps if p and p.strip()}, key=len, reverse=True)
    if not ps:
        return None
    lat = [p for p in ps if not _CJK.search(p)]
    cjk = [p for p in ps if _CJK.search(p)]
    alts = ([r"(?<![\w])(?:" + "|".join(re.escape(p) for p in lat) + r")(?![\w])"] if lat else []) + \
           ([r"(?:" + "|".join(re.escape(p) for p in cjk) + r")"] if cjk else [])
    return re.compile("|".join(alts))


def tag(nodes, titles):
    rx = {i: (phrase_rx(n.get("titles") or []), phrase_rx(n.get("not_titles") or [])) for i, n in nodes.items()}
    rx = {i: v for i, v in rx.items() if v[0] is not None}
    out = []
    for t in titles:
        hit = [i for i, (yes, no) in rx.items() if yes.search(t) and not (no and no.search(t))]
        out.append(hit)
    return out


def main():
    nodes = load()
    bad, cycles = validate(nodes)
    print(f"{len(nodes)} nodes; {bad} bad references; {cycles} cycles")
    t = pl.read_parquet(f"{OUT}/scope_titles.parquet", columns=["uid", "title_lc", "bucket", "age_days"])
    u = t.unique("title_lc").select("title_lc")
    tags = tag(nodes, u["title_lc"].to_list())
    tmap = pl.DataFrame({"title_lc": u["title_lc"], "nodes": tags}, schema={"title_lc": pl.String, "nodes": pl.List(pl.String)})
    jt = t.join(tmap, on="title_lc", how="left")
    jt.select("uid", "nodes").write_parquet(f"{OUT}/job_nodes.parquet", compression="zstd")
    jt = jt.with_columns(tagged=pl.col("nodes").list.len() > 0)
    print("coverage by bucket (all ages / last 90 days):")
    for b, g in jt.group_by("bucket"):
        r = g.filter(pl.col("age_days") <= 90)
        print(f"  {b[0]:8} {g['tagged'].mean():.3f} of {g.height:,} | {r['tagged'].mean():.3f} of {r.height:,}")
    print(f"  all      {jt['tagged'].mean():.3f} of {jt.height:,}")
    un = jt.filter(~pl.col("tagged") & (pl.col("age_days") <= 90)).group_by("title_lc").len().sort("len", descending=True)
    print("most frequent untagged titles (90 days):", un.head(30).rows())
    ex = jt.explode("nodes").filter(pl.col("nodes").is_not_null())
    cnt = {r["nodes"]: (r["n"], r["n30"]) for r in ex.group_by("nodes").agg(
        pl.len().alias("n"), (pl.col("age_days") <= 30).sum().alias("n30")).iter_rows(named=True)}
    multi = jt.filter(pl.col("nodes").list.len() > 3).height
    print(f"jobs with > 3 nodes: {multi:,}")
    edges = []
    for n in nodes.values():
        for p in n.get("parents") or []:
            edges.append({"a": p, "b": n["id"], "kind": "parent", "w": float((n.get("parent_w") or {}).get(p, 1.0))})
        for r in n.get("related") or []:
            edges.append({"a": n["id"], "b": r["id"], "kind": "related", "w": float(r.get("w", 0.5))})
    for n in nodes.values():
        n["n_jobs"], n["n_jobs_30d"] = cnt.get(n["id"], (0, 0))
    json.dump({"nodes": list(nodes.values()), "edges": edges}, open(f"{OUT}/graph.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"wrote {OUT}/graph.json ({len(edges)} edges) and {OUT}/job_nodes.parquet")


if __name__ == "__main__":
    sys.exit(main())
